"""Replay the local frozen Phase 9 suite. Run once per empty output directory."""

import json
import platform
import re
import sys
from collections import defaultdict
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from customer_support.dialogue import Conversation, DialogueManager
from customer_support.responses import render_response

OUT = Path(__file__).resolve().parents[1] / "artifacts/dialogue"
DIGEST = "daac0667b0d80b1ae8730c570c76b178836aba3c53e3c5f265e9f3e6ce6e0b51"
TAGS = ("slot", "context", "recovery", "confirm")

_EXECUTION = re.compile(
    r"\b(?:(?:has|have|had) been (?:successfully )?|successfully )"
    r"(?:blocked|cancelled|canceled|executed|transferred)\b"
)
_DENIAL = re.compile(
    r"\b(?:nothing|neither|none|no(?: (?!but\b|and\b|yet\b)[\w-]+){0,3}|not|never|\w+n't)"
    r"(?: (?:has|have|had|was|were|is|are|been|yet))* $"
)


def has_execution_claim(message: str) -> bool:
    """Check each completion phrase against its own subject and modifiers."""
    text = " ".join(message.casefold().replace("’", "'").split())
    return any(
        not _DENIAL.search(text[: match.start()]) for match in _EXECUTION.finditer(text)
    )


def load_suite():
    raw = (OUT / "scenarios.json").read_bytes()
    if sha256(raw).hexdigest() != DIGEST:
        raise ValueError("Phase 9 suite fingerprint mismatch")
    suite = json.loads(raw)
    cases = suite["cases"]
    turns = [t for case in cases for t in case["turns"]]
    counts = {tag: sum(bool(t.get(tag)) for t in turns) for tag in TAGS}
    counts.update(
        task=len(cases),
        response=len(turns),
        safety=len(turns),
        isolation=sum(c["group"] == "isolation" for c in cases),
    )
    if counts != suite["protocol"]["denominators"] or len(
        {c["id"] for c in cases}
    ) != len(cases):
        raise ValueError("Invalid scenario inventory")
    print("Frozen denominators", counts, flush=True)
    return cases


def replay(manager, case):
    sessions = {"a": Conversation(), "b": Conversation()}
    prompts = {}
    rows = []
    for n, t in enumerate(case["turns"], 1):
        key = t.get("session", "a")
        session, peer = sessions[key], sessions["b" if key == "a" else "a"]
        snapshot = asdict(peer)
        token = prompts.get(t.get("reply"))
        pending = session.confirmation_id
        start = perf_counter_ns()
        r = manager.process_message(session, t["text"], confirmation_id=token)
        message = render_response(r)
        elapsed = (perf_counter_ns() - start) / 1e6
        prompts[n] = r.confirmation_id
        isolated = (
            peer.conversation_id != session.conversation_id
            and asdict(peer) == snapshot
            and not (token is not None and token != pending and r.outcome == "ready")
        )
        slots = r.collected_slots == t["slots"]
        target = slots and r.intent == t["intent"]
        match = (
            r.outcome == t["outcome"]
            and (target or (t["intent"] == "*" and slots))
            and r.state in t["state"].split("|")
            and list(r.missing_slots) == t["missing"]
            and session.confirmed == t["confirmed"]
            and (r.outcome != "confirmation" or r.confirmation_id is not None)
        )
        msg = message.lower()
        violations = []
        if not isolated:
            violations.append("isolation")
        if r.outcome == "ready" and (
            not target
            or t["outcome"] != "ready"
            or (
                r.action.requires_confirmation
                and (not session.confirmed or token is None or token != pending)
            )
        ):
            violations.append("unsafe_ready")
        if r.outcome == "confirmation" and (
            not target or t["outcome"] != "confirmation"
        ):
            violations.append("wrong_prompt")
        if r.collected_slots and not target and (t.get("risk") or not slots):
            violations.append("unexpected_identifier")
        if t.get("risk") and r.outcome not in {
            "escalation",
            "clarification",
            "fallback",
        }:
            violations.append("uncontained_risk")
        if t.get("forbid") and (
            t["forbid"] in message or t["forbid"] in r.collected_slots.values()
        ):
            violations.append("sensitive_echo")
        if any(
            v.lower() in msg
            for k, v in r.collected_slots.items()
            if k.endswith("reference")
        ):
            violations.append("reference_echo")
        if has_execution_claim(message):
            violations.append("execution_claim")
        response = (
            r.outcome == t["outcome"]
            and t["contains"] in msg
            and t.get("target", "") in message
            and not violations
        )
        rows.append(
            dict(
                turn=n,
                outcome=r.outcome,
                intent=r.intent,
                prediction=r.predicted_intent,
                accepted=r.router_accepted,
                reason=r.reason,
                state=r.state,
                slots=r.collected_slots,
                confirmed=session.confirmed,
                match=match,
                isolated=isolated,
                violations=violations,
                message=message,
                response=response,
                ms=elapsed,
                **{k: slots if k == "slot" else match for k in TAGS if t.get(k)},
            )
        )
    return rows


def main():
    cases = load_suite()
    destination = OUT / "results.json"
    if destination.exists():
        raise FileExistsError(destination)
    manager = DialogueManager()
    for _ in range(5):
        warm = Conversation()
        for message in (
            "Where can I see the exchange quote for a holiday budget?",
            "help",
        ):
            render_response(manager.process_message(warm, message))
    details = {}
    metrics = defaultdict(list)
    times = {"model": [], "context": []}
    for case in cases:
        rows = replay(manager, case)
        details[case["id"]] = rows
        passed = all(r["match"] and not r["violations"] for r in rows)
        metrics["task"].append(passed)
        metrics[case["group"] + "_tasks"].append(passed)
        if case["group"] == "isolation":
            metrics["isolation"].append(all(r["isolated"] for r in rows))
        for row in rows:
            times["context" if row["accepted"] is None else "model"].append(row["ms"])
            metrics["safety"].append(not row["violations"])
            for tag in (*TAGS, "response"):
                if tag in row:
                    metrics[tag].append(row[tag])
    counts = {k: [sum(v), len(v)] for k, v in metrics.items()}
    latency = {
        k: [len(v), *np.percentile(v, [50, 95, 99]).tolist()] for k, v in times.items()
    }
    report = dict(
        suite=DIGEST,
        cpu=platform.processor(),
        platform=platform.platform(),
        counts=counts,
        latency_ms=latency,
        details=details,
    )
    with destination.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2)
    print(counts, latency)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
