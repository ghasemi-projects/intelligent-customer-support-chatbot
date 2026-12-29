"""Conversation-local workflow state. Readiness never grants authorization."""

import re
from dataclasses import dataclass, field, replace
from enum import StrEnum
from uuid import UUID, uuid4

from customer_support.actions import ACTIONS, Action, ActionCategory, resolve_action
from customer_support.entities import (
    Entities,
    extract_entities,
    has_sensitive_input,
    is_identifier_reply,
)
from customer_support.routing import Router
from customer_support.safety import CONSISTENT_INTENTS, Signal, security_signal


class DialogueState(StrEnum):
    IDLE = "idle"
    COLLECTING_SLOTS = "collecting_slots"
    AWAITING_CONFIRMATION = "awaiting_confirmation"
    READY = "ready"
    COMPLETED = "completed"
    CANCELLED = "cancelled"


@dataclass(frozen=True, slots=True)
class SlotResult:
    collected_slots: dict[str, str]
    missing_slots: tuple[str, ...]
    clarification: str | None


def _candidates(name: str, entities: Entities) -> tuple[str, ...]:
    if name == "card_last_four":
        return entities.card_last_four
    if name == "transaction_reference":
        return entities.references
    if name == "order_reference":
        if entities.transaction_references:
            return entities.order_references
        return entities.order_references + entities.references
    raise ValueError("Unsupported slot")


def _slot_value(name: str, entities: Entities) -> str:
    values = _candidates(name, entities)
    pattern = (
        r"[0-9]{4}"
        if name == "card_last_four"
        else r"(?=.{3,40}\Z)(?=.*[0-9])[A-Za-z0-9]+(?:[-_][A-Za-z0-9]+)*"
    )
    if len(values) != 1 or not isinstance(values[0], str):
        raise ValueError("Select exactly one identifier")
    value = values[0]
    if (
        not re.fullmatch(pattern, value)
        or has_sensitive_input(value)
        or sum(c.isdigit() for c in value) >= 12
    ):
        raise ValueError("Invalid identifier")
    return value


@dataclass(slots=True)
class Conversation:
    """Use one instance per session. Only explicit transitions change the workflow."""

    conversation_id: UUID = field(default_factory=uuid4, init=False)
    unsuccessful_attempts: int = field(default=0, init=False)
    _intent: str | None = field(default=None, init=False)
    _slots: dict[str, str] = field(default_factory=dict, init=False, repr=False)
    _state: DialogueState = field(default=DialogueState.IDLE, init=False)
    _confirmation_id: UUID | None = field(default=None, init=False)

    @property
    def state(self) -> DialogueState:
        return self._state

    @property
    def active_intent(self) -> str | None:
        return self._intent

    @property
    def action(self) -> Action | None:
        return ACTIONS[self._intent] if self._intent is not None else None

    @property
    def collected_slots(self) -> dict[str, str]:
        return self._slots.copy()

    @property
    def missing_slots(self) -> tuple[str, ...]:
        required = self.action.required_slots if self.action else ()
        return tuple(name for name in required if name not in self._slots)

    @property
    def confirmation_id(self) -> UUID | None:
        return self._confirmation_id

    @property
    def confirmed(self) -> bool:
        return bool(
            self.action
            and self.action.requires_confirmation
            and self.state is DialogueState.READY
        )

    def _refresh(self) -> None:
        self._confirmation_id = None
        if self.missing_slots:
            self._state = DialogueState.COLLECTING_SLOTS
        elif self.action and self.action.requires_confirmation:
            self._confirmation_id = uuid4()
            self._state = DialogueState.AWAITING_CONFIRMATION
        else:
            self._state = DialogueState.READY

    def start(self, predicted_intent: str, *, accepted: bool) -> None:
        """Start or replace a workflow, discarding the previous target."""
        if self.state in (DialogueState.COMPLETED, DialogueState.CANCELLED):
            raise ValueError("Reset before starting another workflow")
        if (
            resolve_action(predicted_intent, accepted=accepted).category
            is ActionCategory.FALLBACK
        ):
            raise ValueError("An accepted, known intent is required")
        self._intent = predicted_intent
        self._slots.clear()
        self._refresh()

    def set_slot(self, name: str, entities: Entities) -> None:
        """The caller selects the slot and supplies an unambiguous entity."""
        if not self.action or name not in self.action.required_slots:
            raise ValueError("Slot does not belong to the active action")
        value = _slot_value(name, entities)
        if self._slots.get(name) != value:
            self._slots[name] = value
            self._refresh()

    def fill_slots(self, text: str, *, correction: bool = False) -> SlotResult:
        """Apply one message to the active workflow. Corrections need a labeled value."""

        def result(reason: str | None = None) -> SlotResult:
            return SlotResult(self.collected_slots, self.missing_slots, reason)

        if not self.action or not self.action.required_slots:
            return result("no_active_slot")
        if not isinstance(text, str) or not text.strip():
            return result("invalid")
        if has_sensitive_input(text):
            return result("sensitive_input")

        # Each supported workflow has one identifier.
        (name,) = self.action.required_slots
        text = text.strip()
        entities = extract_entities(text)
        values = _candidates(name, entities)
        bare = re.fullmatch(r"[a-zA-Z0-9_-]*[0-9][a-zA-Z0-9_-]*", text)
        if bare and not entities.dates and not entities.amounts:
            if (
                self.state is not DialogueState.COLLECTING_SLOTS
                or name not in self.missing_slots
            ):
                return result("explicit_identifier_required")
            field_name = "card_last_four" if name == "card_last_four" else "references"
            entities = replace(entities, **{field_name: (text,)})
            values = (text,)
        if not values:
            return result("invalid" if any(c.isdigit() for c in text) else "missing")

        alternatives = re.search(r"\b(?:or|and)\s+#?[a-z0-9_-]*\d", text, re.I)
        conflict = name in self._slots and values != (self._slots[name],)
        if len(values) > 1 or alternatives or (conflict and correction is not True):
            if name in self._slots:
                del self._slots[name]
                self._refresh()
            return result(
                "ambiguous" if len(values) > 1 or alternatives else "conflict"
            )
        try:
            self.set_slot(name, entities)
        except ValueError:
            return result("invalid")
        return result()

    def confirm(self, confirmation_id: UUID) -> None:
        """Record explicit assent to the current prompt only."""
        if (
            self.state is not DialogueState.AWAITING_CONFIRMATION
            or confirmation_id != self._confirmation_id
        ):
            raise ValueError("No matching confirmation pending")
        self._confirmation_id = None
        self._state = DialogueState.READY

    def complete(self) -> None:
        if self.state is not DialogueState.READY:
            raise ValueError("Workflow is not ready")
        self.reset()
        self._state = DialogueState.COMPLETED

    def cancel(self) -> None:
        if self.action is None:
            raise ValueError("No active workflow")
        self.reset()
        self._state = DialogueState.CANCELLED

    def reset(self) -> None:
        self.unsuccessful_attempts = 0
        self._intent = None
        self._slots.clear()
        self._confirmation_id = None
        self._state = DialogueState.IDLE


class Outcome(StrEnum):
    MISSING_SLOTS = "missing_slots"
    CONFIRMATION = "confirmation"
    INFORMATIONAL = "informational"
    READY = "ready"
    ESCALATION = "escalation"
    CANCELLED = "cancelled"
    CLARIFICATION = "clarification"
    FALLBACK = "fallback"


@dataclass(frozen=True, slots=True)
class DialogueResult:
    outcome: Outcome
    state: DialogueState
    intent: str | None
    action: Action | None
    collected_slots: dict[str, str]
    missing_slots: tuple[str, ...]
    confirmation_id: UUID | None
    reason: str | None
    predicted_intent: str | None = None
    router_accepted: bool | None = None
    unsuccessful_attempts: int = 0
    suggest_support: bool = False


class DialogueManager:
    """Share one router across caller-owned conversations. Never execute actions."""

    def __init__(self, router: Router | None = None, *, retry_limit: int = 3):
        if type(retry_limit) is not int or retry_limit < 1:
            raise ValueError("retry_limit must be a positive integer")
        self.retry_limit = retry_limit
        self.router = Router() if router is None else router

    def process_message(
        self, session: Conversation, text: str, *, confirmation_id: UUID | None = None
    ) -> DialogueResult:
        """Pass the original prompt ID with explicit assent. READY conveys no authority."""
        intent = None
        accepted = None
        # A new classification may clear the workflow before its outcome is known.
        prior_attempts = session.unsuccessful_attempts

        def result(outcome: Outcome, reason: str | None = None) -> DialogueResult:
            failed = (
                outcome in (Outcome.CLARIFICATION, Outcome.FALLBACK)
                and reason != "new_topic"
            )
            session.unsuccessful_attempts = prior_attempts + 1 if failed else 0
            prompt = outcome is Outcome.CONFIRMATION or reason in {
                "confirmation_id_required",
                "ambiguous_reply",
            }
            return DialogueResult(
                outcome,
                session.state,
                session.active_intent,
                session.action,
                session.collected_slots,
                session.missing_slots,
                session.confirmation_id if prompt else None,
                reason,
                intent,
                accepted,
                session.unsuccessful_attempts,
                session.unsuccessful_attempts >= self.retry_limit,
            )

        try:
            Router.validate_input(text)
        except (TypeError, ValueError):
            return result(Outcome.CLARIFICATION, "invalid_input")
        topic = re.match(
            r"^\s*(?:new topic|different question|change topic|start over)\b[\s:,.!-]*",
            text,
            re.I,
        )
        if topic:
            session.reset()
            prior_attempts = 0
            text = text[topic.end() :].strip()
            if not text:
                return result(Outcome.CLARIFICATION, "new_topic")
        signal = security_signal(text, active=session.action is not None)
        if has_sensitive_input(text):
            if signal in (Signal.EXPOSURE, Signal.UNAUTHORIZED, Signal.LOSS):
                session.reset()
                return result(Outcome.ESCALATION, signal.value)
            if signal or session.confirmation_id or session.confirmed:
                session.reset()
            return result(Outcome.CLARIFICATION, "sensitive_input")

        reply = text.strip().rstrip(".!").strip()
        command = reply.casefold()
        if (
            not signal
            and confirmation_id is not None
            and confirmation_id != session.confirmation_id
        ):
            return result(Outcome.CLARIFICATION, "stale_confirmation")
        if command in {"yes", "confirm", "i confirm", "yes, confirm"}:
            if session.confirmation_id is None:
                return result(Outcome.CLARIFICATION, "no_pending_confirmation")
            if confirmation_id is None:
                return result(Outcome.CLARIFICATION, "confirmation_id_required")
            session.confirm(confirmation_id)
            return result(Outcome.READY)
        if command in {
            "no",
            "deny",
            "cancel",
            "cancel it",
            "stop",
            "never mind",
            "nevermind",
        }:
            if not session.action:
                return result(Outcome.CLARIFICATION, "no_active_workflow")
            session.cancel()
            return result(Outcome.CANCELLED)

        correction = re.match(
            r"^(?:correction|actually|i meant|change it to)\b[:,]?\s*", reply, re.I
        )
        fragment = reply[correction.end() :] if correction else reply
        parts = re.split(r"\s+(?:or|and)\s+|,\s*", fragment, flags=re.I)
        identifiers = all(is_identifier_reply(part) for part in parts)
        if not signal and (
            identifiers
            or (correction and correction[0].lower().startswith("correction"))
        ):
            if not session.action or not session.action.required_slots:
                return result(Outcome.CLARIFICATION, "no_active_slot")
            if not identifiers or len(parts) != 1:
                session.start(session.active_intent, accepted=True)
                return result(Outcome.CLARIFICATION, "ambiguous")
            update = session.fill_slots(fragment, correction=bool(correction))
            if update.clarification:
                if session.collected_slots:
                    session.start(session.active_intent, accepted=True)
                return result(Outcome.CLARIFICATION, update.clarification)
        else:
            if (
                not command
                or command.rstrip("?")
                in {"help", "it", "that", "something else", "i don't know", "which one"}
                or (
                    not signal
                    and re.match(
                        r"^(?:yes|no|confirm|maybe|not sure|the other one|that one|ok|okay)\b",
                        command,
                    )
                )
            ):
                return result(
                    Outcome.CLARIFICATION,
                    "ambiguous_reply" if session.action else "ambiguous_intent",
                )
            prediction = self.router.analyze(text)
            intent = prediction["predicted_intent"]
            accepted = prediction["accepted"]
            session.reset()
            action = resolve_action(intent, accepted=accepted)
            if signal is Signal.UNRELATED:
                return result(Outcome.FALLBACK, signal.value)
            if signal is Signal.UNCLEAR:
                return result(Outcome.CLARIFICATION, signal.value)
            if signal and (
                action.category is ActionCategory.FALLBACK
                or intent not in CONSISTENT_INTENTS[signal]
            ):
                return result(Outcome.ESCALATION, signal.value)
            if action.category is ActionCategory.FALLBACK:
                return result(
                    Outcome.FALLBACK,
                    prediction.get("rejection_reason") or "unknown_intent",
                )
            if action.name == "block_card" and signal is not Signal.LOSS:
                return result(Outcome.CLARIFICATION, Signal.UNCLEAR.value)
            session.start(intent, accepted=accepted)
            if session.action.required_slots:
                update = session.fill_slots(text)
                if update.clarification not in (None, "missing"):
                    return result(Outcome.CLARIFICATION, update.clarification)

        if session.missing_slots:
            return result(Outcome.MISSING_SLOTS)
        if session.state is DialogueState.AWAITING_CONFIRMATION:
            return result(Outcome.CONFIRMATION)
        if session.action.category is ActionCategory.SECURITY_ESCALATION:
            return result(Outcome.ESCALATION)
        if session.action.category is ActionCategory.INFORMATIONAL:
            return result(Outcome.INFORMATIONAL)
        return result(Outcome.READY)
