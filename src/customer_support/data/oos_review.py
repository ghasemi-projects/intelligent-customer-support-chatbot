"""Training and validation candidate review only. No OOS target assignment."""

import re

import pandas as pd

from customer_support.data.grouping import leakage_groups, similar_pairs
from customer_support.data.preparation import banking_key

DISTANT = {"weather", "roll_dice", "play_music", "cook_time"}
# Require positive evidence for the nonbanking object of a similar request.
NEAR = {
    "cancel_reservation": r"\b(reservations?|table|restaurant|dinner|lunch)\b",
    "lost_luggage": r"\b(luggage|baggage|bags?|suitcases?|airport)\b",
    "order_status": r"\b(packages?|parcels?|merchandise|speakers?|amazon|pizza|food|clothes|shoes)\b",
    "international_visa": r"\bvisa\b.*\b(travel\w*|visit\w*|vacation\w*|enter\w*|passport|abroad|country|go to|trip)\b|\b(travel\w*|visit\w*|vacation\w*|enter\w*|passport|abroad|country|go to|trip)\b.*\bvisa\b",
}
BLOCKED = set(
    """account_blocked redeem_rewards interest_rate report_lost_card freeze_account
bill_balance improve_credit_score balance exchange_rate credit_limit expiration_date routing
card_declined rewards_balance bill_due transactions credit_score report_fraud spending_history
payday damaged_card pin_change replacement_card_duration new_card income taxes rollover_401k
application_status direct_deposit credit_limit_change pay_bill w2 order_checks travel_alert
apr transfer international_fees min_payment change_user_name travel_notification
user_name cancel insurance insurance_change reset_settings""".split()
)
BANK = re.compile(
    r"\b(?:banks?|banking|accounts?|cards?|debit|credit|atm|cash|withdraw\w*|transfers?|deposits?|money|payments?|pay|transactions?|charges?|fees?|exchange|currenc\w*|refund\w*|balances?|pin|passcode|identity|verify|fraud|salary|beneficiary|top[ -]?up|mastercard|paypal|loans?|overdraft|cheques?|checks?|crypto\w*)\b|[$\u00a3\u20ac]",
    re.I,
)
# Explicitly reviewed for the earlier workflow. Keep only the two unrelated topics.
UNRELATED = {("train", 15001), ("train", 15218)}
SPLITS = ("train", "validation")


def topic(label):
    if label in BLOCKED:
        return "banking or adjacent"
    if label in DISTANT:
        return "distant"
    if label in NEAR:
        return "near"
    return "source OOS" if label == "oos" else "outside scope of shortlist"


def review_candidates(frames, labels, banking, revision, seed=42):
    """Quarantine entire components touching banking or multiple CLINC splits."""
    if set(frames) != set(SPLITS):
        raise ValueError("Only CLINC training and validation are allowed")
    rows = pd.concat(
        [
            frames[k].rename_axis("source_id").reset_index().assign(split=k)
            for k in SPLITS
        ],
        ignore_index=True,
    )
    rows["revision"] = revision
    rows["original_intent"] = rows.intent.map(labels)
    if (
        rows.original_intent.isna().any()
        or rows.duplicated(["split", "source_id"]).any()
    ):
        raise ValueError("Invalid source identity")
    rows["category"] = rows.original_intent.map(topic)
    unrelated = pd.Series(
        [(s, i) in UNRELATED for s, i in zip(rows.split, rows.source_id, strict=True)]
    )
    rows.loc[unrelated & rows.original_intent.eq("oos"), "category"] = "distant"
    rows["key"] = rows.text.map(banking_key)
    bank_keys = set(banking.text.map(banking_key))
    keys = pd.Series(sorted(set(rows.key) | bank_keys))
    edges = similar_pairs(keys, 0.75)
    components = leakage_groups(
        pd.DataFrame({"representative": keys.index}), edges, 0.75
    )
    group_by_key = dict(zip(keys, components, strict=True))
    rows["review_group"] = rows.key.map(group_by_key)
    rows["exact_bank"] = rows.text.isin(banking.text)
    rows["normalized_bank"] = rows.key.isin(bank_keys)
    bank_nodes = set(keys.index[keys.isin(bank_keys)])
    neighbors = set(edges.loc[edges.left.isin(bank_nodes), "right"]) | set(
        edges.loc[edges.right.isin(bank_nodes), "left"]
    )
    rows["near_bank"] = rows.key.isin(keys.loc[sorted(neighbors)])
    rows["bank_component"] = rows.review_group.isin(components.loc[sorted(bank_nodes)])
    rows["shared_component"] = (
        rows.groupby("review_group").split.transform("nunique").gt(1)
    )
    cue = rows.text.str.contains(BANK)
    ambiguous = pd.Series(False, index=rows.index)
    for name, pattern in NEAR.items():
        ambiguous |= (
            rows.original_intent.eq(name)
            & rows.text.map(re.compile(pattern, re.I).search).isna()
        )
    reason = rows.category.map(
        {
            "banking or adjacent": "banking or overlapping intent",
            "source OOS": "source OOS needs semantic review",
            "outside scope of shortlist": "outside shortlisted topics",
        }
    ).fillna("")
    reason[ambiguous] = "insufficient nonbanking context"
    reason[cue & ~rows.original_intent.isin(BLOCKED)] = "potential banking request"
    reason[rows.shared_component] = "cross-split similarity group"
    reason[rows.bank_component] = "BANKING77 overlap group"
    eligible = rows[reason.eq("")].sample(frac=1, random_state=seed)
    reason.loc[eligible.index[eligible.review_group.duplicated()]] = (
        "another group member proposed"
    )
    rows["exclusion_reason"] = reason
    rows["decision"] = reason.eq("").map({True: "propose", False: "exclude"})
    rows["manual_review"] = (
        rows.category.isin(["near", "source OOS"])
        | cue
        | rows.bank_component
        | rows.shared_component
    )
    return rows
