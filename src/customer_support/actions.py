"""Declarative BANKING77 action policy. A match never authorizes execution."""

from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType

from customer_support.data.loader import banking77_config
from customer_support.data.splitting import official_mapping


class ActionCategory(StrEnum):
    INFORMATIONAL = "informational"
    DATABASE_LOOKUP = "database_lookup"
    SIMULATED_OPERATION = "simulated_operation"
    SECURITY_ESCALATION = "security_escalation"
    FALLBACK = "fallback"


@dataclass(frozen=True, slots=True)
class Action:
    category: ActionCategory
    name: str
    required_slots: tuple[str, ...] = ()
    security_sensitive: bool = False

    @property
    def requires_confirmation(self) -> bool:
        """Every simulated change needs explicit confirmation of its target."""
        return self.category is ActionCategory.SIMULATED_OPERATION


_FALLBACK = Action(ActionCategory.FALLBACK, "fallback")
_STATUS = Action(
    ActionCategory.DATABASE_LOOKUP, "transaction_status", ("transaction_reference",)
)
_ESCALATE = Action(
    ActionCategory.SECURITY_ESCALATION, "security_review", security_sensitive=True
)


def _build_actions() -> dict[str, Action]:
    labels = official_mapping(dict(enumerate(banking77_config()["labels"])))[
        "intent_to_id"
    ]
    # Identifiers select a target within an authenticated account. They are
    # never credentials or proof of ownership.
    workflows = {
        "card_arrival": Action(
            ActionCategory.DATABASE_LOOKUP, "card_delivery", ("order_reference",)
        ),
        "lost_or_stolen_card": Action(
            ActionCategory.SIMULATED_OPERATION,
            "block_card",
            ("card_last_four",),
            security_sensitive=True,
        ),
        "cancel_transfer": Action(
            ActionCategory.SIMULATED_OPERATION,
            "cancel_transfer",
            ("transaction_reference",),
            security_sensitive=True,
        ),
        **dict.fromkeys(
            (
                "pending_card_payment",
                "pending_cash_withdrawal",
                "pending_top_up",
                "pending_transfer",
                "failed_transfer",
                "transfer_not_received_by_recipient",
                "Refund_not_showing_up",
                "reverted_card_payment?",
                "top_up_failed",
                "top_up_reverted",
            ),
            _STATUS,
        ),
        **dict.fromkeys(
            (
                "compromised_card",
                "lost_or_stolen_phone",
                "card_swallowed",
                "card_payment_not_recognised",
                "cash_withdrawal_not_recognised",
                "direct_debit_payment_not_recognised",
                "pin_blocked",
                "passcode_forgotten",
                "unable_to_verify_identity",
            ),
            _ESCALATE,
        ),
    }
    sensitive_guidance = {
        "activate_my_card",
        "card_linking",
        "change_pin",
        "edit_personal_details",
        "terminate_account",
        "verify_my_identity",
        "verify_source_of_funds",
        "verify_top_up",
        "why_verify_identity",
    }
    if (workflows.keys() | sensitive_guidance) - labels.keys():
        raise ValueError("Action policy references unknown BANKING77 labels")
    # All other supported labels permit guidance only, including requests
    # for operations outside the simulated workflows.
    return {
        intent: workflows.get(
            intent,
            Action(
                ActionCategory.INFORMATIONAL,
                intent,
                security_sensitive=intent in sensitive_guidance,
            ),
        )
        for intent in labels
    }


ACTIONS = MappingProxyType(_build_actions())


def resolve_action(predicted_intent: str | None, *, accepted: bool) -> Action:
    """Resolve the NLU hypothesis only when the router explicitly accepted it."""
    if accepted is not True or not isinstance(predicted_intent, str):
        return _FALLBACK
    return ACTIONS.get(predicted_intent, _FALLBACK)
