from customer_support.actions import ACTIONS, ActionCategory, resolve_action
from customer_support.data.loader import banking77_config


def test_official_coverage_and_confirmation():
    assert len(ACTIONS) == 77
    assert list(ACTIONS) == banking77_config()["labels"]
    for intent, action in ACTIONS.items():
        assert resolve_action(intent, accepted=True) == action
        change = intent in {"lost_or_stolen_card", "cancel_transfer"}
        assert (action.category is ActionCategory.SIMULATED_OPERATION) == change
        assert action.requires_confirmation == change
        assert bool(action.required_slots) == (
            change or action.category is ActionCategory.DATABASE_LOOKUP
        )
        if change or action.category is ActionCategory.SECURITY_ESCALATION:
            assert action.security_sensitive


def test_workflow_targets_and_security():
    for intent, name, slot in [
        ("pending_transfer", "transaction_status", "transaction_reference"),
        ("card_arrival", "card_delivery", "order_reference"),
        ("lost_or_stolen_card", "block_card", "card_last_four"),
        ("cancel_transfer", "cancel_transfer", "transaction_reference"),
    ]:
        action = resolve_action(intent, accepted=True)
        assert (action.name, action.required_slots) == (name, (slot,))
    assert ACTIONS["compromised_card"].category is ActionCategory.SECURITY_ESCALATION
    assert ACTIONS["change_pin"].security_sensitive
    assert ACTIONS["terminate_account"].category is ActionCategory.INFORMATIONAL


def test_rejected_and_unknown_intents_fall_back():
    for intent in ACTIONS:
        assert (
            resolve_action(intent, accepted=False).category is ActionCategory.FALLBACK
        )
    for intent in (None, "", "unknown", "CANCEL_TRANSFER"):
        assert resolve_action(intent, accepted=True).category is ActionCategory.FALLBACK
