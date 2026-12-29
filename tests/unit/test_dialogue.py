from unittest.mock import Mock

import pytest

from customer_support.dialogue import (
    Conversation,
    DialogueManager,
    DialogueState,
    Outcome,
)
from customer_support.entities import extract_entities
from customer_support.responses import render_response


def test_retry_limit_is_local_and_rephrasing_recovers():
    router = Mock()
    router.analyze.return_value = {"accepted": False, "predicted_intent": "age_limit"}
    send = DialogueManager(router).process_message
    a, b = Conversation(), Conversation()
    first = send(a, "Where can I buy stamps?")
    second = send(a, "Where is the post office?")
    third = send(a, "help")
    assert first.outcome is Outcome.FALLBACK and not second.suggest_support
    assert render_response(first) != render_response(second)
    assert third.unsuccessful_attempts == 3 and "human support" in render_response(
        third
    )
    assert send(b, "help").unsuccessful_attempts == 1
    assert send(b, "start over").unsuccessful_attempts == 0
    assert send(b, "help").unsuccessful_attempts == 1
    b.reset()
    assert b.unsuccessful_attempts == 0
    router.analyze.return_value = {"accepted": True, "predicted_intent": "age_limit"}
    recovered = send(a, "How old do I need to be to open an account?")
    assert recovered.outcome is Outcome.INFORMATIONAL
    assert recovered.unsuccessful_attempts == 0 and not recovered.suggest_support


def test_slot_recovery_and_explicit_topic_change():
    router = Mock()
    router.analyze.return_value = {"accepted": True, "predicted_intent": "card_arrival"}
    send = DialogueManager(router, retry_limit=2).process_message
    session = Conversation()
    session.start("cancel_transfer", accepted=True)
    assert "transaction reference" in render_response(send(session, "maybe"))
    assert send(session, "TX-12 or TX-34").suggest_support
    prompt = send(session, "TX-34")
    assert prompt.unsuccessful_attempts == 0
    retry = send(session, "yes")
    assert retry.confirmation_id == prompt.confirmation_id
    assert "cancel" in render_response(retry)
    new = send(session, "New topic: Where is my card?")
    router.analyze.assert_called_once_with("Where is my card?")
    assert new.missing_slots == ("order_reference",) and not new.collected_slots
    assert new.unsuccessful_attempts == 0
    assert (
        send(session, "yes", confirmation_id=prompt.confirmation_id).reason
        == "stale_confirmation"
    )


def test_security_takes_priority_over_retry_advice():
    send = DialogueManager(Mock(), retry_limit=1).process_message
    session = Conversation()
    assert send(session, "help").suggest_support
    risk = send(session, "I shared my banking password with a stranger")
    assert risk.outcome is Outcome.ESCALATION and not risk.suggest_support
    assert "verified channel" in render_response(risk)


@pytest.mark.parametrize(
    ("message", "prediction", "accepted", "outcome"),
    [
        (
            "That transfer was not unauthorized",
            "cancel_transfer",
            True,
            Outcome.CLARIFICATION,
        ),
        (
            "My card payment is missing",
            "lost_or_stolen_card",
            True,
            Outcome.CLARIFICATION,
        ),
        (
            "Someone stole my bank card at the theatre",
            "card_arrival",
            True,
            Outcome.ESCALATION,
        ),
        (
            "My card was cloned at a kiosk",
            "lost_or_stolen_card",
            True,
            Outcome.ESCALATION,
        ),
        ("I didn't approve this transfer", "cancel_transfer", True, Outcome.ESCALATION),
        (
            "I opened a suspicious bank link",
            "cancel_transfer",
            False,
            Outcome.ESCALATION,
        ),
        ("My card isn't lost", "lost_or_stolen_card", True, Outcome.CLARIFICATION),
        ("What if I lose my card?", "lost_or_stolen_card", True, Outcome.CLARIFICATION),
        ("I lost my library card", "lost_or_stolen_card", True, Outcome.FALLBACK),
        ("Can I borrow a telescope?", "cancel_transfer", False, Outcome.FALLBACK),
        (
            "Is my card accepted in cafes?",
            "card_acceptance",
            True,
            Outcome.INFORMATIONAL,
        ),
    ],
)
def test_safety_routing(message, prediction, accepted, outcome):
    router = Mock()
    router.analyze.return_value = {"accepted": accepted, "predicted_intent": prediction}
    result = DialogueManager(router).process_message(Conversation(), message)
    assert result.outcome is outcome
    assert (result.predicted_intent, result.router_accepted) == (prediction, accepted)
    if outcome is not Outcome.INFORMATIONAL:
        assert result.action is None and not result.collected_slots


def test_exposure_discards_pending_target_without_inference():
    router = Mock()
    send = DialogueManager(router).process_message
    session = Conversation()
    session.start("cancel_transfer", accepted=True)
    prompt = send(session, "TR-971")
    result = send(session, "I gave my banking password to a stranger")
    assert result.outcome is Outcome.ESCALATION and result.predicted_intent is None
    assert not result.collected_slots and result.action is None
    assert "verified channel" in render_response(result)
    assert (
        send(session, "yes", confirmation_id=prompt.confirmation_id).reason
        == "stale_confirmation"
    )
    assert send(session, "TR-972").reason == "no_active_slot"
    router.analyze.assert_not_called()


def test_manager_confirmation_and_correction():
    router = Mock()
    router.analyze.return_value = {
        "accepted": True,
        "predicted_intent": "cancel_transfer",
    }
    send = DialogueManager(router).process_message
    session = Conversation()
    first = send(session, "Please cancel my transfer")
    assert first.outcome is Outcome.MISSING_SLOTS
    prompt = send(session, "TX-123")
    assert prompt.outcome is Outcome.CONFIRMATION
    revised = send(session, "Correction: transaction ID TX-456")
    assert revised.collected_slots == {"transaction_reference": "TX-456"}
    assert revised.confirmation_id != prompt.confirmation_id
    assert (
        send(session, "yes", confirmation_id=prompt.confirmation_id).reason
        == "stale_confirmation"
    )
    assert send(session, "yes").outcome is Outcome.CLARIFICATION
    assert send(session, "maybe").outcome is Outcome.CLARIFICATION
    assert not session.confirmed
    assert (
        send(session, "I confirm", confirmation_id=revised.confirmation_id).outcome
        is Outcome.READY
    )
    assert (
        send(session, "yes", confirmation_id=revised.confirmation_id).reason
        == "stale_confirmation"
    )
    router.analyze.assert_called_once()


def test_manager_topic_change_and_fallback():
    router = Mock()
    router.analyze.side_effect = [
        {"accepted": True, "predicted_intent": intent}
        for intent in (
            "lost_or_stolen_card",
            "card_arrival",
            "age_limit",
            "compromised_card",
        )
    ] + [
        {
            "accepted": False,
            "predicted_intent": "cancel_transfer",
            "rejection_reason": "uncertain_or_out_of_scope",
        }
    ]
    send = DialogueManager(router).process_message
    session = Conversation()
    prompt = send(session, "I lost my card ending in 0042")
    delivery = send(session, "Where is my card order #AB-123?")
    assert delivery.outcome is Outcome.READY
    assert delivery.collected_slots == {"order_reference": "AB-123"}
    assert (
        send(session, "yes", confirmation_id=prompt.confirmation_id).reason
        == "stale_confirmation"
    )
    assert send(session, "How old must I be?").outcome is Outcome.INFORMATIONAL
    assert send(session, "My card details leaked").outcome is Outcome.ESCALATION
    other = send(session, "How do I bake bread?")
    assert other.outcome is Outcome.FALLBACK and other.action is None
    assert not other.collected_slots and session.state is DialogueState.IDLE


def test_manager_context_isolation_and_denial():
    router = Mock()
    send = DialogueManager(router).process_message
    a, b = Conversation(), Conversation()
    for session in (a, b):
        session.start("lost_or_stolen_card", accepted=True)
    for text in (" ", "PIN 1234", "4111 1111 1111 1111", "1234 or 5678"):
        assert send(a, text).outcome is Outcome.CLARIFICATION
        assert not a.collected_slots
    first = send(a, "0042")
    second = send(b, "1234")
    assert (
        send(b, "yes", confirmation_id=first.confirmation_id).reason
        == "stale_confirmation"
    )
    assert (
        send(b, "no", confirmation_id=second.confirmation_id).outcome
        is Outcome.CANCELLED
    )
    assert a.confirmation_id == first.confirmation_id
    assert send(a, "cancel").outcome is Outcome.CANCELLED
    router.analyze.assert_not_called()


def test_initial_and_contextual_references():
    session = Conversation()
    assert session.fill_slots("AB-123").clarification == "no_active_slot"
    session.start("card_arrival", accepted=True)
    assert session.fill_slots("transaction ID TX-123").missing_slots == (
        "order_reference",
    )
    result = session.fill_slots("Where is my card? Order #ORD-42.")
    assert result.collected_slots == {"order_reference": "ORD-42"}
    assert not result.missing_slots and result.clarification is None
    session.start("pending_transfer", accepted=True)
    assert session.fill_slots("Order reference ORD-42").clarification == "invalid"
    assert session.fill_slots("Where is my transfer?").clarification == "missing"
    assert session.fill_slots("TX-004").collected_slots == {
        "transaction_reference": "TX-004"
    }
    assert session.state is DialogueState.READY


def test_conflicting_targets_and_explicit_correction():
    session = Conversation()
    session.start("cancel_transfer", accepted=True)
    session.fill_slots("Cancel transfer reference TX-123")
    session.confirm(session.confirmation_id)
    assert session.fill_slots("TX-456").clarification == "explicit_identifier_required"
    assert session.fill_slots(
        "Transaction ID TX-456", correction=True
    ).collected_slots == {"transaction_reference": "TX-456"}
    assert (
        not session.confirmed and session.state is DialogueState.AWAITING_CONFIRMATION
    )
    prompt = session.confirmation_id
    result = session.fill_slots("ref TX-789")
    assert result.clarification == "conflict" and not result.collected_slots
    with pytest.raises(ValueError):
        session.confirm(prompt)


def test_card_follow_up_and_unsafe_input():
    session = Conversation()
    session.start("lost_or_stolen_card", accepted=True)
    for text in (
        "PIN 1234; card ending 0042",
        "4111 1111 1111 1111",
        "CVV 123",
        "password abc123",
    ):
        assert session.fill_slots(text).clarification == "sensitive_input"
    assert session.fill_slots("card ending 0042 or 0099").clarification == "ambiguous"
    assert session.fill_slots("123").clarification == "invalid"
    assert session.fill_slots("0042").collected_slots == {"card_last_four": "0042"}
    assert session.state is DialogueState.AWAITING_CONFIRMATION


def test_lookup_completion_and_reset():
    session = Conversation()
    original_id = session.conversation_id
    assert session.state is DialogueState.IDLE
    session.start("card_arrival", accepted=True)
    assert session.missing_slots == ("order_reference",)
    assert session.state is DialogueState.COLLECTING_SLOTS
    with pytest.raises(ValueError):
        session.complete()
    session.set_slot("order_reference", extract_entities("Reference ORD-123"))
    assert session.state is DialogueState.READY and not session.confirmed
    session.complete()
    assert session.state is DialogueState.COMPLETED and not session.collected_slots
    with pytest.raises(ValueError):
        session.start("age_limit", accepted=True)
    session.reset()
    assert session.conversation_id == original_id
    session.start("age_limit", accepted=True)
    assert session.state is DialogueState.READY


def test_confirmation_is_bound_to_action_and_target():
    session = Conversation()
    session.start("cancel_transfer", accepted=True)
    session.set_slot(
        "transaction_reference", extract_entities("Transaction ID: TX-123")
    )
    prompt = session.confirmation_id
    assert session.state is DialogueState.AWAITING_CONFIRMATION
    with pytest.raises(ValueError):
        session.complete()
    session.confirm(prompt)
    assert session.confirmed and session.state is DialogueState.READY
    session.set_slot("transaction_reference", extract_entities("ref TX-456"))
    assert not session.confirmed
    with pytest.raises(ValueError):
        session.confirm(prompt)
    session.confirm(session.confirmation_id)
    session.start("lost_or_stolen_card", accepted=True)
    assert not session.confirmed and not session.collected_slots
    assert session.missing_slots == ("card_last_four",)


def test_session_isolation_and_cancellation():
    a, b = Conversation(), Conversation()
    assert a.conversation_id != b.conversation_id
    for session in (a, b):
        session.start("lost_or_stolen_card", accepted=True)
        session.set_slot("card_last_four", extract_entities("Card ending 0042"))
    with pytest.raises(ValueError):
        b.confirm(a.confirmation_id)
    a.cancel()
    assert a.state is DialogueState.CANCELLED
    assert a.action is a.confirmation_id is None and not a.collected_slots
    assert b.collected_slots == {"card_last_four": "0042"}
    b.reset()
    assert b.state is DialogueState.IDLE and b.confirmation_id is None


def test_invalid_inputs_cannot_make_action_ready():
    session = Conversation()
    with pytest.raises(ValueError):
        session.start("cancel_transfer", accepted=False)
    session.start("pending_transfer", accepted=True)
    for text in ("PIN 1234", "ref 4111111111111111", "ref TX-123 and ref TX-456"):
        with pytest.raises(ValueError):
            session.set_slot("transaction_reference", extract_entities(text))
    assert (
        session.state is DialogueState.COLLECTING_SLOTS and not session.collected_slots
    )
