from dataclasses import replace
from unittest.mock import Mock

from customer_support.actions import ACTIONS, ActionCategory
from customer_support.dialogue import Conversation, DialogueManager
from customer_support.responses import INFORMATION, render_response


def test_information_covers_official_labels():
    intents = {
        k for k, a in ACTIONS.items() if a.category is ActionCategory.INFORMATIONAL
    }
    assert len(intents) == 55 and intents == INFORMATION.keys()
    router = Mock()
    manager = DialogueManager(router)
    for intent in intents:
        router.analyze.return_value = {"accepted": True, "predicted_intent": intent}
        reply = render_response(
            manager.process_message(Conversation(), "example request")
        )
        assert reply == INFORMATION[intent] and reply.strip()


def test_confirmation_masks_references_and_rejects_bad_targets():
    session = Conversation()
    session.start("cancel_transfer", accepted=True)
    send = DialogueManager(Mock()).process_message
    prompt = send(session, "TX-45678")
    text = render_response(prompt)
    assert "678" in text and "TX-45678" not in text and "Simulate" in text
    for value in (None, "4111111111111111", "private text", "PIN1234"):
        slots = {"transaction_reference": value} if value else {}
        reply = render_response(replace(prompt, collected_slots=slots))
        assert "Simulate" not in reply and str(value) not in reply
    ready = send(session, "yes", confirmation_id=prompt.confirmation_id)
    assert "Nothing has been executed" in render_response(ready)


def test_dialogue_messages():
    router = Mock()
    send = DialogueManager(router).process_message
    session = Conversation()
    router.analyze.return_value = {
        "accepted": True,
        "predicted_intent": "lost_or_stolen_card",
    }
    assert "last four" in render_response(send(session, "Lost card"))
    assert "just one" in render_response(send(session, "0042 or 1234"))
    assert "ending in 0042" in render_response(send(session, "0042"))
    assert "differ" in render_response(send(session, "card ending 1111"))
    assert "No banking action" in render_response(send(session, "cancel"))
    router.analyze.return_value = {"accepted": True, "predicted_intent": "card_arrival"}
    assert "order reference" in render_response(send(session, "Where is my card?"))
    assert "haven't retrieved" in render_response(send(session, "AB-123"))
    router.analyze.return_value = {
        "accepted": True,
        "predicted_intent": "compromised_card",
    }
    assert "verified channel" in render_response(send(session, "Card data leaked"))
    router.analyze.return_value = {
        "accepted": False,
        "predicted_intent": "cancel_transfer",
    }
    assert "rephrase" in render_response(send(session, "Weather today?"))
