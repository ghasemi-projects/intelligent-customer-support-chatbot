import pytest
from sqlalchemy import select
from sqlalchemy.orm.exc import StaleDataError

from customer_support.database.models import ConversationSlot, Feedback, Message
from customer_support.database.persistence import ConversationStore
from customer_support.dialogue import Conversation, DialogueManager, DialogueState


def test_restore_round_trips_validated_state(db_session):
    chat = Conversation()
    chat.start("card_arrival", accepted=True)
    chat.fill_slots("ORD-004")
    chat.unsuccessful_attempts = 2
    saved = ConversationStore(db_session, customer_id=1).save(chat)
    db_session.expunge_all()
    restored = ConversationStore(db_session, customer_id=1).restore(
        chat.conversation_id
    )
    assert restored.version == saved.version
    assert restored.conversation == chat
    assert restored.conversation is not chat
    assert restored.conversation.state is DialogueState.READY
    assert restored.conversation.collected_slots == {"order_reference": "ORD-004"}
    assert (
        ConversationStore(db_session, customer_id=2).restore(chat.conversation_id)
        is None
    )


def test_sensitive_turn_persists_only_metadata(db_session):
    chat = Conversation()
    turn = DialogueManager(router=object()).process_message(chat, "My PIN is 1234")
    ConversationStore(db_session, customer_id=1).save(chat, turn=turn)
    messages = db_session.scalars(
        select(Message).order_by(Message.sequence_number)
    ).all()
    assert [m.role for m in messages] == ["user", "assistant"]
    assert all(
        m.sanitized_text is None and m.content_status == "omitted" for m in messages
    )
    assert db_session.scalar(select(ConversationSlot)) is None
    with pytest.raises(ValueError):
        Message(sanitized_text="private")
    with pytest.raises(ValueError):
        Feedback(sanitized_comment="private")


def test_feedback_requires_owned_assistant_reply(db_session):
    owner = ConversationStore(db_session, customer_id=1)
    chat = Conversation()
    turn = DialogueManager(router=object()).process_message(chat, "help")
    saved = owner.save(chat, turn=turn)
    user_id = db_session.scalar(
        select(Message.message_id).where(Message.role == "user")
    )
    with pytest.raises(LookupError):
        owner.rate(user_id, 5)
    with pytest.raises(LookupError):
        ConversationStore(db_session, customer_id=2).rate(saved.assistant_message_id, 5)
    owner.rate(saved.assistant_message_id, 4)
    rating = db_session.scalars(select(Feedback)).one()
    assert (rating.message_id, rating.rating) == (saved.assistant_message_id, 4)


def test_stale_version_cannot_overwrite_conversation(db_session):
    store = ConversationStore(db_session, customer_id=1)
    chat = Conversation()
    chat.start("pending_transfer", accepted=True)
    saved = store.save(chat)
    chat.reset()
    with pytest.raises(StaleDataError):
        store.save(chat, version=bytes(8))
    restored = store.restore(chat.conversation_id)
    assert restored.version == saved.version
    assert restored.conversation.active_intent == "pending_transfer"
