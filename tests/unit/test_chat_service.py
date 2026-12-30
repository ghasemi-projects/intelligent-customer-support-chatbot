from unittest.mock import Mock

import pytest
from sqlalchemy import select
from sqlalchemy.orm import sessionmaker

from customer_support.chat_service import ChatService
from customer_support.database.models import (
    BankAccount,
    Customer,
    Message,
    Prediction,
    Transaction,
)
from customer_support.database.persistence import ConversationStore
from customer_support.dialogue import DialogueState, Outcome


@pytest.fixture
def service(db_engine):
    sessions = sessionmaker(db_engine)
    with sessions.begin() as session:
        session.add_all(
            [
                Customer(customer_id=1, status="active"),
                BankAccount(account_id=10, customer_id=1, status="active"),
                Transaction(
                    account_id=10,
                    transaction_reference="TX-101",
                    status="pending",
                    transaction_type="bank_transfer",
                    direction="debit",
                ),
            ]
        )
    router = Mock()
    router.analyze.return_value = {
        "predicted_intent": "pending_transfer",
        "calibrated_confidence": 0.94,
        "oos_similarity": 0.91,
        "accepted": True,
        "rejection_reason": None,
    }
    return ChatService(sessions, router)


def test_contextual_reference_completes_lookup_without_reclassification(service):
    snapshot = service.create(customer_id=1)
    cid = snapshot.conversation.conversation_id
    question = "Why is my transfer pending?"
    first = service.process_message(
        cid, question, customer_id=1, version=snapshot.version
    )
    assert first.outcome == Outcome.MISSING_SLOTS
    assert service.restore(cid, customer_id=1).conversation.missing_slots == (
        "transaction_reference",
    )

    reply = service.process_message(cid, "TX-101", customer_id=1, version=first.version)
    assert reply.state == DialogueState.COMPLETED
    assert reply.banking_status == "pending"
    service.router.analyze.assert_called_once_with(question)
    with service.sessions.begin() as session:
        prediction = session.scalars(select(Prediction)).one()
        assert prediction.message.sequence_number == 1


def test_failure_after_flush_rolls_back_entire_turn(service, monkeypatch):
    snapshot = service.create(customer_id=1)
    cid = snapshot.conversation.conversation_id
    save = ConversationStore.save

    def fail_after_save(store, *args, **kwargs):
        saved = save(store, *args, **kwargs)
        assert saved.assistant_message_id is not None
        assert store.session.scalar(select(Prediction)) is not None
        raise RuntimeError("Injected failure")

    monkeypatch.setattr(ConversationStore, "save", fail_after_save)
    with pytest.raises(RuntimeError, match="Injected failure"):
        service.process_message(
            cid, "My transfer is pending", customer_id=1, version=snapshot.version
        )

    assert service.restore(cid, customer_id=1) == snapshot
    with service.sessions.begin() as session:
        assert session.scalar(select(Message)) is None
        assert session.scalar(select(Prediction)) is None
