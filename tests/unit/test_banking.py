from datetime import datetime
from uuid import UUID

import pytest
from sqlalchemy import select

from customer_support import banking
from customer_support.database.models import (
    BankAccount,
    Card,
    Customer,
    SimulatedOperation,
    Transaction,
)
from customer_support.database.persistence import ConversationStore
from customer_support.dialogue import Conversation


@pytest.fixture
def bank(db_session, monkeypatch):
    monkeypatch.setattr(banking, "_now", lambda _: datetime(2026, 1, 1, 12))
    db_session.add_all(
        [
            Customer(customer_id=1, status="active"),
            Customer(customer_id=2, status="active"),
            BankAccount(account_id=10, customer_id=1, status="active"),
            Transaction(
                transaction_reference="TX-1",
                account_id=10,
                transaction_type="bank_transfer",
                direction="debit",
                status="pending",
            ),
        ]
    )
    return banking.BankingService(db_session, customer_id=1)


def prompt(session, value="TX-1", intent="cancel_transfer"):
    chat = Conversation()
    chat.start(intent, accepted=True)
    chat.fill_slots(value)
    assert chat.confirmation_id
    ConversationStore(session, customer_id=1).save(chat)
    return chat.conversation_id, chat.confirmation_id


def test_customer_scope_hides_foreign_transactions_and_operations(bank, db_session):
    other = banking.BankingService(db_session, customer_id=2)
    assert bank.transaction_status("TX-1").status == "pending"
    missing = other.transaction_status("TX-404")
    assert missing.status == "not_found"
    assert other.transaction_status("TX-1") == missing
    cid, token = prompt(db_session)
    op = bank.prepare(cid, token)
    assert op.status == "pending_confirmation"
    assert other.confirm(cid, op.operation_id, token).status == "not_found"
    assert (
        db_session.get(SimulatedOperation, op.operation_id).status
        == "pending_confirmation"
    )


def test_ambiguous_card_does_not_prepare_operation(bank, db_session):
    for ref in ("CARD-1", "CARD-2"):
        db_session.add(
            Card(account_id=10, card_ref=ref, last_four="0042", status="active")
        )
    assert (
        bank.prepare(*prompt(db_session, "0042", "lost_or_stolen_card")).status
        == "ambiguous"
    )
    assert db_session.scalar(select(SimulatedOperation)) is None


def test_only_eligible_targets_can_be_prepared(bank, db_session):
    for ref, kind, direction, status in (
        ("TX-2", "bank_transfer", "credit", "pending"),
        ("TX-3", "bank_transfer", "debit", "completed"),
        ("TX-4", "card_payment", "debit", "pending"),
    ):
        db_session.add(
            Transaction(
                account_id=10,
                transaction_reference=ref,
                transaction_type=kind,
                direction=direction,
                status=status,
            )
        )
        assert bank.prepare(*prompt(db_session, ref)).status == "ineligible"
    db_session.add(Card(account_id=10, last_four="0075", status="blocked"))
    assert (
        bank.prepare(*prompt(db_session, "0075", "lost_or_stolen_card")).status
        == "ineligible"
    )
    assert db_session.scalar(select(SimulatedOperation)) is None
    db_session.add(Card(account_id=10, last_four="0042", status="active"))
    assert (
        bank.prepare(*prompt(db_session, "0042", "lost_or_stolen_card")).status
        == "pending_confirmation"
    )


def test_confirmation_expires_at_deadline(bank, db_session, monkeypatch):
    cid, token = prompt(db_session)
    op = bank.prepare(cid, token)
    assert op.expires_at == datetime(2026, 1, 1, 12, 5)
    monkeypatch.setattr(banking, "_now", lambda _: op.expires_at)
    assert bank.confirm(cid, op.operation_id, token).status == "expired"
    assert db_session.get(SimulatedOperation, op.operation_id).confirmed_at is None


def test_retries_record_one_simulation_without_changing_transfer(bank, db_session):
    cid, token = prompt(db_session)
    op = bank.prepare(cid, token)
    assert bank.prepare(cid, token) == op
    assert bank.confirm(cid, op.operation_id, UUID(int=0)).status == "not_found"
    result = bank.confirm(cid, op.operation_id, token)
    assert result.status == "simulated"
    assert bank.confirm(cid, op.operation_id, token) == result
    assert (
        db_session.scalars(select(SimulatedOperation)).one().operation_id
        == op.operation_id
    )
    assert bank.transaction_status("TX-1").status == "pending"
