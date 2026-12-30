"""Set RUN_SQLSERVER_TESTS=1 and the local DB settings to run these tests."""

import os
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest
from sqlalchemy import delete, event, select, text
from sqlalchemy.exc import DBAPIError
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.orm.exc import StaleDataError

from customer_support.banking import BankingService
from customer_support.chat_service import ChatService
from customer_support.database.connection import build_engine
from customer_support.database.models import (
    Conversation,
    ConversationSlot,
    Customer,
    Message,
    SimulatedOperation,
)
from customer_support.database.persistence import ConversationStore
from customer_support.dialogue import Conversation as Chat

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        os.getenv("RUN_SQLSERVER_TESTS") != "1",
        reason="Live SQL Server tests require RUN_SQLSERVER_TESTS=1",
    ),
]


def _inventory(engine):
    # Read only. Calling the seeding entry point could populate an empty database.
    from scripts import seed_database as seed

    with engine.begin() as conn:
        seed.verify_target(conn)
        counts = seed.inventory(conn)
        rows, references = {}, {}
        for model, examples in seed.generate().items():
            table = model.__table__
            key = next(iter(table.primary_key))
            fields = examples[0].keys()
            records = conn.execute(select(table)).mappings().all()
            reference, _ = seed.TABLES[model]
            references[model] = {r[key.name]: r[reference] for r in records}
            rows[model] = [
                {
                    field: references[seed.PARENTS[field]][row[field]]
                    if field in seed.PARENTS and row[field] is not None
                    else row[field]
                    for field in fields
                }
                for row in records
            ]
        digest = seed.fingerprint(rows)
        assert digest == seed.EXPECTED_SHA
        print("Verified seed", digest, counts)
        return counts


@pytest.fixture(scope="module")
def engine():
    if (
        os.getenv("DB_SERVER", "").casefold() != r"localhost\sqlexpress"
        or os.getenv("DB_NAME") != "BankingChatbot"
    ):
        pytest.skip("Local BankingChatbot SQL Express settings required")
    pytest.importorskip("pyodbc")
    db = build_engine()

    @event.listens_for(db, "do_connect")
    def login_timeout(dialect, record, args, params):
        params["timeout"] = 5

    @event.listens_for(db, "connect")
    def query_timeout(connection, record):
        connection.timeout = 10
        connection.execute("SET LOCK_TIMEOUT 5000; SET ARITHABORT ON").close()

    try:
        try:
            with db.connect() as conn:
                conn.exec_driver_sql("SELECT 1").scalar_one()
        except DBAPIError:
            pytest.skip("Local SQL Server connection unavailable")
        before = _inventory(db)
        try:
            yield db
        finally:
            assert _inventory(db) == before
    finally:
        db.dispose()


@pytest.fixture
def owner(engine):
    with Session(engine) as session:
        return session.scalars(
            select(Customer.customer_id).where(Customer.customer_ref == "CUS-001")
        ).one()


@pytest.fixture
def conversation(engine, owner):
    # A fresh UUID isolates committed rows visible to independent connections.
    chat = Chat()
    cid = chat.conversation_id
    with Session(engine) as session, session.begin():
        ConversationStore(session, customer_id=owner).save(chat)
    try:
        yield cid
    finally:
        with engine.begin() as conn:
            for model in (Message, SimulatedOperation, ConversationSlot, Conversation):
                conn.execute(delete(model).where(model.conversation_id == cid))


def test_customer_ownership(engine, owner):
    with Session(engine) as session, session.begin():
        other_id = session.scalars(
            select(Customer.customer_id).where(Customer.customer_ref == "CUS-004")
        ).one()
        first = BankingService(session, customer_id=owner)
        other = BankingService(session, customer_id=other_id)
        assert first.transaction_status("TX-00001").status == "pending"
        assert other.track_delivery("ORD-004").status == "in_transit"
        assert other.transaction_status("TX-00001") == other.transaction_status(
            "TX-404"
        )
        assert first.track_delivery("ORD-004") == first.track_delivery("ORD-404")


def test_native_rowversion_rejects_stale_update(engine, conversation):
    with Session(engine) as stale, Session(engine) as writer:
        old = stale.get(Conversation, conversation)
        with writer.begin():
            assert stale.scalar(text("SELECT @@SPID")) != writer.scalar(
                text("SELECT @@SPID")
            )
            current = writer.get(Conversation, conversation)
            assert current.row_version == old.row_version
            current.unsuccessful_attempts = 1
            writer.flush()
            assert current.row_version != old.row_version

        old.unsuccessful_attempts = 2
        with pytest.raises(StaleDataError):
            stale.flush()
        stale.rollback()
        assert stale.get(Conversation, conversation).unsuccessful_attempts == 1


def test_competing_confirmations_commit_once(engine, owner, conversation):
    with Session(engine) as session, session.begin():
        store = ConversationStore(session, customer_id=owner)
        saved = store.restore(conversation)
        chat = saved.conversation
        chat.start("cancel_transfer", accepted=True)
        chat.fill_slots("TX-00001")
        token = chat.confirmation_id
        version = store.save(chat, version=saved.version).version
        pending = store.bank.prepare(conversation, token)
        assert pending.status == "pending_confirmation"

    barrier = Barrier(2, timeout=10)

    def confirm():
        with engine.connect() as conn:
            spid = conn.exec_driver_sql("SELECT @@SPID").scalar_one()
            conn.rollback()
            service = ChatService(sessionmaker(conn), router=object())
            barrier.wait()
            try:
                result = service.process_message(
                    conversation,
                    "confirm",
                    customer_id=owner,
                    version=version,
                    confirmation_id=token,
                )
            except StaleDataError:
                return spid, "stale"
            return spid, result.banking_status

    with ThreadPoolExecutor(max_workers=2) as pool:
        workers = [pool.submit(confirm) for _ in range(2)]
        first, second = (worker.result(timeout=30) for worker in workers)
    assert first[0] != second[0]
    assert {first[1], second[1]} == {"simulated", "stale"}
    with Session(engine) as session:
        operation = session.scalars(
            select(SimulatedOperation).where(
                SimulatedOperation.conversation_id == conversation
            )
        ).one()
        assert operation.operation_id == pending.operation_id
        assert operation.status == "simulated"
        assert operation.confirmed_at is not None
