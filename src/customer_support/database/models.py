"""SQL Server 2022 mappings for customer-scoped lookups and simulated changes."""

from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal
from typing import Annotated
from uuid import UUID, uuid4

from sqlalchemy import (
    BIGINT,
    BINARY,
    CHAR,
    DECIMAL,
    FLOAT,
    NVARCHAR,
    VARCHAR,
    CheckConstraint,
    FetchedValue,
    ForeignKey,
    ForeignKeyConstraint,
    Identity,
    Index,
    MetaData,
    UniqueConstraint,
    text,
)
from sqlalchemy.dialects.mssql import (
    BIT,
    DATETIME2,
    ROWVERSION,
    TINYINT,
    UNIQUEIDENTIFIER,
)
from sqlalchemy.orm import (
    DeclarativeBase,
    Mapped,
    declared_attr,
    mapped_column,
    relationship,
    validates,
)

from customer_support.actions import ACTIONS
from customer_support.dialogue import DialogueState, Outcome
from customer_support.entities import has_sensitive_input
from customer_support.safety import Signal

BIN = "Latin1_General_100_BIN2"
UTC = text("SYSUTCDATETIME()")
Key = Annotated[int, mapped_column(BIGINT, Identity(), primary_key=True)]
Guid = Annotated[UUID, mapped_column(UNIQUEIDENTIFIER)]
Instant = Annotated[datetime, mapped_column(DATETIME2(precision=3))]
Digest = Annotated[bytes, mapped_column(BINARY(32))]
Intent = Annotated[str, mapped_column(VARCHAR(64, collation=BIN))]
Currency = Annotated[str, mapped_column(CHAR(3, collation=BIN))]
Reference = Annotated[str, mapped_column(VARCHAR(40, collation=BIN), unique=True)]
CURRENCIES = "USD GBP EUR INR JPY CNY CAD AUD CHF NZD SGD HKD AED SAR BRL MXN SEK NOK DKK PLN ZAR KRW TRY THB IDR PKR ILS RUB CZK HUF TWD PHP MYR"
SLOTS = sorted({slot for a in ACTIONS.values() for slot in a.required_slots})
OPERATIONS = sorted({a.name for a in ACTIONS.values() if a.requires_confirmation})


def _in(column, values):
    items = values.split() if isinstance(values, str) else values
    return (
        f"[{column}] IN ("
        + ", ".join("'" + v.replace("'", "''") + "'" for v in items)
        + ")"
    )


def choices(column, values):
    return CheckConstraint(_in(column, values), name=column)


def check(name, condition):
    return CheckConstraint(condition, name=name)


def reference_format(col):
    # Count digits even when separated by hyphens or underscores.
    return (
        f"LEN({col}) BETWEEN 3 AND 40 AND {col} NOT LIKE '%[^a-zA-Z0-9_-]%' "
        f"AND {col} NOT LIKE '[-_]%' AND {col} NOT LIKE '%[-_]' AND {col} NOT LIKE '%[-_][-_]%' "
        f"AND LEN({col}) - LEN(REPLACE(TRANSLATE({col}, '0123456789', '##########'), '#', '')) BETWEEN 1 AND 11 "
        f"AND UPPER({col}) NOT LIKE 'PIN[0-9_-]%' AND UPPER({col}) NOT LIKE 'CVV%' "
        f"AND UPPER({col}) NOT LIKE 'CVC%' AND UPPER({col}) NOT LIKE 'PASSWORD%' "
        f"AND UPPER({col}) NOT LIKE 'PASSCODE%' AND UPPER({col}) NOT LIKE 'OTP%'"
    )


class Base(DeclarativeBase):
    metadata = MetaData(
        naming_convention={
            "pk": "pk_%(table_name)s",
            "uq": "uq_%(table_name)s_%(column_0_N_name)s",
            "ck": "ck_%(table_name)s_%(constraint_name)s",
            "fk": "fk_%(table_name)s_%(column_0_N_name)s_%(referred_table_name)s",
            "ix": "ix_%(table_name)s_%(column_0_N_name)s",
        }
    )


class Versioned:
    row_version: Mapped[bytes] = mapped_column(
        ROWVERSION, server_default=FetchedValue(), server_onupdate=FetchedValue()
    )

    @declared_attr.directive
    def __mapper_args__(cls):
        return {
            "version_id_col": cls.row_version,
            "version_id_generator": False,
            "eager_defaults": True,
        }


class Updated:
    updated_at: Mapped[Instant] = mapped_column(server_default=UTC, onupdate=UTC)


class Customer(Versioned, Updated, Base):
    __tablename__ = "customers"
    customer_id: Mapped[Key]
    customer_ref: Mapped[str] = mapped_column(VARCHAR(32, collation=BIN), unique=True)
    display_name: Mapped[str | None] = mapped_column(NVARCHAR(100))

    @validates("display_name")
    def validate_display_name(self, key: str, value: str | None) -> str | None:
        if value is not None and (
            has_sensitive_input(value) or any(c.isdigit() for c in value)
        ):
            raise ValueError("Expected a display name without sensitive data")
        return value

    status: Mapped[str] = mapped_column(VARCHAR(16, collation=BIN))
    created_at: Mapped[Instant] = mapped_column(server_default=UTC)
    accounts: Mapped[list[BankAccount]] = relationship(back_populates="customer")
    conversations: Mapped[list[Conversation]] = relationship(back_populates="customer")
    __table_args__ = (
        choices("status", "active restricted closed"),
        check("reference", reference_format("customer_ref")),
    )


class BankAccount(Versioned, Updated, Base):
    __tablename__ = "bank_accounts"
    account_id: Mapped[Key]
    customer_id: Mapped[int] = mapped_column(ForeignKey("customers.customer_id"))
    account_ref: Mapped[str] = mapped_column(VARCHAR(32, collation=BIN), unique=True)
    account_type: Mapped[str] = mapped_column(VARCHAR(16, collation=BIN))
    currency: Mapped[Currency]
    balance: Mapped[Decimal] = mapped_column(DECIMAL(19, 4), server_default="0")
    status: Mapped[str] = mapped_column(VARCHAR(16, collation=BIN))
    created_at: Mapped[Instant] = mapped_column(server_default=UTC)
    customer: Mapped[Customer] = relationship(back_populates="accounts")
    cards: Mapped[list[Card]] = relationship(back_populates="account")
    transactions: Mapped[list[Transaction]] = relationship(back_populates="account")
    __table_args__ = (
        UniqueConstraint("customer_id", "account_id"),
        Index(None, "customer_id", "status"),
        check("reference", reference_format("account_ref")),
        choices("account_type", "current savings"),
        choices("currency", CURRENCIES),
        choices("status", "active restricted closed"),
    )


class Card(Versioned, Updated, Base):
    __tablename__ = "cards"
    card_id: Mapped[Key]
    account_id: Mapped[int] = mapped_column(ForeignKey("bank_accounts.account_id"))
    card_ref: Mapped[str] = mapped_column(VARCHAR(32, collation=BIN), unique=True)
    last_four: Mapped[str] = mapped_column(CHAR(4, collation=BIN))
    card_type: Mapped[str] = mapped_column(VARCHAR(16, collation=BIN))
    network: Mapped[str] = mapped_column(VARCHAR(16, collation=BIN))
    status: Mapped[str] = mapped_column(VARCHAR(16, collation=BIN))
    created_at: Mapped[Instant] = mapped_column(server_default=UTC)
    account: Mapped[BankAccount] = relationship(back_populates="cards")
    deliveries: Mapped[list[CardDelivery]] = relationship(back_populates="card")
    transactions: Mapped[list[Transaction]] = relationship(
        back_populates="card", viewonly=True
    )
    __table_args__ = (
        UniqueConstraint("account_id", "card_id"),
        Index(None, "account_id", "last_four"),
        check("reference", reference_format("card_ref")),
        check("digits", "last_four LIKE '[0-9][0-9][0-9][0-9]'"),
        choices("card_type", "physical virtual disposable"),
        choices("network", "visa mastercard"),
        choices("status", "pending active blocked expired cancelled"),
    )


class Transaction(Versioned, Updated, Base):
    __tablename__ = "transactions"
    transaction_id: Mapped[Key]
    account_id: Mapped[int] = mapped_column(ForeignKey("bank_accounts.account_id"))
    card_id: Mapped[int | None] = mapped_column(BIGINT)
    transaction_reference: Mapped[Reference]
    transaction_type: Mapped[str] = mapped_column(VARCHAR(24, collation=BIN))
    direction: Mapped[str] = mapped_column(VARCHAR(8, collation=BIN))
    amount: Mapped[Decimal] = mapped_column(DECIMAL(19, 4))
    currency: Mapped[Currency]
    status: Mapped[str] = mapped_column(VARCHAR(16, collation=BIN))
    occurred_at: Mapped[Instant] = mapped_column(server_default=UTC)
    account: Mapped[BankAccount] = relationship(back_populates="transactions")
    card: Mapped[Card | None] = relationship(
        back_populates="transactions", viewonly=True
    )
    __table_args__ = (
        UniqueConstraint("account_id", "transaction_id"),
        ForeignKeyConstraint(
            ["account_id", "card_id"], ["cards.account_id", "cards.card_id"]
        ),
        check("reference", reference_format("transaction_reference")),
        choices(
            "transaction_type",
            "bank_transfer card_payment cash_withdrawal direct_debit top_up refund deposit",
        ),
        choices("direction", "debit credit"),
        check("positive", "amount > 0"),
        choices("currency", CURRENCIES),
        choices("status", "pending completed declined failed reverted cancelled"),
        Index("ix_transaction_history", "account_id", occurred_at.desc()),
        Index(None, "account_id", "status", "transaction_type"),
    )


class CardDelivery(Versioned, Updated, Base):
    __tablename__ = "card_deliveries"
    delivery_id: Mapped[Key]
    card_id: Mapped[int] = mapped_column(ForeignKey("cards.card_id"))
    order_reference: Mapped[Reference]
    status: Mapped[str] = mapped_column(VARCHAR(24, collation=BIN))
    ordered_at: Mapped[Instant] = mapped_column(server_default=UTC)
    dispatched_at: Mapped[Instant | None]
    estimated_delivery_date: Mapped[date | None]
    delivered_at: Mapped[Instant | None]
    card: Mapped[Card] = relationship(back_populates="deliveries")
    __table_args__ = (
        check("reference", reference_format("order_reference")),
        choices(
            "status",
            "ordered processing dispatched in_transit delivered delayed returned cancelled",
        ),
        check(
            "delivery_dates",
            "(dispatched_at IS NULL OR dispatched_at >= ordered_at) AND "
            "(delivered_at IS NULL OR (dispatched_at IS NOT NULL AND delivered_at >= dispatched_at)) "
            "AND (status <> 'delivered' OR delivered_at IS NOT NULL)",
        ),
        Index("ix_delivery_history", "card_id", ordered_at.desc()),
    )


class Conversation(Versioned, Base):
    __tablename__ = "conversations"
    conversation_id: Mapped[Guid] = mapped_column(primary_key=True, default=uuid4)
    customer_id: Mapped[int | None] = mapped_column(ForeignKey("customers.customer_id"))
    active_intent: Mapped[Intent | None]
    dialogue_state: Mapped[str] = mapped_column(
        VARCHAR(32, collation=BIN), server_default="idle"
    )
    # The prompt can exist before a customer or unique banking target is resolved.
    confirmation_id: Mapped[Guid | None]
    unsuccessful_attempts: Mapped[int] = mapped_column(server_default="0")
    started_at: Mapped[Instant] = mapped_column(server_default=UTC)
    last_activity_at: Mapped[Instant] = mapped_column(server_default=UTC, onupdate=UTC)
    ended_at: Mapped[Instant | None]
    customer: Mapped[Customer | None] = relationship(back_populates="conversations")
    slots: Mapped[list[ConversationSlot]] = relationship(
        back_populates="conversation", cascade="all, delete-orphan"
    )
    messages: Mapped[list[Message]] = relationship(
        back_populates="conversation", order_by="Message.sequence_number"
    )
    operations: Mapped[list[SimulatedOperation]] = relationship(
        back_populates="conversation", viewonly=True
    )
    __table_args__ = (
        UniqueConstraint("customer_id", "conversation_id"),
        choices("active_intent", ACTIONS),
        choices("dialogue_state", DialogueState),
        check("attempts", "unsuccessful_attempts >= 0"),
        check(
            "timeline",
            "last_activity_at >= started_at AND (ended_at IS NULL OR ended_at >= started_at)",
        ),
        check(
            "state_intent",
            "(dialogue_state IN ('idle','completed','cancelled') AND active_intent IS NULL) OR "
            "(dialogue_state IN ('collecting_slots','awaiting_confirmation','ready') AND active_intent IS NOT NULL)",
        ),
        check(
            "collecting",
            "dialogue_state <> 'collecting_slots' OR "
            + _in("active_intent", [k for k, a in ACTIONS.items() if a.required_slots]),
        ),
        check(
            "prompt",
            "(dialogue_state <> 'awaiting_confirmation' AND confirmation_id IS NULL) OR "
            "(dialogue_state = 'awaiting_confirmation' AND confirmation_id IS NOT NULL AND "
            + _in(
                "active_intent",
                [k for k, a in ACTIONS.items() if a.requires_confirmation],
            )
            + ")",
        ),
        Index(
            "ux_current_prompt",
            "confirmation_id",
            unique=True,
            mssql_where=text("confirmation_id IS NOT NULL"),
        ),
        Index("ix_customer_activity", "customer_id", last_activity_at.desc()),
    )


class ConversationSlot(Updated, Base):
    __tablename__ = "conversation_slots"
    conversation_id: Mapped[Guid] = mapped_column(
        ForeignKey("conversations.conversation_id"), primary_key=True
    )
    slot_name: Mapped[str] = mapped_column(VARCHAR(32, collation=BIN), primary_key=True)
    slot_value: Mapped[str] = mapped_column(VARCHAR(40, collation=BIN))

    @validates("slot_value")
    def validate_slot_value(self, key: str, value: str) -> str:
        if has_sensitive_input(value) or sum(c.isdigit() for c in value) >= 12:
            raise ValueError("Sensitive slot data is not permitted")
        return value

    conversation: Mapped[Conversation] = relationship(back_populates="slots")
    __table_args__ = (
        choices("slot_name", SLOTS),
        check(
            "value",
            "(slot_name = 'card_last_four' AND DATALENGTH(slot_value)=4 AND slot_value LIKE '[0-9][0-9][0-9][0-9]') OR "
            "(slot_name <> 'card_last_four' AND "
            + reference_format("slot_value")
            + ")",
        ),
    )


class Message(Base):
    """Metadata only. No free text until a trusted sanitization boundary exists."""

    __tablename__ = "messages"
    message_id: Mapped[Key]
    conversation_id: Mapped[Guid] = mapped_column(
        ForeignKey("conversations.conversation_id")
    )
    sequence_number: Mapped[int]
    role: Mapped[str] = mapped_column(VARCHAR(12, collation=BIN))
    sanitized_text: Mapped[str | None] = mapped_column(NVARCHAR())

    @validates("sanitized_text")
    def reject_text(self, key: str, value: str | None) -> None:
        if value is not None:
            raise ValueError("Message persistence is metadata-only")

    content_status: Mapped[str] = mapped_column(
        VARCHAR(16, collation=BIN), server_default="omitted"
    )
    outcome: Mapped[str | None] = mapped_column(VARCHAR(24, collation=BIN))
    reason: Mapped[str | None] = mapped_column(VARCHAR(64, collation=BIN))
    created_at: Mapped[Instant] = mapped_column(server_default=UTC)
    conversation: Mapped[Conversation] = relationship(back_populates="messages")
    prediction: Mapped[Prediction | None] = relationship(back_populates="message")
    feedback: Mapped[Feedback | None] = relationship(back_populates="message")
    __table_args__ = (
        UniqueConstraint("conversation_id", "sequence_number"),
        UniqueConstraint("message_id", "role"),
        check("sequence", "sequence_number > 0"),
        choices("role", "user assistant system"),
        check(
            "privacy",
            "sanitized_text IS NULL AND content_status IN ('redacted','omitted')",
        ),
        choices("outcome", Outcome),
        choices(
            "reason",
            [
                *Signal,
                *(
                    "invalid_input new_topic sensitive_input stale_confirmation no_pending_confirmation "
                    "confirmation_id_required no_active_workflow no_active_slot ambiguous invalid missing conflict "
                    "explicit_identifier_required ambiguous_reply ambiguous_intent uncertain_or_out_of_scope unknown_intent"
                ).split(),
            ],
        ),
    )


class Prediction(Base):
    __tablename__ = "predictions"
    prediction_id: Mapped[Key]
    message_id: Mapped[int] = mapped_column(BIGINT, unique=True)
    message_role: Mapped[str] = mapped_column(
        VARCHAR(12, collation=BIN), server_default="user"
    )
    predicted_intent: Mapped[Intent]
    calibrated_confidence: Mapped[float] = mapped_column(FLOAT(53))
    oos_similarity: Mapped[float] = mapped_column(FLOAT(53))
    router_accepted: Mapped[bool] = mapped_column(BIT)
    rejection_reason: Mapped[str | None] = mapped_column(VARCHAR(64, collation=BIN))
    final_intent: Mapped[Intent | None]
    safety_signal: Mapped[str | None] = mapped_column(VARCHAR(40, collation=BIN))
    deployment_sha256: Mapped[Digest]
    calibration_sha256: Mapped[Digest]
    oos_config_sha256: Mapped[Digest]
    latency_ms: Mapped[Decimal] = mapped_column(DECIMAL(12, 4))
    created_at: Mapped[Instant] = mapped_column(server_default=UTC)
    message: Mapped[Message] = relationship(back_populates="prediction")
    __table_args__ = (
        ForeignKeyConstraint(
            ["message_id", "message_role"], ["messages.message_id", "messages.role"]
        ),
        check("user_message", "message_role='user'"),
        choices("predicted_intent", ACTIONS),
        choices("final_intent", ACTIONS),
        choices("safety_signal", Signal),
        check(
            "scores",
            "calibrated_confidence BETWEEN 0 AND 1 AND oos_similarity BETWEEN -1 AND 1 AND latency_ms >= 0",
        ),
        check(
            "decision",
            "(router_accepted=1 AND rejection_reason IS NULL) OR "
            "(router_accepted=0 AND final_intent IS NULL AND rejection_reason IS NOT NULL AND rejection_reason='uncertain_or_out_of_scope')",
        ),
        Index(None, "predicted_intent", "created_at"),
        Index(None, "router_accepted", "created_at"),
    )


class Feedback(Updated, Base):
    __tablename__ = "feedback"
    feedback_id: Mapped[Key]
    message_id: Mapped[int] = mapped_column(BIGINT, unique=True)
    message_role: Mapped[str] = mapped_column(
        VARCHAR(12, collation=BIN), server_default="assistant"
    )
    rating: Mapped[int] = mapped_column(TINYINT)
    issue_category: Mapped[str | None] = mapped_column(VARCHAR(32, collation=BIN))
    sanitized_comment: Mapped[str | None] = mapped_column(NVARCHAR(1000))

    @validates("sanitized_comment")
    def reject_comment(self, key: str, value: str | None) -> None:
        if value is not None:
            raise ValueError("Only structured feedback is supported")

    created_at: Mapped[Instant] = mapped_column(server_default=UTC)
    message: Mapped[Message] = relationship(back_populates="feedback")
    __table_args__ = (
        ForeignKeyConstraint(
            ["message_id", "message_role"], ["messages.message_id", "messages.role"]
        ),
        check("assistant_message", "message_role='assistant'"),
        check("rating", "rating BETWEEN 1 AND 5"),
        choices(
            "issue_category",
            "incorrect_intent incorrect_response unnecessary_fallback slot_error safety_concern other",
        ),
        check("privacy", "sanitized_comment IS NULL"),
        Index(None, "rating", "created_at"),
    )


class SimulatedOperation(Versioned, Base):
    """Read-only target relationships prevent ORM synchronization across owners."""

    __tablename__ = "simulated_operations"
    operation_id: Mapped[Guid] = mapped_column(primary_key=True, default=uuid4)
    conversation_id: Mapped[Guid]
    customer_id: Mapped[int] = mapped_column(BIGINT)
    account_id: Mapped[int] = mapped_column(BIGINT)
    operation_type: Mapped[str] = mapped_column(VARCHAR(24, collation=BIN))
    card_id: Mapped[int | None] = mapped_column(BIGINT)
    transaction_id: Mapped[int | None] = mapped_column(BIGINT)
    confirmation_id: Mapped[Guid] = mapped_column(unique=True)
    status: Mapped[str] = mapped_column(
        VARCHAR(24, collation=BIN), server_default="pending_confirmation"
    )
    target_row_version: Mapped[bytes] = mapped_column(BINARY(8))
    requested_at: Mapped[Instant] = mapped_column(server_default=UTC)
    expires_at: Mapped[Instant]
    confirmed_at: Mapped[Instant | None]
    finished_at: Mapped[Instant | None]
    conversation: Mapped[Conversation] = relationship(
        back_populates="operations", viewonly=True
    )
    account: Mapped[BankAccount] = relationship(viewonly=True)
    card: Mapped[Card | None] = relationship(viewonly=True)
    transaction: Mapped[Transaction | None] = relationship(viewonly=True)
    __table_args__ = (
        ForeignKeyConstraint(
            ["customer_id", "conversation_id"],
            ["conversations.customer_id", "conversations.conversation_id"],
        ),
        ForeignKeyConstraint(
            ["customer_id", "account_id"],
            ["bank_accounts.customer_id", "bank_accounts.account_id"],
        ),
        ForeignKeyConstraint(
            ["account_id", "card_id"], ["cards.account_id", "cards.card_id"]
        ),
        ForeignKeyConstraint(
            ["account_id", "transaction_id"],
            ["transactions.account_id", "transactions.transaction_id"],
        ),
        choices("operation_type", OPERATIONS),
        choices(
            "status",
            "pending_confirmation confirmed simulated cancelled expired invalidated",
        ),
        check(
            "target",
            "(operation_type='block_card' AND card_id IS NOT NULL AND transaction_id IS NULL) OR "
            "(operation_type='cancel_transfer' AND transaction_id IS NOT NULL AND card_id IS NULL)",
        ),
        check(
            "expiry",
            "expires_at > requested_at AND (confirmed_at IS NULL OR (confirmed_at >= requested_at AND confirmed_at < expires_at))",
        ),
        check(
            "confirmation",
            "(status IN ('confirmed','simulated') AND confirmed_at IS NOT NULL) OR "
            "(status IN ('pending_confirmation','cancelled','expired') AND confirmed_at IS NULL) OR status='invalidated'",
        ),
        check(
            "completion",
            "(status IN ('pending_confirmation','confirmed') AND finished_at IS NULL) OR "
            "(status IN ('simulated','cancelled','expired','invalidated') AND finished_at IS NOT NULL "
            "AND finished_at >= COALESCE(confirmed_at,requested_at))",
        ),
        check(
            "deadline",
            "(status <> 'expired' OR finished_at >= expires_at) AND (status <> 'simulated' OR finished_at < expires_at)",
        ),
        Index(None, "conversation_id", "status"),
        Index(
            "ux_active_simulation",
            "conversation_id",
            unique=True,
            mssql_where=text("status IN ('pending_confirmation', 'confirmed')"),
        ),
        Index(
            "ix_expiring_simulation",
            "expires_at",
            mssql_where=text("status = 'pending_confirmation'"),
        ),
    )
