"""Banking reads scoped to a customer ID supplied by a trusted caller.

The caller owns the session and transaction. Never derive the scope from a
message, conversation identifier or customer-supplied lookup reference.
"""

import re
from dataclasses import dataclass, field
from uuid import UUID

from sqlalchemy import Select, func, select
from sqlalchemy.orm import Session, contains_eager, selectinload

from customer_support.database.models import (
    BankAccount,
    Card,
    CardDelivery,
    Conversation,
    Customer,
    Message,
    SimulatedOperation,
    Transaction,
)


@dataclass(frozen=True, slots=True)
class _CustomerScope:
    session: Session
    customer_id: int = field(kw_only=True)

    def __post_init__(self) -> None:
        if type(self.customer_id) is not int or not 0 < self.customer_id < 2**63:
            raise ValueError("A trusted customer ID is required")


class CustomerRepository(_CustomerScope):
    def is_active(self) -> bool:
        stmt = select(Customer.status).where(Customer.customer_id == self.customer_id)
        return (
            self.session.scalar(stmt.with_hint(Customer, "WITH (HOLDLOCK)", "mssql"))
            == "active"
        )

    def by_reference(self, reference: str) -> Customer | None:
        stmt = select(Customer).where(
            Customer.customer_id == self.customer_id,
            Customer.customer_ref == reference,
        )
        return self.session.scalars(stmt).one_or_none()


class ConversationRepository(_CustomerScope):
    def owned(self, cid: UUID) -> Conversation | None:
        # Serialize slot changes and sequence allocation on the parent row.
        return self.session.scalar(
            select(Conversation)
            .where(
                Conversation.customer_id == self.customer_id,
                Conversation.conversation_id == cid,
            )
            .with_hint(Conversation, "WITH (UPDLOCK, HOLDLOCK)", "mssql")
            .options(selectinload(Conversation.slots))
            .execution_options(populate_existing=True)
        )

    def pending_id(self, cid: UUID, prompt: UUID) -> UUID | None:
        return self.session.scalar(
            select(SimulatedOperation.operation_id)
            .where(
                SimulatedOperation.customer_id == self.customer_id,
                SimulatedOperation.conversation_id == cid,
                SimulatedOperation.confirmation_id == prompt,
                SimulatedOperation.status == "pending_confirmation",
            )
            .with_hint(SimulatedOperation, "WITH (UPDLOCK, HOLDLOCK)", "mssql")
        )

    def next_sequence(self, cid: UUID) -> int:
        last = self.session.scalar(
            select(func.max(Message.sequence_number))
            .join(Message.conversation)
            .where(
                Conversation.customer_id == self.customer_id,
                Conversation.conversation_id == cid,
            )
        )
        return (last or 0) + 1

    def reply_id(self, cid: UUID, sequence: int) -> int | None:
        return self.session.scalar(
            select(Message.message_id)
            .join(Message.conversation)
            .where(
                Conversation.customer_id == self.customer_id,
                Conversation.conversation_id == cid,
                Message.sequence_number == sequence,
                Message.role == "assistant",
            )
            .with_hint(Conversation, "WITH (HOLDLOCK)", "mssql")
        )

    def owns_reply(self, message_id: int) -> bool:
        return (
            self.session.scalar(
                select(Message.message_id)
                .join(Message.conversation)
                .where(
                    Conversation.customer_id == self.customer_id,
                    Message.message_id == message_id,
                    Message.role == "assistant",
                )
                .with_hint(Conversation, "WITH (HOLDLOCK)", "mssql")
            )
            is not None
        )


class BankAccountRepository(_CustomerScope):
    def list_accounts(self) -> list[BankAccount]:
        stmt = (
            select(BankAccount)
            .where(BankAccount.customer_id == self.customer_id)
            .order_by(BankAccount.account_ref)
        )
        return list(self.session.scalars(stmt))

    def by_id(self, account_id: int) -> BankAccount | None:
        stmt = select(BankAccount).where(
            BankAccount.customer_id == self.customer_id,
            BankAccount.account_id == account_id,
        )
        return self.session.scalars(stmt).one_or_none()


class CardRepository(_CustomerScope):
    def _cards(self) -> Select[tuple[Card]]:
        return (
            select(Card)
            .join(Card.account)
            .options(contains_eager(Card.account))
            .where(BankAccount.customer_id == self.customer_id)
        )

    def by_last_four(self, last_four: str, *, lock: bool = False) -> list[Card]:
        if not isinstance(last_four, str) or not re.fullmatch(r"[0-9]{4}", last_four):
            return []
        stmt = self._cards().where(Card.last_four == last_four).order_by(Card.card_ref)
        if lock:
            stmt = (
                stmt.with_hint(Card, "WITH (HOLDLOCK)", "mssql")
                .with_hint(BankAccount, "WITH (HOLDLOCK)", "mssql")
                .execution_options(populate_existing=True)
            )
        return list(self.session.scalars(stmt))

    def by_id(self, card_id: int) -> Card | None:
        return self.session.scalars(
            self._cards().where(Card.card_id == card_id)
        ).one_or_none()


class TransactionRepository(_CustomerScope):
    def by_reference(self, reference: str, *, lock: bool = False) -> Transaction | None:
        stmt = (
            select(Transaction)
            .join(Transaction.account)
            .options(contains_eager(Transaction.account))
            .where(
                BankAccount.customer_id == self.customer_id,
                Transaction.transaction_reference == reference,
            )
        )
        if lock:
            stmt = (
                stmt.with_hint(Transaction, "WITH (HOLDLOCK)", "mssql")
                .with_hint(BankAccount, "WITH (HOLDLOCK)", "mssql")
                .execution_options(populate_existing=True)
            )
        return self.session.scalars(stmt).one_or_none()


class CardDeliveryRepository(_CustomerScope):
    def by_order_reference(self, reference: str) -> CardDelivery | None:
        stmt = (
            select(CardDelivery)
            .join(CardDelivery.card)
            .join(Card.account)
            .options(contains_eager(CardDelivery.card).contains_eager(Card.account))
            .where(
                BankAccount.customer_id == self.customer_id,
                CardDelivery.order_reference == reference,
            )
            .execution_options(populate_existing=True)
        )
        return self.session.scalars(stmt).one_or_none()
