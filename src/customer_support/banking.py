"""Customer-scoped reads and simulations. Use a dedicated caller-owned Session.begin()."""

from dataclasses import dataclass
from datetime import date, datetime, timedelta
from uuid import UUID

from sqlalchemy import cast, func, select
from sqlalchemy.dialects.mssql import DATETIME2
from sqlalchemy.orm import Session, SessionTransactionOrigin

from customer_support.actions import ACTIONS
from customer_support.database.models import (
    Card,
    Conversation,
    ConversationSlot,
    SimulatedOperation,
    Transaction,
)
from customer_support.database.repositories import (
    CardDeliveryRepository,
    CardRepository,
    CustomerRepository,
    TransactionRepository,
)
from customer_support.dialogue import DialogueState


@dataclass(frozen=True, slots=True)
class BankingResult:
    status: str
    operation_id: UUID | None = None
    expires_at: datetime | None = None
    estimated_delivery_date: date | None = None


def _now(session: Session) -> datetime:
    return session.scalar(select(cast(func.sysutcdatetime(), DATETIME2(precision=3))))


class BankingService:
    """The caller supplies a trusted identity and explicit assent. IDs alone grant neither."""

    def __init__(
        self,
        session: Session,
        *,
        customer_id: int,
        ttl: timedelta = timedelta(minutes=5),
    ):
        if ttl < timedelta(milliseconds=1):
            raise ValueError("Invalid confirmation lifetime")
        self.session = session
        self.customer = CustomerRepository(session, customer_id=customer_id)
        self.cards = CardRepository(session, customer_id=customer_id)
        self.transfers = TransactionRepository(session, customer_id=customer_id)
        self.deliveries = CardDeliveryRepository(session, customer_id=customer_id)
        self.ttl = ttl

    def _require_transaction(self) -> None:
        tx = self.session.get_transaction()
        if tx is None or tx.origin is SessionTransactionOrigin.AUTOBEGIN:
            raise RuntimeError("Use an explicit session.begin() transaction")

    def transaction_status(self, reference: str) -> BankingResult:
        self._require_transaction()
        tx = self.transfers.by_reference(reference, lock=True)
        if not tx or not self.customer.is_active() or tx.account.status != "active":
            return BankingResult("not_found")
        return BankingResult(tx.status)

    def track_delivery(self, reference: str) -> BankingResult:
        self._require_transaction()
        item = self.deliveries.by_order_reference(reference)
        if (
            not item
            or not self.customer.is_active()
            or item.card.account.status != "active"
        ):
            return BankingResult("not_found")
        return BankingResult(
            item.status, estimated_delivery_date=item.estimated_delivery_date
        )

    def _conversation(self, conversation_id: UUID) -> Conversation | None:
        self._require_transaction()
        # Serialize transitions for this conversation, including first preparation.
        stmt = (
            select(Conversation)
            .where(
                Conversation.customer_id == self.customer.customer_id,
                Conversation.conversation_id == conversation_id,
            )
            .with_hint(Conversation, "WITH (UPDLOCK, HOLDLOCK)", "mssql")
            .execution_options(populate_existing=True)
        )
        return self.session.scalar(stmt)

    def _operations(self, cid: UUID):
        return (
            select(SimulatedOperation)
            .where(
                SimulatedOperation.customer_id == self.customer.customer_id,
                SimulatedOperation.conversation_id == cid,
            )
            .with_hint(SimulatedOperation, "WITH (UPDLOCK, HOLDLOCK)", "mssql")
            .execution_options(populate_existing=True)
        )

    def _target(
        self, conversation: Conversation, token: UUID
    ) -> Card | Transaction | BankingResult:
        action = ACTIONS.get(conversation.active_intent)
        if (
            conversation.ended_at is not None
            or conversation.dialogue_state != DialogueState.AWAITING_CONFIRMATION
            or conversation.confirmation_id != token
            or not action
            or not action.requires_confirmation
        ):
            return BankingResult("invalidated")
        if not self.customer.is_active():
            return BankingResult("ineligible")
        stmt = (
            select(ConversationSlot.slot_name, ConversationSlot.slot_value)
            .where(ConversationSlot.conversation_id == conversation.conversation_id)
            .with_hint(ConversationSlot, "WITH (HOLDLOCK)", "mssql")
        )
        slots = dict(self.session.execute(stmt).all())
        if set(slots) != set(action.required_slots):
            return BankingResult("invalidated")
        if action.name == "block_card":
            matches = self.cards.by_last_four(slots["card_last_four"], lock=True)
            if len(matches) != 1:
                return BankingResult("ambiguous" if matches else "not_found")
            target = matches[0]
            eligible = target.status == "active"
        elif action.name == "cancel_transfer":
            target = self.transfers.by_reference(
                slots["transaction_reference"], lock=True
            )
            if not target:
                return BankingResult("not_found")
            eligible = (
                target.transaction_type == "bank_transfer"
                and target.direction == "debit"
                and target.status == "pending"
            )
        else:
            return BankingResult("ineligible")
        if not eligible or target.account.status != "active":
            return BankingResult("ineligible")
        return target

    def _result(
        self,
        op: SimulatedOperation,
        status: str | None = None,
        now: datetime | None = None,
    ) -> BankingResult:
        if status:
            op.status = status
            op.finished_at = now
            if status == "simulated":
                op.confirmed_at = now
        self.session.flush()
        return BankingResult(op.status, op.operation_id, op.expires_at)

    def prepare(self, conversation_id: UUID, confirmation_id: UUID) -> BankingResult:
        conversation = self._conversation(conversation_id)
        if (
            not conversation
            or not isinstance(confirmation_id, UUID)
            or conversation.confirmation_id != confirmation_id
        ):
            return BankingResult("not_found")
        stmt = self._operations(conversation_id)
        op = self.session.scalar(
            stmt.where(SimulatedOperation.confirmation_id == confirmation_id)
        )
        if op:
            return self._transition(conversation, op, "review")
        previous = self.session.scalar(
            stmt.where(
                SimulatedOperation.status.in_(("pending_confirmation", "confirmed"))
            )
        )
        if previous:
            self._transition(conversation, previous, "invalidated")
        target = self._target(conversation, confirmation_id)
        if isinstance(target, BankingResult):
            return target
        now = _now(self.session)
        op = SimulatedOperation(
            customer_id=self.customer.customer_id,
            conversation_id=conversation_id,
            confirmation_id=confirmation_id,
            operation_type=ACTIONS[conversation.active_intent].name,
            account_id=target.account_id,
            card_id=target.card_id if isinstance(target, Card) else None,
            transaction_id=target.transaction_id
            if isinstance(target, Transaction)
            else None,
            target_row_version=target.row_version,
            requested_at=now,
            expires_at=now + self.ttl,
        )
        self.session.add(op)
        return self._result(op)

    def _transition(
        self, conversation: Conversation, op: SimulatedOperation, request: str
    ) -> BankingResult:
        if op.status not in ("pending_confirmation", "confirmed"):
            return self._result(op)
        if request not in ("cancelled", "invalidated", "expire"):
            target = self._target(conversation, op.confirmation_id)
            if (
                isinstance(target, BankingResult)
                or op.operation_type != ACTIONS[conversation.active_intent].name
                or op.account_id != target.account_id
                or op.target_row_version != target.row_version
                or (isinstance(target, Card) and op.card_id != target.card_id)
                or (
                    isinstance(target, Transaction)
                    and op.transaction_id != target.transaction_id
                )
            ):
                request = "invalidated"
        now = _now(self.session)
        if now >= op.expires_at:
            request = (
                "expired" if op.status == "pending_confirmation" else "invalidated"
            )
        elif request in ("review", "expire"):
            return self._result(op)
        elif request == "cancelled" and op.status == "confirmed":
            request = "invalidated"
        return self._result(op, request, now)

    def _apply(
        self,
        conversation_id: UUID,
        operation_id: UUID,
        confirmation_id: UUID,
        request: str,
    ) -> BankingResult:
        conversation = self._conversation(conversation_id)
        if not conversation:
            return BankingResult("not_found")
        op = self.session.scalar(
            self._operations(conversation_id).where(
                SimulatedOperation.operation_id == operation_id,
                SimulatedOperation.confirmation_id == confirmation_id,
            )
        )
        if not op:
            return BankingResult("not_found")
        return self._transition(conversation, op, request)

    def confirm(
        self, conversation_id: UUID, operation_id: UUID, confirmation_id: UUID
    ) -> BankingResult:
        """Consume explicit assent and record the simulation in the same transaction."""
        return self._apply(conversation_id, operation_id, confirmation_id, "simulated")

    def cancel(
        self, conversation_id: UUID, operation_id: UUID, confirmation_id: UUID
    ) -> BankingResult:
        return self._apply(conversation_id, operation_id, confirmation_id, "cancelled")

    def invalidate(
        self, conversation_id: UUID, operation_id: UUID, confirmation_id: UUID
    ) -> BankingResult:
        return self._apply(
            conversation_id, operation_id, confirmation_id, "invalidated"
        )

    def expire(
        self, conversation_id: UUID, operation_id: UUID, confirmation_id: UUID
    ) -> BankingResult:
        return self._apply(conversation_id, operation_id, confirmation_id, "expire")
