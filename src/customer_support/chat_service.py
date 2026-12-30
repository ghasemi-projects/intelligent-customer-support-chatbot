"""Transactional chat turns. Customer IDs must come from a trusted caller."""

from dataclasses import dataclass, replace
from threading import Lock
from time import perf_counter
from uuid import UUID

from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.orm.exc import StaleDataError

from customer_support.actions import ActionCategory
from customer_support.banking import BankingResult
from customer_support.database.persistence import ConversationStore, Snapshot
from customer_support.dialogue import (
    Conversation,
    DialogueManager,
    DialogueState,
    Outcome,
)
from customer_support.responses import render_response
from customer_support.routing import Router


@dataclass(frozen=True, slots=True)
class ChatResult:
    conversation_id: UUID
    version: bytes
    state: DialogueState
    outcome: Outcome
    response: str
    assistant_message_id: int
    confirmation_id: UUID | None
    banking_status: str | None
    reply_sequence: int


class _TurnRouter:
    """Capture only this turn's classification for prediction logging."""

    def __init__(self, router: Router, lock: Lock):
        self.router = router
        self.lock = lock
        self.prediction = None
        self.latency_ms = None

    def analyze(self, text: str) -> dict:
        with self.lock:
            start = perf_counter()
            self.prediction = self.router.analyze(text)
            self.latency_ms = (perf_counter() - start) * 1000
        return self.prediction


def _bank_response(action: str, result: BankingResult) -> str:
    if result.status == "not_found":
        return "I couldn't find a matching record. Please check the reference."
    if result.status == "ambiguous":
        return "More than one card matches. Contact your bank through a verified channel for help."
    if action == "transaction_status":
        return f"Transaction status: {result.status.replace('_', ' ')}."
    if action == "card_delivery":
        message = f"Card delivery status: {result.status.replace('_', ' ')}."
        if result.estimated_delivery_date and result.status == "in_transit":
            message += (
                f" Estimated delivery: {result.estimated_delivery_date.isoformat()}."
            )
        return message
    if result.status == "simulated":
        label = "card block" if action == "block_card" else "transfer cancellation"
        return f"The {label} was simulated. No real banking changes were made."
    if result.status == "ineligible":
        return "This request isn't eligible for simulation. No changes were made."
    return "The confirmation is no longer valid. Please start the request again."


class ChatService:
    """One shared router, one database transaction per call. Never retry assent automatically."""

    def __init__(self, sessions: sessionmaker[Session], router: Router | None = None):
        self.sessions = sessions
        self.router = router if router is not None else Router()
        self._lock = Lock()

    def create(self, *, customer_id: int) -> Snapshot:
        with self.sessions.begin() as session:
            store = ConversationStore(session, customer_id=customer_id)
            if not store.bank.customer.is_active():
                raise LookupError("Customer unavailable")
            return store.save(Conversation())

    @staticmethod
    def _load(store: ConversationStore, cid: UUID, version: bytes) -> Snapshot:
        # Check the caller's version before restore can retire an expired prompt.
        row = store.repo.owned(cid)
        if row is None or row.row_version != version:
            raise StaleDataError("Conversation unavailable or stale")
        snap = store.restore(cid)
        if snap is None:
            raise LookupError("Conversation unavailable")
        return snap

    def restore(self, cid: UUID, *, customer_id: int) -> Snapshot:
        with self.sessions.begin() as session:
            snap = ConversationStore(session, customer_id=customer_id).restore(cid)
            if snap is None:
                raise LookupError("Conversation unavailable")
            return snap

    def reset(self, cid: UUID, *, customer_id: int, version: bytes) -> Snapshot:
        with self.sessions.begin() as session:
            store = ConversationStore(session, customer_id=customer_id)
            snap = self._load(store, cid, version)
            snap.conversation.reset()
            return store.save(snap.conversation, version=snap.version)

    def feedback(self, message_id: int, rating: int, *, customer_id: int) -> None:
        with self.sessions.begin() as session:
            ConversationStore(session, customer_id=customer_id).rate(message_id, rating)

    def feedback_for_reply(
        self, cid: UUID, sequence: int, rating: int, *, customer_id: int
    ) -> None:
        with self.sessions.begin() as session:
            store = ConversationStore(session, customer_id=customer_id)
            message_id = store.repo.reply_id(cid, sequence)
            if message_id is None:
                raise LookupError("Assistant message unavailable")
            store.rate(message_id, rating)

    def process_message(
        self,
        cid: UUID,
        text: str,
        *,
        customer_id: int,
        version: bytes,
        confirmation_id: UUID | None = None,
    ) -> ChatResult:
        with self.sessions.begin() as session:
            store = ConversationStore(session, customer_id=customer_id)
            snap = self._load(store, cid, version)
            chat = snap.conversation
            prompt = chat.confirmation_id
            router = _TurnRouter(self.router, self._lock)
            turn = DialogueManager(router).process_message(
                chat, text, confirmation_id=confirmation_id
            )
            action = turn.action
            result = None
            if turn.outcome == Outcome.CONFIRMATION:
                # BankingService validates the persisted prompt and slots before display.
                snap = store.save(chat, version=snap.version)
                result = store.bank.prepare(cid, turn.confirmation_id)
                if result.status != "pending_confirmation":
                    chat.start(turn.intent, accepted=True)
                    turn = replace(
                        turn,
                        outcome=Outcome.CLARIFICATION,
                        state=chat.state,
                        collected_slots={},
                        missing_slots=chat.missing_slots,
                        confirmation_id=None,
                        reason="ambiguous"
                        if result.status == "ambiguous"
                        else "invalid",
                    )
            elif turn.outcome == Outcome.READY and action:
                if action.category == ActionCategory.DATABASE_LOOKUP:
                    if action.name == "transaction_status":
                        result = store.bank.transaction_status(
                            turn.collected_slots["transaction_reference"]
                        )
                    elif action.name == "card_delivery":
                        result = store.bank.track_delivery(
                            turn.collected_slots["order_reference"]
                        )
                elif action.requires_confirmation:
                    # Only DialogueManager's explicit assent transition consumes this prompt.
                    if not (
                        prompt
                        and prompt == confirmation_id
                        and snap.operation_id
                        and chat.confirmed
                    ):
                        raise StaleDataError("No matching confirmation")
                    result = store.bank.confirm(cid, snap.operation_id, prompt)

            if result and result.status != "pending_confirmation":
                response = _bank_response(action.name, result)
            else:
                response = render_response(turn)
            saved = store.save(
                chat,
                version=snap.version,
                turn=turn,
                prediction=router.prediction,
                latency_ms=router.latency_ms,
            )
            if turn.outcome == Outcome.READY and result:
                if result.status == "simulated" or (
                    action.category == ActionCategory.DATABASE_LOOKUP
                    and result.status != "not_found"
                ):
                    chat.complete()
                else:
                    chat.cancel()
                version = store.save(chat, version=saved.version).version
            else:
                version = saved.version
            return ChatResult(
                cid,
                version,
                chat.state,
                turn.outcome,
                response,
                saved.assistant_message_id,
                turn.confirmation_id,
                result.status if result else None,
                saved.reply_sequence,
            )
