"""Use a dedicated Session.begin() and let errors roll back the whole turn."""

from dataclasses import dataclass
from decimal import Decimal
from uuid import UUID

from sqlalchemy.orm import Session, SessionTransactionOrigin
from sqlalchemy.orm.exc import StaleDataError

from customer_support.banking import BankingService
from customer_support.calibration import CONFIG, sha
from customer_support.database.models import (
    UTC,
    ConversationSlot,
    Feedback,
    Message,
    Prediction,
)
from customer_support.database.models import Conversation as Record
from customer_support.database.repositories import ConversationRepository
from customer_support.dialogue import Conversation, DialogueResult, DialogueState
from customer_support.entities import Entities
from customer_support.safety import Signal


@dataclass(frozen=True, slots=True)
class Snapshot:
    conversation: Conversation
    version: bytes
    operation_id: UUID | None = None
    assistant_message_id: int | None = None
    reply_sequence: int | None = None


def _rebuild(
    cid: UUID,
    intent: str | None,
    state: DialogueState,
    slots: dict[str, str],
    attempts: int,
    prompt: UUID | None,
) -> Conversation:
    """Replay slot validation without parsing stored identifiers as new messages."""
    chat = Conversation()
    chat.conversation_id = cid
    if intent is not None:
        chat.start(intent, accepted=True)
        for name, value in slots.items():
            card = name == "card_last_four"
            chat.set_slot(
                name,
                Entities(
                    (), (), (), () if card else (value,), (value,) if card else (), ()
                ),
            )
        if state == DialogueState.READY and chat.confirmation_id:
            # READY records dialogue state only. Never synthesize a banking confirmation.
            chat._state = state
            chat._confirmation_id = None
    elif slots or state not in (
        DialogueState.IDLE,
        DialogueState.COMPLETED,
        DialogueState.CANCELLED,
    ):
        raise ValueError("Invalid inactive conversation")
    else:
        chat._state = state
    if (
        state != chat.state
        or (prompt is not None) != (state == DialogueState.AWAITING_CONFIRMATION)
        or type(attempts) is not int
        or attempts < 0
    ):
        raise ValueError("Inconsistent dialogue state")
    chat._confirmation_id = prompt
    chat.unsuccessful_attempts = attempts
    return chat


def _prediction(turn: DialogueResult, data: dict, latency_ms: float) -> Prediction:
    latency = Decimal(str(latency_ms))
    if (
        data["predicted_intent"] != turn.predicted_intent
        or data["accepted"] is not turn.router_accepted
        or not latency.is_finite()
        or latency < 0
    ):
        raise ValueError("Invalid routing metadata")
    return Prediction(
        predicted_intent=turn.predicted_intent,
        calibrated_confidence=data["calibrated_confidence"],
        oos_similarity=data["oos_similarity"],
        router_accepted=turn.router_accepted,
        rejection_reason=data["rejection_reason"],
        final_intent=turn.intent,
        safety_signal=turn.reason if turn.reason in Signal else None,
        deployment_sha256=bytes.fromhex(sha(CONFIG)),
        calibration_sha256=bytes.fromhex(
            sha(CONFIG.with_name("model_calibration.json"))
        ),
        oos_config_sha256=bytes.fromhex(sha(CONFIG.with_name("oos_deployment.json"))),
        latency_ms=latency,
    )


class ConversationStore:
    """Use a trusted customer ID. Pass the last snapshot version on every update."""

    def __init__(self, session: Session, *, customer_id: int):
        self.session = session
        self.repo = ConversationRepository(session, customer_id=customer_id)
        self.bank = BankingService(session, customer_id=customer_id)

    def _require_transaction(self) -> None:
        tx = self.session.get_transaction()
        if tx is None or tx.origin is SessionTransactionOrigin.AUTOBEGIN:
            raise RuntimeError("Use an explicit session.begin() transaction")

    def restore(self, cid: UUID) -> Snapshot | None:
        self._require_transaction()
        row = self.repo.owned(cid)
        if row is None or row.ended_at is not None:
            return None
        chat = _rebuild(
            cid,
            row.active_intent,
            DialogueState(row.dialogue_state),
            {s.slot_name: s.slot_value for s in row.slots},
            row.unsuccessful_attempts,
            row.confirmation_id,
        )
        prompt = chat.confirmation_id
        if prompt:
            # Only review an existing locked operation. Never prepare a missing one.
            op = self.repo.pending_id(cid, prompt)
            if op and self.bank.prepare(cid, prompt).status == "pending_confirmation":
                return Snapshot(chat, row.row_version, op)
            chat.cancel()
            return self.save(chat, version=row.row_version)
        return Snapshot(chat, row.row_version)

    def save(
        self,
        chat: Conversation,
        *,
        version: bytes | None = None,
        turn: DialogueResult | None = None,
        prediction: dict | None = None,
        latency_ms: float | None = None,
    ) -> Snapshot:
        """Prepare new prompts via BankingService after save in the same transaction.

        Consume explicit assent via BankingService before saving a transition to READY.
        """
        self._require_transaction()
        cid, prompt, slots = (
            chat.conversation_id,
            chat.confirmation_id,
            chat.collected_slots,
        )
        _rebuild(
            cid,
            chat.active_intent,
            chat.state,
            slots,
            chat.unsuccessful_attempts,
            prompt,
        )
        if turn and (
            turn.state != chat.state
            or turn.intent != chat.active_intent
            or turn.collected_slots != slots
            or turn.unsuccessful_attempts != chat.unsuccessful_attempts
            or (turn.confirmation_id and turn.confirmation_id != prompt)
        ):
            raise ValueError("Turn does not match conversation")
        routed = turn is not None and turn.predicted_intent is not None
        if routed != (prediction is not None) or routed != (latency_ms is not None):
            raise ValueError("Supply routing metadata only for classified turns")
        log = _prediction(turn, prediction, latency_ms) if routed else None
        row = self.repo.owned(cid)
        if row is None:
            if version is not None:
                raise StaleDataError("Conversation unavailable or stale")
            row = Record(conversation_id=cid, customer_id=self.repo.customer_id)
            self.session.add(row)
        elif row.ended_at is not None or version != row.row_version:
            raise StaleDataError("Conversation unavailable or stale")
        existing = {s.slot_name: s for s in row.slots}
        old = row.confirmation_id
        if old:
            if old == prompt:
                if row.active_intent != chat.active_intent or slots != {
                    k: s.slot_value for k, s in existing.items()
                }:
                    raise ValueError("Target changes require a fresh prompt")
            elif op := self.repo.pending_id(cid, old):
                close = (
                    self.bank.cancel
                    if chat.state == DialogueState.CANCELLED
                    else self.bank.invalidate
                )
                close(cid, op, old)
        if version is not None:
            row.last_activity_at = UTC  # Advance ROWVERSION even on slot-only changes.
        row.active_intent = chat.active_intent
        row.dialogue_state = chat.state.value
        row.confirmation_id = prompt
        row.unsuccessful_attempts = chat.unsuccessful_attempts
        for name, slot in existing.items():
            if name not in slots:
                row.slots.remove(slot)
        for name, value in slots.items():
            if name in existing:
                existing[name].slot_value = value
            else:
                row.slots.append(ConversationSlot(slot_name=name, slot_value=value))
        self.session.flush()
        reply = None
        if turn:
            seq = self.repo.next_sequence(cid)
            user = Message(
                conversation_id=cid,
                sequence_number=seq,
                role="user",
                outcome=turn.outcome.value,
                reason=turn.reason,
                prediction=log,
            )
            reply = Message(
                conversation_id=cid,
                sequence_number=seq + 1,
                role="assistant",
                outcome=turn.outcome.value,
                reason=turn.reason,
            )
            self.session.add_all([user, reply])
            self.session.flush()
        return Snapshot(
            chat,
            row.row_version,
            self.repo.pending_id(cid, prompt) if prompt else None,
            reply.message_id if reply else None,
            reply.sequence_number if reply else None,
        )

    def rate(self, message_id: int, rating: int) -> None:
        self._require_transaction()
        if type(rating) is not int or not 1 <= rating <= 5:
            raise ValueError("Rating must be an integer from 1 to 5")
        if not self.repo.owns_reply(message_id):
            raise LookupError("Assistant message unavailable")
        self.session.add(Feedback(message_id=message_id, rating=rating))
        self.session.flush()
