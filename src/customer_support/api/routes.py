"""Synchronous conversation endpoints backed by caller-scoped service operations."""

from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, Path

from customer_support.api.dependencies import get_chat_service, get_customer_id
from customer_support.api.schemas import (
    ChatRequest,
    ChatResponse,
    ConversationResetRequest,
    ConversationResponse,
    ErrorResponse,
    FeedbackRequest,
    FeedbackResponse,
)
from customer_support.chat_service import ChatService

router = APIRouter(
    prefix="/api/v1",
    tags=["Conversations"],
    responses={
        422: {"model": ErrorResponse, "description": "Invalid request"},
        500: {"model": ErrorResponse, "description": "Internal error"},
        503: {"model": ErrorResponse, "description": "Service unavailable"},
    },
)
Customer = Annotated[int, Depends(get_customer_id)]
Service = Annotated[ChatService, Depends(get_chat_service)]


@router.post("/conversations", status_code=201)
def create_conversation(customer: Customer, service: Service) -> ConversationResponse:
    return ConversationResponse.model_validate(service.create(customer_id=customer))


@router.get(
    "/conversations/{conversation_id}",
    responses={404: {"model": ErrorResponse, "description": "Resource unavailable"}},
)
def restore_conversation(
    conversation_id: UUID, customer: Customer, service: Service
) -> ConversationResponse:
    snapshot = service.restore(conversation_id, customer_id=customer)
    return ConversationResponse.model_validate(snapshot)


@router.post(
    "/chat",
    responses={409: {"model": ErrorResponse, "description": "Stale conversation"}},
)
def process_message(
    request: ChatRequest, customer: Customer, service: Service
) -> ChatResponse:
    result = service.process_message(
        request.conversation_id,
        request.message,
        customer_id=customer,
        version=request.version,
        confirmation_id=request.confirmation_id,
    )
    return ChatResponse.model_validate(result)


@router.post(
    "/conversations/reset",
    responses={409: {"model": ErrorResponse, "description": "Stale conversation"}},
)
def reset_conversation(
    request: ConversationResetRequest, customer: Customer, service: Service
) -> ConversationResponse:
    snapshot = service.reset(
        request.conversation_id, customer_id=customer, version=request.version
    )
    return ConversationResponse.model_validate(snapshot)


@router.post(
    "/conversations/{conversation_id}/replies/{reply_sequence}/feedback",
    status_code=201,
    responses={
        404: {"model": ErrorResponse, "description": "Resource unavailable"},
        409: {"model": ErrorResponse, "description": "Feedback conflict"},
    },
)
def submit_feedback(
    conversation_id: UUID,
    reply_sequence: Annotated[int, Path(gt=0, le=2147483647)],
    request: FeedbackRequest,
    customer: Customer,
    service: Service,
) -> FeedbackResponse:
    service.feedback_for_reply(
        conversation_id, reply_sequence, request.rating, customer_id=customer
    )
    return FeedbackResponse(status="recorded")
