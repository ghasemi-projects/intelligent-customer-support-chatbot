"""Public chat payloads. Identity and feedback targets are resolved separately."""

from typing import Annotated, Literal
from uuid import UUID

from pydantic import (
    AliasChoices,
    AliasPath,
    BaseModel,
    ConfigDict,
    Field,
    WithJsonSchema,
    field_validator,
)

from customer_support.dialogue import DialogueState, Outcome
from customer_support.routing import Router

Version = Annotated[
    bytes,
    Field(min_length=8, max_length=8),
    WithJsonSchema({"type": "string", "pattern": "^[0-9a-fA-F]{16}$"}),
]


class _Request(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)


class ConversationResetRequest(_Request):
    model_config = ConfigDict(val_json_bytes="hex", ser_json_bytes="hex")

    conversation_id: UUID
    version: Version


class ChatRequest(ConversationResetRequest):
    message: str = Field(
        strict=True, min_length=1, max_length=Router.MAX_REQUEST_CHARS, repr=False
    )
    confirmation_id: UUID | None = None

    @field_validator("message")
    @classmethod
    def validate_message(cls, value: str) -> str:
        Router.validate_input(value)
        return value


class ConversationResponse(BaseModel):
    """Read either a persistence snapshot or a flat chat result."""

    model_config = ConfigDict(
        from_attributes=True, val_json_bytes="hex", ser_json_bytes="hex"
    )

    conversation_id: UUID = Field(
        validation_alias=AliasChoices(
            "conversation_id", AliasPath("conversation", "conversation_id")
        )
    )
    version: Version
    state: DialogueState = Field(
        validation_alias=AliasChoices("state", AliasPath("conversation", "state"))
    )
    confirmation_id: UUID | None = Field(
        validation_alias=AliasChoices(
            "confirmation_id", AliasPath("conversation", "confirmation_id")
        )
    )


class ChatResponse(ConversationResponse):
    reply_sequence: int = Field(
        gt=0, description="Assistant reply number within this conversation."
    )
    outcome: Outcome
    response: str
    banking_status: str | None


class FeedbackRequest(_Request):
    rating: int = Field(strict=True, ge=1, le=5)


class FeedbackResponse(BaseModel):
    status: Literal["recorded"]


class ErrorResponse(BaseModel):
    """Use a stable error code and a public message without exception details."""

    code: str
    message: str
