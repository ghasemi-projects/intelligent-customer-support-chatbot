"""Single-customer loopback demo only. This is not authentication."""

import os
import re
from typing import Annotated

from fastapi import Depends, HTTPException, Request
from sqlalchemy.orm import Session

from customer_support.chat_service import ChatService
from customer_support.database.repositories import CustomerRepository


def get_chat_service(request: Request) -> ChatService:
    service = getattr(request.app.state, "chat_service", None)
    if service is None:
        raise HTTPException(503)
    return service


def demo_customer_id() -> int:
    configured = os.getenv("DEMO_CUSTOMER_ID", "")
    if (
        os.getenv("LOCAL_DEMO_ENABLED") != "1"
        or not re.fullmatch(r"[1-9][0-9]{0,18}", configured)
        or int(configured) >= 2**63
    ):
        raise HTTPException(503)
    return int(configured)


def require_active_customer(session: Session, customer_id: int) -> None:
    if not CustomerRepository(session, customer_id=customer_id).is_active():
        raise HTTPException(503)


def get_customer_id(
    request: Request, service: Annotated[ChatService, Depends(get_chat_service)]
) -> int:
    if request.client is None or request.client.host not in {"127.0.0.1", "::1"}:
        raise HTTPException(503)
    customer_id = demo_customer_id()
    if customer_id != request.app.state.demo_customer_id:
        raise HTTPException(503)
    with service.sessions.begin() as session:
        require_active_customer(session, customer_id)
    return customer_id
