from unittest.mock import Mock
from uuid import UUID

from fastapi.testclient import TestClient
from sqlalchemy.orm import sessionmaker

from customer_support.api.dependencies import get_chat_service, get_customer_id
from customer_support.api.main import create_app
from customer_support.chat_service import ChatService
from customer_support.database.models import Customer


def test_invalid_chat_payloads_rejected_before_processing():
    app = create_app()
    service = Mock(spec=ChatService)
    app.dependency_overrides[get_chat_service] = lambda: service
    app.dependency_overrides[get_customer_id] = lambda: 1
    payload = {
        "conversation_id": str(UUID(int=1)),
        "version": "0000000000000001",
        "message": "Private request",
    }
    with TestClient(app) as client:
        for invalid in (
            {"message": "   "},
            {"message": "x" * 4097},
            {"version": "bad"},
            {"confirmation_id": "invalid"},
            {"customer_id": 2},
        ):
            response = client.post("/api/v1/chat", json=payload | invalid)
            assert response.status_code == 422
            assert response.json()["code"] == "invalid_request"
            assert "Private request" not in response.text
    service.process_message.assert_not_called()


def test_demo_identity_cannot_be_overridden_to_access_another_conversation(
    db_engine, monkeypatch
):
    service = ChatService(sessionmaker(db_engine), router=object())
    with service.sessions.begin() as session:
        session.add_all(Customer(customer_id=i, status="active") for i in (1, 2))
    owned = service.create(customer_id=1).conversation.conversation_id
    foreign = service.create(customer_id=2).conversation.conversation_id
    monkeypatch.setenv("LOCAL_DEMO_ENABLED", "1")
    monkeypatch.setenv("DEMO_CUSTOMER_ID", "1")
    app = create_app()
    app.state.demo_customer_id = 1
    app.dependency_overrides[get_chat_service] = lambda: service

    with TestClient(app, client=("127.0.0.1", 5000)) as client:
        client.headers["X-Customer-ID"] = "2"
        client.cookies.set("customer_id", "2")
        path = "/api/v1/conversations/"
        assert client.get(f"{path}{owned}?customer_id=2").status_code == 200
        denied = client.get(f"{path}{foreign}?customer_id=2")
        missing = client.get(f"{path}{UUID(int=0)}")
        assert denied.status_code == missing.status_code == 404
        assert denied.json() == missing.json()
