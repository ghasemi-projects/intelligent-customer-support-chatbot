"""ASGI application entry point."""

import logging
from contextlib import asynccontextmanager
from pathlib import Path
from time import perf_counter
from typing import Literal

from alembic.config import Config
from alembic.migration import MigrationContext
from alembic.script import ScriptDirectory
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from sqlalchemy.exc import IntegrityError, OperationalError
from sqlalchemy.exc import TimeoutError as PoolTimeout
from sqlalchemy.orm.exc import StaleDataError
from starlette.exceptions import HTTPException

from customer_support import __version__
from customer_support.api.dependencies import (
    demo_customer_id,
    get_chat_service,
    require_active_customer,
)
from customer_support.api.routes import router
from customer_support.api.schemas import ErrorResponse
from customer_support.chat_service import ChatService
from customer_support.data.loader import PROJECT_ROOT
from customer_support.database.connection import build_engine, session_factory
from customer_support.routing import Router

logger = logging.getLogger(__name__)
FRONTEND = Path(__file__).resolve().parents[1] / "frontend"

_ERRORS = {
    400: ("bad_request", "Invalid request."),
    404: ("not_found", "Resource unavailable."),
    405: ("method_not_allowed", "Method not allowed."),
    409: ("conflict", "Request conflicts with existing data."),
    422: ("invalid_request", "Invalid request."),
    500: ("internal_error", "Unable to process the request."),
    503: ("service_unavailable", "Service unavailable."),
}


def _error(status: int, detail: tuple[str, str] | None = None) -> JSONResponse:
    code, message = detail or _ERRORS.get(status, ("request_failed", "Request failed."))
    return JSONResponse(ErrorResponse(code=code, message=message).model_dump(), status)


def _redact_access(record: logging.LogRecord) -> bool:
    # Uvicorn includes the entire path and query string in its access record.
    if not isinstance(record.args, tuple) or len(record.args) != 5:
        return False
    client, method, _, protocol, status = record.args
    record.args = (client, method, "[redacted]", protocol, status)
    return True


class HealthResponse(BaseModel):
    status: Literal["ok"]


def _shutdown(app: FastAPI) -> None:
    app.state.chat_service = None
    app.state.demo_customer_id = None
    engine = app.state.engine
    app.state.engine = None
    if engine is not None:
        try:
            engine.dispose()
        except Exception:
            logger.error("Database disposal failed")


def _initialize(app: FastAPI) -> None:
    customer_id = demo_customer_id()
    engine = app.state.engine = build_engine()
    sessions = session_factory(engine)
    scripts = ScriptDirectory.from_config(Config(str(PROJECT_ROOT / "alembic.ini")))
    expected = scripts.get_current_head()
    with sessions.begin() as session:
        current = MigrationContext.configure(
            session.connection()
        ).get_current_revision()
        if not expected or current != expected:
            raise RuntimeError("Database revision mismatch")
        require_active_customer(session, customer_id)

    inference = Router()
    start = perf_counter()
    inference.analyze("How do I activate a new card?")
    app.state.warmup_seconds = perf_counter() - start
    app.state.demo_customer_id = customer_id
    app.state.chat_service = ChatService(sessions, inference)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Tests can override the service and identity before entering the lifespan.
    if get_chat_service in app.dependency_overrides:
        yield
        return
    start = perf_counter()
    app.state.warmup_seconds = None
    try:
        _initialize(app)
    except Exception:
        _shutdown(app)
        logger.error("Chat initialization failed. Service unavailable.")
    app.state.startup_seconds = perf_counter() - start
    try:
        yield
    finally:
        _shutdown(app)


def create_app() -> FastAPI:
    logging.getLogger("uvicorn.access").addFilter(_redact_access)
    app = FastAPI(
        lifespan=lifespan,
        redirect_slashes=False,
        title="Banking Customer Support API",
        version=__version__,
        description="Local demo only. All callers share one server-configured customer. No user authentication.",
        openapi_tags=[
            {"name": "Health", "description": "Service liveness and readiness."}
        ],
    )

    app.state.engine = None
    app.state.chat_service = None
    app.state.demo_customer_id = None
    app.include_router(router)
    app.mount("/static", StaticFiles(directory=FRONTEND), name="static")

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(FRONTEND / "index.html")

    @app.exception_handler(HTTPException)
    async def http_error(_: Request, exc: HTTPException) -> JSONResponse:
        return _error(exc.status_code)

    @app.exception_handler(RequestValidationError)
    async def invalid(_: Request, exc: RequestValidationError) -> JSONResponse:
        return _error(422)

    @app.middleware("http")
    async def service_errors(request: Request, call_next):
        # Catch failures before the ASGI server can log exception details.
        try:
            return await call_next(request)
        except StaleDataError:
            return _error(409, ("stale_version", "Refresh the conversation."))
        except IntegrityError:
            return _error(409)
        except (OperationalError, PoolTimeout):
            return _error(503)
        except Exception as exc:
            # The service raises plain LookupError. KeyError and IndexError are bugs.
            if type(exc) is LookupError:
                return _error(404)
            logging.getLogger(__name__).error("Unexpected API request failure")
            return _error(500)

    @app.get("/health", tags=["Health"], summary="Check API liveness")
    async def health() -> HealthResponse:
        """Report whether the API responds without checking models or the database."""
        return HealthResponse(status="ok")

    @app.get("/ready", tags=["Health"], responses={503: {"model": ErrorResponse}})
    async def ready() -> HealthResponse:
        """Report whether startup verification and inference warm-up succeeded."""
        if app.state.chat_service is None:
            raise HTTPException(503)
        return HealthResponse(status="ok")

    return app


app = create_app()
