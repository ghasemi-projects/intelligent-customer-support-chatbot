import pytest


@pytest.fixture
def db_engine():
    """Exercise ORM queries without emulating SQL Server constraints or version updates."""
    from sqlalchemy import (
        Column,
        Integer,
        LargeBinary,
        MetaData,
        Numeric,
        String,
        Table,
        create_engine,
        text,
    )
    from sqlalchemy.pool import StaticPool

    from customer_support.database.models import Base

    # TestClient runs synchronous endpoints on a worker thread.
    engine = create_engine(
        "sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False}
    )
    with engine.connect() as connection:
        connection.connection.driver_connection.create_function(
            "SYSUTCDATETIME", 0, lambda: "2026-01-01 12:00:00"
        )
    schema = MetaData()
    for source in Base.metadata.tables.values():
        table = Table(source.name, schema)
        for column in source.columns:
            kind = Integer if isinstance(column.type, Integer) else String
            if isinstance(column.type, Numeric):
                kind = column.type
            default = getattr(column.server_default, "arg", None)
            if not isinstance(default, str):
                default = None
            if column.name == "row_version":
                kind, default = LargeBinary, text("X'0000000000000001'")
            table.append_column(
                Column(
                    column.name,
                    kind,
                    primary_key=column.primary_key,
                    server_default=default,
                )
            )
    schema.create_all(engine)
    try:
        yield engine
    finally:
        engine.dispose()


@pytest.fixture
def db_session(db_engine):
    from sqlalchemy.orm import Session

    with Session(db_engine) as session, session.begin():
        yield session
