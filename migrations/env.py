"""Online migrations use the project engine. SQL previews need no server or secrets."""

from alembic import context
from sqlalchemy.dialects import mssql

from customer_support.database.connection import build_engine
from customer_support.database.models import Base


def compare_type(
    migration_context, inspected_column, metadata_column, inspected_type, metadata_type
) -> bool | None:
    """SQL Server reflects ROWVERSION as its TIMESTAMP synonym."""
    if migration_context.dialect.name == "mssql" and {
        type(inspected_type),
        type(metadata_type),
    } == {mssql.TIMESTAMP, mssql.ROWVERSION}:
        return False
    return None


def run_migrations(connection=None) -> None:
    options = (
        {"url": "mssql+pyodbc://", "literal_binds": True}
        if connection is None
        else {"connection": connection}
    )
    context.configure(
        target_metadata=Base.metadata, compare_type=compare_type, **options
    )
    with context.begin_transaction():
        # SQL Server requires these session options for filtered indexes.
        context.execute(
            "SET ANSI_NULLS, ANSI_PADDING, ANSI_WARNINGS, ARITHABORT, "
            "CONCAT_NULL_YIELDS_NULL, QUOTED_IDENTIFIER ON"
        )
        context.execute("SET NUMERIC_ROUNDABORT OFF")
        context.run_migrations()


if context.is_offline_mode():
    run_migrations()
else:
    engine = build_engine()
    try:
        with engine.connect() as connection:
            run_migrations(connection)
    finally:
        engine.dispose()
