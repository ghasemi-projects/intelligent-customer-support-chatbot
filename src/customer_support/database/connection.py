"""Set DB_SERVER and DB_NAME. Omit DB_USER and DB_PASSWORD for Windows auth."""

import os

from sqlalchemy import URL, Engine, create_engine
from sqlalchemy.orm import Session, sessionmaker


def database_url() -> URL:
    server = os.environ["DB_SERVER"].strip()
    database = os.environ["DB_NAME"].strip()
    driver = os.getenv("DB_DRIVER", "ODBC Driver 18 for SQL Server").strip()
    if any(
        not v or any(c in v for c in ";{}\r\n\x00") for v in (server, database, driver)
    ):
        raise ValueError("Invalid database connection settings")
    user, password = os.getenv("DB_USER"), os.getenv("DB_PASSWORD")
    if (user is not None or password is not None) and not (
        user and user.strip() and password
    ):
        raise ValueError("Supply both DB_USER and DB_PASSWORD or neither")
    trust = os.getenv("DB_TRUST_SERVER_CERTIFICATE", "no").strip().lower()
    if trust not in {"yes", "no"}:
        raise ValueError("DB_TRUST_SERVER_CERTIFICATE must be yes or no")
    # The pyodbc dialect adds Trusted_Connection=Yes when credentials are absent.
    return URL.create(
        "mssql+pyodbc",
        username=user,
        password=password,
        host=server,
        database=database,
        query={"driver": driver, "Encrypt": "yes", "TrustServerCertificate": trust},
    )


def build_engine() -> Engine:
    return create_engine(database_url(), pool_pre_ping=True, hide_parameters=True)


def session_factory(engine: Engine) -> sessionmaker[Session]:
    return sessionmaker(bind=engine)
