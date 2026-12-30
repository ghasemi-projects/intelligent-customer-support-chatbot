"""Seed an empty local BankingChatbot database or verify an exact existing seed."""

import json
import random
import string
import sys
from collections import Counter
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from hashlib import sha256
from pathlib import Path

from alembic.config import Config
from alembic.script import ScriptDirectory
from sqlalchemy import insert, select

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from customer_support.database.connection import build_engine
from customer_support.database.models import (
    BankAccount,
    Base,
    Card,
    CardDelivery,
    Customer,
    Transaction,
)

REVISION = "a8bbb127e341"
# DATETIME2 stores UTC without an offset. All times are relative to this snapshot.
AS_OF = datetime(2026, 12, 30, 12, tzinfo=UTC).replace(tzinfo=None)
TABLES = {
    Customer: ("customer_ref", 100),
    BankAccount: ("account_ref", 150),
    Card: ("card_ref", 200),
    CardDelivery: ("order_reference", 120),
    Transaction: ("transaction_reference", 5000),
}
PARENTS = {"customer_id": Customer, "account_id": BankAccount, "card_id": Card}
EXPECTED_SHA = "9ba932ddf9229bb24c36a882879bb2545d6da3673222fce75ae7b4f925cddcc0"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def generate():
    """Represent foreign keys by stable parent references until insertion."""
    rng = random.Random(42)
    rows = {model: [] for model in TABLES}
    for i in range(100):
        suffix = string.ascii_uppercase[i // 26] + string.ascii_uppercase[i % 26]
        rows[Customer].append(
            dict(
                customer_ref=f"CUS-{i + 1:03}",
                display_name=f"Demo {suffix}",
                status="restricted" if i >= 95 else "active",
                created_at=AS_OF - timedelta(days=800 + i),
            )
        )
    for i in range(150):
        owner = rows[Customer][i % 100]
        rows[BankAccount].append(
            dict(
                account_ref=f"ACC-{i + 1:03}",
                customer_id=owner["customer_ref"],
                account_type="current" if i < 100 else "savings",
                currency=rng.choice(["GBP", "EUR", "USD", "CAD"]) if i else "GBP",
                balance=Decimal(0),
                status=owner["status"],
                created_at=AS_OF - timedelta(days=600 + i),
            )
        )

    endings = rng.sample(range(1000, 9900), 200)
    endings[0:5] = [42, 75, 88, 96, 59]
    endings[102] = 88
    stages = {
        4: "in_transit",
        5: "delivered",
        **{
            i: stage
            for i, stage in enumerate(
                [
                    "ordered",
                    "processing",
                    "dispatched",
                    "in_transit",
                    "delayed",
                    "returned",
                    "cancelled",
                ]
                * 3,
                70,
            )
        },
    }
    age = {
        "ordered": 0,
        "processing": 1,
        "dispatched": 2,
        "in_transit": 4,
        "delayed": 12,
        "returned": 19,
        "cancelled": 3,
    }
    for i in range(1, 201):
        account = rows[BankAccount][(i - 1) % 100]
        physical = i <= 120
        stage = stages.get(i, "delivered")
        status = "active"
        if stage in ("returned", "cancelled"):
            status = "cancelled"
        elif stage != "delivered":
            status = "pending"
        elif account["status"] == "restricted" or i in (2, 25, 48, 131, 152):
            status = "blocked"
        elif i in (128, 148, 177):
            status = "cancelled"
        created = AS_OF - timedelta(days=age.get(stage, 200 + i), hours=3)
        card = dict(
            account_id=account["account_ref"],
            card_ref=f"CARD-{i:03}",
            last_four=f"{endings[i - 1]:04}",
            network=rng.choice(["visa", "mastercard"]),
            card_type="physical" if physical else "virtual",
            status=status,
            created_at=created,
        )
        rows[Card].append(card)
        if physical:
            sent = stage not in ("ordered", "processing", "cancelled")
            rows[CardDelivery].append(
                dict(
                    card_id=card["card_ref"],
                    order_reference=f"ORD-{i:03}",
                    status=stage,
                    ordered_at=created,
                    dispatched_at=created + timedelta(days=2) if sent else None,
                    estimated_delivery_date=(created + timedelta(days=7)).date()
                    if stage != "cancelled"
                    else None,
                    delivered_at=created + timedelta(days=rng.randint(3, 7))
                    if stage == "delivered"
                    else None,
                )
            )

    def record(account, kind, direction, amount, status, when, card=None):
        rows[Transaction].append(
            dict(
                transaction_reference=f"TX-{len(rows[Transaction]) + 1:05}",
                account_id=account["account_ref"],
                card_id=card["card_ref"] if card else None,
                transaction_type=kind,
                direction=direction,
                amount=amount,
                currency=account["currency"],
                status=status,
                occurred_at=when,
            )
        )
        if status == "completed":
            account["balance"] += amount if direction == "credit" else -amount

    for i, (owner, direction, status) in enumerate(
        [
            (0, "debit", "pending"),
            (0, "debit", "completed"),
            (0, "credit", "pending"),
            (4, "debit", "pending"),
        ],
        1,
    ):
        record(
            rows[BankAccount][owner],
            "bank_transfer",
            direction,
            Decimal(50 * i),
            status,
            AS_OF - timedelta(hours=i),
        )
    for account in rows[BankAccount]:
        record(
            account,
            "deposit",
            "credit",
            Decimal(rng.randint(2000, 6000)),
            "completed",
            AS_OF - timedelta(days=100),
        )
    active = [a for a in rows[BankAccount] if a["status"] == "active"]
    usable = [c for c in rows[Card] if c["status"] == "active"]
    physical_cards = [c for c in usable if c["card_type"] == "physical"]
    for _ in range(5000 - len(rows[Transaction])):
        kind = rng.choices(
            [
                "bank_transfer",
                "card_payment",
                "cash_withdrawal",
                "direct_debit",
                "top_up",
                "refund",
                "deposit",
            ],
            [24, 36, 7, 10, 10, 5, 8],
        )[0]
        card = None
        if kind in ("card_payment", "cash_withdrawal", "refund"):
            card = rng.choice(physical_cards if kind == "cash_withdrawal" else usable)
            account = rows[BankAccount][int(card["account_id"][-3:]) - 1]
        elif kind in ("direct_debit", "top_up"):
            account = rng.choice(active[:95])
        else:
            account = rng.choice(active)
        credit = kind in ("top_up", "deposit", "refund") or (
            kind == "bank_transfer" and rng.random() < 0.45
        )
        amount = (
            Decimal(rng.randint(1, 25) * 10)
            if kind == "cash_withdrawal"
            else Decimal(rng.randint(150, 15000)) / 100
        )
        status = rng.choices(
            ["completed", "pending", "declined", "failed", "reverted", "cancelled"],
            [80, 8, 4, 3, 3, 2],
        )[0]
        if (status == "cancelled" and (kind != "bank_transfer" or credit)) or (
            credit and status == "declined"
        ):
            status = "completed"
        when = AS_OF - timedelta(
            minutes=rng.randint(1, 1440 if status == "pending" else 129600)
        )
        record(
            account, kind, "credit" if credit else "debit", amount, status, when, card
        )
    return rows


def fingerprint(rows):
    # Exclude surrogate IDs and server-maintained fields. Keep event dates and ownership.
    data = {}
    for model, (ref, count) in TABLES.items():
        records = rows[model]
        require(
            len(records) == count and len({r[ref] for r in records}) == count,
            model.__tablename__,
        )
        data[model.__tablename__] = sorted(records, key=lambda r: r[ref])

    def encode(v):
        return format(v, ".4f") if isinstance(v, Decimal) else v.isoformat()

    return sha256(
        json.dumps(data, sort_keys=True, default=encode, separators=(",", ":")).encode()
    ).hexdigest()


def validate(rows):
    accounts = {a["account_ref"]: a for a in rows[BankAccount]}
    cards = {c["card_ref"]: c for c in rows[Card]}
    owners = {r["customer_ref"] for r in rows[Customer]}
    require(all(a["customer_id"] in owners for a in accounts.values()), "Unknown owner")
    balances = Counter()
    for t in sorted(rows[Transaction], key=lambda t: t["occurred_at"]):
        ref = t["account_id"]
        require(
            t["currency"] == accounts[ref]["currency"] and t["amount"] > 0,
            "Invalid amount or currency",
        )
        if t["card_id"]:
            require(cards[t["card_id"]]["account_id"] == ref, "Card ownership")
        if t["status"] == "completed":
            balances[ref] += t["amount"] if t["direction"] == "credit" else -t["amount"]
            require(balances[ref] >= 0, "Overdrawn account")
    require(
        all(balances[k] == a["balance"] for k, a in accounts.items()),
        "Balance mismatch",
    )
    for d in rows[CardDelivery]:
        require(cards[d["card_id"]]["card_type"] == "physical", "Nonphysical delivery")
        times = [
            t
            for t in (d["ordered_at"], d["dispatched_at"], d["delivered_at"], AS_OF)
            if t
        ]
        require(
            times == sorted(times)
            and (d["status"] == "delivered") == bool(d["delivered_at"]),
            "Delivery timeline",
        )
    endings = Counter(
        (accounts[c["account_id"]]["customer_id"], c["last_four"])
        for c in cards.values()
    )
    require(
        endings["CUS-003", "0088"] == 2
        and endings["CUS-001", "0042"] == endings["CUS-002", "0075"] == 1,
        "Card fixtures",
    )
    require(
        cards["CARD-001"]["status"] == "active"
        and cards["CARD-002"]["status"] == "blocked",
        "Block fixtures",
    )
    require(
        any(
            d["order_reference"] == "ORD-004" and d["status"] == "in_transit"
            for d in rows[CardDelivery]
        ),
        "Tracking fixture",
    )
    transfers = {t["transaction_reference"]: t for t in rows[Transaction]}
    for i, (owner, eligible) in enumerate(
        [("CUS-001", True), ("CUS-001", False), ("CUS-001", False), ("CUS-005", True)],
        1,
    ):
        t = transfers[f"TX-{i:05}"]
        require(
            accounts[t["account_id"]]["customer_id"] == owner
            and t["transaction_type"] == "bank_transfer"
            and (t["status"] == "pending" and t["direction"] == "debit") == eligible,
            "Cancellation fixture",
        )
    return fingerprint(rows)


def verify_target(conn):
    sql = conn.exec_driver_sql
    target = sql(
        "SELECT DB_NAME(),CONVERT(nvarchar(128),SERVERPROPERTY('InstanceName')),compatibility_level,SCHEMA_NAME() FROM sys.databases WHERE name=DB_NAME()"
    ).one()
    require(
        tuple(target) == ("BankingChatbot", "SQLEXPRESS", 160, "dbo"),
        "Unexpected database target",
    )
    require(
        sql("SELECT version_num FROM dbo.alembic_version WITH (TABLOCKX,HOLDLOCK)")
        .scalars()
        .all()
        == [REVISION],
        "Database revision mismatch",
    )
    tables = set(
        sql(
            "SELECT SCHEMA_NAME(schema_id)+'.'+name FROM sys.tables WHERE is_ms_shipped=0"
        ).scalars()
    )
    require(
        tables
        == {"dbo." + name for name in Base.metadata.tables} | {"dbo.alembic_version"},
        "Unexpected schema",
    )
    require(
        not sql(
            "SELECT 1 FROM sys.foreign_keys WHERE is_disabled=1 OR is_not_trusted=1 UNION ALL SELECT 1 FROM sys.check_constraints WHERE is_disabled=1 OR is_not_trusted=1"
        ).first(),
        "Inactive constraints",
    )


def inventory(conn):
    return {
        name: conn.exec_driver_sql(
            f"SELECT COUNT_BIG(*) FROM dbo.[{name}] WITH (TABLOCKX,HOLDLOCK)"
        ).scalar_one()
        for name in sorted(Base.metadata.tables)
    }


def seed(conn, rows):
    conn.exec_driver_sql("SET LOCK_TIMEOUT 10000")
    conn.exec_driver_sql(
        "SET ANSI_NULLS, ANSI_PADDING, ANSI_WARNINGS, ARITHABORT, CONCAT_NULL_YIELDS_NULL, QUOTED_IDENTIFIER ON"
    )
    conn.exec_driver_sql("SET NUMERIC_ROUNDABORT OFF")
    verify_target(conn)
    counts = inventory(conn)
    expected = dict.fromkeys(counts, 0)
    expected.update({m.__tablename__: n for m, (_, n) in TABLES.items()})
    empty = not any(counts.values())
    require(
        empty or counts == expected, "Partial or unexpected data. No changes allowed."
    )
    keys = {}
    stored = {}
    for model, (ref, _) in TABLES.items():
        table = model.__table__
        fields = list(rows[model][0])
        links = {field: keys[PARENTS[field]] for field in fields if field in PARENTS}
        if empty:
            payload = [
                {
                    k: links[k][v] if k in links and v is not None else v
                    for k, v in row.items()
                }
                for row in rows[model]
            ]
            conn.execute(insert(table), payload)
        pk = next(iter(table.primary_key))
        records = (
            conn.execute(select(pk, *(table.c[k] for k in fields))).mappings().all()
        )
        keys[model] = {r[ref]: r[pk.name] for r in records}
        reverse = {
            k: {value: key for key, value in lookup.items()}
            for k, lookup in links.items()
        }
        stored[model] = [
            {
                k: reverse[k][r[k]] if k in reverse and r[k] is not None else r[k]
                for k in fields
            }
            for r in records
        ]
    require(inventory(conn) == expected, "Unexpected final counts")
    require(validate(stored) == EXPECTED_SHA, "Business data fingerprint mismatch")
    return empty, stored


def main():
    config = Config(str(Path(__file__).resolve().parents[1] / "alembic.ini"))
    require(
        ScriptDirectory.from_config(config).get_heads() == [REVISION],
        "Unsupported migration head",
    )
    rows = generate()
    require(validate(rows) == EXPECTED_SHA, "Generator fingerprint mismatch")
    engine = build_engine()
    try:
        require(
            engine.url.host.casefold() == r"localhost\sqlexpress"
            and engine.url.database == "BankingChatbot",
            "Local development only",
        )
        with engine.begin() as conn:
            inserted, stored = seed(conn, rows)
    finally:
        engine.dispose()
    print("Inserted" if inserted else "Verified, no changes", EXPECTED_SHA)
    for model, records in stored.items():
        print(
            model.__tablename__,
            len(records),
            dict(Counter(r["status"] for r in records)),
        )
    print("All six dialogue and simulation tables empty.")


if __name__ == "__main__":
    main()
