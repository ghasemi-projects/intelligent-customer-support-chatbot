"""Create initial chatbot schema

Revision ID: a8bbb127e341
Revises:
Create Date: 2026-12-30 18:54:49.571273

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import mssql

# revision identifiers, used by Alembic.
revision: str = "a8bbb127e341"
down_revision: str | Sequence[str] | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Upgrade schema."""
    op.create_table(
        "customers",
        sa.Column(
            "customer_id", sa.BIGINT(), sa.Identity(always=False), nullable=False
        ),
        sa.Column(
            "customer_ref",
            sa.VARCHAR(length=32, collation="Latin1_General_100_BIN2"),
            nullable=False,
        ),
        sa.Column("display_name", sa.NVARCHAR(length=100), nullable=True),
        sa.Column(
            "status",
            sa.VARCHAR(length=16, collation="Latin1_General_100_BIN2"),
            nullable=False,
        ),
        sa.Column(
            "created_at",
            mssql.DATETIME2(precision=3),
            server_default=sa.text("SYSUTCDATETIME()"),
            nullable=False,
        ),
        sa.Column(
            "row_version",
            mssql.ROWVERSION(),
            server_default=sa.FetchedValue(),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            mssql.DATETIME2(precision=3),
            server_default=sa.text("SYSUTCDATETIME()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "LEN(customer_ref) BETWEEN 3 AND 40 AND customer_ref NOT LIKE '%[^a-zA-Z0-9_-]%' AND customer_ref NOT LIKE '[-_]%' AND customer_ref NOT LIKE '%[-_]' AND customer_ref NOT LIKE '%[-_][-_]%' AND LEN(customer_ref) - LEN(REPLACE(TRANSLATE(customer_ref, '0123456789', '##########'), '#', '')) BETWEEN 1 AND 11 AND UPPER(customer_ref) NOT LIKE 'PIN[0-9_-]%' AND UPPER(customer_ref) NOT LIKE 'CVV%' AND UPPER(customer_ref) NOT LIKE 'CVC%' AND UPPER(customer_ref) NOT LIKE 'PASSWORD%' AND UPPER(customer_ref) NOT LIKE 'PASSCODE%' AND UPPER(customer_ref) NOT LIKE 'OTP%'",
            name=op.f("ck_customers_reference"),
        ),
        sa.CheckConstraint(
            "[status] IN ('active', 'restricted', 'closed')",
            name=op.f("ck_customers_status"),
        ),
        sa.PrimaryKeyConstraint("customer_id", name=op.f("pk_customers")),
        sa.UniqueConstraint("customer_ref", name=op.f("uq_customers_customer_ref")),
    )
    op.create_table(
        "bank_accounts",
        sa.Column("account_id", sa.BIGINT(), sa.Identity(always=False), nullable=False),
        sa.Column("customer_id", sa.BIGINT(), nullable=False),
        sa.Column(
            "account_ref",
            sa.VARCHAR(length=32, collation="Latin1_General_100_BIN2"),
            nullable=False,
        ),
        sa.Column(
            "account_type",
            sa.VARCHAR(length=16, collation="Latin1_General_100_BIN2"),
            nullable=False,
        ),
        sa.Column(
            "currency",
            sa.CHAR(length=3, collation="Latin1_General_100_BIN2"),
            nullable=False,
        ),
        sa.Column(
            "balance",
            sa.DECIMAL(precision=19, scale=4),
            server_default="0",
            nullable=False,
        ),
        sa.Column(
            "status",
            sa.VARCHAR(length=16, collation="Latin1_General_100_BIN2"),
            nullable=False,
        ),
        sa.Column(
            "created_at",
            mssql.DATETIME2(precision=3),
            server_default=sa.text("SYSUTCDATETIME()"),
            nullable=False,
        ),
        sa.Column(
            "row_version",
            mssql.ROWVERSION(),
            server_default=sa.FetchedValue(),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            mssql.DATETIME2(precision=3),
            server_default=sa.text("SYSUTCDATETIME()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "LEN(account_ref) BETWEEN 3 AND 40 AND account_ref NOT LIKE '%[^a-zA-Z0-9_-]%' AND account_ref NOT LIKE '[-_]%' AND account_ref NOT LIKE '%[-_]' AND account_ref NOT LIKE '%[-_][-_]%' AND LEN(account_ref) - LEN(REPLACE(TRANSLATE(account_ref, '0123456789', '##########'), '#', '')) BETWEEN 1 AND 11 AND UPPER(account_ref) NOT LIKE 'PIN[0-9_-]%' AND UPPER(account_ref) NOT LIKE 'CVV%' AND UPPER(account_ref) NOT LIKE 'CVC%' AND UPPER(account_ref) NOT LIKE 'PASSWORD%' AND UPPER(account_ref) NOT LIKE 'PASSCODE%' AND UPPER(account_ref) NOT LIKE 'OTP%'",
            name=op.f("ck_bank_accounts_reference"),
        ),
        sa.CheckConstraint(
            "[account_type] IN ('current', 'savings')",
            name=op.f("ck_bank_accounts_account_type"),
        ),
        sa.CheckConstraint(
            "[currency] IN ('USD', 'GBP', 'EUR', 'INR', 'JPY', 'CNY', 'CAD', 'AUD', 'CHF', 'NZD', 'SGD', 'HKD', 'AED', 'SAR', 'BRL', 'MXN', 'SEK', 'NOK', 'DKK', 'PLN', 'ZAR', 'KRW', 'TRY', 'THB', 'IDR', 'PKR', 'ILS', 'RUB', 'CZK', 'HUF', 'TWD', 'PHP', 'MYR')",
            name=op.f("ck_bank_accounts_currency"),
        ),
        sa.CheckConstraint(
            "[status] IN ('active', 'restricted', 'closed')",
            name=op.f("ck_bank_accounts_status"),
        ),
        sa.ForeignKeyConstraint(
            ["customer_id"],
            ["customers.customer_id"],
            name=op.f("fk_bank_accounts_customer_id_customers"),
        ),
        sa.PrimaryKeyConstraint("account_id", name=op.f("pk_bank_accounts")),
        sa.UniqueConstraint("account_ref", name=op.f("uq_bank_accounts_account_ref")),
        sa.UniqueConstraint(
            "customer_id",
            "account_id",
            name=op.f("uq_bank_accounts_customer_id_account_id"),
        ),
    )
    op.create_index(
        op.f("ix_bank_accounts_customer_id_status"),
        "bank_accounts",
        ["customer_id", "status"],
        unique=False,
    )
    op.create_table(
        "conversations",
        sa.Column("conversation_id", mssql.UNIQUEIDENTIFIER(), nullable=False),
        sa.Column("customer_id", sa.BIGINT(), nullable=True),
        sa.Column(
            "active_intent",
            sa.VARCHAR(length=64, collation="Latin1_General_100_BIN2"),
            nullable=True,
        ),
        sa.Column(
            "dialogue_state",
            sa.VARCHAR(length=32, collation="Latin1_General_100_BIN2"),
            server_default="idle",
            nullable=False,
        ),
        sa.Column("confirmation_id", mssql.UNIQUEIDENTIFIER(), nullable=True),
        sa.Column(
            "unsuccessful_attempts", sa.Integer(), server_default="0", nullable=False
        ),
        sa.Column(
            "started_at",
            mssql.DATETIME2(precision=3),
            server_default=sa.text("SYSUTCDATETIME()"),
            nullable=False,
        ),
        sa.Column(
            "last_activity_at",
            mssql.DATETIME2(precision=3),
            server_default=sa.text("SYSUTCDATETIME()"),
            nullable=False,
        ),
        sa.Column("ended_at", mssql.DATETIME2(precision=3), nullable=True),
        sa.Column(
            "row_version",
            mssql.ROWVERSION(),
            server_default=sa.FetchedValue(),
            nullable=False,
        ),
        sa.CheckConstraint(
            "(dialogue_state <> 'awaiting_confirmation' AND confirmation_id IS NULL) OR (dialogue_state = 'awaiting_confirmation' AND confirmation_id IS NOT NULL AND [active_intent] IN ('cancel_transfer', 'lost_or_stolen_card'))",
            name=op.f("ck_conversations_prompt"),
        ),
        sa.CheckConstraint(
            "(dialogue_state IN ('idle','completed','cancelled') AND active_intent IS NULL) OR (dialogue_state IN ('collecting_slots','awaiting_confirmation','ready') AND active_intent IS NOT NULL)",
            name=op.f("ck_conversations_state_intent"),
        ),
        sa.CheckConstraint(
            "[active_intent] IN ('activate_my_card', 'age_limit', 'apple_pay_or_google_pay', 'atm_support', 'automatic_top_up', 'balance_not_updated_after_bank_transfer', 'balance_not_updated_after_cheque_or_cash_deposit', 'beneficiary_not_allowed', 'cancel_transfer', 'card_about_to_expire', 'card_acceptance', 'card_arrival', 'card_delivery_estimate', 'card_linking', 'card_not_working', 'card_payment_fee_charged', 'card_payment_not_recognised', 'card_payment_wrong_exchange_rate', 'card_swallowed', 'cash_withdrawal_charge', 'cash_withdrawal_not_recognised', 'change_pin', 'compromised_card', 'contactless_not_working', 'country_support', 'declined_card_payment', 'declined_cash_withdrawal', 'declined_transfer', 'direct_debit_payment_not_recognised', 'disposable_card_limits', 'edit_personal_details', 'exchange_charge', 'exchange_rate', 'exchange_via_app', 'extra_charge_on_statement', 'failed_transfer', 'fiat_currency_support', 'get_disposable_virtual_card', 'get_physical_card', 'getting_spare_card', 'getting_virtual_card', 'lost_or_stolen_card', 'lost_or_stolen_phone', 'order_physical_card', 'passcode_forgotten', 'pending_card_payment', 'pending_cash_withdrawal', 'pending_top_up', 'pending_transfer', 'pin_blocked', 'receiving_money', 'Refund_not_showing_up', 'request_refund', 'reverted_card_payment?', 'supported_cards_and_currencies', 'terminate_account', 'top_up_by_bank_transfer_charge', 'top_up_by_card_charge', 'top_up_by_cash_or_cheque', 'top_up_failed', 'top_up_limits', 'top_up_reverted', 'topping_up_by_card', 'transaction_charged_twice', 'transfer_fee_charged', 'transfer_into_account', 'transfer_not_received_by_recipient', 'transfer_timing', 'unable_to_verify_identity', 'verify_my_identity', 'verify_source_of_funds', 'verify_top_up', 'virtual_card_not_working', 'visa_or_mastercard', 'why_verify_identity', 'wrong_amount_of_cash_received', 'wrong_exchange_rate_for_cash_withdrawal')",
            name=op.f("ck_conversations_active_intent"),
        ),
        sa.CheckConstraint(
            "[dialogue_state] IN ('idle', 'collecting_slots', 'awaiting_confirmation', 'ready', 'completed', 'cancelled')",
            name=op.f("ck_conversations_dialogue_state"),
        ),
        sa.CheckConstraint(
            "dialogue_state <> 'collecting_slots' OR [active_intent] IN ('cancel_transfer', 'card_arrival', 'failed_transfer', 'lost_or_stolen_card', 'pending_card_payment', 'pending_cash_withdrawal', 'pending_top_up', 'pending_transfer', 'Refund_not_showing_up', 'reverted_card_payment?', 'top_up_failed', 'top_up_reverted', 'transfer_not_received_by_recipient')",
            name=op.f("ck_conversations_collecting"),
        ),
        sa.CheckConstraint(
            "last_activity_at >= started_at AND (ended_at IS NULL OR ended_at >= started_at)",
            name=op.f("ck_conversations_timeline"),
        ),
        sa.CheckConstraint(
            "unsuccessful_attempts >= 0", name=op.f("ck_conversations_attempts")
        ),
        sa.ForeignKeyConstraint(
            ["customer_id"],
            ["customers.customer_id"],
            name=op.f("fk_conversations_customer_id_customers"),
        ),
        sa.PrimaryKeyConstraint("conversation_id", name=op.f("pk_conversations")),
        sa.UniqueConstraint(
            "customer_id",
            "conversation_id",
            name=op.f("uq_conversations_customer_id_conversation_id"),
        ),
    )
    op.create_index(
        "ix_customer_activity",
        "conversations",
        ["customer_id", sa.literal_column("last_activity_at DESC")],
        unique=False,
    )
    op.create_index(
        "ux_current_prompt",
        "conversations",
        ["confirmation_id"],
        unique=True,
        mssql_where=sa.text("confirmation_id IS NOT NULL"),
    )
    op.create_table(
        "cards",
        sa.Column("card_id", sa.BIGINT(), sa.Identity(always=False), nullable=False),
        sa.Column("account_id", sa.BIGINT(), nullable=False),
        sa.Column(
            "card_ref",
            sa.VARCHAR(length=32, collation="Latin1_General_100_BIN2"),
            nullable=False,
        ),
        sa.Column(
            "last_four",
            sa.CHAR(length=4, collation="Latin1_General_100_BIN2"),
            nullable=False,
        ),
        sa.Column(
            "card_type",
            sa.VARCHAR(length=16, collation="Latin1_General_100_BIN2"),
            nullable=False,
        ),
        sa.Column(
            "network",
            sa.VARCHAR(length=16, collation="Latin1_General_100_BIN2"),
            nullable=False,
        ),
        sa.Column(
            "status",
            sa.VARCHAR(length=16, collation="Latin1_General_100_BIN2"),
            nullable=False,
        ),
        sa.Column(
            "created_at",
            mssql.DATETIME2(precision=3),
            server_default=sa.text("SYSUTCDATETIME()"),
            nullable=False,
        ),
        sa.Column(
            "row_version",
            mssql.ROWVERSION(),
            server_default=sa.FetchedValue(),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            mssql.DATETIME2(precision=3),
            server_default=sa.text("SYSUTCDATETIME()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "LEN(card_ref) BETWEEN 3 AND 40 AND card_ref NOT LIKE '%[^a-zA-Z0-9_-]%' AND card_ref NOT LIKE '[-_]%' AND card_ref NOT LIKE '%[-_]' AND card_ref NOT LIKE '%[-_][-_]%' AND LEN(card_ref) - LEN(REPLACE(TRANSLATE(card_ref, '0123456789', '##########'), '#', '')) BETWEEN 1 AND 11 AND UPPER(card_ref) NOT LIKE 'PIN[0-9_-]%' AND UPPER(card_ref) NOT LIKE 'CVV%' AND UPPER(card_ref) NOT LIKE 'CVC%' AND UPPER(card_ref) NOT LIKE 'PASSWORD%' AND UPPER(card_ref) NOT LIKE 'PASSCODE%' AND UPPER(card_ref) NOT LIKE 'OTP%'",
            name=op.f("ck_cards_reference"),
        ),
        sa.CheckConstraint(
            "[card_type] IN ('physical', 'virtual', 'disposable')",
            name=op.f("ck_cards_card_type"),
        ),
        sa.CheckConstraint(
            "[network] IN ('visa', 'mastercard')", name=op.f("ck_cards_network")
        ),
        sa.CheckConstraint(
            "[status] IN ('pending', 'active', 'blocked', 'expired', 'cancelled')",
            name=op.f("ck_cards_status"),
        ),
        sa.CheckConstraint(
            "last_four LIKE '[0-9][0-9][0-9][0-9]'", name=op.f("ck_cards_digits")
        ),
        sa.ForeignKeyConstraint(
            ["account_id"],
            ["bank_accounts.account_id"],
            name=op.f("fk_cards_account_id_bank_accounts"),
        ),
        sa.PrimaryKeyConstraint("card_id", name=op.f("pk_cards")),
        sa.UniqueConstraint(
            "account_id", "card_id", name=op.f("uq_cards_account_id_card_id")
        ),
        sa.UniqueConstraint("card_ref", name=op.f("uq_cards_card_ref")),
    )
    op.create_index(
        op.f("ix_cards_account_id_last_four"),
        "cards",
        ["account_id", "last_four"],
        unique=False,
    )
    op.create_table(
        "conversation_slots",
        sa.Column("conversation_id", mssql.UNIQUEIDENTIFIER(), nullable=False),
        sa.Column(
            "slot_name",
            sa.VARCHAR(length=32, collation="Latin1_General_100_BIN2"),
            nullable=False,
        ),
        sa.Column(
            "slot_value",
            sa.VARCHAR(length=40, collation="Latin1_General_100_BIN2"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            mssql.DATETIME2(precision=3),
            server_default=sa.text("SYSUTCDATETIME()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "(slot_name = 'card_last_four' AND DATALENGTH(slot_value)=4 AND slot_value LIKE '[0-9][0-9][0-9][0-9]') OR (slot_name <> 'card_last_four' AND LEN(slot_value) BETWEEN 3 AND 40 AND slot_value NOT LIKE '%[^a-zA-Z0-9_-]%' AND slot_value NOT LIKE '[-_]%' AND slot_value NOT LIKE '%[-_]' AND slot_value NOT LIKE '%[-_][-_]%' AND LEN(slot_value) - LEN(REPLACE(TRANSLATE(slot_value, '0123456789', '##########'), '#', '')) BETWEEN 1 AND 11 AND UPPER(slot_value) NOT LIKE 'PIN[0-9_-]%' AND UPPER(slot_value) NOT LIKE 'CVV%' AND UPPER(slot_value) NOT LIKE 'CVC%' AND UPPER(slot_value) NOT LIKE 'PASSWORD%' AND UPPER(slot_value) NOT LIKE 'PASSCODE%' AND UPPER(slot_value) NOT LIKE 'OTP%')",
            name=op.f("ck_conversation_slots_value"),
        ),
        sa.CheckConstraint(
            "[slot_name] IN ('card_last_four', 'order_reference', 'transaction_reference')",
            name=op.f("ck_conversation_slots_slot_name"),
        ),
        sa.ForeignKeyConstraint(
            ["conversation_id"],
            ["conversations.conversation_id"],
            name=op.f("fk_conversation_slots_conversation_id_conversations"),
        ),
        sa.PrimaryKeyConstraint(
            "conversation_id", "slot_name", name=op.f("pk_conversation_slots")
        ),
    )
    op.create_table(
        "messages",
        sa.Column("message_id", sa.BIGINT(), sa.Identity(always=False), nullable=False),
        sa.Column("conversation_id", mssql.UNIQUEIDENTIFIER(), nullable=False),
        sa.Column("sequence_number", sa.Integer(), nullable=False),
        sa.Column(
            "role",
            sa.VARCHAR(length=12, collation="Latin1_General_100_BIN2"),
            nullable=False,
        ),
        sa.Column("sanitized_text", sa.NVARCHAR(), nullable=True),
        sa.Column(
            "content_status",
            sa.VARCHAR(length=16, collation="Latin1_General_100_BIN2"),
            server_default="omitted",
            nullable=False,
        ),
        sa.Column(
            "outcome",
            sa.VARCHAR(length=24, collation="Latin1_General_100_BIN2"),
            nullable=True,
        ),
        sa.Column(
            "reason",
            sa.VARCHAR(length=64, collation="Latin1_General_100_BIN2"),
            nullable=True,
        ),
        sa.Column(
            "created_at",
            mssql.DATETIME2(precision=3),
            server_default=sa.text("SYSUTCDATETIME()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "[outcome] IN ('missing_slots', 'confirmation', 'informational', 'ready', 'escalation', 'cancelled', 'clarification', 'fallback')",
            name=op.f("ck_messages_outcome"),
        ),
        sa.CheckConstraint(
            "[reason] IN ('card_loss', 'possible_exposure', 'unauthorized_activity', 'unclear_security_request', 'unrelated_card', 'invalid_input', 'new_topic', 'sensitive_input', 'stale_confirmation', 'no_pending_confirmation', 'confirmation_id_required', 'no_active_workflow', 'no_active_slot', 'ambiguous', 'invalid', 'missing', 'conflict', 'explicit_identifier_required', 'ambiguous_reply', 'ambiguous_intent', 'uncertain_or_out_of_scope', 'unknown_intent')",
            name=op.f("ck_messages_reason"),
        ),
        sa.CheckConstraint(
            "[role] IN ('user', 'assistant', 'system')", name=op.f("ck_messages_role")
        ),
        sa.CheckConstraint(
            "sanitized_text IS NULL AND content_status IN ('redacted','omitted')",
            name=op.f("ck_messages_privacy"),
        ),
        sa.CheckConstraint("sequence_number > 0", name=op.f("ck_messages_sequence")),
        sa.ForeignKeyConstraint(
            ["conversation_id"],
            ["conversations.conversation_id"],
            name=op.f("fk_messages_conversation_id_conversations"),
        ),
        sa.PrimaryKeyConstraint("message_id", name=op.f("pk_messages")),
        sa.UniqueConstraint(
            "conversation_id",
            "sequence_number",
            name=op.f("uq_messages_conversation_id_sequence_number"),
        ),
        sa.UniqueConstraint(
            "message_id", "role", name=op.f("uq_messages_message_id_role")
        ),
    )
    op.create_table(
        "card_deliveries",
        sa.Column(
            "delivery_id", sa.BIGINT(), sa.Identity(always=False), nullable=False
        ),
        sa.Column("card_id", sa.BIGINT(), nullable=False),
        sa.Column(
            "order_reference",
            sa.VARCHAR(length=40, collation="Latin1_General_100_BIN2"),
            nullable=False,
        ),
        sa.Column(
            "status",
            sa.VARCHAR(length=24, collation="Latin1_General_100_BIN2"),
            nullable=False,
        ),
        sa.Column(
            "ordered_at",
            mssql.DATETIME2(precision=3),
            server_default=sa.text("SYSUTCDATETIME()"),
            nullable=False,
        ),
        sa.Column("dispatched_at", mssql.DATETIME2(precision=3), nullable=True),
        sa.Column("estimated_delivery_date", sa.Date(), nullable=True),
        sa.Column("delivered_at", mssql.DATETIME2(precision=3), nullable=True),
        sa.Column(
            "row_version",
            mssql.ROWVERSION(),
            server_default=sa.FetchedValue(),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            mssql.DATETIME2(precision=3),
            server_default=sa.text("SYSUTCDATETIME()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "(dispatched_at IS NULL OR dispatched_at >= ordered_at) AND (delivered_at IS NULL OR (dispatched_at IS NOT NULL AND delivered_at >= dispatched_at)) AND (status <> 'delivered' OR delivered_at IS NOT NULL)",
            name=op.f("ck_card_deliveries_delivery_dates"),
        ),
        sa.CheckConstraint(
            "LEN(order_reference) BETWEEN 3 AND 40 AND order_reference NOT LIKE '%[^a-zA-Z0-9_-]%' AND order_reference NOT LIKE '[-_]%' AND order_reference NOT LIKE '%[-_]' AND order_reference NOT LIKE '%[-_][-_]%' AND LEN(order_reference) - LEN(REPLACE(TRANSLATE(order_reference, '0123456789', '##########'), '#', '')) BETWEEN 1 AND 11 AND UPPER(order_reference) NOT LIKE 'PIN[0-9_-]%' AND UPPER(order_reference) NOT LIKE 'CVV%' AND UPPER(order_reference) NOT LIKE 'CVC%' AND UPPER(order_reference) NOT LIKE 'PASSWORD%' AND UPPER(order_reference) NOT LIKE 'PASSCODE%' AND UPPER(order_reference) NOT LIKE 'OTP%'",
            name=op.f("ck_card_deliveries_reference"),
        ),
        sa.CheckConstraint(
            "[status] IN ('ordered', 'processing', 'dispatched', 'in_transit', 'delivered', 'delayed', 'returned', 'cancelled')",
            name=op.f("ck_card_deliveries_status"),
        ),
        sa.ForeignKeyConstraint(
            ["card_id"],
            ["cards.card_id"],
            name=op.f("fk_card_deliveries_card_id_cards"),
        ),
        sa.PrimaryKeyConstraint("delivery_id", name=op.f("pk_card_deliveries")),
        sa.UniqueConstraint(
            "order_reference", name=op.f("uq_card_deliveries_order_reference")
        ),
    )
    op.create_index(
        "ix_delivery_history",
        "card_deliveries",
        ["card_id", sa.literal_column("ordered_at DESC")],
        unique=False,
    )
    op.create_table(
        "feedback",
        sa.Column(
            "feedback_id", sa.BIGINT(), sa.Identity(always=False), nullable=False
        ),
        sa.Column("message_id", sa.BIGINT(), nullable=False),
        sa.Column(
            "message_role",
            sa.VARCHAR(length=12, collation="Latin1_General_100_BIN2"),
            server_default="assistant",
            nullable=False,
        ),
        sa.Column("rating", mssql.TINYINT(), nullable=False),
        sa.Column(
            "issue_category",
            sa.VARCHAR(length=32, collation="Latin1_General_100_BIN2"),
            nullable=True,
        ),
        sa.Column("sanitized_comment", sa.NVARCHAR(length=1000), nullable=True),
        sa.Column(
            "created_at",
            mssql.DATETIME2(precision=3),
            server_default=sa.text("SYSUTCDATETIME()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            mssql.DATETIME2(precision=3),
            server_default=sa.text("SYSUTCDATETIME()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "[issue_category] IN ('incorrect_intent', 'incorrect_response', 'unnecessary_fallback', 'slot_error', 'safety_concern', 'other')",
            name=op.f("ck_feedback_issue_category"),
        ),
        sa.CheckConstraint(
            "message_role='assistant'", name=op.f("ck_feedback_assistant_message")
        ),
        sa.CheckConstraint("rating BETWEEN 1 AND 5", name=op.f("ck_feedback_rating")),
        sa.CheckConstraint(
            "sanitized_comment IS NULL", name=op.f("ck_feedback_privacy")
        ),
        sa.ForeignKeyConstraint(
            ["message_id", "message_role"],
            ["messages.message_id", "messages.role"],
            name=op.f("fk_feedback_message_id_message_role_messages"),
        ),
        sa.PrimaryKeyConstraint("feedback_id", name=op.f("pk_feedback")),
        sa.UniqueConstraint("message_id", name=op.f("uq_feedback_message_id")),
    )
    op.create_index(
        op.f("ix_feedback_rating_created_at"),
        "feedback",
        ["rating", "created_at"],
        unique=False,
    )
    op.create_table(
        "predictions",
        sa.Column(
            "prediction_id", sa.BIGINT(), sa.Identity(always=False), nullable=False
        ),
        sa.Column("message_id", sa.BIGINT(), nullable=False),
        sa.Column(
            "message_role",
            sa.VARCHAR(length=12, collation="Latin1_General_100_BIN2"),
            server_default="user",
            nullable=False,
        ),
        sa.Column(
            "predicted_intent",
            sa.VARCHAR(length=64, collation="Latin1_General_100_BIN2"),
            nullable=False,
        ),
        sa.Column("calibrated_confidence", sa.FLOAT(precision=53), nullable=False),
        sa.Column("oos_similarity", sa.FLOAT(precision=53), nullable=False),
        sa.Column("router_accepted", mssql.BIT(), nullable=False),
        sa.Column(
            "rejection_reason",
            sa.VARCHAR(length=64, collation="Latin1_General_100_BIN2"),
            nullable=True,
        ),
        sa.Column(
            "final_intent",
            sa.VARCHAR(length=64, collation="Latin1_General_100_BIN2"),
            nullable=True,
        ),
        sa.Column(
            "safety_signal",
            sa.VARCHAR(length=40, collation="Latin1_General_100_BIN2"),
            nullable=True,
        ),
        sa.Column("deployment_sha256", sa.BINARY(length=32), nullable=False),
        sa.Column("calibration_sha256", sa.BINARY(length=32), nullable=False),
        sa.Column("oos_config_sha256", sa.BINARY(length=32), nullable=False),
        sa.Column("latency_ms", sa.DECIMAL(precision=12, scale=4), nullable=False),
        sa.Column(
            "created_at",
            mssql.DATETIME2(precision=3),
            server_default=sa.text("SYSUTCDATETIME()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "(router_accepted=1 AND rejection_reason IS NULL) OR (router_accepted=0 AND final_intent IS NULL AND rejection_reason IS NOT NULL AND rejection_reason='uncertain_or_out_of_scope')",
            name=op.f("ck_predictions_decision"),
        ),
        sa.CheckConstraint(
            "[final_intent] IN ('activate_my_card', 'age_limit', 'apple_pay_or_google_pay', 'atm_support', 'automatic_top_up', 'balance_not_updated_after_bank_transfer', 'balance_not_updated_after_cheque_or_cash_deposit', 'beneficiary_not_allowed', 'cancel_transfer', 'card_about_to_expire', 'card_acceptance', 'card_arrival', 'card_delivery_estimate', 'card_linking', 'card_not_working', 'card_payment_fee_charged', 'card_payment_not_recognised', 'card_payment_wrong_exchange_rate', 'card_swallowed', 'cash_withdrawal_charge', 'cash_withdrawal_not_recognised', 'change_pin', 'compromised_card', 'contactless_not_working', 'country_support', 'declined_card_payment', 'declined_cash_withdrawal', 'declined_transfer', 'direct_debit_payment_not_recognised', 'disposable_card_limits', 'edit_personal_details', 'exchange_charge', 'exchange_rate', 'exchange_via_app', 'extra_charge_on_statement', 'failed_transfer', 'fiat_currency_support', 'get_disposable_virtual_card', 'get_physical_card', 'getting_spare_card', 'getting_virtual_card', 'lost_or_stolen_card', 'lost_or_stolen_phone', 'order_physical_card', 'passcode_forgotten', 'pending_card_payment', 'pending_cash_withdrawal', 'pending_top_up', 'pending_transfer', 'pin_blocked', 'receiving_money', 'Refund_not_showing_up', 'request_refund', 'reverted_card_payment?', 'supported_cards_and_currencies', 'terminate_account', 'top_up_by_bank_transfer_charge', 'top_up_by_card_charge', 'top_up_by_cash_or_cheque', 'top_up_failed', 'top_up_limits', 'top_up_reverted', 'topping_up_by_card', 'transaction_charged_twice', 'transfer_fee_charged', 'transfer_into_account', 'transfer_not_received_by_recipient', 'transfer_timing', 'unable_to_verify_identity', 'verify_my_identity', 'verify_source_of_funds', 'verify_top_up', 'virtual_card_not_working', 'visa_or_mastercard', 'why_verify_identity', 'wrong_amount_of_cash_received', 'wrong_exchange_rate_for_cash_withdrawal')",
            name=op.f("ck_predictions_final_intent"),
        ),
        sa.CheckConstraint(
            "[predicted_intent] IN ('activate_my_card', 'age_limit', 'apple_pay_or_google_pay', 'atm_support', 'automatic_top_up', 'balance_not_updated_after_bank_transfer', 'balance_not_updated_after_cheque_or_cash_deposit', 'beneficiary_not_allowed', 'cancel_transfer', 'card_about_to_expire', 'card_acceptance', 'card_arrival', 'card_delivery_estimate', 'card_linking', 'card_not_working', 'card_payment_fee_charged', 'card_payment_not_recognised', 'card_payment_wrong_exchange_rate', 'card_swallowed', 'cash_withdrawal_charge', 'cash_withdrawal_not_recognised', 'change_pin', 'compromised_card', 'contactless_not_working', 'country_support', 'declined_card_payment', 'declined_cash_withdrawal', 'declined_transfer', 'direct_debit_payment_not_recognised', 'disposable_card_limits', 'edit_personal_details', 'exchange_charge', 'exchange_rate', 'exchange_via_app', 'extra_charge_on_statement', 'failed_transfer', 'fiat_currency_support', 'get_disposable_virtual_card', 'get_physical_card', 'getting_spare_card', 'getting_virtual_card', 'lost_or_stolen_card', 'lost_or_stolen_phone', 'order_physical_card', 'passcode_forgotten', 'pending_card_payment', 'pending_cash_withdrawal', 'pending_top_up', 'pending_transfer', 'pin_blocked', 'receiving_money', 'Refund_not_showing_up', 'request_refund', 'reverted_card_payment?', 'supported_cards_and_currencies', 'terminate_account', 'top_up_by_bank_transfer_charge', 'top_up_by_card_charge', 'top_up_by_cash_or_cheque', 'top_up_failed', 'top_up_limits', 'top_up_reverted', 'topping_up_by_card', 'transaction_charged_twice', 'transfer_fee_charged', 'transfer_into_account', 'transfer_not_received_by_recipient', 'transfer_timing', 'unable_to_verify_identity', 'verify_my_identity', 'verify_source_of_funds', 'verify_top_up', 'virtual_card_not_working', 'visa_or_mastercard', 'why_verify_identity', 'wrong_amount_of_cash_received', 'wrong_exchange_rate_for_cash_withdrawal')",
            name=op.f("ck_predictions_predicted_intent"),
        ),
        sa.CheckConstraint(
            "[safety_signal] IN ('card_loss', 'possible_exposure', 'unauthorized_activity', 'unclear_security_request', 'unrelated_card')",
            name=op.f("ck_predictions_safety_signal"),
        ),
        sa.CheckConstraint(
            "message_role='user'", name=op.f("ck_predictions_user_message")
        ),
        sa.CheckConstraint(
            "calibrated_confidence BETWEEN 0 AND 1 AND oos_similarity BETWEEN -1 AND 1 AND latency_ms >= 0",
            name=op.f("ck_predictions_scores"),
        ),
        sa.ForeignKeyConstraint(
            ["message_id", "message_role"],
            ["messages.message_id", "messages.role"],
            name=op.f("fk_predictions_message_id_message_role_messages"),
        ),
        sa.PrimaryKeyConstraint("prediction_id", name=op.f("pk_predictions")),
        sa.UniqueConstraint("message_id", name=op.f("uq_predictions_message_id")),
    )
    op.create_index(
        op.f("ix_predictions_predicted_intent_created_at"),
        "predictions",
        ["predicted_intent", "created_at"],
        unique=False,
    )
    op.create_index(
        op.f("ix_predictions_router_accepted_created_at"),
        "predictions",
        ["router_accepted", "created_at"],
        unique=False,
    )
    op.create_table(
        "transactions",
        sa.Column(
            "transaction_id", sa.BIGINT(), sa.Identity(always=False), nullable=False
        ),
        sa.Column("account_id", sa.BIGINT(), nullable=False),
        sa.Column("card_id", sa.BIGINT(), nullable=True),
        sa.Column(
            "transaction_reference",
            sa.VARCHAR(length=40, collation="Latin1_General_100_BIN2"),
            nullable=False,
        ),
        sa.Column(
            "transaction_type",
            sa.VARCHAR(length=24, collation="Latin1_General_100_BIN2"),
            nullable=False,
        ),
        sa.Column(
            "direction",
            sa.VARCHAR(length=8, collation="Latin1_General_100_BIN2"),
            nullable=False,
        ),
        sa.Column("amount", sa.DECIMAL(precision=19, scale=4), nullable=False),
        sa.Column(
            "currency",
            sa.CHAR(length=3, collation="Latin1_General_100_BIN2"),
            nullable=False,
        ),
        sa.Column(
            "status",
            sa.VARCHAR(length=16, collation="Latin1_General_100_BIN2"),
            nullable=False,
        ),
        sa.Column(
            "occurred_at",
            mssql.DATETIME2(precision=3),
            server_default=sa.text("SYSUTCDATETIME()"),
            nullable=False,
        ),
        sa.Column(
            "row_version",
            mssql.ROWVERSION(),
            server_default=sa.FetchedValue(),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            mssql.DATETIME2(precision=3),
            server_default=sa.text("SYSUTCDATETIME()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "LEN(transaction_reference) BETWEEN 3 AND 40 AND transaction_reference NOT LIKE '%[^a-zA-Z0-9_-]%' AND transaction_reference NOT LIKE '[-_]%' AND transaction_reference NOT LIKE '%[-_]' AND transaction_reference NOT LIKE '%[-_][-_]%' AND LEN(transaction_reference) - LEN(REPLACE(TRANSLATE(transaction_reference, '0123456789', '##########'), '#', '')) BETWEEN 1 AND 11 AND UPPER(transaction_reference) NOT LIKE 'PIN[0-9_-]%' AND UPPER(transaction_reference) NOT LIKE 'CVV%' AND UPPER(transaction_reference) NOT LIKE 'CVC%' AND UPPER(transaction_reference) NOT LIKE 'PASSWORD%' AND UPPER(transaction_reference) NOT LIKE 'PASSCODE%' AND UPPER(transaction_reference) NOT LIKE 'OTP%'",
            name=op.f("ck_transactions_reference"),
        ),
        sa.CheckConstraint(
            "[currency] IN ('USD', 'GBP', 'EUR', 'INR', 'JPY', 'CNY', 'CAD', 'AUD', 'CHF', 'NZD', 'SGD', 'HKD', 'AED', 'SAR', 'BRL', 'MXN', 'SEK', 'NOK', 'DKK', 'PLN', 'ZAR', 'KRW', 'TRY', 'THB', 'IDR', 'PKR', 'ILS', 'RUB', 'CZK', 'HUF', 'TWD', 'PHP', 'MYR')",
            name=op.f("ck_transactions_currency"),
        ),
        sa.CheckConstraint(
            "[direction] IN ('debit', 'credit')", name=op.f("ck_transactions_direction")
        ),
        sa.CheckConstraint(
            "[status] IN ('pending', 'completed', 'declined', 'failed', 'reverted', 'cancelled')",
            name=op.f("ck_transactions_status"),
        ),
        sa.CheckConstraint(
            "[transaction_type] IN ('bank_transfer', 'card_payment', 'cash_withdrawal', 'direct_debit', 'top_up', 'refund', 'deposit')",
            name=op.f("ck_transactions_transaction_type"),
        ),
        sa.CheckConstraint("amount > 0", name=op.f("ck_transactions_positive")),
        sa.ForeignKeyConstraint(
            ["account_id", "card_id"],
            ["cards.account_id", "cards.card_id"],
            name=op.f("fk_transactions_account_id_card_id_cards"),
        ),
        sa.ForeignKeyConstraint(
            ["account_id"],
            ["bank_accounts.account_id"],
            name=op.f("fk_transactions_account_id_bank_accounts"),
        ),
        sa.PrimaryKeyConstraint("transaction_id", name=op.f("pk_transactions")),
        sa.UniqueConstraint(
            "account_id",
            "transaction_id",
            name=op.f("uq_transactions_account_id_transaction_id"),
        ),
        sa.UniqueConstraint(
            "transaction_reference", name=op.f("uq_transactions_transaction_reference")
        ),
    )
    op.create_index(
        "ix_transaction_history",
        "transactions",
        ["account_id", sa.literal_column("occurred_at DESC")],
        unique=False,
    )
    op.create_index(
        op.f("ix_transactions_account_id_status_transaction_type"),
        "transactions",
        ["account_id", "status", "transaction_type"],
        unique=False,
    )
    op.create_table(
        "simulated_operations",
        sa.Column("operation_id", mssql.UNIQUEIDENTIFIER(), nullable=False),
        sa.Column("conversation_id", mssql.UNIQUEIDENTIFIER(), nullable=False),
        sa.Column("customer_id", sa.BIGINT(), nullable=False),
        sa.Column("account_id", sa.BIGINT(), nullable=False),
        sa.Column(
            "operation_type",
            sa.VARCHAR(length=24, collation="Latin1_General_100_BIN2"),
            nullable=False,
        ),
        sa.Column("card_id", sa.BIGINT(), nullable=True),
        sa.Column("transaction_id", sa.BIGINT(), nullable=True),
        sa.Column("confirmation_id", mssql.UNIQUEIDENTIFIER(), nullable=False),
        sa.Column(
            "status",
            sa.VARCHAR(length=24, collation="Latin1_General_100_BIN2"),
            server_default="pending_confirmation",
            nullable=False,
        ),
        sa.Column("target_row_version", sa.BINARY(length=8), nullable=False),
        sa.Column(
            "requested_at",
            mssql.DATETIME2(precision=3),
            server_default=sa.text("SYSUTCDATETIME()"),
            nullable=False,
        ),
        sa.Column("expires_at", mssql.DATETIME2(precision=3), nullable=False),
        sa.Column("confirmed_at", mssql.DATETIME2(precision=3), nullable=True),
        sa.Column("finished_at", mssql.DATETIME2(precision=3), nullable=True),
        sa.Column(
            "row_version",
            mssql.ROWVERSION(),
            server_default=sa.FetchedValue(),
            nullable=False,
        ),
        sa.CheckConstraint(
            "(operation_type='block_card' AND card_id IS NOT NULL AND transaction_id IS NULL) OR (operation_type='cancel_transfer' AND transaction_id IS NOT NULL AND card_id IS NULL)",
            name=op.f("ck_simulated_operations_target"),
        ),
        sa.CheckConstraint(
            "(status <> 'expired' OR finished_at >= expires_at) AND (status <> 'simulated' OR finished_at < expires_at)",
            name=op.f("ck_simulated_operations_deadline"),
        ),
        sa.CheckConstraint(
            "(status IN ('confirmed','simulated') AND confirmed_at IS NOT NULL) OR (status IN ('pending_confirmation','cancelled','expired') AND confirmed_at IS NULL) OR status='invalidated'",
            name=op.f("ck_simulated_operations_confirmation"),
        ),
        sa.CheckConstraint(
            "(status IN ('pending_confirmation','confirmed') AND finished_at IS NULL) OR (status IN ('simulated','cancelled','expired','invalidated') AND finished_at IS NOT NULL AND finished_at >= COALESCE(confirmed_at,requested_at))",
            name=op.f("ck_simulated_operations_completion"),
        ),
        sa.CheckConstraint(
            "[operation_type] IN ('block_card', 'cancel_transfer')",
            name=op.f("ck_simulated_operations_operation_type"),
        ),
        sa.CheckConstraint(
            "[status] IN ('pending_confirmation', 'confirmed', 'simulated', 'cancelled', 'expired', 'invalidated')",
            name=op.f("ck_simulated_operations_status"),
        ),
        sa.CheckConstraint(
            "expires_at > requested_at AND (confirmed_at IS NULL OR (confirmed_at >= requested_at AND confirmed_at < expires_at))",
            name=op.f("ck_simulated_operations_expiry"),
        ),
        sa.ForeignKeyConstraint(
            ["account_id", "card_id"],
            ["cards.account_id", "cards.card_id"],
            name=op.f("fk_simulated_operations_account_id_card_id_cards"),
        ),
        sa.ForeignKeyConstraint(
            ["account_id", "transaction_id"],
            ["transactions.account_id", "transactions.transaction_id"],
            name=op.f("fk_simulated_operations_account_id_transaction_id_transactions"),
        ),
        sa.ForeignKeyConstraint(
            ["customer_id", "account_id"],
            ["bank_accounts.customer_id", "bank_accounts.account_id"],
            name=op.f("fk_simulated_operations_customer_id_account_id_bank_accounts"),
        ),
        sa.ForeignKeyConstraint(
            ["customer_id", "conversation_id"],
            ["conversations.customer_id", "conversations.conversation_id"],
            name=op.f(
                "fk_simulated_operations_customer_id_conversation_id_conversations"
            ),
        ),
        sa.PrimaryKeyConstraint("operation_id", name=op.f("pk_simulated_operations")),
        sa.UniqueConstraint(
            "confirmation_id", name=op.f("uq_simulated_operations_confirmation_id")
        ),
    )
    op.create_index(
        "ix_expiring_simulation",
        "simulated_operations",
        ["expires_at"],
        unique=False,
        mssql_where=sa.text("status = 'pending_confirmation'"),
    )
    op.create_index(
        op.f("ix_simulated_operations_conversation_id_status"),
        "simulated_operations",
        ["conversation_id", "status"],
        unique=False,
    )
    op.create_index(
        "ux_active_simulation",
        "simulated_operations",
        ["conversation_id"],
        unique=True,
        mssql_where=sa.text("status IN ('pending_confirmation', 'confirmed')"),
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_index("ux_active_simulation", table_name="simulated_operations")
    op.drop_index(
        op.f("ix_simulated_operations_conversation_id_status"),
        table_name="simulated_operations",
    )
    op.drop_index("ix_expiring_simulation", table_name="simulated_operations")
    op.drop_table("simulated_operations")
    op.drop_index(
        op.f("ix_transactions_account_id_status_transaction_type"),
        table_name="transactions",
    )
    op.drop_index("ix_transaction_history", table_name="transactions")
    op.drop_table("transactions")
    op.drop_index(
        op.f("ix_predictions_router_accepted_created_at"), table_name="predictions"
    )
    op.drop_index(
        op.f("ix_predictions_predicted_intent_created_at"), table_name="predictions"
    )
    op.drop_table("predictions")
    op.drop_index(op.f("ix_feedback_rating_created_at"), table_name="feedback")
    op.drop_table("feedback")
    op.drop_index("ix_delivery_history", table_name="card_deliveries")
    op.drop_table("card_deliveries")
    op.drop_table("messages")
    op.drop_table("conversation_slots")
    op.drop_index(op.f("ix_cards_account_id_last_four"), table_name="cards")
    op.drop_table("cards")
    op.drop_index("ux_current_prompt", table_name="conversations")
    op.drop_index("ix_customer_activity", table_name="conversations")
    op.drop_table("conversations")
    op.drop_index(
        op.f("ix_bank_accounts_customer_id_status"), table_name="bank_accounts"
    )
    op.drop_table("bank_accounts")
    op.drop_table("customers")
