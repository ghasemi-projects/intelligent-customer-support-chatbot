from datetime import date
from decimal import Decimal

from customer_support.entities import DateMention, Money, extract_entities


def test_multiple_transactions():
    result = extract_entities(
        "Card payment £1,234.50 on 2026-03-19, card ending in 0042. "
        "Paid 20 EUR yesterday. Refund 5 US dollars on March 21, 2026. Transaction ID: AB-123."
    )
    assert result.amounts == (
        Money(Decimal("1234.50"), "GBP", "1,234.50"),
        Money(Decimal("20"), "EUR", "20"),
        Money(Decimal("5"), "USD", "5"),
    )
    assert result.currencies == ("GBP", "EUR", "USD")
    assert result.dates == (
        DateMention("2026-03-19", date(2026, 3, 19)),
        DateMention("yesterday", None),
        DateMention("March 21, 2026", date(2026, 3, 21)),
    )
    assert result.card_last_four == ("0042",)
    assert result.references == ("AB-123",)
    assert result.transaction_types == ("card_payment", "refund")


def test_ambiguous_values():
    assert extract_entities("Should I try again?") == extract_entities("")
    result = extract_entities("Transfer $1,200 on 03/04/2026 or 31 February 2026. 1234")
    assert result.amounts == (Money(None, "$", "1,200"),)
    assert [d.value for d in result.dates] == [None, None]
    assert not result.card_last_four and not result.references


def test_sensitive_values_are_omitted():
    text = (
        "Card ending 4111 1111 1111 1111; ref 4111111111111111; "
        "PIN 1234; CVV 321; password ref CODE-555; passcode £1234"
    )
    assert extract_entities(text) == extract_entities("")
