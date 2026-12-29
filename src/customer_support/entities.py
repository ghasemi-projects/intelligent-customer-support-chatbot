"""Rule-based banking entities. No raw request or credential fields are stored."""

import re
from dataclasses import dataclass
from datetime import date
from decimal import Decimal


@dataclass(frozen=True, slots=True)
class Money:
    amount: Decimal | None
    currency: str | None
    number: str  # Retain ambiguous decimal separators for clarification.


@dataclass(frozen=True, slots=True)
class DateMention:
    expression: str
    value: date | None


@dataclass(frozen=True, slots=True)
class Entities:
    amounts: tuple[Money, ...]
    currencies: tuple[str, ...]
    dates: tuple[DateMention, ...]
    references: tuple[str, ...]
    card_last_four: tuple[str, ...]
    transaction_types: tuple[str, ...]
    order_references: tuple[str, ...] = ()
    transaction_references: tuple[str, ...] = ()


# Ambiguous symbols and names remain literal.
_NAMES = {
    "USD": ("us dollar", "us dollars", "us$"),
    "GBP": (
        "£",
        "pound",
        "pounds",
        "pound sterling",
        "pounds sterling",
        "sterling",
        "quid",
    ),
    "EUR": ("€", "euro", "euros"),
    "INR": ("₹", "indian rupees", "indian rupee"),
    "JPY": ("yen", "japanese yen"),
    "CNY": ("yuan", "renminbi"),
    "CAD": ("canadian dollar", "canadian dollars", "ca$"),
    "AUD": ("australian dollar", "australian dollars", "au$"),
    "CHF": ("swiss franc", "swiss francs"),
}
_CODES = "NZD SGD HKD AED SAR BRL MXN SEK NOK DKK PLN ZAR KRW TRY THB IDR PKR ILS RUB CZK HUF TWD PHP MYR".split()
_ALIASES = {s: code for code, names in _NAMES.items() for s in (*names, code.lower())}
_ALIASES.update({code.lower(): code for code in _CODES})
_ALIASES.update({s: s for s in ("$", "¥", "dollar", "dollars", "rupee", "rupees")})
_CUR = "|".join(
    r"(?-i:TRY)" if alias == "try" else re.escape(alias)
    for alias in sorted(_ALIASES, key=len, reverse=True)
)
_NUMBER = r"[+-]?[0-9]+(?:[.,][0-9]+)*"
_MONEY = re.compile(
    rf"(?<!\w)(?:(?P<before>{_CUR})\s*(?P<amount>{_NUMBER})|"
    rf"(?P<number>{_NUMBER})\s*(?P<after>{_CUR})|"
    rf"(?:amount(?: of)?|paid|spent|cost|charged|sent|withdrew|transferred)\s*:?\s*(?P<bare>{_NUMBER})(?!\s*(?:{_CUR})(?![a-z])))(?!\w|[.,]\d)",
    re.I,
)
_CURRENCY = re.compile(rf"(?<![a-z])(?:{_CUR})(?![a-z])", re.I)
_MONTHS = "january february march april may june july august september october november december".split()
_MONTH = "|".join([*_MONTHS, *(m[:3] for m in _MONTHS)])
_DATE = re.compile(
    rf"\b(?:\d{{4}}-\d{{2}}-\d{{2}}|\d{{1,2}}[./-]\d{{1,2}}[./-](?:\d{{4}}|\d{{2}})|"
    rf"\d{{1,2}}(?:st|nd|rd|th)? (?:{_MONTH})(?:,? \d{{4}})?|"
    rf"(?:{_MONTH}) \d{{1,2}}(?:st|nd|rd|th)?(?:,? \d{{4}})?|"
    r"day before yesterday|yesterday|today|tomorrow|tonight|"
    r"(?:last|this|next) (?:week|month|year|monday|tuesday|wednesday|thursday|friday|saturday|sunday)|"
    r"(?:\d+|one|two|three|a) (?:days?|weeks?|months?) ago)\b",
    re.I,
)
_REFERENCE = re.compile(
    r"\b(?:(?P<kind>transaction|transfer|payment|txn|order)\s*"
    r"(?:(?:id|number|ref(?:erence)?)\b|(?=#))|ref(?:erence)?\b)"
    r"(?:\s+(?:is|no\.?|number))?\s*[:#=]?\s*"
    r"(?P<id>[a-z0-9]+(?:[-_][a-z0-9]+)*)(?![\w-])",
    re.I,
)
_CARD = re.compile(
    r"\b(?:card\s+(?:ends? (?:in|with)|ending(?: in| with)?|last (?:four|4)(?: digits)?)|"
    r"card['’]s last (?:four|4)(?: digits)?|"
    r"last (?:four|4) digits (?:of|on) (?:my |the )?card)"
    r"(?: are| is)?\s*[:#]?\s*(\d{4})\b",
    re.I,
)
_TYPES = {
    "cash_withdrawal": r"(?:atm |cash )?withdrawals?|withdrew cash",
    "bank_transfer": r"(?:bank |wire )?transfers?|transferred",
    "card_payment": r"(?:(?:credit|debit) )?card (?:payments?|purchases?)|paid by card",
    "direct_debit": r"direct debits?",
    "top_up": r"top[ -]?ups?|topped up",
    "refund": r"refunds?|refunded",
    "deposit": r"(?:cash |cheque )?deposits?|deposited",
}
_TRANSACTION = re.compile(
    r"\b(?:" + "|".join(f"(?P<{k}>{v})" for k, v in _TYPES.items()) + r")\b", re.I
)
_CREDENTIAL = re.compile(
    r"\b(?:password|passphrase|passcode|pin|cvv2?|cvc2?|security code|verification code|otp|one[- ]time code)(?![a-z])",
    re.I,
)
_LONG = re.compile(r"\d(?:[\s._/-]*\d){11,}")


def has_sensitive_input(text: str) -> bool:
    """Block the entire slot update, even if a separate clause looks safe."""
    return bool(_CREDENTIAL.search(text) or _LONG.search(text))


def is_identifier_reply(text: str) -> bool:
    """Match only identifier fragments, leaving complete requests for the router."""
    return bool(
        _CARD.fullmatch(text)
        or _REFERENCE.fullmatch(text)
        or re.fullmatch(r"[a-zA-Z0-9_-]*[0-9][a-zA-Z0-9_-]*", text)
    )


def _date_value(expression: str) -> date | None:
    parts = re.findall(r"\d+|[a-z]+", expression.lower())
    parts = [p for p in parts if p not in {"st", "nd", "rd", "th"}]
    if len(parts) != 3:
        return None
    a, b, c = parts
    try:
        if len(a) == 4 and "-" in expression:
            return date(int(a), int(b), int(c))
        if len(c) != 4 or not c.isdigit():
            return None
        if a.isalpha() or b.isalpha():
            name, day = (a, b) if a.isalpha() else (b, a)
            month = [m[:3] for m in _MONTHS].index(name[:3]) + 1
            return date(int(c), month, int(day))
        if int(a) > 12 or int(b) > 12:
            return date(int(c), min(int(a), int(b)), max(int(a), int(b)))
    except ValueError:
        return None
    return None


def _money(match: re.Match[str]) -> Money:
    token = match["before"] or match["after"]
    number = match["amount"] or match["number"] or match["bare"]
    amount = None
    if re.fullmatch(r"[+-]?\d+(?:[.,]\d{1,2})?", number):
        amount = Decimal(number.replace(",", "."))
    elif re.fullmatch(r"[+-]?\d{1,3}(?:,\d{3})+\.\d{1,2}", number):
        amount = Decimal(number.replace(",", ""))
    elif re.fullmatch(r"[+-]?\d{1,3}(?:\.\d{3})+,\d{1,2}", number):
        amount = Decimal(number.replace(".", "").replace(",", "."))
    return Money(amount, _ALIASES[token.lower()] if token else None, number)


def extract_entities(text: str) -> Entities:
    """Extract explicit mentions in order. Never resolve dates against the system clock."""
    if not isinstance(text, str):
        raise TypeError("Expected text")
    # Discard credential-bearing clauses before matching any entity.
    text = " | ".join(
        s for s in re.split(r"[;\n]|(?<=[.!?])\s+", text) if not _CREDENTIAL.search(s)
    )
    text = _LONG.sub(" | ", text)
    references = [
        ((m["kind"] or "").lower(), m["id"])
        for m in _REFERENCE.finditer(text)
        if 3 <= len(m["id"]) <= 40 and any(c.isdigit() for c in m["id"])
    ]
    text = _REFERENCE.sub(" | ", text)
    cards = tuple(_CARD.findall(text))
    text = _CARD.sub(" | ", text)
    dates = tuple(DateMention(m[0], _date_value(m[0])) for m in _DATE.finditer(text))
    text = _DATE.sub(" | ", text)
    return Entities(
        tuple(map(_money, _MONEY.finditer(text))),
        tuple(_ALIASES[m[0].lower()] for m in _CURRENCY.finditer(text)),
        dates,
        tuple(value for kind, value in references if kind != "order"),
        cards,
        tuple(m.lastgroup for m in _TRANSACTION.finditer(text) if m.lastgroup),
        tuple(value for kind, value in references if kind == "order"),
        tuple(value for kind, value in references if kind and kind != "order"),
    )
