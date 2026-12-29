"""Conservative signals for dialogue review, never action selection."""

import re
from enum import StrEnum


class Signal(StrEnum):
    LOSS = "card_loss"
    EXPOSURE = "possible_exposure"
    UNAUTHORIZED = "unauthorized_activity"
    UNCLEAR = "unclear_security_request"
    UNRELATED = "unrelated_card"


CONSISTENT_INTENTS = {
    Signal.LOSS: {"lost_or_stolen_card"},
    Signal.EXPOSURE: {"compromised_card"},
    Signal.UNAUTHORIZED: {
        "card_payment_not_recognised",
        "cash_withdrawal_not_recognised",
        "direct_debit_payment_not_recognised",
    },
}


_OTHER = re.compile(
    r"\b(?:library|memory|sim|gift|playing|birthday|loyalty|graphics|membership|bus|student id) cards?\b"
)
_BANK = re.compile(
    r"\b(?:bank(?:ing)?|debit|credit|atm|account|payment|transfer|withdrawal|transaction|charge|purchase|deposit)s?\b"
)
_LOSS = re.compile(
    r"\b(?:lost|missing|stolen|stole|misplaced|can't find|cannot find)\b"
)
_EXPOSURE = re.compile(
    r"\b(?:leak(?:ed)?|exposed|compromised|cloned|skimmed|hacked|copied|shared|gave|sent|entered|typed|disclosed|revealed)\b"
)
_SECRET = re.compile(
    r"\b(?:pin|cvv|cvc|password|passcode|otp|credentials|login details|security code|verification code|one.time code|card (?:details|number|data|information))\b"
)
_PHISH = re.compile(
    r"\b(?:phishing|phished|scam(?:med)?|(?:fake|suspicious|fraudulent|malicious|dodgy) (?:\w+ ){0,2}(?:link|email|text|site|website|page|message|sms))\b"
)
_FRAUD = re.compile(
    r"\b(?:unauthori[sz]ed|unrecogni[sz]ed|fraud(?:ulent)?|not mine|without (?:my )?(?:permission|consent)|"
    r"(?:didn't|did not|don't|do not|never|can't|cannot) (?:recogni[sz]e|authori[sz]e|make|approve|initiate)|"
    r"someone (?:else )?(?:used|spent|withdrew|transferred))\b"
)
_NEGATED = re.compile(
    r"\b(?:not|never|isn't|wasn't|haven't|didn't|don't|no longer|hasn't|wouldn't)\b"
    r"(?: \w+){0,4} (?:lost|lose|stolen|missing|compromised|hacked|shared?|give|gave|click(?:ed)?|entered|phishing|fraud(?:ulent)?|unauthori[sz]ed|block|cancel)\b"
)


def security_signal(text: str, *, active: bool) -> Signal | None:
    """Use context only to flag possible risk, never to infer a target."""
    text = " ".join(text.casefold().replace("’", "'").split())
    bank = bool(_BANK.search(text))
    if _OTHER.search(text) and not bank:
        return Signal.UNRELATED
    card = bool(re.search(r"\bcards?\b", text))
    context = (
        bank or card or (active and bool(re.search(r"\b(?:it|that|this)\b", text)))
    )
    secret = bool(_SECRET.search(text))
    threat = _PHISH.search(text) or _LOSS.search(text) or _EXPOSURE.search(text)
    if _NEGATED.search(text) or (
        threat
        and re.search(r"\b(?:what if|hypothetically|if i|might have|not sure)\b", text)
    ):
        return Signal.UNCLEAR
    if context and _FRAUD.search(text):
        return Signal.UNAUTHORIZED
    if _PHISH.search(text) or (
        secret and (_EXPOSURE.search(text) or _LOSS.search(text))
    ):
        return Signal.EXPOSURE
    if context and re.search(
        r"\b(?:compromised|skimmed|cloned|hacked|leaked|exposed)\b", text
    ):
        return Signal.EXPOSURE
    if (
        card
        and _LOSS.search(text)
        and re.search(r"\b(?:payment|transaction|transfer|refund|phone)\b", text)
    ):
        return Signal.UNCLEAR
    if card and _LOSS.search(text):
        return Signal.LOSS
    if (
        active
        and not bank
        and re.search(r"\bit (?:was|is|got) (?:stolen|lost|compromised)\b", text)
    ):
        return Signal.UNCLEAR
    return None
