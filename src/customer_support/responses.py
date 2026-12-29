"""Render dialogue outcomes without executing actions or echoing request text."""

import re

from customer_support.actions import ACTIONS, ActionCategory
from customer_support.dialogue import DialogueResult, DialogueState, Outcome
from customer_support.entities import has_sensitive_input

INFORMATION = {
    "activate_my_card": "Check the activation instructions supplied with your card or open the card in your bank's official app.",
    "age_limit": "Check the eligibility terms for the account you want. Age requirements can vary by account and country.",
    "apple_pay_or_google_pay": "Check whether your card issuer supports your device's wallet before trying to add the card.",
    "atm_support": "Compare the network logo on your card with the networks listed on the ATM.",
    "automatic_top_up": "Look for automatic top-ups in your funding settings. Check the trigger balance and amount before enabling one.",
    "balance_not_updated_after_bank_transfer": "Check the sending bank's transfer receipt against the receiving account details. If the balance still looks wrong, contact support with the reference.",
    "balance_not_updated_after_cheque_or_cash_deposit": "Keep the deposit receipt and check your account activity. Ask the bank to trace the deposit if it is missing.",
    "beneficiary_not_allowed": "Check the recipient details and any eligibility message shown by your bank. Support can review the restriction.",
    "card_about_to_expire": "Check your bank's renewal instructions and make sure your delivery address is current.",
    "card_acceptance": "Ask the merchant whether it accepts your card network and card type for this purchase.",
    "card_delivery_estimate": "Check the order confirmation or tracking page for the latest delivery estimate.",
    "card_linking": "Look for a card-linking option in your bank's official app. Use a secure channel if you need help linking it.",
    "card_not_working": "Check the card's status and payment settings. If it looks damaged, ask your issuer about replacement.",
    "card_payment_fee_charged": "Compare the fee on the purchase with your card's fee schedule and the merchant receipt.",
    "card_payment_wrong_exchange_rate": "Check the original purchase currency and the conversion shown on the settled payment. Ask your issuer to review any discrepancy.",
    "cash_withdrawal_charge": "Compare your withdrawal receipt with your bank's ATM fees. The ATM operator may also list a separate charge.",
    "change_pin": "Use your issuer's secure PIN-change instructions. Keep your PIN private.",
    "contactless_not_working": "Check whether contactless payments are enabled and whether the terminal accepts them.",
    "country_support": "Check your bank's list of eligible countries for your country of residence and account type.",
    "declined_card_payment": "Review the decline notice, available balance and card controls before retrying the purchase.",
    "declined_cash_withdrawal": "Check the ATM notice, available balance and withdrawal limits. If you were debited without receiving cash, contact your bank.",
    "declined_transfer": "Check the transfer's decline notice and recipient details. Ask support to review the reason before resending.",
    "disposable_card_limits": "Check the disposable card's spending and usage limits in the issuer's terms.",
    "edit_personal_details": "Use the secure profile settings in your bank's app or contact verified support for changes you cannot make there.",
    "exchange_charge": "Review the exchange quote for any conversion fee before confirming.",
    "exchange_rate": "Check a live quote for the two currencies and amount you want to exchange.",
    "exchange_via_app": "If exchange is available in your app, select both currencies and review the quoted amount and fees before confirming.",
    "extra_charge_on_statement": "Check whether the extra entry is pending or settled. Contact your bank promptly if you do not recognize it.",
    "fiat_currency_support": "Check which currencies your account can hold. The list may differ from the currencies available for payments.",
    "get_disposable_virtual_card": "Check whether your account offers single-use virtual cards in the card settings.",
    "get_physical_card": "Check your account plan for physical card availability and any issue or delivery fees.",
    "getting_spare_card": "Ask your issuer whether you can keep a spare card active alongside your current one.",
    "getting_virtual_card": "Look for a virtual card option in your bank's app and check its terms before creating one.",
    "order_physical_card": "Use your bank's secure card ordering process. Review the delivery address and charges before placing the order.",
    "receiving_money": "Check which incoming payment methods your account supports and use the receiving details for that method.",
    "request_refund": "Contact the merchant with your purchase receipt to request a refund. Your issuer can explain dispute options if needed.",
    "supported_cards_and_currencies": "Check the accepted funding card types and currencies for your chosen payment method.",
    "terminate_account": "Ask your bank about its secure account closure process and how to handle any balance or pending payments.",
    "top_up_by_bank_transfer_charge": "Check the incoming transfer fee schedule and any charges quoted by the sending bank.",
    "top_up_by_card_charge": "Review the fee displayed for your funding card before confirming a top-up.",
    "top_up_by_cash_or_cheque": "Check whether your account accepts cash or cheque deposits and which deposit locations are supported.",
    "top_up_limits": "Check the funding limits for your account and top-up method, including any remaining allowance.",
    "topping_up_by_card": "If card funding is available, choose the funding card in your bank's app and review the amount before confirming.",
    "transaction_charged_twice": "Compare the two entries with your receipt. If both have settled for one purchase, contact the merchant or your issuer.",
    "transfer_fee_charged": "Compare the transfer receipt with the fee schedule for the destination and currency.",
    "transfer_into_account": "Use the receiving details provided by your bank for the transfer currency and payment network.",
    "transfer_timing": "Check the arrival estimate on the transfer receipt. Processing times can vary by payment network and destination.",
    "verify_my_identity": "Check your bank's secure verification instructions for accepted documents and submission steps.",
    "verify_source_of_funds": "Check the bank's request for the evidence it accepts for your source of funds. Submit documents through a verified secure channel.",
    "verify_top_up": "Follow the verification instructions for the top-up in your bank's official app. Keep verification codes private.",
    "virtual_card_not_working": "Check the virtual card's status, expiry and online payment settings. Review any decline message.",
    "visa_or_mastercard": "Check the network logo on your card. Ask the issuer whether you can choose a network when ordering.",
    "why_verify_identity": "Identity checks help banks prevent impersonation and fraud. Your bank can explain why a particular check is needed.",
    "wrong_amount_of_cash_received": "Record the ATM location, time and amount received. Keep the receipt and report the discrepancy to your bank.",
    "wrong_exchange_rate_for_cash_withdrawal": "Compare the ATM receipt currency and conversion with the settled withdrawal. Ask your bank to review any difference.",
}

_QUESTIONS = {
    "transaction_reference": "What is the transaction reference on your receipt?",
    "order_reference": "What is the order reference in your card delivery confirmation?",
    "card_last_four": "Which card should I use? Please provide only the last four digits.",
}
_CLARIFY = {
    "new_topic": "What banking question would you like to start with?",
    "ambiguous_intent": "What do you need help with, for example a card, payment or transfer?",
    "no_pending_confirmation": "There is nothing to confirm. What would you like to do?",
    "unclear_security_request": "Is there a current security concern, or are you asking a general question? Please leave out private details.",
    "ambiguous": "I found more than one possible target. Please specify just one.",
    "conflict": "The details differ from the earlier ones. Which single identifier should I use?",
    "sensitive_input": "Please leave out private credentials and full card numbers. Use your bank's secure channel for sensitive details.",
    "invalid_input": "Please send a short, non-empty message.",
    "stale_confirmation": "That confirmation is no longer valid. Which request do you want to continue?",
    "confirmation_id_required": "Please reply directly to the current confirmation prompt.",
    "explicit_identifier_required": "Please label the identifier you want to correct.",
    "no_active_slot": "What would you like help with? Please describe the request before sharing an identifier.",
    "no_active_workflow": "There is no active request to cancel.",
}
_SECURITY = "Contact your bank immediately through a verified channel to report the security concern. I haven't filed a report or changed your account."
_FALLBACK = "I'm unsure how to handle that. Could you rephrase your banking request?"


def _confirmation(result: DialogueResult) -> str:
    action = result.action
    if (
        result.state is not DialogueState.AWAITING_CONFIRMATION
        or not result.confirmation_id
        or result.missing_slots
        or not action
        or not action.requires_confirmation
        or ACTIONS.get(result.intent) != action
    ):
        return "I need a valid action and target before asking for confirmation."
    (slot,) = action.required_slots
    value = result.collected_slots.get(slot)
    if not isinstance(value, str) or has_sensitive_input(value):
        return _QUESTIONS[slot]
    if action.name == "block_card" and re.fullmatch(r"[0-9]{4}", value):
        return f"Simulate blocking the card ending in {value}? Reply yes or no."
    if (
        action.name == "cancel_transfer"
        and re.fullmatch(r"[A-Za-z0-9]+(?:[-_][A-Za-z0-9]+)*", value)
        and 3 <= len(value) <= 40
        and 0 < sum(c.isdigit() for c in value) < 12
    ):
        return f"Simulate cancelling the transfer with reference ending in {value[-3:] if len(value) > 4 else value[-2:]}? Reply yes or no."
    return _QUESTIONS[slot]


def _recovery(result: DialogueResult) -> str:
    if result.outcome is Outcome.FALLBACK:
        if result.reason == "unrelated_card":
            return "I can help with bank cards. Do you have a banking question?"
        if result.unsuccessful_attempts > 1:
            return "Could you describe the banking task in one sentence, without private details?"
        return _FALLBACK
    reason = result.reason
    if (
        reason in {"ambiguous_reply", "confirmation_id_required"}
        and result.confirmation_id
    ):
        return _confirmation(result)
    if result.missing_slots and reason in {
        "invalid",
        "ambiguous_reply",
        "ambiguous",
        "conflict",
        "no_pending_confirmation",
    }:
        question = _QUESTIONS.get(result.missing_slots[0], _FALLBACK)
        if reason == "ambiguous":
            return "Please choose just one. " + question
        if reason == "conflict":
            return "The identifiers differ. " + question
        return question
    if reason == "ambiguous_intent" and result.unsuccessful_attempts > 1:
        return "What happened, and what would you like to do next?"
    return _CLARIFY.get(reason, "Could you clarify what you want to do?")


def render_response(result: DialogueResult) -> str:
    """Return one message using the structured outcome and approved labels."""
    match result.outcome:
        case Outcome.INFORMATIONAL:
            return INFORMATION.get(result.intent, _FALLBACK)
        case Outcome.MISSING_SLOTS:
            return next(
                (_QUESTIONS[s] for s in result.missing_slots if s in _QUESTIONS),
                _FALLBACK,
            )
        case Outcome.CLARIFICATION | Outcome.FALLBACK:
            message = _recovery(result)
            if result.suggest_support:
                message += " You can also contact a human support agent through your bank's official channels."
            return message
        case Outcome.CONFIRMATION:
            return _confirmation(result)
        case Outcome.READY:
            if (
                result.state is not DialogueState.READY
                or result.missing_slots
                or not result.action
            ):
                return _FALLBACK
            if result.action.category is ActionCategory.DATABASE_LOOKUP:
                return "The lookup is ready. I haven't retrieved any records."
            if result.action.requires_confirmation:
                return "The simulation is ready. Nothing has been executed or changed."
            return _FALLBACK
        case Outcome.ESCALATION:
            if result.reason == "possible_exposure":
                return "Avoid the suspicious link or message. If banking details may be exposed, contact your bank now through a verified channel. I haven't taken any action."
            if result.intent == "unable_to_verify_identity":
                return "Contact verified bank support for help with the identity check. I haven't submitted any documents."
            return _SECURITY
        case Outcome.CANCELLED:
            return "I've stopped this request. No banking action was taken."
    return _FALLBACK
