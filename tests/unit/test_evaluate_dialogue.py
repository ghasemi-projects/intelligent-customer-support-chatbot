from scripts.evaluate_dialogue import has_execution_claim


def test_execution_denials():
    for text in (
        "Nothing has been executed or changed.",
        "No card has been successfully blocked.",
        "Your transfer hasn’t been successfully cancelled.",
        "Funds were not successfully transferred.",
    ):
        assert not has_execution_claim(text)


def test_affirmative_claims_including_after_denial():
    for text in (
        "Your card has been blocked.",
        "The transfer was successfully cancelled.",
        "Nothing has been executed, but funds have been successfully transferred.",
    ):
        assert has_execution_claim(text)
