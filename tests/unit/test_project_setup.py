"""Tests for the initial project configuration."""

from importlib.metadata import version

import customer_support


def test_package_import() -> None:
    """Verify that the project package is importable."""
    assert customer_support.__name__ == "customer_support"


def test_package_version() -> None:
    """Verify consistency between package and distribution versions."""
    assert customer_support.__version__ == version(
        "intelligent-customer-support-chatbot"
    )
