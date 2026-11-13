from splent_framework.fixtures.fixtures import *  # noqa: F401,F403
import pytest


@pytest.fixture
def in_english(test_app, test_client, monkeypatch):
    """The test client reads the site in English, as the language switcher
    leaves it; English is offered for the length of the test if the product
    does not offer it."""
    supported = list(test_app.config.get("BABEL_SUPPORTED_LOCALES") or ["en"])
    if "en" not in supported:
        monkeypatch.setitem(
            test_app.config, "BABEL_SUPPORTED_LOCALES", [*supported, "en"]
        )
    with test_client.session_transaction() as session:
        session["locale"] = "en"
    return test_client
