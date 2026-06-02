"""Tests for typed settings (SPEC §10.5)."""

import pytest
from pydantic import ValidationError

from common.settings import Settings, get_settings


def _set_required_keys(monkeypatch):
    """Set the three required API keys so Settings() constructs cleanly."""
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    monkeypatch.setenv("VOYAGE_API_KEY", "vk-test")
    monkeypatch.setenv("COHERE_API_KEY", "ck-test")


def test_settings_reads_env(monkeypatch):
    _set_required_keys(monkeypatch)
    monkeypatch.setenv("QDRANT_URL", "http://example:6333")
    # _env_file=None so the real .env (if any) does not interfere with the test.
    s = Settings(_env_file=None)
    assert s.anthropic_api_key == "sk-test"
    assert s.qdrant_url == "http://example:6333"
    assert s.langsmith_project == "knowledge-agent"


def test_optional_settings_default(monkeypatch):
    _set_required_keys(monkeypatch)
    s = Settings(_env_file=None)
    assert s.openai_api_key is None
    assert s.qdrant_url == "http://localhost:6333"


def test_missing_required_key_raises_at_startup(monkeypatch):
    """A missing required API key must fail fast with ValidationError rather than
    defaulting to '' and surfacing later as a cryptic SDK auth error (ka-wwt)."""
    for var in ("ANTHROPIC_API_KEY", "VOYAGE_API_KEY", "COHERE_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    with pytest.raises(ValidationError) as exc_info:
        Settings(_env_file=None)
    missing = {e["loc"][0] for e in exc_info.value.errors() if e["type"] == "missing"}
    assert {"anthropic_api_key", "voyage_api_key", "cohere_api_key"} <= missing


def test_get_settings_is_cached(monkeypatch):
    _set_required_keys(monkeypatch)
    get_settings.cache_clear()
    a = get_settings()
    b = get_settings()
    assert a is b
