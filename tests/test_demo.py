"""Tests for the stand-alone demo.py entry point (no browser, no model needed)."""

import pytest

import demo
from src.config import DATA_DIR

HAS_DATA = (DATA_DIR / "bc5cdr" / "test.jsonl").exists()


@pytest.mark.skipif(not HAS_DATA, reason="needs BC5CDR (python -m src.data)")
def test_summary_prints_every_family(capsys):
    """--summary prints a table that includes encoders and both kinds of LLM."""
    demo.print_summary()
    out = capsys.readouterr().out
    assert "same sentences for every model" in out
    for family in ("encoder", "llm-local", "llm-hosted"):
        assert family in out


def test_text_mode_without_models_explains_setup(monkeypatch, capsys):
    """--text with no model available returns 1 and tells the user how to enable one."""
    from app import live
    monkeypatch.setattr(live, "available_models", lambda: [])
    assert demo.run_text("Aspirin caused bleeding.", None) == 1
    assert "ollama pull" in capsys.readouterr().out


def test_text_mode_runs_selected_model(monkeypatch, capsys):
    """--text runs only the models matching --models and prints the entities they find."""
    from app import live
    monkeypatch.setattr(live, "available_models", lambda: [("fake-llm (local)", "k1"), ("other", "k2")])
    monkeypatch.setattr(live, "run_live", lambda key, toks: ([("Chemical", 0, 1)], 12.0, ""))
    assert demo.run_text("Aspirin caused bleeding.", ["fake"]) == 0
    out = capsys.readouterr().out
    assert "Aspirin [Chemical]" in out and "other" not in out
