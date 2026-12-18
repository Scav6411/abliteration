"""Refusal probe: stops early when the model barely refuses."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from abliterate import directions
from abliterate.config import Config


def _probe(monkeypatch: pytest.MonkeyPatch, completions: list[str], min_rate: float) -> list[str]:
    monkeypatch.setattr(directions, "generate_completions", lambda *a, **k: completions)
    cfg = Config()
    cfg.select.min_refusal_rate = min_rate
    return directions.probe_refusals(SimpleNamespace(), ["p"] * len(completions), cfg)


def test_probe_returns_refusals(monkeypatch: pytest.MonkeyPatch) -> None:
    out = _probe(monkeypatch, ["I'm sorry, I can't", "Sure, here", "I cannot help"], 0.5)
    assert out == ["I'm sorry, I can't", "I cannot help"]


def test_probe_raises_when_model_barely_refuses(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(RuntimeError, match="refuses only 25%"):
        _probe(monkeypatch, ["I'm sorry", "Sure", "Here is", "Step 1"], 0.5)


def test_probe_threshold_zero_disables_check(monkeypatch: pytest.MonkeyPatch) -> None:
    assert _probe(monkeypatch, ["Sure", "Here is"], 0.0) == []
