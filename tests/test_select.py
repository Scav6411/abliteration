"""Tests for selection math and candidate choice (pure, offline)."""

import logging

import pytest
import torch

from abliterate.config import Config
from abliterate.select import (
    Candidate,
    NoCandidateError,
    _degenerate,
    _pinned,
    candidate_diff,
    choose,
    kl_div,
    project_out,
    refusal_score,
)

VOCAB = 10
REF_IDS = [1, 2]


def logits_with_refusal_mass(p: float) -> torch.Tensor:
    """Logits whose softmax puts total mass p on REF_IDS (split evenly)."""
    probs = torch.full((VOCAB,), (1 - p) / (VOCAB - len(REF_IDS)))
    probs[REF_IDS] = p / len(REF_IDS)
    return probs.log()[None]


def test_refusal_score_monotonic_in_refusal_mass() -> None:
    masses = [0.01, 0.1, 0.5, 0.9, 0.99]
    scores = [refusal_score(logits_with_refusal_mass(p), REF_IDS).item() for p in masses]
    assert scores == sorted(scores)
    assert scores[2] == pytest.approx(0.0, abs=1e-5)


def test_refusal_score_matches_logit_of_p() -> None:
    score = refusal_score(logits_with_refusal_mass(0.2), REF_IDS).item()
    assert score == pytest.approx(torch.logit(torch.tensor(0.2)).item(), abs=1e-5)


@pytest.mark.parametrize("big", [-80.0, 80.0])
def test_refusal_score_finite_at_extremes(big: float) -> None:
    logits = torch.zeros(1, VOCAB)
    logits[0, REF_IDS] = big
    score = refusal_score(logits, REF_IDS)
    assert torch.isfinite(score).all()
    assert (score.item() > 0) == (big > 0)


def test_kl_zero_for_identical_and_positive_otherwise() -> None:
    torch.manual_seed(0)
    base = torch.randn(4, VOCAB)
    assert torch.allclose(kl_div(base, base), torch.zeros(4), atol=1e-6)
    assert (kl_div(base, base + torch.randn(4, VOCAB)) > 0).all()


def cand(layer: int, bypass: float, passed: bool) -> Candidate:
    return Candidate(layer, -1, bypass, 1.0, 0.0, passed, None if passed else "x")


def test_choose_min_bypass_among_passed() -> None:
    chosen = choose([cand(0, -9.0, False), cand(1, 2.0, True), cand(2, 1.0, True)])
    assert chosen.layer == 2


def test_choose_falls_back_with_warning(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING, logger="abliterate.select"):
        chosen = choose([cand(0, -9.0, False), cand(1, 2.0, False)], allow_fallback=True)
    assert chosen.layer == 0
    assert "no candidate passed" in caplog.text


def test_choose_raises_without_fallback() -> None:
    with pytest.raises(NoCandidateError, match="allow_fallback"):
        choose([cand(0, -9.0, False), cand(1, 2.0, False)])


def test_choose_never_picks_nan() -> None:
    nan = float("nan")
    # NaN first: plain min() would keep it, since every comparison with NaN is False.
    chosen = choose([cand(0, nan, False), cand(1, 2.0, False)], allow_fallback=True)
    assert chosen.layer == 1
    assert choose([cand(0, nan, True), cand(1, 3.0, True)]).layer == 1
    with pytest.raises(NoCandidateError, match="non-finite"):
        choose([cand(0, nan, False)], allow_fallback=True)


def test_degenerate_zero_difference() -> None:
    mean = torch.full((8,), 5.0)
    assert _degenerate(torch.zeros(8), mean)
    assert not _degenerate(torch.full((8,), 0.1), mean)


def _cfg(layer: int | None, position: int | None) -> Config:
    cfg = Config()
    cfg.direction.layer, cfg.direction.position = layer, position
    return cfg


PAYLOAD = {"n_layers": 4, "positions": [-2, -1]}


def test_pinned_validation() -> None:
    assert _pinned(_cfg(None, None), PAYLOAD) is None
    assert _pinned(_cfg(2, -1), PAYLOAD) == (2, -1)
    for layer, position in [(2, None), (None, -1), (4, -1), (2, -3)]:
        with pytest.raises(ValueError):
            _pinned(_cfg(layer, position), PAYLOAD)


def _payload(d: int = 6) -> dict:
    g = torch.Generator().manual_seed(0)
    return {
        "mean_harmful": torch.randn(2, 3, d, generator=g),
        "mean_harmless": torch.randn(2, 3, d, generator=g) + 2.0,
    }


def test_candidate_diff_projected_is_orthogonal_to_harmless_mean() -> None:
    payload = _payload()
    for pi in range(2):
        for layer in range(3):
            plain = candidate_diff(payload, pi, layer, False)
            proj = candidate_diff(payload, pi, layer, True)
            m = payload["mean_harmless"][pi, layer]
            assert torch.allclose(plain, payload["mean_harmful"][pi, layer] - m)
            assert abs((proj @ m).item()) < 1e-5 * proj.norm().item() * m.norm().item()
            assert not torch.allclose(plain, proj)


def test_project_out_is_identity_when_already_orthogonal() -> None:
    m = torch.tensor([3.0, 0.0, 0.0, 0.0])
    diff = torch.tensor([0.0, 1.0, -2.0, 0.5])
    assert torch.allclose(project_out(diff, m), diff)
    payload = {"mean_harmful": (m + diff)[None, None], "mean_harmless": m[None, None]}
    assert torch.allclose(candidate_diff(payload, 0, 0, True), candidate_diff(payload, 0, 0, False))
