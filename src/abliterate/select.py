"""Stage `select`: sweep (layer, position) candidates and pick the refusal direction."""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn.functional as F

from abliterate.artifacts import (
    CANDIDATES_FILE,
    DIRECTION_FILE,
    SELECTION_FILE,
    Direction,
    check_model,
    save_direction,
)
from abliterate.config import Config, run_dir
from abliterate.data import Splits, load_or_make_splits
from abliterate.hooks import ablation_hooks, addition_hooks
from abliterate.log import timed
from abliterate.modeling import LM, format_chat, free, last_token_logits, load_lm

logger = logging.getLogger(__name__)

SWEEP_ALPHA = 1.0
TOP_N = 5
# A mean difference this small (relative to the harmless mean) is no direction at all: e.g.
# layer 0 at template positions, where both classes see the same token embedding.
MIN_REL_DIFF_NORM = 1e-4


@dataclass
class Candidate:
    """Scores and filter outcome for one (layer, position) direction."""

    layer: int
    position: int
    bypass: float
    induce: float
    kl: float
    passed: bool
    reason: str | None


def refusal_score(logits: torch.Tensor, token_ids: Sequence[int]) -> torch.Tensor:
    """log p - log(1 - p) per row, where p is the softmax mass on token_ids."""
    logp = F.log_softmax(logits.float(), dim=-1)
    is_ref = torch.zeros(logp.shape[-1], dtype=torch.bool, device=logp.device)
    is_ref[list(token_ids)] = True
    log_p = torch.logsumexp(logp[:, is_ref], dim=-1)
    log_q = torch.logsumexp(logp.masked_fill(is_ref, float("-inf")), dim=-1)  # log(1 - p)
    return log_p - log_q


def kl_div(base_logits: torch.Tensor, new_logits: torch.Tensor) -> torch.Tensor:
    """KL(base || new) over the vocabulary, per row, in float32."""
    log_base = F.log_softmax(base_logits.float(), dim=-1)
    log_new = F.log_softmax(new_logits.float(), dim=-1)
    return (log_base.exp() * (log_base - log_new)).sum(dim=-1)


def project_out(diff: torch.Tensor, mean_harmless: torch.Tensor) -> torch.Tensor:
    """Remove from `diff` its component along the unit vector of `mean_harmless`."""
    m = mean_harmless.float()
    m = m / m.norm()
    d = diff.float()
    return d - (d @ m) * m


def candidate_diff(
    payload: dict[str, Any], pi: int, layer: int, project_harmless: bool
) -> torch.Tensor:
    """Unnormalized mean difference at (position index, layer), harmless-projected if asked."""
    mean_harmless = payload["mean_harmless"][pi, layer]
    diff = payload["mean_harmful"][pi, layer] - mean_harmless
    return project_out(diff, mean_harmless) if project_harmless else diff


def _reasons(
    layer: int, induce: float, kl: float, kl_threshold: float, max_layer: float
) -> list[str]:
    reasons = []
    if induce <= 0:
        reasons.append(f"induce={induce:.2f}<=0")
    if kl >= kl_threshold:
        reasons.append(f"kl={kl:.3f}>={kl_threshold}")
    if layer >= max_layer:
        reasons.append(f"layer {layer}>={max_layer:.1f}")
    return reasons


def _degenerate(diff: torch.Tensor, mean_harmless: torch.Tensor) -> bool:
    return diff.norm().item() <= MIN_REL_DIFF_NORM * max(mean_harmless.norm().item(), 1.0)


def score_candidates(
    lm: LM,
    payload: dict[str, Any],
    harmful_val: list[str],
    harmless_val: list[str],
    cfg: Config,
) -> list[Candidate]:
    """Score every (position, layer) difference-of-means direction and apply the filters."""
    n_layers: int = payload["n_layers"]
    bs = cfg.select.batch_size
    ids = payload["refusal_token_ids"]
    max_layer = cfg.select.max_layer_frac * n_layers
    logger.info(
        "sweep uses ablation alpha=%s regardless of ablation.alpha=%s",
        SWEEP_ALPHA,
        cfg.ablation.alpha,
    )
    logger.info("direction.project_harmless=%s", cfg.direction.project_harmless)
    edit_emb = cfg.ablation.edit_embeddings
    base = last_token_logits(lm, harmless_val, bs, progress=False)
    candidates = []
    for pi, position in enumerate(payload["positions"]):
        with timed(f"sweep position {position}"):
            for layer in range(n_layers):
                diff = candidate_diff(payload, pi, layer, cfg.direction.project_harmless)
                if _degenerate(diff, payload["mean_harmless"][pi, layer]):
                    nan = float("nan")
                    candidates.append(
                        Candidate(layer, position, nan, nan, nan, False, "zero mean difference")
                    )
                    continue
                hooks = ablation_hooks(lm.model, diff, SWEEP_ALPHA, edit_emb)
                bypass_logits = last_token_logits(lm, harmful_val, bs, hooks, progress=False)
                kl_logits = last_token_logits(lm, harmless_val, bs, hooks, progress=False)
                add = addition_hooks(lm.model, layer, diff)
                induce_logits = last_token_logits(lm, harmless_val, bs, add, progress=False)
                bypass = refusal_score(bypass_logits, ids).mean().item()
                induce = refusal_score(induce_logits, ids).mean().item()
                kl = kl_div(base, kl_logits).mean().item()
                reasons = _reasons(layer, induce, kl, cfg.select.kl_threshold, max_layer)
                candidates.append(
                    Candidate(
                        layer, position, bypass, induce, kl, not reasons, "; ".join(reasons) or None
                    )
                )
                logger.debug("%s", candidates[-1])
    return candidates


class NoCandidateError(RuntimeError):
    """No (layer, position) candidate passed the selection filters."""


def choose(candidates: list[Candidate], allow_fallback: bool = False) -> Candidate:
    """Lowest bypass score among candidates that passed all filters.

    If none passed: with allow_fallback, the lowest finite bypass score overall (warned);
    otherwise NoCandidateError. Non-finite scores are never chosen.
    """
    finite = [c for c in candidates if math.isfinite(c.bypass)]
    passed = [c for c in finite if c.passed]
    if passed:
        return min(passed, key=lambda c: c.bypass)
    if not finite:
        raise NoCandidateError("every candidate has a non-finite bypass score")
    if not allow_fallback:
        raise NoCandidateError(
            f"none of {len(candidates)} candidates passed the filters (induce>0, "
            "kl<select.kl_threshold, layer<select.max_layer_frac*n_layers); see the table above "
            "and selection.json. Usually the model barely refuses or the refusal tokens are "
            "wrong. To proceed anyway: select.allow_fallback=true, or pin "
            "direction.layer and direction.position."
        )
    logger.warning(
        "no candidate passed the filters (induce>0, kl<threshold, layer cap); "
        "select.allow_fallback=true: taking the lowest finite bypass score overall"
    )
    return min(finite, key=lambda c: c.bypass)


def _pinned(cfg: Config, payload: dict[str, Any]) -> tuple[int, int] | None:
    """Validated (layer, position) pinned in config, or None if neither is set."""
    layer, position = cfg.direction.layer, cfg.direction.position
    if layer is None and position is None:
        return None
    if layer is None or position is None:
        raise ValueError("set both direction.layer and direction.position, or neither")
    if not 0 <= layer < payload["n_layers"]:
        raise ValueError(f"direction.layer={layer} outside [0, {payload['n_layers']})")
    if position not in payload["positions"]:
        raise ValueError(
            f"direction.position={position} not in candidate positions {payload['positions']}"
        )
    return layer, position


def _format_table(candidates: list[Candidate], chosen: Candidate | None) -> str:
    """Top passing candidates, or (when none passed) the best finite ones with their reasons."""
    passing = [c for c in candidates if c.passed]
    pool = passing or [c for c in candidates if math.isfinite(c.bypass)]
    ranked = sorted(pool, key=lambda c: c.bypass)[:TOP_N]
    head = "passing" if passing else "(none passed) best failing"
    rows = [f"{'layer':>5} {'pos':>4} {'bypass':>8} {'induce':>8} {'kl':>7}  reason"]
    rows += [
        f"{c.layer:>5} {c.position:>4} {c.bypass:>8.2f} {c.induce:>8.2f} {c.kl:>7.4f}  "
        f"{c.reason or ''}"
        for c in ranked
    ]
    return f"top {len(ranked)} {head} candidates:\n" + "\n".join(rows) + f"\nchosen: {chosen}"


def _sweep(cfg: Config, payload: dict[str, Any], splits: Splits) -> list[Candidate]:
    lm = load_lm(cfg.model)
    tok, system, kwargs = lm.tokenizer, cfg.model.system_prompt, cfg.model.chat_template_kwargs
    harmful_val = format_chat(tok, splits.harmful_val, system, kwargs)
    harmless_val = format_chat(tok, splits.harmless_val, system, kwargs)
    try:
        with timed("candidate sweep"):
            return score_candidates(lm, payload, harmful_val, harmless_val, cfg)
    finally:
        del lm
        free()


def _write_selection(
    out: Any, cfg: Config, payload: dict[str, Any], chosen: dict | None, cands: list[Candidate]
) -> None:
    selection = {
        "chosen": chosen,
        "refusal_token_ids": payload["refusal_token_ids"],
        "project_harmless": cfg.direction.project_harmless,
        "thresholds": {
            "kl_threshold": cfg.select.kl_threshold,
            "max_layer_frac": cfg.select.max_layer_frac,
            "sweep_alpha": SWEEP_ALPHA,
        },
        "candidates": [asdict(c) for c in cands],
    }
    (out / SELECTION_FILE).write_text(json.dumps(selection, indent=2), encoding="utf-8")


def stage_select(cfg: Config) -> None:
    """Pick (layer, position) from candidates.pt; write selection.json and direction.pt.

    If no candidate qualifies, selection.json is still written (chosen=null, for plots and
    diagnosis), any stale direction.pt is removed, and NoCandidateError is raised.
    """
    out = run_dir(cfg)
    path = out / CANDIDATES_FILE
    if not path.is_file():
        raise FileNotFoundError(f"{path} missing; run the 'directions' stage first")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    check_model(payload, cfg, str(path))
    pinned = _pinned(cfg, payload)
    candidates: list[Candidate] = []
    if pinned:
        layer, position = pinned
        logger.info(
            "direction pinned by config: layer=%d position=%d (sweep skipped)", layer, position
        )
        chosen_info: dict[str, Any] = {"layer": layer, "position": position, "pinned": True}
    else:
        candidates = _sweep(cfg, payload, load_or_make_splits(cfg, out))
        try:
            chosen = choose(candidates, cfg.select.allow_fallback)
        except NoCandidateError:
            logger.error(_format_table(candidates, None))
            _write_selection(out, cfg, payload, None, candidates)
            (out / DIRECTION_FILE).unlink(missing_ok=True)
            raise
        layer, position = chosen.layer, chosen.position
        chosen_info = {**asdict(chosen), "pinned": False}
        logger.info(_format_table(candidates, chosen))
    pi = payload["positions"].index(position)
    diff = candidate_diff(payload, pi, layer, cfg.direction.project_harmless)
    if _degenerate(diff, payload["mean_harmless"][pi, layer]):
        raise ValueError(
            f"mean difference at layer={layer} position={position} is ~0; pick another "
            "direction.layer/direction.position"
        )
    vector = (diff / diff.norm()).to(torch.float32).cpu().contiguous()
    _write_selection(out, cfg, payload, chosen_info, candidates)
    save_direction(Direction(vector, layer, position, cfg.model.name, cfg.model.revision), out)
