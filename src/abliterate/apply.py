"""Weight editing stage: orthogonalize the residual-stream writers against the refusal direction."""

from __future__ import annotations

import json
import logging
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from transformers import PreTrainedModel

from abliterate import __version__
from abliterate.arch import Writer, resolve_writers, untie_embeddings
from abliterate.artifacts import METADATA_FILE, MODEL_DIR, load_direction, model_meta
from abliterate.config import Config, run_dir
from abliterate.log import timed
from abliterate.modeling import free, load_hf
from abliterate.orthogonalize import (
    project_out_embedding,
    project_out_linear,
    residual_ratio,
    writer_direction,
)

logger = logging.getLogger(__name__)

RATIO_TOL = 1e-3


def expected_ratio(alpha: float, preserve_norm: bool) -> float | None:
    """Component left along u after an edit, relative to before; None if not predictable."""
    if not preserve_norm:
        return abs(1.0 - alpha)
    return 0.0 if alpha == 1.0 else None


def _check(name: str, ratio: float, expected: float | None) -> float:
    """Raise if `ratio` deviates from `expected`; return the absolute error (0.0 if unknown)."""
    if expected is None:
        logger.info(
            "%s: residual ratio %.4f (norm-preserving, alpha != 1; not checked)", name, ratio
        )
        return 0.0
    error = abs(ratio - expected)
    if error > RATIO_TOL:
        raise RuntimeError(
            f"verification failed for {name}: residual ratio {ratio:.6f}, expected "
            f"{expected:.6f} (tol {RATIO_TOL}); weights are not orthogonalized as intended"
        )
    logger.debug("%s: residual ratio %.6f (expected %.6f)", name, ratio, expected)
    return error


@dataclass
class EditResult:
    """Verification numbers for one edited tensor."""

    ratio: float
    error: float
    stored_error: float


def _stored_error(
    before: torch.Tensor, stored: torch.Tensor, u: torch.Tensor, axis: int, expected: float | None
) -> float:
    """Ratio error measured on the weight as stored (after casting back to its dtype)."""
    if expected is None:
        return 0.0
    return abs(residual_ratio(before, stored.detach(), u, axis) - expected)


def _edit_embedding(
    model: PreTrainedModel, r: torch.Tensor, alpha: float, preserve_norm: bool
) -> EditResult:
    """Edit the input embedding in place; verify in float32, then on the stored weight."""
    weight = model.get_input_embeddings().weight
    if r.shape[0] != weight.shape[1]:
        raise ValueError(f"direction has d={r.shape[0]} but embedding has d={weight.shape[1]}")
    before = weight.detach().to(torch.float32, copy=True)  # copy: float32 would alias
    after = project_out_embedding(before, r, alpha, preserve_norm)
    expected = expected_ratio(alpha, preserve_norm)
    ratio = residual_ratio(before, after, r, axis=1)
    error = _check("embedding", ratio, expected)
    weight.copy_(after)
    return EditResult(ratio, error, _stored_error(before, weight, r, 1, expected))


def _edit_matrix(
    name: str,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    u: torch.Tensor,
    alpha: float,
    preserve_norm: bool,
) -> EditResult:
    """Edit one [d_model, d_in] weight view (and [d_model] bias) in place and verify it."""
    w = weight.detach().to(torch.float32, copy=True)  # copy: float32 would alias
    b = bias.detach().float() if bias is not None else None
    new_w, new_b = project_out_linear(w, b, u, alpha, preserve_norm)
    expected = expected_ratio(alpha, preserve_norm)
    ratio = residual_ratio(w, new_w, u, axis=0)
    error = _check(name, ratio, expected)
    weight.copy_(new_w)
    if new_b is not None:
        bias.copy_(new_b)
    return EditResult(ratio, error, _stored_error(w, weight, u, 0, expected))


def _edit_writer(writer: Writer, r: torch.Tensor, alpha: float, preserve_norm: bool) -> EditResult:
    """Edit one writer in place (through its post-norm direction, if any) and verify it.

    Fused expert tensors are edited one expert at a time (views into the parameter), so peak
    extra memory is a single expert in float32.
    """
    u = writer_direction(writer, r)
    if not writer.experts:
        return _edit_matrix(writer.name, writer.weight, writer.bias, u, alpha, preserve_norm)
    results = []
    for e in range(writer.weight.shape[0]):
        view = writer.weight[e].T if writer.transposed else writer.weight[e]
        bias = writer.bias[e] if writer.bias is not None else None
        results.append(_edit_matrix(f"{writer.name}[{e}]", view, bias, u, alpha, preserve_norm))
    return EditResult(
        max(x.ratio for x in results),
        max(x.error for x in results),
        max(x.stored_error for x in results),
    )


def abliterate_model(
    model: PreTrainedModel,
    direction: torch.Tensor,
    alpha: float,
    preserve_norm: bool,
    edit_embeddings: bool,
) -> dict[str, Any]:
    """Orthogonalize embeddings and all writers against `direction` in place; return stats."""
    r = direction.detach().float()
    results: list[EditResult] = []
    untied = False
    with torch.no_grad():
        if edit_embeddings:
            untied = untie_embeddings(model)
            results.append(_edit_embedding(model, r, alpha, preserve_norm))
        writers = resolve_writers(model)
        results.extend(_edit_writer(w, r, alpha, preserve_norm) for w in writers)
    stats = {
        "n_writers": len(writers),
        "n_expert_tensors": sum(w.experts for w in writers),
        "untied": untied,
        "edited_embeddings": edit_embeddings,
        "alpha": alpha,
        "preserve_norm": preserve_norm,
        "max_ratio": max(e.ratio for e in results),
        "max_ratio_error": max(e.error for e in results),
        "max_stored_ratio_error": max(e.stored_error for e in results),
    }
    logger.info("edited %d writers (embedding=%s): %s", len(writers), edit_embeddings, stats)
    return stats


def _prepare_model_dir(model_dir: Path) -> None:
    """Refuse to clobber foreign content; clear the output of an earlier abliteration run."""
    if not model_dir.exists() or not any(model_dir.iterdir()):
        return
    if not (model_dir / METADATA_FILE).is_file():
        raise FileExistsError(
            f"{model_dir} is non-empty and has no {METADATA_FILE}; refusing to overwrite. "
            "Remove it or choose a different run.name"
        )
    logger.warning("overwriting earlier abliterated model in %s", model_dir)
    shutil.rmtree(model_dir)


def _warn_if_mtp(model: PreTrainedModel) -> None:
    """Warn that multi-token-prediction weights are dropped by transformers on load."""
    configs = [model.config, getattr(model.config, "text_config", None)]
    layers = max((getattr(c, "mtp_num_hidden_layers", 0) or 0) for c in configs if c is not None)
    if layers > 0:
        logger.warning(
            "config has mtp_num_hidden_layers=%d: MTP weights are not loaded by transformers, so "
            "the saved checkpoint does not contain them (speculative decoding heads are lost)",
            layers,
        )


def stage_apply(cfg: Config) -> None:
    """Write the weight-orthogonalized model (skipped for method=hooks)."""
    method = cfg.ablation.method
    if method == "hooks":
        logger.info("ablation.method=hooks: no weights are written; use eval.target=hooks")
        return
    out = run_dir(cfg)
    model_dir = out / MODEL_DIR
    _prepare_model_dir(model_dir)
    direction = load_direction(out, cfg)
    with timed("load model"):
        model, tokenizer, processor = load_hf(cfg.model.name, cfg.model)
    with timed("orthogonalize"):
        stats = abliterate_model(
            model,
            direction.vector,
            cfg.ablation.alpha,
            method == "norm_preserving",
            cfg.ablation.edit_embeddings,
        )
    _warn_if_mtp(model)
    meta = {
        **model_meta(cfg),
        "layer": direction.layer,
        "position": direction.position,
        "method": method,
        "alpha": cfg.ablation.alpha,
        "edit_embeddings": cfg.ablation.edit_embeddings,
        "direction_sha256": direction.sha256,
        "stats": stats,
        "toolkit_version": __version__,
    }
    with timed("save model"):
        model.save_pretrained(model_dir, safe_serialization=True)
        tokenizer.save_pretrained(model_dir)
        if processor is not None:
            processor.save_pretrained(model_dir)
        if model.generation_config is not None:
            model.generation_config.save_pretrained(model_dir)
        (model_dir / METADATA_FILE).write_text(json.dumps(meta, indent=2) + "\n")
    logger.info("saved abliterated model to %s", model_dir)
    free(model, tokenizer, processor)
