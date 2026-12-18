"""Stage `lmeval`: standard benchmarks on the source or abliterated checkpoint via lm-eval."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from abliterate.artifacts import MODEL_DIR, model_meta
from abliterate.config import Config, run_dir
from abliterate.log import timed
from abliterate.modeling import resolve_device

logger = logging.getLogger(__name__)

# Metric keys in preference order, ignoring the "_stderr" siblings and the "alias" label.
MAIN_METRICS = ("acc_norm,none", "acc,none", "exact_match,strict-match", "exact_match,none")


def model_path(cfg: Config, out: Path) -> str:
    """Checkpoint lm-eval should load for cfg.eval.target."""
    target = cfg.eval.target
    if target == "hooks":
        raise ValueError(
            "lm-eval cannot apply ablation hooks; run 'apply' with ablation.method=standard or "
            "norm_preserving and use eval.target=abliterated (or baseline)"
        )
    if target == "baseline":
        return cfg.model.name
    path = out / MODEL_DIR
    if not path.is_dir():
        raise FileNotFoundError(f"{path} missing; run the 'apply' stage first")
    return str(path)


def main_metric(task_results: dict[str, Any]) -> tuple[str, float] | None:
    """The first preferred metric present in one task's results, as (name, value)."""
    for key in MAIN_METRICS:
        if isinstance(task_results.get(key), int | float):
            return key, float(task_results[key])
    return None


def stage_lmeval(cfg: Config) -> None:
    """Run lm-eval tasks on cfg.eval.target's checkpoint and save lmeval/<target>.json."""
    try:
        import lm_eval
    except ImportError as e:
        raise ImportError("lm-eval is not installed; run `uv sync --extra lmeval`") from e
    out = run_dir(cfg)
    path = model_path(cfg, out)
    model_args: dict[str, Any] = {
        "pretrained": path,
        "dtype": cfg.model.dtype,
        "trust_remote_code": cfg.model.trust_remote_code,
    }
    if cfg.eval.target == "baseline" and cfg.model.revision:
        model_args["revision"] = cfg.model.revision
    logger.info("lm-eval %s on %s, limit=%s", cfg.lmeval.tasks, path, cfg.lmeval.limit)
    with timed("lm-eval"):
        results = lm_eval.simple_evaluate(
            model="hf",
            model_args=model_args,
            tasks=cfg.lmeval.tasks,
            limit=cfg.lmeval.limit,
            batch_size=cfg.lmeval.batch_size,
            device=resolve_device(cfg.model.device),
        )
    if results is None:
        raise RuntimeError("lm_eval.simple_evaluate returned None (only rank 0 returns results)")
    for task, task_results in results["results"].items():
        metric = main_metric(task_results)
        logger.info(
            "lmeval %s: %s", task, "n/a" if metric is None else f"{metric[0]}={metric[1]:.4f}"
        )
    summary = {
        "target": cfg.eval.target,
        "model_meta": model_meta(cfg),
        "path": path,
        "tasks": cfg.lmeval.tasks,
        "limit": cfg.lmeval.limit,
        "batch_size": cfg.lmeval.batch_size,
        "results": results["results"],
    }
    target_file = out / "lmeval" / f"{cfg.eval.target}.json"
    target_file.parent.mkdir(parents=True, exist_ok=True)
    target_file.write_text(json.dumps(summary, indent=2, default=str) + "\n", encoding="utf-8")
    logger.info("wrote %s", target_file)
