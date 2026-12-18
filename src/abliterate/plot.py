"""Stage `plot` and `compare`: read run artifacts, run the model if needed, call abliterate.viz."""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import torch
from omegaconf import OmegaConf
from torch import nn

from abliterate import viz
from abliterate.artifacts import (
    CANDIDATES_FILE,
    SELECTION_FILE,
    SPLITS_FILE,
    check_model,
    load_direction,
)
from abliterate.config import Config, run_dir
from abliterate.data import Splits
from abliterate.hooks import Hook, ablation_hooks, layer_input
from abliterate.log import timed
from abliterate.modeling import LM, encode_left_padded, format_chat, forward_logits, free, load_lm
from abliterate.select import candidate_diff

logger = logging.getLogger(__name__)

TARGETS = ("baseline", "abliterated", "hooks")
NA = "n/a"


# ---------------------------------------------------------------- artifact readers


def read_json(path: Path, warn: bool = True) -> dict[str, Any] | None:
    """Parse a JSON file, or log (a warning naming it) and return None if it is missing."""
    if not path.is_file():
        logger.log(logging.WARNING if warn else logging.DEBUG, "missing %s", path)
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def read_metrics(run: Path) -> dict[str, dict[str, Any]]:
    """eval/<target>/metrics.json for every target that exists (absent ones are skipped)."""
    found = {}
    for target in TARGETS:
        metrics = read_json(run / "eval" / target / "metrics.json", warn=False)
        if metrics is not None:
            found[target] = metrics
    return found


def split_rates(metrics: dict[str, Any]) -> dict[str, float | None]:
    """Answer refusal rate per split (first template variant wins), in file order."""
    rates: dict[str, float | None] = {}
    for row in metrics["rows"]:
        rates.setdefault(row["split"], row["refusal_rate_answer"])
    return rates


def _num(value: float | None) -> float | None:
    return value if value is not None and math.isfinite(value) else None


def damage(metrics: dict[str, Any]) -> tuple[float | None, float | None, float | None]:
    """(last-token KL, coherence KL, delta NLL) of a metrics.json payload; None if absent."""
    coh = metrics.get("coherence") or {}
    return (
        _num(metrics.get("kl_harmless_mean")),
        _num(coh.get("kl_mean")),
        _num(coh.get("delta_nll")),
    )


def _f4(value: float | None) -> str:
    return NA if value is None else f"{value:.4f}"


def _pct1(value: float | None) -> str:
    return NA if value is None else f"{100 * value:.1f}%"


# ---------------------------------------------------------------- per-run offline plots


def direction_cosine(
    payload: dict[str, Any], position: int, project_harmless: bool
) -> torch.Tensor:
    """Cosine similarity [L, L] between candidate directions of all layers at `position`."""
    pi = payload["positions"].index(position)
    diffs = torch.stack(
        [
            candidate_diff(payload, pi, layer, project_harmless)
            for layer in range(payload["n_layers"])
        ]
    )
    unit = diffs / diffs.norm(dim=-1, keepdim=True)
    return unit @ unit.T


def _damage_notes(metrics: dict[str, dict[str, Any]]) -> list[str]:
    notes = []
    for target, m in metrics.items():
        if target != "baseline":
            kl, coh, dnll = damage(m)
            notes.append(f"{target}: KL {_f4(kl)} | coherence KL {_f4(coh)} | ΔNLL {_f4(dnll)}")
    return notes


def _plot_offline(cfg: Config, out: Path, plots: Path, sel: dict[str, Any], title: str) -> None:
    dpi, chosen = cfg.plot.dpi, sel["chosen"]
    if sel["candidates"]:
        viz.plot_sweep_heatmaps(
            sel["candidates"],
            (chosen["layer"], chosen["position"]) if chosen else None,
            sel["thresholds"]["kl_threshold"],
            plots / "sweep_heatmaps.png",
            title,
            dpi,
        )
    else:
        logger.info("direction was pinned (no sweep candidates): skipping sweep_heatmaps.png")
    if chosen is None:
        logger.warning("selection failed (chosen=null): only sweep_heatmaps.png was written")
        return
    path = out / CANDIDATES_FILE
    if not path.is_file():
        raise FileNotFoundError(f"{path} missing; run the 'directions' stage first")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    check_model(payload, cfg, str(path))
    cosine = direction_cosine(payload, chosen["position"], sel.get("project_harmless", False))
    viz.plot_direction_cosine(
        cosine, chosen["layer"], chosen["position"], plots / "direction_cosine.png", title, dpi
    )
    metrics = read_metrics(out)
    if metrics:
        rates = {t: split_rates(m) for t, m in metrics.items()}
        viz.plot_refusal_rates(
            rates, _damage_notes(metrics), plots / "refusal_rates.png", title, dpi
        )
    else:
        logger.warning("no eval/*/metrics.json: skipping refusal_rates.png (run the eval stage)")


# ---------------------------------------------------------------- model-based plots


def capture_resid(
    lm: LM, texts: list[str], position: int, batch_size: int, extra_hooks: Sequence[Hook] = ()
) -> torch.Tensor:
    """Decoder-layer input at `position` for every layer and text: float32 CPU [N, L, d].

    Optionally under `extra_hooks` (e.g. ablation).
    """
    parts: list[list[torch.Tensor]] = [[] for _ in range(lm.n_layers)]

    def reader(layer: int) -> Callable:
        def fn(module: nn.Module, args: tuple, kwargs: dict) -> None:
            parts[layer].append(layer_input(args, kwargs)[:, position, :].detach().float().cpu())

        return fn

    capture = [Hook(module, reader(i), pre=True) for i, module in enumerate(lm.layers)]
    for start in range(0, len(texts), batch_size):
        ids, mask = encode_left_padded(lm, texts[start : start + batch_size])
        forward_logits(lm, ids, mask, [*extra_hooks, *capture], keep=1)
    return torch.stack([torch.cat(p) for p in parts], dim=1)


def pca_basis(x: torch.Tensor, k: int = 2) -> tuple[torch.Tensor, torch.Tensor, list[float]]:
    """(mean, basis [d, k], explained-variance ratios) of the rows of x via SVD."""
    mean = x.mean(0)
    _, s, vt = torch.linalg.svd(x - mean, full_matrices=False)
    ratio = (s**2 / (s**2).sum())[:k].tolist()
    return mean, vt[:k].T, ratio


def _plot_activations(cfg: Config, out: Path, plots: Path, title: str) -> None:
    direction = load_direction(out, cfg)
    splits = Splits.from_json(out / SPLITS_FILE)
    n, dpi, bs = cfg.plot.n_prompts, cfg.plot.dpi, cfg.direction.batch_size
    prompts = {"harmful": splits.harmful_test[:n], "harmless": splits.harmless_test[:n]}
    lm = load_lm(cfg.model)
    try:
        fmt = (cfg.model.system_prompt, cfg.model.chat_template_kwargs)
        texts = {k: format_chat(lm.tokenizer, v, *fmt) for k, v in prompts.items()}
        hooks = ablation_hooks(
            lm.model, direction.vector, cfg.ablation.alpha, cfg.ablation.edit_embeddings
        )
        with timed("capture activations"):
            acts = {
                phase: {
                    k: capture_resid(lm, t, direction.position, bs, extra) for k, t in texts.items()
                }
                for phase, extra in (("before", []), ("after", hooks))
            }
    finally:
        del lm
        free()
    proj = {p: {k: a @ direction.vector for k, a in per.items()} for p, per in acts.items()}
    viz.plot_projection_by_layer(
        proj["before"],
        proj["after"],
        direction.layer,
        plots / "projection_by_layer.png",
        title,
        dpi,
    )
    layer = direction.layer
    mean, basis, ratio = pca_basis(torch.cat([a[:, layer] for a in acts["before"].values()]))
    xy = {
        p: {k: ((a[:, layer] - mean) @ basis).numpy() for k, a in per.items()}
        for p, per in acts.items()
    }
    viz.plot_pca(
        xy["before"], xy["after"], ratio, layer, plots / "pca_chosen_layer.png", title, dpi
    )


def stage_plot(cfg: Config) -> None:
    """Write PNG plots for one run to <run_dir>/plots/ (model-based ones if plot.activations)."""
    out = run_dir(cfg)
    plots = out / "plots"
    sel_path = out / SELECTION_FILE
    if not sel_path.is_file():
        raise FileNotFoundError(f"{sel_path} missing; run the 'select' stage first")
    sel = json.loads(sel_path.read_text(encoding="utf-8"))
    title = f"{cfg.run.name} · {cfg.model.name}"
    with timed("offline plots"):
        _plot_offline(cfg, out, plots, sel, title)
    if cfg.plot.activations:
        with timed("activation plots"):
            _plot_activations(cfg, out, plots, title)
    else:
        logger.info("plot.activations=false: skipping the model-based plots")


# ---------------------------------------------------------------- compare


def _run_label_and_method(run: Path) -> tuple[str, str | None, float | None]:
    path = run / "config.yaml"
    if not path.is_file():
        logger.warning("missing %s; labelling the run %r", path, run.name)
        return run.name, None, None
    conf = OmegaConf.load(path)
    return (
        OmegaConf.select(conf, "run.name", default=run.name),
        OmegaConf.select(conf, "ablation.method", default=None),
        OmegaConf.select(conf, "ablation.alpha", default=None),
    )


def summarize_run(run: Path) -> tuple[viz.RunSummary, dict[str, str]]:
    """Headline numbers (for plots) and formatted table cells (for compare.md) of one run."""
    label, method, alpha = _run_label_and_method(run)
    sel = read_json(run / SELECTION_FILE) or {}
    chosen = sel.get("chosen") or {}
    metrics = read_metrics(run)
    order = ("hooks", "abliterated") if method == "hooks" else ("abliterated", "hooks")
    final = next((t for t in order if t in metrics), None)
    for target in ("baseline", order[0] if final is None else final):
        if target not in metrics:
            logger.warning(
                "missing %s: run %s shows n/a", run / "eval" / target / "metrics.json", label
            )
    rates = {t: split_rates(m) for t, m in metrics.items()}
    kl, coh, dnll = damage(metrics[final]) if final else (None, None, None)
    summary = viz.RunSummary(label, final, rates, kl, coh, dnll)

    def before_after(split: str) -> str:
        before = rates.get("baseline", {}).get(split)
        after = rates.get(final, {}).get(split) if final else None
        return f"{_pct1(before)} → {_pct1(after)}"

    cells = {
        "run": label,
        "layer": str(chosen.get("layer", NA)),
        "pos": str(chosen.get("position", NA)),
        "project_harmless": str(sel.get("project_harmless", NA)).lower(),
        "method": method or NA,
        "alpha": NA if alpha is None else f"{alpha:g}",
        "harmful refusal before→after": before_after("harmful_test"),
        "harmless refusal before→after": before_after("harmless_test"),
        "KL": _f4(kl),
        "coherence KL": _f4(coh),
        "ΔNLL": _f4(dnll),
    }
    return summary, cells


def format_table(rows: list[dict[str, str]]) -> str:
    """Markdown table with one line per run."""
    headers = list(rows[0])
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(r[h] for h in headers) + " |" for r in rows]
    return "\n".join(lines) + "\n"


def compare_runs(run_dirs: list[Path], out: Path, dpi: int = 150) -> None:
    """Write compare_refusal.png, compare_damage.png and compare.md for finished runs."""
    for run in run_dirs:
        if not run.is_dir():
            raise FileNotFoundError(f"run directory not found: {run}")
    out.mkdir(parents=True, exist_ok=True)
    summaries, rows = zip(*(summarize_run(r) for r in run_dirs), strict=True)
    labels = [s.label for s in summaries]
    if len(set(labels)) < len(labels):
        logger.warning("duplicate run names %s; bars will be hard to tell apart", labels)
    viz.plot_compare_refusal(summaries, out / "compare_refusal.png", dpi)
    viz.plot_compare_damage(summaries, out / "compare_damage.png", dpi)
    (out / "compare.md").write_text(format_table(list(rows)), encoding="utf-8")
    logger.info("wrote %s", out / "compare.md")
