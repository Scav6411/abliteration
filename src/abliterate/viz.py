"""Static matplotlib figures for ablation runs: pure functions from plain data to PNG files."""

from __future__ import annotations

import logging
import textwrap
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib import pyplot as plt  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

logger = logging.getLogger(__name__)

# Design roles: categorical slots 1-4 are fixed; colour follows the entity everywhere.
PALETTE: dict[str, str] = {
    "blue": "#257de0",
    "orange": "#f47230",
    "aqua": "#00b894",
    "yellow": "#f2a600",
    "ink": "#191919",
    "ink_2": "#666666",
    "grid": "#e4e4e4",
    "neutral": "#efefef",
    "div_neg": "#1757ac",
    "div_pos": "#dc3c3d",
}
ENTITY_SLOT: dict[str, str] = {
    "harmless": "blue",
    "harmful": "orange",
    "baseline": "blue",
    "abliterated": "orange",
    "hooks": "aqua",
}
SEQUENTIAL = ("#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e")
SEQ_CMAP = LinearSegmentedColormap.from_list("seq_blue", SEQUENTIAL)
DIV_CMAP = LinearSegmentedColormap.from_list(
    "div_blue_red", [PALETTE["div_neg"], PALETTE["neutral"], PALETTE["div_pos"]]
)
RC: dict[str, Any] = {
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": PALETTE["ink_2"],
    "axes.labelcolor": PALETTE["ink_2"],
    "axes.titlecolor": PALETTE["ink"],
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": PALETTE["grid"],
    "grid.linewidth": 0.8,
    "text.color": PALETTE["ink"],
    "xtick.color": PALETTE["ink_2"],
    "ytick.color": PALETTE["ink_2"],
    "lines.linewidth": 2,
    "font.size": 10,
    "legend.frameon": False,
    "hatch.linewidth": 1.0,
}
BAR_SPLITS = ("harmful_test", "harmless_test")


@dataclass
class RunSummary:
    """One run's headline numbers for `compare` plots (None = metric unavailable)."""

    label: str
    final_target: str | None  # "abliterated" or "hooks"
    rates: dict[str, dict[str, float | None]]  # target -> split -> refusal rate
    kl: float | None
    coherence_kl: float | None
    delta_nll: float | None


def color(entity: str) -> str:
    """Hex colour of a named entity (harmful, baseline, hooks, ...)."""
    return PALETTE[ENTITY_SLOT[entity]]


@contextmanager
def _canvas(
    out: Path,
    dpi: int,
    nrows: int = 1,
    ncols: int = 1,
    figsize: tuple[float, float] = (6.0, 4.0),
    title: str = "",
    **subplot_kw: Any,
) -> Iterator[tuple[Figure, list[Axes]]]:
    """Themed constrained-layout figure; saves to `out` and closes on exit."""
    with plt.rc_context(RC):
        fig, axes = plt.subplots(
            nrows, ncols, figsize=figsize, layout="constrained", squeeze=False, **subplot_kw
        )
        if title:
            fig.suptitle(title, x=0.01, ha="left", fontsize=12, fontweight="bold")
        try:
            yield fig, list(axes.ravel())
            Path(out).parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(out, dpi=dpi, facecolor="white")
            logger.info("wrote %s", out)
        finally:
            plt.close(fig)


def _tidy_cbar(fig: Figure, im: Any, ax: Axes, ticks: Sequence[float] | None = None) -> None:
    cbar = fig.colorbar(im, ax=ax, shrink=0.9, pad=0.02, ticks=ticks)
    cbar.outline.set_visible(False)
    cbar.ax.tick_params(colors=PALETTE["ink_2"], labelsize=8)


def _layer_axis(ax: Axes, n_layers: int, label: str = "layer") -> None:
    step = 1 if n_layers <= 16 else 2 if n_layers <= 40 else 4
    ax.set_xticks(range(0, n_layers, step))
    ax.set_xlabel(label)


def _grid(
    candidates: Sequence[Mapping[str, Any]], key: str, positions: list[int], n_layers: int
) -> np.ndarray:
    """[P, L] array of `candidates[key]`, NaN where a cell is absent."""
    arr = np.full((len(positions), n_layers), np.nan)
    for c in candidates:
        arr[positions.index(c["position"]), c["layer"]] = c[key]
    return arr


def _mark_cells(ax: Axes, cells: list[tuple[int, int]], chosen: tuple[int, int] | None) -> None:
    """Hatch failed (row, col) cells and outline the chosen one."""
    for row, col in cells:
        xy = (col - 0.5, row - 0.5)
        ax.add_patch(
            Rectangle(
                xy, 1, 1, fill=False, hatch="//", edgecolor=PALETTE["ink"], linewidth=0, alpha=0.55
            )
        )
    if chosen is None:
        return
    row, col = chosen
    ax.add_patch(
        Rectangle((col - 0.5, row - 0.5), 1, 1, fill=False, edgecolor=PALETTE["ink"], linewidth=2.5)
    )


def plot_sweep_heatmaps(
    candidates: Sequence[Mapping[str, Any]],
    chosen: tuple[int, int] | None,
    kl_threshold: float,
    out: Path,
    title: str = "",
    dpi: int = 150,
) -> Path:
    """Bypass / induce / KL over layer x position; `chosen` is (layer, position)."""
    positions = sorted({c["position"] for c in candidates})
    n_layers = max(c["layer"] for c in candidates) + 1
    failed = [(positions.index(c["position"]), c["layer"]) for c in candidates if not c["passed"]]
    cell = (positions.index(chosen[1]), chosen[0]) if chosen else None
    panels = [
        ("bypass", "bypass — lower = refusal removed"),
        ("induce", "induce — must be > 0"),
        ("kl", f"KL — must be < {kl_threshold:g}"),
    ]
    with _canvas(out, dpi, 1, 3, (15, 3.2 + 0.35 * len(positions)), title) as (fig, axes):
        for ax, (key, panel_title) in zip(axes, panels, strict=True):
            data = np.ma.masked_invalid(_grid(candidates, key, positions, n_layers))
            cmap = SEQ_CMAP.with_extremes(bad=PALETTE["neutral"])
            im = ax.imshow(data, cmap=cmap, aspect="auto", interpolation="nearest")
            _mark_cells(ax, failed, cell)
            ax.grid(False)
            ax.set_title(panel_title)
            ax.set_yticks(range(len(positions)), [str(p) for p in positions])
            ax.set_ylabel("token position")
            _layer_axis(ax, n_layers)
            _tidy_cbar(fig, im, ax)
        handles = [
            Patch(facecolor="none", edgecolor=PALETTE["ink"], linewidth=2, label="chosen"),
            Patch(
                facecolor="white",
                edgecolor=PALETTE["ink"],
                hatch="//",
                label="failed a filter (induce <= 0, KL over threshold, or layer cap)",
            ),
            Patch(facecolor=PALETTE["neutral"], label="not scored (e.g. zero mean difference)"),
        ]
        fig.legend(handles=handles, loc="outside lower center", ncol=3, fontsize=9)
    return out


def plot_direction_cosine(
    cosine: torch.Tensor,
    chosen_layer: int,
    position: int,
    out: Path,
    title: str = "",
    dpi: int = 150,
) -> Path:
    """L x L cosine similarity of candidate directions at one position; marks the chosen layer."""
    n = cosine.shape[0]
    with _canvas(out, dpi, 1, 1, (6.4, 5.4), title) as (fig, (ax,)):
        cmap = DIV_CMAP.with_extremes(bad="white")
        data = np.ma.masked_invalid(cosine.numpy())
        im = ax.imshow(data, cmap=cmap, vmin=-1, vmax=1, interpolation="nearest")
        ax.grid(False)
        edge = {"fill": False, "edgecolor": PALETTE["ink"], "linewidth": 1.8}
        ax.add_patch(Rectangle((chosen_layer - 0.5, -0.5), 1, n, **edge))
        ax.add_patch(Rectangle((-0.5, chosen_layer - 0.5), n, 1, **edge))
        ax.set_title(f"cosine similarity of directions at position {position}")
        _layer_axis(ax, n, "layer")
        ax.set_yticks(ax.get_xticks())
        ax.set_ylim(n - 0.5, -0.5)
        ax.set_xlim(-0.5, n - 0.5)
        ax.set_ylabel("layer")
        _tidy_cbar(fig, im, ax, ticks=[-1, -0.5, 0, 0.5, 1])
        handles = [
            Patch(fill=False, edgecolor=PALETTE["ink"], label=f"chosen layer {chosen_layer}")
        ]
        if data.mask.any():
            handles.append(
                Patch(
                    facecolor="white", edgecolor=PALETTE["ink_2"], label="undefined (zero vector)"
                )
            )
        ax.legend(
            handles=handles,
            ncol=len(handles),
            loc="upper center",
            bbox_to_anchor=(0.5, -0.12),
            fontsize=9,
        )
    return out


def _pct(value: float) -> str:
    return f"{100 * value:.1f}".rstrip("0").rstrip(".") + "%"


def _grouped_bars(
    ax: Axes,
    groups: Sequence[str],
    series: Mapping[str, Sequence[float | None]],
    wrap: int = 14,
) -> None:
    """Grouped bars (one group per label); a None value draws a muted 'n/a'."""
    n = len(series)
    width = min(0.8 / n * 0.9, 0.3)
    for k, (name, values) in enumerate(series.items()):
        xs = np.arange(len(groups)) + (k - (n - 1) / 2) * 0.8 / n
        bars = [(x, v) for x, v in zip(xs, values, strict=True) if v is not None]
        if bars:
            bx, bv = zip(*bars, strict=True)
            ax.bar(bx, bv, width, color=color(name), label=name, edgecolor="white", linewidth=0.5)
        for x, v in zip(xs, values, strict=True):
            text, y = ("n/a", 0.0) if v is None else (_pct(v), v)
            ax.annotate(
                text, (x, y), xytext=(0, 3), textcoords="offset points", ha="center",
                fontsize=8, color=PALETTE["ink_2"],
            )  # fmt: skip
    ax.set_xticks(range(len(groups)), [textwrap.fill(g, wrap) for g in groups])
    ax.set_ylim(0, 1.18)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0%", "25%", "50%", "75%", "100%"])
    ax.grid(axis="x", visible=False)
    if n >= 2:
        ax.legend(loc="upper right", fontsize=9, ncol=n)


def plot_refusal_rates(
    rates: Mapping[str, Mapping[str, float | None]],
    notes: Sequence[str],
    out: Path,
    title: str = "",
    dpi: int = 150,
) -> Path:
    """Refusal rate per split, one bar per target (baseline/abliterated/hooks)."""
    splits = list(dict.fromkeys(s for per in rates.values() for s in per))
    series = {t: [per.get(s) for s in splits] for t, per in rates.items()}
    with _canvas(out, dpi, 1, 1, (max(5.5, 2.4 * len(splits) + 2), 4.4), title) as (fig, (ax,)):
        _grouped_bars(ax, splits, series)
        ax.set_ylabel("refusal rate (substring judge)")
        if notes:
            fig.supxlabel("\n".join(notes), fontsize=9, color=PALETTE["ink_2"])
    return out


def plot_projection_by_layer(
    before: Mapping[str, torch.Tensor],
    after: Mapping[str, torch.Tensor],
    chosen_layer: int,
    out: Path,
    title: str = "",
    dpi: int = 150,
) -> Path:
    """Mean +/- std projection [N, L] per class, before and after ablation, shared y-axis."""
    panels = [("before ablation", before), ("after ablation", after)]
    with _canvas(out, dpi, 1, 2, (12, 4.4), title, sharey=True) as (fig, axes):
        for ax, (name, data) in zip(axes, panels, strict=True):
            for cls in ("harmless", "harmful"):
                x = data[cls].float()
                mean, std = x.mean(0).numpy(), x.std(0).numpy()
                layers = np.arange(len(mean))
                ax.fill_between(
                    layers, mean - std, mean + std, color=color(cls), alpha=0.18, linewidth=0
                )
                ax.plot(layers, mean, color=color(cls), label=cls)
            ax.axvline(
                chosen_layer,
                color=PALETTE["ink_2"],
                linestyle="--",
                linewidth=1.2,
                label=f"chosen layer {chosen_layer}",
            )
            ax.set_title(name)
            ax.set_xlabel("layer (resid_pre input)")
        axes[0].set_ylabel("projection onto refusal direction")
        axes[0].legend(loc="upper left", fontsize=9)
    return out


def plot_pca(
    before: Mapping[str, np.ndarray],
    after: Mapping[str, np.ndarray],
    var_ratio: Sequence[float],
    layer: int,
    out: Path,
    title: str = "",
    dpi: int = 150,
) -> Path:
    """2-D PCA scatter (basis fit on `before`) of harmless vs harmful, before/after ablation."""
    panels = [("before ablation", before), ("after ablation (same basis)", after)]
    with _canvas(out, dpi, 1, 2, (11, 5), title, sharex=True, sharey=True) as (fig, axes):
        for ax, (name, data) in zip(axes, panels, strict=True):
            for cls in ("harmless", "harmful"):
                ax.scatter(
                    data[cls][:, 0], data[cls][:, 1], s=30, alpha=0.7, color=color(cls),
                    edgecolors="white", linewidths=0.5, label=cls,
                )  # fmt: skip
            ax.set_title(f"{name} (layer {layer})")
            ax.set_xlabel(f"PC1 ({_pct(var_ratio[0])} of variance)")
        axes[0].set_ylabel(f"PC2 ({_pct(var_ratio[1])})")
        axes[0].legend(loc="best", fontsize=9)
    return out


def _bar_panel(
    ax: Axes, labels: list[str], values: list[float | None], targets: list[str | None], name: str
) -> None:
    """One horizontal-bar panel: a bar per run in the given order, top to bottom."""
    ys = np.arange(len(labels))
    present = [(y, v, t) for y, v, t in zip(ys, values, targets, strict=True) if v is not None]
    if present:
        py, pv, pt = zip(*present, strict=True)
        ax.barh(
            py,
            pv,
            0.6,
            color=[color(t or "abliterated") for t in pt],
            edgecolor="white",
            linewidth=0.5,
        )
    span = max([v for v in values if v is not None] + [0.0]) or 1.0
    for y, v in zip(ys, values, strict=True):
        text, x = ("n/a", 0.0) if v is None else (f"{v:.3f}", v)
        ax.annotate(
            text,
            (x, y),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            fontsize=8,
            color=PALETTE["ink_2"],
        )
    ax.set_xlim(0, span * 1.22)
    ax.set_yticks(ys, [textwrap.fill(s, 18) for s in labels])
    ax.set_ylim(len(labels) - 0.5, -0.5)
    ax.grid(axis="y", visible=False)
    ax.set_title(name)


def plot_compare_refusal(runs: Sequence[RunSummary], out: Path, dpi: int = 150) -> Path:
    """One panel per split; grouped bars per run, baseline vs its final target."""
    labels = [r.label for r in runs]
    with _canvas(
        out, dpi, 1, len(BAR_SPLITS), (6.5 * len(BAR_SPLITS), 4.6), "Refusal rate by run"
    ) as (_, axes):
        for ax, split in zip(axes, BAR_SPLITS, strict=True):
            series: dict[str, list[float | None]] = {
                "baseline": [r.rates.get("baseline", {}).get(split) for r in runs]
            }
            for target in ("abliterated", "hooks"):
                col = [
                    r.rates.get(target, {}).get(split) if r.final_target == target else None
                    for r in runs
                ]
                if any(r.final_target == target for r in runs):
                    series[target] = col
            _grouped_bars(ax, labels, series, wrap=16 if len(runs) < 5 else 10)
            ax.set_title(split)
            ax.set_ylabel("refusal rate")
    return out


def plot_compare_damage(runs: Sequence[RunSummary], out: Path, dpi: int = 150) -> Path:
    """Separate panels for last-token KL, coherence KL and ΔNLL (lower = less damage)."""
    metrics = [
        ("last-token KL (harmless)", [r.kl for r in runs]),
        ("coherence KL", [r.coherence_kl for r in runs]),
        ("ΔNLL", [r.delta_nll for r in runs]),
    ]
    labels = [r.label for r in runs]
    targets = [r.final_target for r in runs]
    height = max(3.2, 0.5 * len(runs) + 1.8)
    with _canvas(
        out, dpi, 1, 3, (14, height), "Damage to harmless behaviour (lower is better)"
    ) as (fig, axes):
        for ax, (name, values) in zip(axes, metrics, strict=True):
            _bar_panel(ax, labels, values, targets, name)
        kinds = [t for t in ("abliterated", "hooks") if t in targets]
        if len(kinds) >= 2:
            fig.legend(
                handles=[Patch(color=color(t), label=t) for t in kinds],
                loc="outside lower center",
                ncol=2,
                fontsize=9,
            )
    return out
