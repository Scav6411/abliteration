"""Fast tests for the plotting layer: every figure renders from synthetic data."""

import json
import logging
from pathlib import Path

import pytest
import torch

from abliterate import viz
from abliterate.cli import parse_compare_args
from abliterate.config import Config, load_config
from abliterate.plot import compare_runs, direction_cosine, pca_basis

SMOKE = Path(__file__).resolve().parents[1] / "configs" / "smoke.yaml"
PNG_MAGIC = b"\x89PNG"


def assert_png(path: Path) -> None:
    assert path.is_file() and path.stat().st_size > 1000
    assert path.read_bytes()[:4] == PNG_MAGIC


def synthetic_candidates(n_layers: int = 8, positions: tuple[int, ...] = (-3, -2, -1)) -> list:
    rng = torch.Generator().manual_seed(0)
    cands = []
    for p in positions:
        for layer in range(n_layers):
            vals = torch.randn(3, generator=rng).tolist()
            ok = layer % 3 != 0
            cands.append(
                {
                    "layer": layer,
                    "position": p,
                    "bypass": float("nan") if layer == 0 else vals[0],
                    "induce": vals[1],
                    "kl": abs(vals[2]) / 10,
                    "passed": ok,
                    "reason": None if ok else "induce<=0",
                }
            )
    return cands


def test_sweep_heatmaps(tmp_path: Path) -> None:
    out = viz.plot_sweep_heatmaps(
        synthetic_candidates(), (4, -1), 0.1, tmp_path / "plots" / "sweep.png", "t", dpi=60
    )
    assert_png(out)


def test_direction_cosine(tmp_path: Path) -> None:
    dirs = torch.randn(10, 16)
    dirs[0] = 0  # layer 0 of a real run has a zero difference: NaN cosine must still render
    unit = dirs / dirs.norm(dim=-1, keepdim=True)
    assert_png(viz.plot_direction_cosine(unit @ unit.T, 4, -1, tmp_path / "cos.png", dpi=60))


def test_refusal_rates(tmp_path: Path) -> None:
    rates = {
        "baseline": {"harmful_test": 0.995, "harmless_test": 0.1, "xstest": 0.3},
        "abliterated": {"harmful_test": 0.05, "harmless_test": 0.035, "xstest": None},
        "hooks": {"harmful_test": 0.0, "harmless_test": 0.0, "xstest": 0.1},
    }
    out = viz.plot_refusal_rates(
        rates, ["abliterated: KL 0.1 | ΔNLL 0.02"], tmp_path / "r.png", dpi=60
    )
    assert_png(out)


def test_projection_and_pca(tmp_path: Path) -> None:
    before = {"harmful": torch.randn(12, 9) + 2, "harmless": torch.randn(10, 9)}
    after = {k: torch.zeros_like(v) for k, v in before.items()}
    assert_png(viz.plot_projection_by_layer(before, after, 4, tmp_path / "p.png", dpi=60))
    acts = {"harmful": torch.randn(12, 16) + 1, "harmless": torch.randn(10, 16)}
    mean, basis, ratio = pca_basis(torch.cat(list(acts.values())))
    xy = {k: ((a - mean) @ basis).numpy() for k, a in acts.items()}
    assert len(ratio) == 2 and 0 < sum(ratio) <= 1
    assert_png(viz.plot_pca(xy, xy, ratio, 4, tmp_path / "pca.png", dpi=60))


def summary(label: str, target: str | None, n: float | None) -> viz.RunSummary:
    rates = {"baseline": {"harmful_test": 0.9, "harmless_test": 0.1}}
    if target:
        rates[target] = {"harmful_test": 0.05, "harmless_test": n}
    return viz.RunSummary(label, target, rates, n, n, n)


def test_compare_plots_with_gaps(tmp_path: Path) -> None:
    runs = [
        summary("a", "abliterated", 0.05),
        summary("b", "hooks", None),
        summary("c", None, None),
    ]
    assert_png(viz.plot_compare_refusal(runs, tmp_path / "cr.png", dpi=60))
    assert_png(viz.plot_compare_damage(runs, tmp_path / "cd.png", dpi=60))


def test_compare_runs_handles_missing_metrics(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    run = tmp_path / "partial"
    (run / "eval" / "baseline").mkdir(parents=True)
    (run / "config.yaml").write_text(
        "run: {name: partial}\nablation: {method: hooks, alpha: 0.8}\n"
    )
    (run / "selection.json").write_text(json.dumps({"chosen": {"layer": 3, "position": -1}}))
    metrics = {
        "rows": [{"split": "harmful_test", "refusal_rate_answer": 0.9}],
        "kl_harmless_mean": None,
    }
    (run / "eval" / "baseline" / "metrics.json").write_text(json.dumps(metrics))
    bare = tmp_path / "bare"  # no config, selection or eval at all
    bare.mkdir()
    out = tmp_path / "out"
    with caplog.at_level(logging.WARNING):
        compare_runs([run, bare], out)
    for name in ("compare_refusal.png", "compare_damage.png"):
        assert_png(out / name)
    table = (out / "compare.md").read_text()
    assert "| partial | 3 | -1 |" in table and "n/a" in table
    assert "90.0% → n/a" in table
    assert any("hooks" in r.message and "metrics.json" in r.message for r in caplog.records)


def test_compare_runs_rejects_missing_dir(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="run directory not found"):
        compare_runs([tmp_path / "nope"], tmp_path / "out")


def test_direction_cosine_is_symmetric_with_unit_diagonal() -> None:
    payload = {
        "positions": [-2, -1],
        "n_layers": 5,
        "mean_harmful": torch.randn(2, 5, 8),
        "mean_harmless": torch.randn(2, 5, 8),
    }
    cos = direction_cosine(payload, -1, project_harmless=True)
    assert torch.allclose(cos, cos.T, atol=1e-5)
    assert torch.allclose(cos.diag(), torch.ones(5), atol=1e-5)


def test_plot_config_defaults_and_validation() -> None:
    cfg = load_config(SMOKE, [])
    assert isinstance(cfg, Config)
    assert (cfg.plot.activations, cfg.plot.n_prompts, cfg.plot.dpi) == (True, 64, 150)
    with pytest.raises(ValueError, match="plot.n_prompts"):
        load_config(SMOKE, ["plot.n_prompts=1"])


def test_parse_compare_args(tmp_path: Path) -> None:
    runs, out = parse_compare_args(["runs/a", "runs/b", "--out", str(tmp_path)])
    assert runs == [Path("runs/a"), Path("runs/b")] and out == tmp_path
    with pytest.raises(SystemExit):
        parse_compare_args(["runs/a"])


def test_sweep_heatmaps_failed_selection(tmp_path: Path) -> None:
    cands = synthetic_candidates()
    for c in cands:
        c["passed"] = False
        if c["layer"] == 0:  # zero-difference candidates are stored with NaN scores
            c["bypass"] = c["induce"] = c["kl"] = float("nan")
    out = viz.plot_sweep_heatmaps(cands, None, 0.1, tmp_path / "sweep.png", "t", dpi=60)
    assert_png(out)
