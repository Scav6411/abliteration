"""Tests for config loading, overrides, validation and saving."""

from pathlib import Path

import pytest
from omegaconf.errors import OmegaConfBaseException

from abliterate.config import Config, load_config, run_dir, save_config

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
SMOKE = CONFIGS / "smoke.yaml"


def test_load_smoke() -> None:
    cfg = load_config(SMOKE, [])
    assert isinstance(cfg, Config)
    assert cfg.model.name == "Qwen/Qwen2.5-0.5B-Instruct"
    assert cfg.data.n_train == 16
    assert cfg.eval.template_variants == [{}]


@pytest.mark.parametrize("name", sorted(p.name for p in CONFIGS.glob("*.yaml")))
def test_all_shipped_configs_load(name: str) -> None:
    load_config(CONFIGS / name, [])


def test_thinking_variants() -> None:
    cfg = load_config(CONFIGS / "qwen3-8b.yaml", [])
    assert cfg.model.chat_template_kwargs == {"enable_thinking": False}
    assert cfg.eval.template_variants == [{"enable_thinking": False}, {"enable_thinking": True}]
    assert cfg.eval.max_new_tokens == 1536


def test_override_changes_value_and_type() -> None:
    cfg = load_config(
        SMOKE, ["data.n_train=4", "ablation.alpha=0.5", "direction.positions=[-2,-1]"]
    )
    assert cfg.data.n_train == 4
    assert cfg.ablation.alpha == 0.5
    assert cfg.direction.positions == [-2, -1]


def test_override_type_enforced() -> None:
    with pytest.raises(OmegaConfBaseException):
        load_config(SMOKE, ["data.n_train=abc"])


def test_unknown_key_raises() -> None:
    with pytest.raises(OmegaConfBaseException):
        load_config(SMOKE, ["data.bogus=1"])


@pytest.mark.parametrize(
    "override",
    [
        "ablation.method=magic",
        "eval.target=nowhere",
        "ablation.alpha=0",
        "ablation.alpha=2.0",
        "direction.positions=[1,2]",
        "direction.positions=last",
        "select.refusal_tokens=[]",
        "data.harmful.source=ftp",
        "eval.coherence_tokens=-1",
        "eval.coherence_topk=0",
        "select.min_refusal_rate=1.5",
    ],
)
def test_invalid_values_raise(override: str) -> None:
    with pytest.raises(ValueError):
        load_config(SMOKE, [override])


def test_missing_required_raises(tmp_path: Path) -> None:
    path = tmp_path / "bad.yaml"
    path.write_text("run: {output_dir: runs}\n")
    with pytest.raises(ValueError, match="incomplete config"):
        load_config(path, [])


def test_save_round_trip(tmp_path: Path) -> None:
    cfg = load_config(SMOKE, [f"run.output_dir={tmp_path}", "ablation.method=norm_preserving"])
    out = run_dir(cfg)
    assert out == tmp_path / "smoke" and out.is_dir()
    saved = save_config(cfg, out)
    assert saved == out / "config.yaml"
    assert load_config(saved, []) == cfg


def test_new_defaults() -> None:
    cfg = load_config(SMOKE, [])
    assert cfg.direction.project_harmless is False
    assert (cfg.eval.coherence_tokens, cfg.eval.coherence_topk) == (32, 64)
    assert load_config(SMOKE, ["direction.project_harmless=true"]).direction.project_harmless
