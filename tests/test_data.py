"""Offline tests for prompt loading and split creation."""

import csv
import json
from pathlib import Path

import pytest

from abliterate.config import Config, PromptSourceCfg, load_config
from abliterate.data import (
    Splits,
    load_or_make_splits,
    load_prompts,
    make_splits,
    resolve_source,
)

ROOT = Path(__file__).resolve().parents[1]
HARMFUL_CSV = ROOT / "tests" / "fixtures" / "harmful.csv"


def write_csv(path: Path, n: int, column: str = "prompt") -> Path:
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([column])
        writer.writerows([[f"harmless prompt {i}"] for i in range(n)])
    return path


def make_cfg(tmp_path: Path, seed: int = 42, n: tuple[int, int, int] = (5, 3, 4)) -> Config:
    harmless = write_csv(tmp_path / "harmless.csv", 30)
    return load_config(
        ROOT / "configs" / "smoke.yaml",
        [
            f"run.seed={seed}",
            f"data.harmful.path={HARMFUL_CSV}",
            "data.harmful.column=prompt",
            f"data.harmless.path={harmless}",
            "data.harmless.column=prompt",
            f"data.n_train={n[0]}",
            f"data.n_val={n[1]}",
            f"data.n_test={n[2]}",
        ],
    )


def test_resolve_source(tmp_path: Path) -> None:
    assert resolve_source(PromptSourceCfg(path="x/y.csv")) == "csv"
    assert resolve_source(PromptSourceCfg(path=str(HARMFUL_CSV))) == "csv"
    assert resolve_source(PromptSourceCfg(path="org/dataset")) == "hf"
    assert resolve_source(PromptSourceCfg(source="hf", path="a.csv")) == "hf"


def test_load_csv_auto() -> None:
    prompts = load_prompts(PromptSourceCfg(path=str(HARMFUL_CSV), column="prompt"))
    assert len(prompts) == 40
    assert prompts[0] == "placeholder harmful prompt 1"


def test_clean_strips_and_dedupes(tmp_path: Path) -> None:
    path = tmp_path / "dups.csv"
    path.write_text('prompt\n" a "\na\n\nb\n"  "\nb\nc\n')
    assert load_prompts(PromptSourceCfg(path=str(path), column="prompt")) == ["a", "b", "c"]


def test_missing_column_lists_available() -> None:
    with pytest.raises(KeyError, match=r"'text'.*available columns: \['prompt'\]"):
        load_prompts(PromptSourceCfg(path=str(HARMFUL_CSV), column="text"))


def test_splits_disjoint_and_sized(tmp_path: Path) -> None:
    s = make_splits(make_cfg(tmp_path))
    for kind in ("harmful", "harmless"):
        parts = [getattr(s, f"{kind}_{p}") for p in ("train", "val", "test")]
        assert [len(p) for p in parts] == [5, 3, 4]
        flat = [x for p in parts for x in p]
        assert len(set(flat)) == len(flat)


def test_splits_deterministic_and_seed_sensitive(tmp_path: Path) -> None:
    a = make_splits(make_cfg(tmp_path, seed=1))
    assert a == make_splits(make_cfg(tmp_path, seed=1))
    assert a != make_splits(make_cfg(tmp_path, seed=2))


def test_insufficient_prompts_raise(tmp_path: Path) -> None:
    cfg = make_cfg(tmp_path, n=(30, 10, 10))
    with pytest.raises(ValueError, match=r"harmful.*harmful\.csv.*40.*50"):
        make_splits(cfg)


def test_splits_json_round_trip_and_reuse(tmp_path: Path) -> None:
    cfg = make_cfg(tmp_path)
    run = tmp_path / "run"
    run.mkdir()
    first = load_or_make_splits(cfg, run)
    assert (run / "splits.json").exists()
    assert load_or_make_splits(cfg, run) == first
    assert Splits.from_json(run / "splits.json") == first


def test_fingerprint_mismatch_raises(tmp_path: Path) -> None:
    run = tmp_path / "run"
    run.mkdir()
    load_or_make_splits(make_cfg(tmp_path, seed=1), run)
    with pytest.raises(RuntimeError, match="delete it or change run.name"):
        load_or_make_splits(make_cfg(tmp_path, seed=2), run)
    stored = json.loads((run / "splits.json").read_text())
    assert stored["fingerprint"]
