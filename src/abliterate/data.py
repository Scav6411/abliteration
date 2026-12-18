"""Prompt loading and reproducible harmful/harmless train/val/test splits."""

from __future__ import annotations

import hashlib
import json
import logging
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

from datasets import load_dataset
from omegaconf import OmegaConf

from abliterate.config import Config, PromptSourceCfg

logger = logging.getLogger(__name__)

SPLIT_FIELDS = (
    "harmful_train",
    "harmful_val",
    "harmful_test",
    "harmless_train",
    "harmless_val",
    "harmless_test",
)


@dataclass
class Splits:
    """Disjoint prompt splits for both prompt classes."""

    harmful_train: list[str]
    harmful_val: list[str]
    harmful_test: list[str]
    harmless_train: list[str]
    harmless_val: list[str]
    harmless_test: list[str]

    def to_json(self, path: Path, fingerprint: str | None = None) -> None:
        """Write splits (and an optional data fingerprint) to a JSON file."""
        payload = {"fingerprint": fingerprint, **asdict(self)}
        Path(path).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def from_json(cls, path: Path) -> Splits:
        """Read splits from a JSON file written by `to_json`."""
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(**{name: raw[name] for name in SPLIT_FIELDS})


def resolve_source(src: PromptSourceCfg) -> Literal["hf", "csv"]:
    """Resolve `source: auto` to csv (path ends in .csv or is a file) or hf."""
    if src.source in ("hf", "csv"):
        return src.source  # type: ignore[return-value]
    if src.source != "auto":
        raise ValueError(f"unknown prompt source {src.source!r}; expected auto, hf or csv")
    return "csv" if src.path.lower().endswith(".csv") or Path(src.path).is_file() else "hf"


def _clean(texts: list[object]) -> list[str]:
    seen: dict[str, None] = {}
    for text in texts:
        if text is None:
            continue
        stripped = str(text).strip()
        if stripped:
            seen.setdefault(stripped, None)
    return list(seen)


def load_prompts(src: PromptSourceCfg) -> list[str]:
    """Load one text column from an HF dataset or CSV; strip, drop empty, dedupe in order."""
    kind = resolve_source(src)
    if kind == "csv":
        if not Path(src.path).is_file():
            raise FileNotFoundError(f"CSV prompt file not found: {src.path}")
        ds = load_dataset("csv", data_files=str(src.path), split="train")
    else:
        ds = load_dataset(src.path, src.subset, split=src.split)
    if src.column not in ds.column_names:
        raise KeyError(
            f"column {src.column!r} not found in {src.path}; available columns: {ds.column_names}"
        )
    raw = list(ds[src.column])
    prompts = _clean(raw)
    logger.info(
        "loaded %d prompts from %s (%s, column=%s); dropped %d empty/duplicate",
        len(prompts),
        src.path,
        kind,
        src.column,
        len(raw) - len(prompts),
    )
    return prompts


def _split_one(prompts: list[str], cfg: Config, name: str, src: PromptSourceCfg) -> list[list[str]]:
    sizes = [cfg.data.n_train, cfg.data.n_val, cfg.data.n_test]
    if len(prompts) < sum(sizes):
        raise ValueError(
            f"{name} source {src.path!r} has {len(prompts)} usable prompts but "
            f"n_train+n_val+n_test = {sum(sizes)}; lower data.n_* or use a larger source"
        )
    shuffled = list(prompts)
    random.Random(cfg.run.seed).shuffle(shuffled)
    bounds = [0, sizes[0], sizes[0] + sizes[1], sum(sizes)]
    return [shuffled[a:b] for a, b in zip(bounds, bounds[1:], strict=False)]


def make_splits(cfg: Config) -> Splits:
    """Load both sources and shuffle (seeded) into disjoint train/val/test slices."""
    harmful = _split_one(load_prompts(cfg.data.harmful), cfg, "harmful", cfg.data.harmful)
    harmless = _split_one(load_prompts(cfg.data.harmless), cfg, "harmless", cfg.data.harmless)
    return Splits(*harmful, *harmless)


def data_fingerprint(cfg: Config) -> str:
    """Hash of cfg.data and the seed, identifying which prompts the splits came from."""
    blob = json.dumps(
        {"data": OmegaConf.to_container(OmegaConf.structured(cfg.data)), "seed": cfg.run.seed},
        sort_keys=True,
    )
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def load_or_make_splits(cfg: Config, run_dir: Path) -> Splits:
    """Reuse run_dir/splits.json if its fingerprint matches cfg; otherwise create it."""
    path = run_dir / "splits.json"
    fingerprint = data_fingerprint(cfg)
    if path.exists():
        recorded = json.loads(path.read_text(encoding="utf-8")).get("fingerprint")
        if recorded != fingerprint:
            raise RuntimeError(
                f"{path} was made with different data settings or seed "
                f"(recorded {recorded}, current {fingerprint}); "
                "delete it or change run.name to start a new run"
            )
        logger.info("reusing %s", path)
        return Splits.from_json(path)
    splits = make_splits(cfg)
    splits.to_json(path, fingerprint)
    logger.info("wrote %s", path)
    return splits
