"""Run-directory artifact contracts shared between stages."""

from __future__ import annotations

import hashlib
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch

from abliterate.config import Config

logger = logging.getLogger(__name__)

SPLITS_FILE = "splits.json"
CANDIDATES_FILE = "candidates.pt"
SELECTION_FILE = "selection.json"
DIRECTION_FILE = "direction.pt"
BASELINE_LOGITS_FILE = "baseline_logits.pt"
BASELINE_COHERENCE_FILE = "baseline_coherence.pt"
MODEL_DIR = "model"
METADATA_FILE = "abliteration.json"  # inside MODEL_DIR


def model_meta(cfg: Config) -> dict[str, Any]:
    """Identity of the source model, recorded in every artifact."""
    return {"model": cfg.model.name, "revision": cfg.model.revision}


def check_model(meta: dict[str, Any], cfg: Config, what: str) -> None:
    """Raise if an artifact was produced for a different source model."""
    expected = model_meta(cfg)
    found = {k: meta.get(k) for k in expected}
    if found != expected:
        raise ValueError(
            f"{what} was produced for {found}, but config is {expected}; "
            "use a different run.name or rerun the producing stage"
        )


@dataclass
class Direction:
    """Chosen refusal direction: unit vector (float32, CPU) plus where it was read."""

    vector: torch.Tensor
    layer: int
    position: int
    model: str
    revision: str | None

    @property
    def sha256(self) -> str:
        """Content hash of the vector, for provenance metadata."""
        return hashlib.sha256(self.vector.numpy().tobytes()).hexdigest()


def save_direction(direction: Direction, run_dir: Path) -> Path:
    """Write direction.pt."""
    path = run_dir / DIRECTION_FILE
    torch.save(asdict(direction), path)
    logger.info(
        "saved direction (layer=%d, position=%d, sha256=%s) to %s",
        direction.layer,
        direction.position,
        direction.sha256[:12],
        path,
    )
    return path


def load_direction(run_dir: Path, cfg: Config) -> Direction:
    """Read direction.pt and check it belongs to cfg.model."""
    path = run_dir / DIRECTION_FILE
    if not path.is_file():
        raise FileNotFoundError(f"{path} missing; run the 'select' stage first")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    check_model(payload, cfg, str(path))
    direction = Direction(**payload)
    norm = direction.vector.norm().item()
    if abs(norm - 1.0) > 1e-4:
        raise ValueError(f"{path}: direction norm is {norm:.6f}, expected unit vector")
    return direction
