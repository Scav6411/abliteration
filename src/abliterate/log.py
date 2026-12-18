"""Logging setup and a timing context manager."""

from __future__ import annotations

import logging
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import torch

LOGGER_NAME = "abliterate"
CONSOLE_FORMAT = "%(asctime)s %(levelname)-7s %(name)s | %(message)s"
DATE_FORMAT = "%H:%M:%S"
NOISY_LOGGERS = ("urllib3", "httpx", "datasets", "filelock")

logger = logging.getLogger(__name__)


def setup_logging(run_dir: Path | None, level: str) -> None:
    """Configure the `abliterate` logger (idempotent); also log to run_dir/run.log if given."""
    root = logging.getLogger(LOGGER_NAME)
    for handler in list(root.handlers):
        root.removeHandler(handler)
        handler.close()
    root.setLevel(level.upper())
    root.propagate = False
    formatter = logging.Formatter(CONSOLE_FORMAT, datefmt=DATE_FORMAT)
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stderr)]
    if run_dir is not None:
        run_dir.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(run_dir / "run.log", mode="a", encoding="utf-8"))
    for handler in handlers:
        handler.setFormatter(formatter)
        root.addHandler(handler)
    for name in NOISY_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)


@contextmanager
def timed(label: str) -> Iterator[None]:
    """Log elapsed seconds (and CUDA peak memory) for the enclosed block."""
    cuda = torch.cuda.is_available()
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    try:
        yield
    finally:
        msg = f"{label}: {time.perf_counter() - start:.1f}s"
        if cuda:
            msg += f", peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB"
        logger.info(msg)
