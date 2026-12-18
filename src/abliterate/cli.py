"""Command-line entry point.

`abliterate <stage> -c config.yaml [dot.overrides=...]` runs one stage (or the whole pipeline);
`abliterate compare RUN_DIR [RUN_DIR ...] --out DIR` plots several finished runs side by side;
`abliterate chat MODEL [--compare base|MODEL]` opens an interactive terminal chat.
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib
import json
import logging
import sys
from pathlib import Path

from omegaconf import OmegaConf

from abliterate.config import Config, load_config, run_dir, save_config
from abliterate.log import setup_logging, timed

logger = logging.getLogger(__name__)

STAGES: dict[str, tuple[str, str]] = {
    "directions": ("abliterate.directions", "stage_directions"),
    "select": ("abliterate.select", "stage_select"),
    "apply": ("abliterate.apply", "stage_apply"),
    "eval": ("abliterate.evaluate", "stage_eval"),
    "lmeval": ("abliterate.lmeval", "stage_lmeval"),
    "plot": ("abliterate.plot", "stage_plot"),
}
# Stages that only read artifacts: they must not rewrite the run's saved config.yaml.
READ_ONLY_STAGES = ("plot",)


def _run_stage(stage: str, cfg: Config) -> None:
    label = f"{stage} ({cfg.eval.target})" if stage == "eval" else stage
    with timed(f"stage {label}"):
        dispatch(stage, cfg)


def _eval_with(cfg: Config, target: str) -> Config:
    return dataclasses.replace(cfg, eval=dataclasses.replace(cfg.eval, target=target))


def _log_comparison(out: Path, final_target: str) -> None:
    from abliterate.evaluate import first_rate, fmt4

    def load(target: str) -> dict:
        return json.loads((out / "eval" / target / "metrics.json").read_text(encoding="utf-8"))

    base, after = load("baseline"), load(final_target)
    logger.info(
        "RESULT harmful refusal %.3f -> %.3f (%s) | harmless refusal %.3f -> %.3f | KL %s "
        "| coherence KL %s dNLL %s",
        first_rate(base, "harmful_test"),
        first_rate(after, "harmful_test"),
        final_target,
        first_rate(base, "harmless_test"),
        first_rate(after, "harmless_test"),
        fmt4(after["kl_harmless_mean"]),
        fmt4((after.get("coherence") or {}).get("kl_mean")),
        fmt4((after.get("coherence") or {}).get("delta_nll")),
    )


def run_pipeline(cfg: Config) -> None:
    """Run directions, select, baseline eval, then apply+eval (or hooks eval)."""
    for stage in ("directions", "select"):
        _run_stage(stage, cfg)
    _run_stage("eval", _eval_with(cfg, "baseline"))
    if cfg.ablation.method == "hooks":
        final = "hooks"
    else:
        _run_stage("apply", cfg)
        final = "abliterated"
    _run_stage("eval", _eval_with(cfg, final))
    _log_comparison(run_dir(cfg), final)


def parse_args(argv: list[str] | None = None) -> tuple[str, Path, list[str]]:
    """Parse argv into (stage, config path, dotlist overrides)."""
    parser = argparse.ArgumentParser(
        prog="abliterate",
        description="Refusal-direction ablation. Extra `key.sub=value` args override the config.",
        epilog="Also (no config needed): abliterate compare RUN_DIR [RUN_DIR ...] --out DIR; "
        "abliterate chat MODEL [--compare base|MODEL].",
    )
    parser.add_argument("stage", choices=[*STAGES, "run"])
    parser.add_argument("-c", "--config", type=Path, required=True, help="experiment YAML")
    args, extra = parser.parse_known_args(argv)
    bad = [a for a in extra if a.startswith("-") or "=" not in a]
    if bad:
        parser.error(f"unrecognized arguments (overrides must look like key=value): {bad}")
    return args.stage, args.config, extra


def parse_compare_args(argv: list[str]) -> tuple[list[Path], Path]:
    """Parse `compare RUN_DIR [RUN_DIR ...] --out DIR` (argv without the leading 'compare')."""
    parser = argparse.ArgumentParser(
        prog="abliterate compare", description="Compare finished runs: PNG plots and compare.md."
    )
    parser.add_argument("run_dirs", type=Path, nargs="+", metavar="RUN_DIR")
    parser.add_argument("--out", type=Path, required=True, help="output directory")
    args = parser.parse_args(argv)
    return args.run_dirs, args.out


def parse_chat_args(argv: list[str]) -> argparse.Namespace:
    """Parse `chat MODEL [options]` (argv without the leading 'chat')."""
    parser = argparse.ArgumentParser(
        prog="abliterate chat", description="Interactive terminal chat (plain HF generate)."
    )
    parser.add_argument("model", help="HF id, model directory, or run directory (uses its model/)")
    parser.add_argument(
        "--compare",
        metavar="base|MODEL",
        help="second model answering every turn; 'base' = the abliterated model's source model",
    )
    parser.add_argument("--system", help="system prompt")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.0, help="0 = greedy")
    parser.add_argument("--dtype", default="bfloat16", help="float32 | bfloat16 | float16")
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--no-think", action="store_true", help="pass enable_thinking=False to the chat template"
    )
    parser.add_argument(
        "--think-tags",
        nargs=2,
        metavar=("OPEN", "CLOSE"),
        default=["<think>", "</think>"],
        help="reasoning delimiters, e.g. '<|channel>thought' '<channel|>' for Gemma 4",
    )
    return parser.parse_args(argv)


def dispatch(stage: str, cfg: Config) -> None:
    """Run one stage, importing its module lazily."""
    if stage == "run":
        run_pipeline(cfg)
        return
    module_name, func_name = STAGES[stage]
    getattr(importlib.import_module(module_name), func_name)(cfg)


def _main_compare(argv: list[str]) -> None:
    run_dirs, out = parse_compare_args(argv)
    setup_logging(None, "INFO")
    try:
        from abliterate.plot import compare_runs

        compare_runs(run_dirs, out)
    except Exception:
        logging.getLogger(__name__).exception("abliterate compare failed")
        sys.exit(1)


def _main_chat(argv: list[str]) -> None:
    args = parse_chat_args(argv)
    setup_logging(None, "INFO")
    from abliterate.chat import ChatSettings, run_chat

    settings = ChatSettings(
        system_prompt=args.system,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        template_kwargs={"enable_thinking": False} if args.no_think else {},
        thinking_tags=tuple(args.think_tags),
    )
    try:
        run_chat(args.model, args.compare, settings, dtype=args.dtype, device=args.device)
    except Exception:
        logger.exception("abliterate chat failed")
        sys.exit(1)


def main(argv: list[str] | None = None) -> None:
    """CLI entry point; exits with code 1 on any error."""
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["compare"]:
        _main_compare(argv[1:])
        return
    if argv[:1] == ["chat"]:
        _main_chat(argv[1:])
        return
    stage, config_path, overrides = parse_args(argv)
    setup_logging(None, "INFO")
    try:
        cfg = load_config(config_path, overrides)
        out = run_dir(cfg)
        setup_logging(out, cfg.run.log_level)
        if stage not in READ_ONLY_STAGES:
            save_config(cfg, out)
        logger.debug("resolved config:\n%s", OmegaConf.to_yaml(OmegaConf.structured(cfg)))
        logger.info(
            "stage=%s run=%s model=%s method=%s alpha=%s out=%s",
            stage,
            cfg.run.name,
            cfg.model.name,
            cfg.ablation.method,
            cfg.ablation.alpha,
            out,
        )
        dispatch(stage, cfg)
    except Exception:
        logging.getLogger(__name__).exception("abliterate %s failed", stage)
        sys.exit(1)


if __name__ == "__main__":
    main()
