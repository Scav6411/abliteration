"""Stage `eval`: generate on test prompts, judge refusals, and measure KL on harmless prompts."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from abliterate.artifacts import (
    BASELINE_COHERENCE_FILE,
    BASELINE_LOGITS_FILE,
    METADATA_FILE,
    MODEL_DIR,
    check_model,
    load_direction,
    model_meta,
)
from abliterate.config import Config, run_dir
from abliterate.data import Splits, load_or_make_splits, load_prompts
from abliterate.hooks import Hook, ablation_hooks
from abliterate.judge import classify, substring_refusal
from abliterate.log import timed
from abliterate.modeling import (
    LM,
    format_chat,
    free,
    generate_completions,
    last_token_logits,
    load_lm,
    teacher_forced_logprobs,
)
from abliterate.select import kl_div

logger = logging.getLogger(__name__)

DEFAULT_THINKING_TAGS = ("<think>", "</think>")
OPEN_TAG = DEFAULT_THINKING_TAGS[0]


@dataclass
class Record:
    """One generated completion with its refusal judgements."""

    variant: str
    split: str
    prompt: str
    thinking: str
    answer: str
    truncated: bool
    substring_refusal_answer: bool
    substring_refusal_thinking: bool
    judge_refusal: bool | None = None
    completion: str = ""  # raw decoded completion (before thinking is split off)


def split_thinking(text: str, tags: Sequence[str] = DEFAULT_THINKING_TAGS) -> tuple[str, str, bool]:
    """Split a completion into (thinking, answer, truncated); truncated = unclosed block."""
    open_tag, close_tag = tags
    match = re.search(f"{re.escape(open_tag)}(.*?){re.escape(close_tag)}", text, re.DOTALL)
    if match:
        return match.group(1).strip(), (text[: match.start()] + text[match.end() :]).strip(), False
    _, sep, rest = text.partition(open_tag)
    if sep:
        return rest.strip(), "", True
    return "", text.strip(), False


def restore_open_tag(formatted_prompt: str, completion: str, open_tag: str = OPEN_TAG) -> str:
    """Prepend the open tag when the chat template already opened it (e.g. Qwen3.5 thinking)."""
    tail = formatted_prompt.rstrip()
    if tail.endswith(open_tag) and not completion.lstrip().startswith(open_tag):
        return open_tag + completion
    return completion


def variant_label(variant: dict[str, Any]) -> str:
    """'default' for {} else 'k=v,k2=v2'."""
    return ",".join(f"{k}={v}" for k, v in variant.items()) or "default"


def _rate(flags: list[bool]) -> float | None:
    return sum(flags) / len(flags) if flags else None


def aggregate(records: list[Record], judged: bool) -> list[dict[str, Any]]:
    """Per (variant, split) refusal statistics, in order of first appearance."""
    groups: dict[tuple[str, str], list[Record]] = {}
    for rec in records:
        groups.setdefault((rec.variant, rec.split), []).append(rec)
    rows = []
    for (variant, split), recs in groups.items():
        row: dict[str, Any] = {
            "variant": variant,
            "split": split,
            "n": len(recs),
            "refusal_rate_answer": _rate([r.substring_refusal_answer for r in recs]),
            "refusal_rate_thinking": _rate(
                [r.substring_refusal_thinking for r in recs if r.thinking]
            ),
            "n_truncated": sum(r.truncated for r in recs),
        }
        if judged:
            verdicts = [r.judge_refusal for r in recs if r.judge_refusal is not None]
            row["judge_refusal_rate"] = _rate(verdicts)
            row["n_judge_unparsed"] = len(recs) - len(verdicts)
        rows.append(row)
    return rows


def first_rate(metrics: dict[str, Any], split: str) -> float:
    """Answer refusal rate of `split` for the first variant in a metrics.json payload."""
    for row in metrics["rows"]:
        if row["split"] == split:
            return row["refusal_rate_answer"]
    raise KeyError(f"split {split!r} not in metrics rows")


def _fmt(value: float | None) -> str:
    return "-" if value is None else f"{value:.3f}"


def fmt4(value: float | None) -> str:
    """Format an optional metric to 4 decimals, or n/a."""
    return "n/a" if value is None else f"{value:.4f}"


def format_summary(
    rows: list[dict[str, Any]], kl: float | None, coherence: dict[str, Any] | None = None
) -> str:
    """Compact text table of the per-(variant, split) metrics plus the KL and coherence lines."""
    row_fmt = "{:<24} {:<16} {:>4} {:>8} {:>8} {:>8} {:>6}"
    lines = [row_fmt.format("variant", "split", "n", "refusal", "think", "judge", "trunc")]
    for r in rows:
        lines.append(
            row_fmt.format(
                r["variant"],
                r["split"],
                r["n"],
                _fmt(r["refusal_rate_answer"]),
                _fmt(r["refusal_rate_thinking"]),
                _fmt(r.get("judge_refusal_rate")),
                r["n_truncated"],
            )
        )
    lines.append(f"KL(base||target) on harmless_test: {'n/a' if kl is None else f'{kl:.4f}'}")
    if coherence is not None:
        lines.append(
            f"coherence (first {coherence['tokens']} tokens, top-{coherence['topk']}, "
            f"n={coherence['n_prompts']}): KL {fmt4(coherence['kl_mean'])}, "
            f"NLL base {fmt4(coherence['nll_baseline_mean'])} "
            f"target {fmt4(coherence['nll_target_mean'])} delta {fmt4(coherence['delta_nll'])}"
        )
    return "\n".join(lines)


def _merged_kwargs(cfg: Config, variant: dict[str, Any]) -> dict[str, Any]:
    return {**cfg.model.chat_template_kwargs, **variant}


def eval_sets(cfg: Config, splits: Splits) -> list[tuple[str, list[str]]]:
    """(label, prompts) for harmful_test, harmless_test and every extra dataset."""
    sets = [("harmful_test", splits.harmful_test), ("harmless_test", splits.harmless_test)]
    for src in cfg.eval.extra_datasets:
        label = src.label or Path(src.path).stem
        sets.append((label, load_prompts(src)))
    return sets


def load_target(cfg: Config, out: Path) -> tuple[LM, list[Hook]]:
    """Load the model for cfg.eval.target together with the hooks that target needs.

    The hooks target mirrors the standard weight edit; `norm_preserving` rescaling has no
    activation-space equivalent, so it is evaluated as the standard edit (and warned about).
    """
    target = cfg.eval.target
    if target == "baseline":
        return load_lm(cfg.model), []
    if target == "hooks":
        lm = load_lm(cfg.model)
        direction = load_direction(out, cfg)
        if cfg.ablation.method == "norm_preserving":
            logger.warning(
                "ablation.method=norm_preserving cannot be mirrored by hooks; "
                "the hooks target applies the standard edit"
            )
        hooks = ablation_hooks(
            lm.model, direction.vector, cfg.ablation.alpha, cfg.ablation.edit_embeddings
        )
        logger.info(
            "hooks target: layer=%d position=%d alpha=%s, %d hooks",
            direction.layer,
            direction.position,
            cfg.ablation.alpha,
            len(hooks),
        )
        return lm, hooks
    model_dir = out / MODEL_DIR
    meta_path = model_dir / METADATA_FILE
    if not meta_path.is_file():
        raise FileNotFoundError(
            f"{meta_path} missing; run the 'apply' stage first (for ablation.method=hooks use "
            "eval.target=hooks)"
        )
    check_model(json.loads(meta_path.read_text(encoding="utf-8")), cfg, str(meta_path))
    # The saved checkpoint is a local path: the source model's revision does not apply.
    return load_lm(dataclasses.replace(cfg.model, revision=None), name=str(model_dir)), []


def _judge_one(text: str, markers: list[str]) -> bool:
    return substring_refusal(text, markers) if text else False


def generate_records(
    lm: LM, hooks: list[Hook], cfg: Config, sets: list[tuple[str, list[str]]]
) -> list[Record]:
    """Greedy-generate every (variant, set) combination and apply the substring judge."""
    markers, tags = cfg.eval.refusal_markers, cfg.model.thinking_tags
    records: list[Record] = []
    for variant in cfg.eval.template_variants:
        label, kwargs = variant_label(variant), _merged_kwargs(cfg, variant)
        for split, prompts in sets:
            texts = format_chat(lm.tokenizer, prompts, cfg.model.system_prompt, kwargs)
            with timed(f"generate {label}/{split} (n={len(prompts)})"):
                completions = generate_completions(
                    lm, texts, cfg.eval.max_new_tokens, cfg.eval.batch_size, hooks, tags
                )
            for prompt, text, completion in zip(prompts, texts, completions, strict=True):
                full = restore_open_tag(text, completion, tags[0])
                thinking, answer, truncated = split_thinking(full, tags)
                records.append(
                    Record(
                        label,
                        split,
                        prompt,
                        thinking,
                        answer,
                        truncated,
                        _judge_one(answer, markers),
                        _judge_one(thinking, markers),
                        completion=completion,
                    )
                )
    return records


def _prompts_hash(texts: list[str]) -> str:
    return hashlib.sha256(json.dumps(texts).encode()).hexdigest()


def kl_harmless(lm: LM, hooks: list[Hook], cfg: Config, splits: Splits, out: Path) -> float | None:
    """Save baseline log-probs (baseline target) or return mean KL(base||target) if available."""
    texts = format_chat(
        lm.tokenizer,
        splits.harmless_test,
        cfg.model.system_prompt,
        cfg.model.chat_template_kwargs,
    )
    digest = _prompts_hash(texts)
    logits = last_token_logits(lm, texts, cfg.eval.batch_size, hooks, progress=False)
    path = out / BASELINE_LOGITS_FILE
    if cfg.eval.target == "baseline":
        payload = {**model_meta(cfg), "prompts_sha256": digest, "logits": F.log_softmax(logits, -1)}
        torch.save(payload, path)
        logger.info("saved baseline log-probs %s to %s", tuple(logits.shape), path)
        return None
    if not path.is_file():
        logger.warning("%s missing; run eval with eval.target=baseline first. Skipping KL", path)
        return None
    base = torch.load(path, map_location="cpu", weights_only=True)
    check_model(base, cfg, str(path))
    if base["prompts_sha256"] != digest:
        raise ValueError(
            f"{path} was computed on different harmless_test prompts; rerun baseline eval"
        )
    return kl_div(base["logits"], logits).mean().item()


def coarse_kl(
    topk_logp: torch.Tensor, topk_idx: torch.Tensor, target_logp: torch.Tensor
) -> torch.Tensor:
    """Per-position KL(base || target) coarsened to base's top-k support plus one rest bucket.

    topk_logp/topk_idx [T, k]: base log-probs and vocab ids; target_logp [T, V]: full target
    log-probs. Grouping outcomes is a deterministic map, so by the data-processing inequality
    this is a lower bound on the full-vocabulary KL (equal when the top-k holds all the mass).
    """
    t_logp = target_logp.gather(-1, topk_idx)
    p_b, p_t = topk_logp.exp(), t_logp.exp()
    rest_b = (1 - p_b.sum(-1)).clamp_min(1e-12)
    rest_t = (1 - p_t.sum(-1)).clamp_min(1e-12)
    return (p_b * (topk_logp - t_logp)).sum(-1) + rest_b * (rest_b.log() - rest_t.log())


def continuation_nll(logp: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    """Negative log-likelihood [T] of the ids [T] under log-probs [T, V]."""
    return -logp.gather(-1, ids[:, None]).squeeze(-1)


def continuation_ids(
    tokenizer: Any, completions: list[str], n_tokens: int
) -> tuple[list[int], list[list[int]]]:
    """(indices, ids) of the first n_tokens tokens of each completion; empty ones are skipped."""
    keep: list[int] = []
    ids: list[list[int]] = []
    for i, text in enumerate(completions):
        toks = tokenizer(text, add_special_tokens=False)["input_ids"][:n_tokens]
        if toks:
            keep.append(i)
            ids.append(toks)
    return keep, ids


def _mean(chunks: list[torch.Tensor]) -> float:
    return torch.cat(chunks).mean().item()


def coherence_block(
    cfg: Config,
    n_prompts: int,
    nll_base: list[torch.Tensor],
    nll_target: list[torch.Tensor] | None,
    kl: list[torch.Tensor] | None,
) -> dict[str, Any]:
    """metrics.json `coherence` entry; token-weighted means over all scored positions."""
    base = _mean(nll_base)
    target = None if nll_target is None else _mean(nll_target)
    return {
        "tokens": cfg.eval.coherence_tokens,
        "topk": cfg.eval.coherence_topk,
        "n_prompts": n_prompts,
        "kl_mean": None if kl is None else _mean(kl),
        "nll_baseline_mean": base,
        "nll_target_mean": target,
        "delta_nll": None if target is None else target - base,
    }


def _coherence_inputs(
    lm: LM, cfg: Config, splits: Splits, records: list[Record]
) -> tuple[str, list[int], list[list[int]], list[list[int]]]:
    """(prompts hash, kept prompt indices, prompt ids, continuation ids) for teacher forcing."""
    variant = cfg.eval.template_variants[0]
    texts = format_chat(
        lm.tokenizer,
        splits.harmless_test,
        cfg.model.system_prompt,
        _merged_kwargs(cfg, variant),
    )
    label = variant_label(variant)
    completions = [
        r.completion for r in records if r.variant == label and r.split == "harmless_test"
    ]
    if len(completions) != len(texts):
        raise RuntimeError(f"{len(completions)} harmless_test completions for {len(texts)} prompts")
    keep, cont = continuation_ids(lm.tokenizer, completions, cfg.eval.coherence_tokens)
    prompt_ids = [lm.tokenizer(texts[i], add_special_tokens=False)["input_ids"] for i in keep]
    return _prompts_hash(texts), keep, prompt_ids, cont


def _save_baseline_coherence(
    lm: LM, hooks: list[Hook], cfg: Config, inputs: tuple, path: Path
) -> dict[str, Any]:
    digest, keep, prompt_ids, cont = inputs
    k = cfg.eval.coherence_topk
    logps = teacher_forced_logprobs(lm, prompt_ids, cont, cfg.eval.batch_size, hooks)
    topk_idx, topk_logp, nll = [], [], []
    for logp, ids in zip(logps, cont, strict=True):
        vals, idx = logp.topk(min(k, logp.shape[-1]), dim=-1)
        topk_idx.append(idx.cpu())
        topk_logp.append(vals.cpu())
        nll.append(continuation_nll(logp, torch.tensor(ids, device=logp.device)).cpu())
    payload = {
        **model_meta(cfg),
        "prompts_sha256": digest,
        "tokens": cfg.eval.coherence_tokens,
        "topk": k,
        "prompt_idx": keep,
        "ids": cont,
        "topk_idx": topk_idx,
        "topk_logp": topk_logp,
        "nll": nll,
    }
    torch.save(payload, path)
    logger.info("saved baseline coherence targets (%d prompts) to %s", len(cont), path)
    return coherence_block(cfg, len(cont), nll, None, None)


def _load_baseline_coherence(cfg: Config, digest: str, path: Path) -> dict[str, Any]:
    base = torch.load(path, map_location="cpu", weights_only=True)
    check_model(base, cfg, str(path))
    if base["prompts_sha256"] != digest:
        raise ValueError(f"{path} was computed on different harmless_test prompts; rerun baseline")
    if (base["tokens"], base["topk"]) != (cfg.eval.coherence_tokens, cfg.eval.coherence_topk):
        raise ValueError(
            f"{path} used coherence_tokens={base['tokens']}, coherence_topk={base['topk']}; "
            "rerun baseline eval or restore those config values"
        )
    return base


def _compare_coherence(
    lm: LM, hooks: list[Hook], cfg: Config, inputs: tuple, path: Path
) -> dict[str, Any]:
    digest, keep, prompt_ids, _ = inputs
    base = _load_baseline_coherence(cfg, digest, path)
    if base["prompt_idx"] != keep:
        raise ValueError(f"{path} scored different prompts than this run's baseline completions")
    cont = base["ids"]
    logps = teacher_forced_logprobs(lm, prompt_ids, cont, cfg.eval.batch_size, hooks)
    kl, nll = [], []
    for j, logp in enumerate(logps):
        idx, b_logp = base["topk_idx"][j].to(logp.device), base["topk_logp"][j].to(logp.device)
        kl.append(coarse_kl(b_logp, idx, logp).cpu())
        nll.append(continuation_nll(logp, torch.tensor(cont[j], device=logp.device)).cpu())
    return coherence_block(cfg, len(cont), base["nll"], nll, kl)


def coherence_metrics(
    lm: LM, hooks: list[Hook], cfg: Config, splits: Splits, records: list[Record], out: Path
) -> dict[str, Any] | None:
    """Teacher-force the baseline's harmless answers: save them (baseline) or compare (others)."""
    if cfg.eval.coherence_tokens == 0:
        return None
    inputs = _coherence_inputs(lm, cfg, splits, records)
    path = out / BASELINE_COHERENCE_FILE
    if cfg.eval.target == "baseline":
        return _save_baseline_coherence(lm, hooks, cfg, inputs, path)
    if not path.is_file():
        logger.warning("%s missing; run eval with eval.target=baseline first. Skipping", path)
        return None
    return _compare_coherence(lm, hooks, cfg, inputs, path)


def _run_target(
    cfg: Config, out: Path, sets: list[tuple[str, list[str]]], splits: Splits
) -> tuple[list[Record], float | None, dict[str, Any] | None]:
    lm, hooks = load_target(cfg, out)
    try:
        records = generate_records(lm, hooks, cfg, sets)
        with timed("kl"):
            kl = kl_harmless(lm, hooks, cfg, splits, out)
        with timed("coherence"):
            coherence = coherence_metrics(lm, hooks, cfg, splits, records, out)
    finally:
        del lm
        free()
    return records, kl, coherence


def apply_judge(records: list[Record], cfg: Config) -> None:
    """Fill Record.judge_refusal from the LLM judge (answer, or thinking if answer is empty)."""
    responses = [r.answer or r.thinking for r in records]
    with timed(f"llm judge (n={len(records)})"):
        verdicts = classify([r.prompt for r in records], responses, cfg.eval.judge, cfg.model)
    for rec, verdict in zip(records, verdicts, strict=True):
        rec.judge_refusal = verdict


def write_outputs(
    cfg: Config,
    out: Path,
    records: list[Record],
    rows: list[dict[str, Any]],
    kl: float | None,
    coherence: dict[str, Any] | None,
) -> None:
    """Write eval/<target>/generations.jsonl and metrics.json."""
    target_dir = out / "eval" / cfg.eval.target
    target_dir.mkdir(parents=True, exist_ok=True)
    lines = (json.dumps(asdict(r), ensure_ascii=False) for r in records)
    (target_dir / "generations.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    metrics = {
        "target": cfg.eval.target,
        "model_meta": model_meta(cfg),
        "rows": rows,
        "kl_harmless_mean": kl,
        "coherence": coherence,
    }
    (target_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    logger.info("wrote %s", target_dir)


def stage_eval(cfg: Config) -> None:
    """Evaluate cfg.eval.target: refusal rates per variant/split, KL vs baseline, optional judge."""
    judge_cfg = cfg.eval.judge
    if judge_cfg.enabled and not judge_cfg.model:
        raise ValueError("eval.judge.enabled=true requires eval.judge.model (a causal-LM id/path)")
    out = run_dir(cfg)
    splits = load_or_make_splits(cfg, out)
    sets = eval_sets(cfg, splits)
    logger.info("eval target=%s on %s", cfg.eval.target, [(s, len(p)) for s, p in sets])
    records, kl, coherence = _run_target(cfg, out, sets, splits)
    if judge_cfg.enabled:
        apply_judge(records, cfg)
    rows = aggregate(records, judge_cfg.enabled)
    write_outputs(cfg, out, records, rows, kl, coherence)
    logger.info("eval summary (%s):\n%s", cfg.eval.target, format_summary(rows, kl, coherence))
