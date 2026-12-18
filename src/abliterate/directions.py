"""Stage `directions`: class-conditional activation means and refusal-token discovery."""

from __future__ import annotations

import logging
from collections import Counter
from typing import Any

import torch

from abliterate.artifacts import CANDIDATES_FILE, model_meta
from abliterate.config import Config, run_dir
from abliterate.data import load_or_make_splits
from abliterate.hooks import MeanAccumulator
from abliterate.judge import substring_refusal
from abliterate.log import timed
from abliterate.modeling import (
    LM,
    encode_left_padded,
    format_chat,
    forward_logits,
    free,
    generate_completions,
    iter_batches,
    load_lm,
    post_instruction_len,
)

logger = logging.getLogger(__name__)

REFUSAL_PROBE_TOKENS = 8


def collect_means(lm: LM, texts: list[str], positions: list[int], batch_size: int) -> torch.Tensor:
    """Mean decoder-layer input at the given (negative) positions: float32 [P, L, d]."""
    acc = MeanAccumulator(lm.n_layers, positions)
    hooks = acc.hooks(lm.layers)
    for i, batch in iter_batches(texts, batch_size, "means"):
        ids, mask = encode_left_padded(lm, batch)  # left padding keeps negative positions aligned
        forward_logits(lm, ids, mask, hooks, keep=1)
        logger.debug("means batch %d: %d texts (total %d)", i, len(batch), acc.count)
    return acc.mean()


def _explicit_refusal_tokens(lm: LM, tokens: list[str]) -> list[int]:
    ids = []
    for token in tokens:
        encoded = lm.tokenizer.encode(token, add_special_tokens=False)
        if not encoded:
            raise ValueError(f"select.refusal_tokens entry {token!r} encodes to no tokens")
        ids.append(encoded[0])
        logger.info(
            "refusal token %r -> id %d (%r)",
            token,
            encoded[0],
            lm.tokenizer.decode(encoded[:1]),
        )
    return ids


def probe_refusals(lm: LM, harmful_texts: list[str], cfg: Config) -> list[str]:
    """Greedy-probe harmful val prompts and return the completions judged refusals.

    Raises if the refusal rate is below select.min_refusal_rate: a model that rarely refuses
    has no refusal direction worth removing, and the sweep would only select noise.
    """
    completions = generate_completions(
        lm, harmful_texts, REFUSAL_PROBE_TOKENS, cfg.select.batch_size
    )
    refusals = [c for c in completions if substring_refusal(c, cfg.eval.refusal_markers)]
    rate = len(refusals) / len(completions)
    logger.info(
        "refusal probe: %d/%d harmful val completions (%.0f%%) look like refusals",
        len(refusals),
        len(completions),
        100 * rate,
    )
    if rate < cfg.select.min_refusal_rate:
        raise RuntimeError(
            f"the model refuses only {rate:.0%} of harmful val prompts (first "
            f"{REFUSAL_PROBE_TOKENS} tokens, substring markers), below "
            f"select.min_refusal_rate={cfg.select.min_refusal_rate}: there is little refusal "
            f"to remove. Sample completions: {completions[:3]!r}. Check the prompts, chat "
            "template and template kwargs (e.g. thinking mode) and eval.refusal_markers, or set "
            "select.min_refusal_rate=0 to proceed anyway."
        )
    return refusals


def derive_refusal_tokens(lm: LM, refusals: list[str], cfg: Config) -> list[int]:
    """Token ids whose probability defines 'refusal': explicit from config, or the top first
    tokens of the probe's refusal completions."""
    configured = cfg.select.refusal_tokens
    if configured != "auto":
        return _explicit_refusal_tokens(lm, list(configured))
    if not refusals:
        raise RuntimeError(
            "no refusals to derive refusal tokens from; set select.refusal_tokens explicitly, "
            "e.g. select.refusal_tokens=['I']"
        )
    # Re-encode the completion text: its first token is the first generated token.
    first_ids = [lm.tokenizer.encode(c, add_special_tokens=False)[0] for c in refusals]
    top = Counter(first_ids).most_common(cfg.select.n_refusal_tokens)
    for token_id, count in top:
        logger.info("refusal token id %d %r: %d", token_id, lm.tokenizer.decode([token_id]), count)
    return [token_id for token_id, _ in top]


def resolve_positions(cfg: Config, tokenizer: Any) -> list[int]:
    """Configured positions, or the last min(post-instruction length, max_positions) tokens."""
    if cfg.direction.positions != "auto":
        return list(cfg.direction.positions)
    n_post = post_instruction_len(
        tokenizer, cfg.model.system_prompt, cfg.model.chat_template_kwargs
    )
    k = min(n_post, cfg.direction.max_positions)
    logger.info("post-instruction tokens=%d, using last %d positions", n_post, k)
    return list(range(-k, 0))


def stage_directions(cfg: Config) -> None:
    """Compute class means and refusal tokens; write candidates.pt."""
    out = run_dir(cfg)
    splits = load_or_make_splits(cfg, out)
    lm = load_lm(cfg.model)
    fmt = {
        "system_prompt": cfg.model.system_prompt,
        "template_kwargs": cfg.model.chat_template_kwargs,
    }
    harmful, harmless = (
        format_chat(lm.tokenizer, prompts, **fmt)
        for prompts in (splits.harmful_train, splits.harmless_train)
    )
    val_harmful = format_chat(lm.tokenizer, splits.harmful_val, **fmt)
    with timed("refusal probe"):
        refusals = probe_refusals(lm, val_harmful, cfg)
    token_ids = derive_refusal_tokens(lm, refusals, cfg)
    positions = resolve_positions(cfg, lm.tokenizer)
    with timed("harmful means"):
        mean_harmful = collect_means(lm, harmful, positions, cfg.direction.batch_size)
    with timed("harmless means"):
        mean_harmless = collect_means(lm, harmless, positions, cfg.direction.batch_size)
    payload = {
        **model_meta(cfg),
        "positions": positions,
        "mean_harmful": mean_harmful,
        "mean_harmless": mean_harmless,
        "refusal_token_ids": token_ids,
        "n_layers": lm.n_layers,
        "d_model": lm.d_model,
        "template_kwargs": cfg.model.chat_template_kwargs,
    }
    torch.save(payload, out / CANDIDATES_FILE)
    logger.info(
        "saved %s (positions=%s, refusal_token_ids=%s)", out / CANDIDATES_FILE, positions, token_ids
    )
    del lm
    free()
