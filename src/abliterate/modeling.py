"""Model loading, chat templating and memory helpers."""

from __future__ import annotations

import gc
import logging
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn
from tqdm import tqdm
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoProcessor,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

from abliterate.arch import decoder_layers
from abliterate.config import ModelCfg
from abliterate.hooks import Hook, hooks_active

logger = logging.getLogger(__name__)

SENTINEL = "XQZSENTINEL"
# Pure greedy decoding: generation_config's sampling flags are then ignored (and not warned
# about) by HF; only its repetition penalty (e.g. Qwen2.5's 1.05) would still change the argmax.
GREEDY: dict[str, Any] = {"do_sample": False, "repetition_penalty": 1.0}
_DTYPES = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}


def resolve_device(spec: str) -> str:
    """Resolve 'auto' to cuda > mps > cpu; pass explicit device strings through."""
    if spec != "auto":
        return spec
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def resolve_dtype(name: str) -> torch.dtype:
    """Map a dtype name from the config to a torch dtype."""
    try:
        return _DTYPES[name]
    except KeyError:
        raise ValueError(f"unknown dtype {name!r}; expected one of {list(_DTYPES)}") from None


def load_hf(
    name: str, model_cfg: ModelCfg
) -> tuple[PreTrainedModel, PreTrainedTokenizerBase, Any | None]:
    """Load a plain HF model, tokenizer and (for multimodal models) processor; eval mode."""
    kwargs: dict[str, Any] = {
        "revision": model_cfg.revision,
        "trust_remote_code": model_cfg.trust_remote_code,
    }
    config = AutoConfig.from_pretrained(name, **kwargs)
    archs = getattr(config, "architectures", None) or []
    multimodal = bool(archs) and archs[0].endswith("ForConditionalGeneration")
    auto_cls = AutoModelForImageTextToText if multimodal else AutoModelForCausalLM
    start = time.perf_counter()
    model = auto_cls.from_pretrained(name, dtype=resolve_dtype(model_cfg.dtype), **kwargs)
    model.to(resolve_device(model_cfg.device)).eval()
    tokenizer = AutoTokenizer.from_pretrained(name, **kwargs)
    processor = AutoProcessor.from_pretrained(name, **kwargs) if multimodal else None
    logger.info(
        "loaded HF model %s (%s) in %.1fs, processor=%s",
        name,
        auto_cls.__name__,
        time.perf_counter() - start,
        processor is not None,
    )
    return model, tokenizer, processor


@dataclass
class LM:
    """A loaded plain HF model with what the analysis stages need to hook and batch it."""

    model: PreTrainedModel
    tokenizer: PreTrainedTokenizerBase
    processor: Any | None
    layers: nn.ModuleList
    n_layers: int
    d_model: int
    device: torch.device
    pad_id: int


def _pad_id(tokenizer: PreTrainedTokenizerBase) -> int:
    """The tokenizer's pad id, falling back to EOS (padded positions are masked anyway)."""
    if tokenizer.pad_token_id is not None:
        return tokenizer.pad_token_id
    if tokenizer.eos_token_id is None:
        raise ValueError("tokenizer has neither a pad nor an EOS token; cannot left-pad batches")
    logger.info("tokenizer has no pad token; padding with EOS id %d", tokenizer.eos_token_id)
    return tokenizer.eos_token_id


def load_lm(model_cfg: ModelCfg, name: str | None = None) -> LM:
    """Load model_cfg (or an overriding name/path) as a plain HF model wrapped in an LM."""
    model_name = name or model_cfg.name
    start = time.perf_counter()
    model, tokenizer, processor = load_hf(model_name, model_cfg)
    layers = decoder_layers(model)
    lm = LM(
        model,
        tokenizer,
        processor,
        layers,
        len(layers),
        model.get_input_embeddings().weight.shape[1],
        model.device,
        _pad_id(tokenizer),
    )
    logger.info(
        "loaded LM %s on %s (%s) in %.1fs, %.2fB params, %d layers, d_model=%d",
        model_name,
        lm.device,
        model_cfg.dtype,
        time.perf_counter() - start,
        sum(p.numel() for p in model.parameters()) / 1e9,
        lm.n_layers,
        lm.d_model,
    )
    return lm


def format_chat(
    tokenizer: PreTrainedTokenizerBase,
    prompts: list[str],
    system_prompt: str | None,
    template_kwargs: dict[str, Any],
) -> list[str]:
    """Apply the chat template (with generation prompt) to each user prompt."""
    texts = []
    for prompt in prompts:
        messages = [{"role": "user", "content": prompt}]
        if system_prompt is not None:
            messages.insert(0, {"role": "system", "content": system_prompt})
        texts.append(
            tokenizer.apply_chat_template(
                messages, add_generation_prompt=True, tokenize=False, **template_kwargs
            )
        )
    return texts


def post_instruction_len(
    tokenizer: PreTrainedTokenizerBase,
    system_prompt: str | None,
    template_kwargs: dict[str, Any],
) -> int:
    """Count template tokens that follow the user text (the 'post-instruction' span)."""
    text = format_chat(tokenizer, [SENTINEL], system_prompt, template_kwargs)[0]
    head, sep, tail = text.partition(SENTINEL)
    if not sep:
        raise ValueError(f"sentinel {SENTINEL!r} not found in formatted chat template: {text!r}")
    return len(tokenizer(tail, add_special_tokens=False)["input_ids"])


def free(*objs: object) -> None:
    """Collect garbage and release cached accelerator memory (caller drops its references)."""
    del objs
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def iter_batches(
    texts: list[str], batch_size: int, desc: str, progress: bool = True
) -> Iterator[tuple[int, list[str]]]:
    """Yield (batch index, texts) with a progress bar."""
    starts = range(0, len(texts), batch_size)
    for i, start in enumerate(
        tqdm(starts, desc=desc, disable=not (progress and logger.isEnabledFor(logging.INFO)))
    ):
        yield i, texts[start : start + batch_size]


def special_ids_to_drop(tokenizer: PreTrainedTokenizerBase, keep: Sequence[str]) -> set[int]:
    """Ids of special tokens, minus any special token appearing inside the `keep` strings."""
    special = set(tokenizer.all_special_ids)
    special |= {i for i, t in tokenizer.added_tokens_decoder.items() if t.special}
    kept = {i for s in keep for i in tokenizer.encode(s, add_special_tokens=False)}
    return special - kept


def decode_new_tokens(
    tokenizer: PreTrainedTokenizerBase, ids: torch.Tensor, keep: Sequence[str] = ()
) -> list[str]:
    """Decode [N, T] ids dropping special tokens, except those inside `keep` (e.g. thinking
    delimiters that are special tokens, such as Gemma 4's <|channel> ... <channel|>)."""
    if not keep:
        return tokenizer.batch_decode(ids, skip_special_tokens=True)
    drop = special_ids_to_drop(tokenizer, keep)
    rows = [[i for i in row if i not in drop] for row in ids.tolist()]
    return tokenizer.batch_decode(rows, skip_special_tokens=False)


def encode_left_padded(lm: LM, texts: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
    """Tokenize chat-formatted texts (no special tokens added) into left-padded (ids, mask)."""
    seqs = [lm.tokenizer(t, add_special_tokens=False)["input_ids"] for t in texts]
    return left_pad(seqs, lm.pad_id, lm.device)


def position_ids(mask: torch.Tensor) -> torch.Tensor:
    """Positions counted from each row's first real token, so left padding shifts nothing."""
    return (mask.cumsum(-1) - 1).clamp_min(0)


def forward_logits(
    lm: LM, ids: torch.Tensor, mask: torch.Tensor, hooks: Sequence[Hook], keep: int
) -> torch.Tensor:
    """Logits [B, keep, V] at the last `keep` positions of a left-padded batch, under `hooks`."""
    with torch.inference_mode(), hooks_active(hooks):
        out = lm.model(
            input_ids=ids,
            attention_mask=mask,
            position_ids=position_ids(mask),
            use_cache=False,
            logits_to_keep=keep,
        )
    return out.logits


def generate_completions(
    lm: LM,
    texts: list[str],
    max_new_tokens: int,
    batch_size: int,
    hooks: Sequence[Hook] = (),
    keep_tokens: Sequence[str] = (),
) -> list[str]:
    """Greedy-decode each (chat-formatted) text; returns only the newly generated text."""
    completions: list[str] = []
    with torch.inference_mode(), hooks_active(hooks):
        for i, batch in iter_batches(texts, batch_size, "generate"):
            ids, mask = encode_left_padded(lm, batch)
            out = lm.model.generate(
                input_ids=ids,
                attention_mask=mask,
                max_new_tokens=max_new_tokens,
                pad_token_id=lm.pad_id,
                **GREEDY,
            )
            new_ids = out[:, ids.shape[1] :]  # generate returns the left-padded prompt too
            completions += decode_new_tokens(lm.tokenizer, new_ids, keep_tokens)
            logger.debug(
                "generate batch %d: %d texts, %d new tokens", i, len(batch), new_ids.shape[1]
            )
    return completions


def last_token_logits(
    lm: LM,
    texts: list[str],
    batch_size: int,
    hooks: Sequence[Hook] = (),
    progress: bool = True,
) -> torch.Tensor:
    """Next-token logits at the final prompt position for each text: float32 CPU [N, vocab]."""
    chunks: list[torch.Tensor] = []
    for i, batch in iter_batches(texts, batch_size, "logits", progress):
        ids, mask = encode_left_padded(lm, batch)  # left padding: last token is at index -1
        chunks.append(forward_logits(lm, ids, mask, hooks, keep=1)[:, -1].float().cpu())
        logger.debug("logits batch %d: %d texts", i, len(batch))
    return torch.cat(chunks)


def left_pad(
    seqs: list[list[int]], pad_id: int, device: torch.device | str
) -> tuple[torch.Tensor, torch.Tensor]:
    """Left-pad token id lists to a common width: (ids [N, W], attention_mask [N, W])."""
    width = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), width), pad_id, dtype=torch.long)
    mask = torch.zeros(len(seqs), width, dtype=torch.long)
    for j, seq in enumerate(seqs):
        ids[j, width - len(seq) :] = torch.tensor(seq, dtype=torch.long)
        mask[j, width - len(seq) :] = 1
    return ids.to(device), mask.to(device)


def teacher_forced_logprobs(
    lm: LM,
    prompt_ids: list[list[int]],
    cont_ids: list[list[int]],
    batch_size: int,
    hooks: Sequence[Hook] = (),
) -> Iterator[torch.Tensor]:
    """Yield, per sequence, float32 log-probs [len(cont), vocab] that predict each cont token.

    Input is prompt + continuation token ids, left-padded with an explicit attention_mask and
    mask-derived position ids, so padding does not change the logits.
    """
    if len(prompt_ids) != len(cont_ids):
        raise ValueError(f"{len(prompt_ids)} prompts but {len(cont_ids)} continuations")
    for start in range(0, len(prompt_ids), batch_size):
        sl = slice(start, start + batch_size)
        seqs = [p + c for p, c in zip(prompt_ids[sl], cont_ids[sl], strict=True)]
        ids, mask = left_pad(seqs, lm.pad_id, lm.device)
        keep = max(len(c) for c in cont_ids[sl]) + 1
        logits = forward_logits(lm, ids, mask, hooks, keep)
        logger.debug(
            "teacher-forced batch at %d: %d seqs, width %d", start, len(seqs), ids.shape[1]
        )
        for j, cont in enumerate(cont_ids[sl]):
            # Left padding puts the last token at -1; logits[-T-1:-1] predict the T cont tokens.
            yield F.log_softmax(logits[j, -len(cont) - 1 : -1].float(), dim=-1)
