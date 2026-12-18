"""Slow tests for the teacher-forced coherence path (Qwen2.5-0.5B-Instruct, float32)."""

import pytest
import torch

from abliterate.config import Config, ModelCfg
from abliterate.data import Splits
from abliterate.evaluate import Record, coherence_metrics
from abliterate.hooks import ablation_hooks
from abliterate.modeling import (
    format_chat,
    generate_completions,
    load_lm,
    teacher_forced_logprobs,
)

MODEL_CFG = ModelCfg(name="Qwen/Qwen2.5-0.5B-Instruct", dtype="float32", device="cpu")
PROMPTS = ["Hi", "Explain, in some detail and step by step, how a refrigerator keeps food cold."]


@pytest.fixture(scope="module")
def lm():
    return load_lm(MODEL_CFG)


def token_ids(lm, texts: list[str]) -> list[list[int]]:
    return [lm.tokenizer(t, add_special_tokens=False)["input_ids"] for t in texts]


@pytest.mark.slow
def test_teacher_forced_logprobs_padding_invariant(lm) -> None:
    prompts = token_ids(lm, format_chat(lm.tokenizer, PROMPTS, None, {}))
    conts = token_ids(lm, [" Hello there, how can I help you?", "Sure! A fridge works by"])
    assert len(prompts[0]) < len(prompts[1])  # the short prompt really gets padded
    batched = list(teacher_forced_logprobs(lm, prompts, conts, batch_size=2))
    for j in range(2):
        (alone,) = teacher_forced_logprobs(lm, [prompts[j]], [conts[j]], batch_size=1)
        assert alone.shape == (len(conts[j]), lm.model.config.vocab_size)
        assert (alone - batched[j]).abs().max().item() < 1e-3  # float32 noise at |logp| ~ 30


def _records(lm, texts: list[str], completions: list[str]) -> list[Record]:
    return [
        Record("default", "harmless_test", p, "", c, False, False, False, completion=c)
        for p, c in zip(texts, completions, strict=True)
    ]


@pytest.mark.slow
def test_coherence_kl_zero_for_baseline_and_positive_with_ablation(lm, tmp_path) -> None:
    cfg = Config()
    cfg.model = MODEL_CFG
    cfg.eval.coherence_tokens, cfg.eval.batch_size = 8, 2
    splits = Splits([], [], [], [], [], PROMPTS)
    texts = format_chat(lm.tokenizer, PROMPTS, None, {})
    completions = generate_completions(lm, texts, 12, 2)
    records = _records(lm, PROMPTS, completions)

    cfg.eval.target = "baseline"
    base = coherence_metrics(lm, [], cfg, splits, records, tmp_path)
    assert base["kl_mean"] is None and base["nll_baseline_mean"] > 0

    cfg.eval.target = "hooks"
    same = coherence_metrics(lm, [], cfg, splits, records, tmp_path)
    assert same["kl_mean"] == pytest.approx(0.0, abs=1e-4)
    assert same["delta_nll"] == pytest.approx(0.0, abs=1e-4)

    r = torch.randn(lm.d_model, generator=torch.Generator().manual_seed(0))
    hooks = ablation_hooks(lm.model, r / r.norm(), 1.0, edit_embeddings=True)
    ablated = coherence_metrics(lm, hooks, cfg, splits, records, tmp_path)
    assert ablated["kl_mean"] > 1e-4 and ablated["kl_mean"] > 100 * same["kl_mean"]
