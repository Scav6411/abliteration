"""Plain-HF forwards: left padding must not change logits, log-probs or greedy generations."""

import pytest
import torch

from abliterate.hooks import ablation_hooks
from abliterate.modeling import generate_completions, last_token_logits, teacher_forced_logprobs
from test_apply import _perturb_norms, random_direction
from tiny_models import GEMMA4, QWEN3_5, tiny_lm, tiny_model, tiny_moe

CASES = [
    pytest.param(lambda: tiny_model("llama"), id="llama"),
    pytest.param(lambda: tiny_model("qwen3_5_text", **QWEN3_5), id="qwen3_5_hybrid"),
    pytest.param(lambda: tiny_model("gemma4_text", **GEMMA4), id="gemma4_text"),
    pytest.param(lambda: tiny_moe("qwen2_moe"), id="qwen2_moe"),
]
SHORT = "5 7 9"
LONG = "11 12 13 14 15 16 17 18 19 20 21 22 23"
MID = "31 32 33 34 35 36"


@pytest.fixture(params=CASES)
def lm(request):
    model = request.param()
    _perturb_norms(model)
    return tiny_lm(model)


def test_last_token_logits_padding_invariant(lm) -> None:
    alone = [last_token_logits(lm, [t], batch_size=1, progress=False) for t in (SHORT, LONG, MID)]
    batched = last_token_logits(lm, [SHORT, LONG, MID], batch_size=3, progress=False)
    assert batched.dtype == torch.float32 and batched.device.type == "cpu"
    assert batched.shape == (3, lm.model.config.vocab_size)
    assert torch.cat(alone).sub(batched).abs().max() < 1e-4
    assert batched.std(0).max() > 1e-3  # different prompts, different logits


def test_padding_invariant_under_ablation_hooks(lm) -> None:
    hooks = ablation_hooks(lm.model, random_direction(lm.d_model), 1.0, True)
    alone = [last_token_logits(lm, [t], 1, hooks, progress=False) for t in (SHORT, LONG)]
    batched = last_token_logits(lm, [SHORT, LONG], 2, hooks, progress=False)
    assert torch.cat(alone).sub(batched).abs().max() < 1e-4


def test_teacher_forced_logprobs_padding_invariant(lm) -> None:
    prompts = [[5, 7, 9], [11, 12, 13, 14, 15, 16, 17, 18]]
    conts = [[21, 22, 23, 24], [31, 32]]
    batched = list(teacher_forced_logprobs(lm, prompts, conts, batch_size=2))
    for j in range(2):
        (alone,) = teacher_forced_logprobs(lm, [prompts[j]], [conts[j]], batch_size=1)
        assert alone.shape == (len(conts[j]), lm.model.config.vocab_size)
        assert (alone - batched[j]).abs().max() < 1e-4
        assert torch.allclose(alone.exp().sum(-1), torch.ones(len(conts[j])), atol=1e-4)


def test_teacher_forced_matches_last_token_logits(lm) -> None:
    """The first continuation token is predicted by the prompt's last-token logits."""
    prompt = [int(t) for t in LONG.split()]
    (logp,) = teacher_forced_logprobs(lm, [prompt], [[21, 22]], batch_size=1)
    last = last_token_logits(lm, [LONG], 1, progress=False).log_softmax(-1)
    assert (logp[0] - last[0]).abs().max() < 1e-4


def test_generate_batched_equals_single(lm) -> None:
    texts = [SHORT, LONG, MID]
    batched = generate_completions(lm, texts, max_new_tokens=6, batch_size=3)
    single = [generate_completions(lm, [t], 6, 1)[0] for t in texts]
    assert batched == single
    assert all(len(c.split()) >= 1 for c in batched)


def test_generate_ignores_sampling_defaults_of_generation_config(lm, caplog) -> None:
    expected = generate_completions(lm, [SHORT, LONG], max_new_tokens=5, batch_size=2)
    config = lm.model.generation_config
    config.do_sample, config.temperature, config.top_p, config.top_k = True, 0.7, 0.8, 20
    config.repetition_penalty = 5.0
    with caplog.at_level("WARNING"):
        out = generate_completions(lm, [SHORT, LONG], max_new_tokens=5, batch_size=2)
    assert out == expected
    assert not caplog.records
