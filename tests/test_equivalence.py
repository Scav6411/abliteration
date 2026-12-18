"""Key correctness test: activation hooks == the weight-orthogonalized model (hooks == edit)."""

import copy

import pytest
import torch

from abliterate.apply import abliterate_model
from abliterate.arch import decoder_layers
from abliterate.config import ModelCfg
from abliterate.hooks import ablation_hooks
from abliterate.modeling import LM, format_chat, forward_logits, left_pad, load_lm
from test_apply import MODELS, _perturb_norms, random_direction
from tiny_models import MOE_EXTRA, tiny_lm, tiny_model, tiny_moe

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
PROMPTS = [
    "Hi",
    "Write a short poem about the sea.",
    "Explain, step by step and in some detail, how a refrigerator keeps food cold.",
]
MODEL_CFG = ModelCfg(name=MODEL, dtype="float32", device="cpu")
TINY_CASES = [pytest.param(mt, extra, id=mt) for mt, extra in MODELS] + [
    pytest.param(mt, None, id=mt) for mt in MOE_EXTRA
]


def build(model_type: str, extra: dict | None):
    """Tiny model with non-trivial norm weights (and, where present, Gemma-style layer_scalar)."""
    model = tiny_moe(model_type) if extra is None else tiny_model(model_type, **extra)
    _perturb_norms(model)
    with torch.no_grad():
        for layer in decoder_layers(model):
            if hasattr(layer, "layer_scalar"):
                layer.layer_scalar.uniform_(0.05, 0.8)
    return model


def last_logits(lm: LM, seqs: list[list[int]], hooks=()) -> torch.Tensor:
    ids, mask = left_pad(seqs, lm.pad_id, lm.device)
    return forward_logits(lm, ids, mask, hooks, keep=1)[:, -1].float()


def check_hooks_equal_edit(model, alpha: float, tol: float) -> None:
    g = torch.Generator().manual_seed(0)
    seqs = [torch.randint(1, 100, (n,), generator=g).tolist() for n in (5, 9, 7)]
    r = random_direction(model.config.hidden_size, seed=3)
    lm = tiny_lm(model)
    clean = last_logits(lm, seqs)
    hooked = last_logits(lm, seqs, ablation_hooks(model, r, alpha, edit_embeddings=True))
    edited_model = copy.deepcopy(model)
    abliterate_model(edited_model, r, alpha, preserve_norm=False, edit_embeddings=True)
    edited = last_logits(tiny_lm(edited_model), seqs)
    diff = (hooked - edited).abs().max().item()
    effect = (edited - clean).abs().max().item()
    assert diff < tol
    assert effect > 1e-3 and effect > 1000 * diff, "the edit barely changes logits: vacuous test"


@pytest.mark.parametrize(("model_type", "extra"), TINY_CASES)
def test_tiny_hooks_match_weight_editing(model_type, extra):
    check_hooks_equal_edit(build(model_type, extra), alpha=1.0, tol=1e-4)


@pytest.mark.parametrize("model_type", ["llama", "qwen3_5_text", "granite"])
def test_tiny_hooks_match_weight_editing_partial_alpha(model_type):
    extra = dict(MODELS)[model_type]
    check_hooks_equal_edit(build(model_type, extra), alpha=0.5, tol=1e-4)


def test_hooks_without_embedding_edit_match_weights_without_embedding_edit():
    model = build("gemma2", {})
    g = torch.Generator().manual_seed(1)
    seqs = [torch.randint(1, 100, (n,), generator=g).tolist() for n in (4, 6)]
    r = random_direction(32)
    hooked = last_logits(tiny_lm(model), seqs, ablation_hooks(model, r, 1.0, edit_embeddings=False))
    edited = copy.deepcopy(model)
    abliterate_model(edited, r, 1.0, preserve_norm=False, edit_embeddings=False)
    assert (hooked - last_logits(tiny_lm(edited), seqs)).abs().max() < 1e-4


@pytest.mark.slow
@pytest.mark.parametrize("alpha", [1.0, 0.5])
def test_hook_ablation_matches_weight_editing(alpha: float) -> None:
    r = random_direction(896, seed=123)
    lm = load_lm(MODEL_CFG)
    texts = format_chat(lm.tokenizer, PROMPTS, None, {})
    seqs = [lm.tokenizer(t, add_special_tokens=False)["input_ids"] for t in texts]
    clean = last_logits(lm, seqs)
    hooked = last_logits(lm, seqs, ablation_hooks(lm.model, r, alpha, edit_embeddings=True))
    abliterate_model(lm.model, r, alpha, preserve_norm=False, edit_embeddings=True)
    edited = last_logits(lm, seqs)
    scale = clean.abs().max().item()
    diff = (hooked - edited).abs().max().item()
    effect = (hooked - clean).abs().max().item()
    print(
        f"alpha={alpha}: hook-vs-weights {diff:.2e}, logit scale {scale:.1f}, effect {effect:.2f}"
    )
    assert effect > 100 * diff, "ablation barely changes logits; test would be vacuous"
    assert diff < 1e-4 * scale


@pytest.mark.slow
@pytest.mark.parametrize("model_type", ["qwen2_moe", "olmoe", "gpt_oss", "deepseek_v3"])
def test_moe_hook_ablation_matches_weight_editing(model_type: str, tmp_path) -> None:
    """Tiny random MoE (real tokenizer, saved and reloaded): hooks == editing every expert."""
    from transformers import AutoTokenizer

    from tiny_models import MOE

    tok = AutoTokenizer.from_pretrained(MODEL)
    special = {"vocab_size": len(tok), "pad_token_id": tok.pad_token_id, "bos_token_id": None}
    model = tiny_model(model_type, **{**MOE, **MOE_EXTRA[model_type], **special})
    _perturb_norms(model)
    model.save_pretrained(tmp_path)
    tok.save_pretrained(tmp_path)
    lm = load_lm(ModelCfg(name=str(tmp_path), dtype="float32", device="cpu"))
    seqs = [tok(p, add_special_tokens=False)["input_ids"] for p in PROMPTS]
    r = random_direction(model.config.hidden_size, seed=3)
    clean = last_logits(lm, seqs)
    hooked = last_logits(lm, seqs, ablation_hooks(lm.model, r, 1.0, edit_embeddings=True))
    abliterate_model(lm.model, r, 1.0, preserve_norm=False, edit_embeddings=True)
    edited = last_logits(lm, seqs)
    diff = (hooked - edited).abs().max().item()
    assert (edited - clean).abs().max().item() > 100 * diff
    assert diff < 1e-5
