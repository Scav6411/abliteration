"""Tiny randomly initialised HF models for offline tests."""

from __future__ import annotations

from typing import Any

import torch
from transformers import AutoConfig, AutoModelForCausalLM, PreTrainedModel

from abliterate.arch import decoder_layers
from abliterate.modeling import LM

COMMON: dict[str, Any] = {
    "vocab_size": 100,
    "hidden_size": 32,
    "intermediate_size": 64,
    "num_hidden_layers": 3,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 8,
}

QWEN3_5: dict[str, Any] = {
    "layer_types": ["linear_attention", "full_attention", "linear_attention"],
    "linear_num_key_heads": 2,
    "linear_num_value_heads": 4,
    "linear_key_head_dim": 8,
    "linear_value_head_dim": 8,
    "linear_conv_kernel_dim": 2,
}

MOE: dict[str, Any] = {
    "moe_intermediate_size": 16,
    "shared_expert_intermediate_size": 16,
    "num_experts": 4,
    "num_local_experts": 4,
    "num_experts_per_tok": 2,
    "pad_token_id": 0,
}

# MLA attention: KV heads == attention heads (no grouped-query sharing), as in real DeepSeek.
_MLA = {
    "q_lora_rank": 16,
    "kv_lora_rank": 8,
    "qk_nope_head_dim": 8,
    "v_head_dim": 8,
    "num_key_value_heads": 4,
}
# Extra tiny-config settings per MoE type (on top of MOE), chosen so each builds and runs.
MOE_EXTRA: dict[str, dict[str, Any]] = {
    "qwen2_moe": {},
    "qwen3_moe": {},
    "qwen3_5_moe_text": QWEN3_5,
    "mixtral": {},
    "olmoe": {},
    "phimoe": {},
    "granitemoe": {},
    "granitemoeshared": {"shared_intermediate_size": 24},  # 2*24 != hidden: not square
    "gpt_oss": {  # transposed expert layout with bias
        "layer_types": ["sliding_attention", "full_attention", "sliding_attention"],
        "sliding_window": 4,
    },
    "deepseek_v2": {
        **_MLA,
        "qk_rope_head_dim": 4,
        "n_routed_experts": 4,
        "n_shared_experts": 1,
        "first_k_dense_replace": 1,
    },
    "deepseek_v3": {
        **_MLA,
        "qk_rope_head_dim": 8,
        "head_dim": 8,
        "rope_interleave": False,
        "n_routed_experts": 4,
        "n_shared_experts": 1,
        "first_k_dense_replace": 1,
        "n_group": 1,
        "topk_group": 1,
    },
}


def tiny_moe(model_type: str, seed: int = 0) -> PreTrainedModel:
    """Tiny MoE model of `model_type` (see MOE_EXTRA)."""
    return tiny_model(model_type, seed, **MOE, **MOE_EXTRA[model_type])


def tiny_model(model_type: str, seed: int = 0, **overrides: Any) -> PreTrainedModel:
    """Build a tiny eval-mode causal LM of `model_type` with random weights."""
    kwargs = {**COMMON, **overrides}
    config = AutoConfig.for_model(model_type, **kwargs)
    torch.manual_seed(seed)
    return AutoModelForCausalLM.from_config(config).eval()


GEMMA4: dict[str, Any] = {
    "hidden_size_per_layer_input": 0,  # as in gemma-4-12B: no per-layer-embedding writer
    "global_head_dim": 8,
    "num_global_key_value_heads": 2,
    "enable_moe_block": False,
}


class DigitTokenizer:
    """Whitespace-separated integers are token ids; just enough tokenizer API for modeling.py."""

    pad_token_id = 0
    eos_token_id = None

    def __call__(self, text: str, add_special_tokens: bool = False) -> dict[str, list[int]]:
        return {"input_ids": [int(t) for t in text.split()]}

    def batch_decode(self, ids: Any, skip_special_tokens: bool = True) -> list[str]:
        rows = ids.tolist() if hasattr(ids, "tolist") else ids
        return [" ".join(str(i) for i in row if i != self.pad_token_id) for row in rows]


def tiny_lm(model: PreTrainedModel) -> LM:
    """Wrap a tiny model as an LM with the digit tokenizer (pad id 0)."""
    layers = decoder_layers(model)
    d_model = model.get_input_embeddings().weight.shape[1]
    return LM(model, DigitTokenizer(), None, layers, len(layers), d_model, model.device, 0)
