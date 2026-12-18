"""Locate the weights that write to the residual stream in a plain HF decoder model.

Writers are the attention output projection and every feed-forward output: a dense MLP's
`down_proj`, shared experts, and the fused expert tensors of MoE blocks (transformers 5 stores
experts as one [n_experts, ...] parameter and records its layout on the module).
"""

from __future__ import annotations

import copy
import logging
from dataclasses import dataclass

import torch
from torch import nn
from transformers import PreTrainedModel

logger = logging.getLogger(__name__)


@dataclass
class Writer:
    """A weight whose output is added to the residual stream (optionally via a post-norm).

    `weight` is a Linear weight [d_model, d_in], or for `experts=True` a fused expert tensor
    [n_experts, d_model, d_ff] (`transposed=False`) or [n_experts, d_ff, d_model] (`True`).
    `bias` is [d_model] or [n_experts, d_model].
    """

    name: str
    weight: nn.Parameter
    bias: nn.Parameter | None
    post_norm: nn.Module | None
    offset: float
    experts: bool = False
    transposed: bool = False


def decoder_layers(model: PreTrainedModel) -> nn.ModuleList:
    """Return the text decoder's layer list (multimodal or plain layout)."""
    for path in ("model.language_model.layers", "model.layers"):
        obj: object = model
        for part in path.split("."):
            obj = getattr(obj, part, None)
            if obj is None:
                break
        if isinstance(obj, nn.ModuleList):
            return obj
    children = [name for name, _ in model.named_children()]
    raise NotImplementedError(
        f"{type(model).__name__}: no decoder layers at model.language_model.layers or "
        f"model.layers; top-level children: {children}"
    )


def _layers_prefix(model: PreTrainedModel) -> str:
    """Dotted path of the layer list, for naming writers."""
    layers = decoder_layers(model)
    for name, module in model.named_modules():
        if module is layers:
            return name
    raise AssertionError("decoder layers are not reachable via named_modules")


def norm_offset(norm: nn.Module) -> float:
    """Return the constant added to `norm.weight` in its scale: 1.0 (Gemma-style) or 0.0.

    Probed behaviourally on a zero-weight copy: output ~ 0 means plain `w`; output equal to the
    unit-RMS input means `(1 + w)`. Anything else is rejected.
    """
    probe = copy.deepcopy(norm).float().cpu()
    dim = probe.weight.shape[0]
    x = torch.randn(1, dim)
    with torch.no_grad():
        probe.weight.zero_()
        y = probe(x)
    unit = x / x.pow(2).mean().sqrt()
    if torch.allclose(y, unit, atol=1e-3):
        return 1.0
    if torch.allclose(y, torch.zeros_like(y), atol=1e-6):
        return 0.0
    raise NotImplementedError(f"{type(norm).__name__}: cannot infer weight offset of the norm")


ATTN_CHILDREN = ("self_attn", "linear_attn")


def _expert_writer(name: str, module: nn.Module, d_model: int) -> Writer:
    """Writer for a transformers fused-experts module (reads its layout flags)."""
    if getattr(module, "has_post_expert_norm", False):
        raise NotImplementedError(f"{name}: experts with a per-expert output norm")
    weight, transposed = module.down_proj, bool(module.is_transposed)
    if weight.ndim != 3 or weight.shape[2 if transposed else 1] != d_model:
        raise NotImplementedError(
            f"{name}: unexpected expert down_proj shape {tuple(weight.shape)} "
            f"(transposed={transposed}, d_model={d_model})"
        )
    bias = getattr(module, "down_proj_bias", None) if module.has_bias else None
    return Writer(f"{name}.down_proj", weight, bias, None, 0.0, True, transposed)


def _is_experts(module: nn.Module) -> bool:
    return hasattr(module, "is_transposed") and isinstance(
        getattr(module, "down_proj", None), nn.Parameter
    )


def _ffn_writers(layer: nn.Module, prefix: str, d_model: int) -> list[Writer]:
    """Every feed-forward writer in one layer: Linear outputs of width d_model, plus experts.

    Found by structure, not by name (dense `down_proj`, shared experts, Granite's
    `output_linear`, ...). Raises on layouts it cannot edit safely.
    """
    writers: list[Writer] = []
    for child_name, child in layer.named_children():
        if child_name in ATTN_CHILDREN:
            continue
        if isinstance(child, nn.Linear) and child.out_features == d_model:
            raise NotImplementedError(
                f"{prefix}.{child_name}: Linear writer directly on the layer (e.g. a per-layer "
                "input projection with its own norm) is not supported"
            )
        experts_done: list[str] = []
        for name, sub in child.named_modules(prefix=f"{prefix}.{child_name}"):
            if any(name.startswith(e + ".") for e in experts_done):
                continue
            if _is_experts(sub):
                writers.append(_expert_writer(name, sub, d_model))
                experts_done.append(name)
            elif isinstance(sub, nn.Linear) and sub.out_features == d_model:
                if sub.in_features == d_model:
                    raise NotImplementedError(
                        f"{name}: square [d_model, d_model] feed-forward Linear; cannot tell a "
                        "writer from a reader"
                    )
                writers.append(Writer(name, sub.weight, sub.bias, None, 0.0))
            elif any(p.ndim >= 3 for p in sub.parameters(recurse=False)):
                raise NotImplementedError(
                    f"{name}: unrecognized fused weight in {type(sub).__name__}"
                )
    return writers


def _post_norms(layer: nn.Module, idx: int, children: list[str]) -> tuple:
    """(attention post-norm, feed-forward post-norm) or (None, None) for pre-norm layers."""
    # A `post_feedforward_layernorm` marks the post-norm layout (Gemma 2-4 sandwich norms;
    # OLMo 2/3 and EXAONE 4 post-norm only): there `post_attention_layernorm` normalizes the
    # attention output before the residual add. Without it (Llama-style pre-norm),
    # `post_attention_layernorm` is the MLP's *input* norm and must not be treated as a post-norm.
    if any(c.startswith("post_feedforward_layernorm_") for c in children):
        raise NotImplementedError(
            f"layer {idx}: several feed-forward post-norms (parallel dense + MoE paths): {children}"
        )
    if not hasattr(layer, "post_feedforward_layernorm"):
        return None, None
    attn_norm = getattr(layer, "post_attention_layernorm", None)
    if attn_norm is None:
        raise NotImplementedError(
            f"layer {idx}: post_feedforward_layernorm without post_attention_layernorm: {children}"
        )
    return attn_norm, layer.post_feedforward_layernorm


def _with_norm(writer: Writer, norm: nn.Module | None) -> Writer:
    writer.post_norm = norm
    writer.offset = norm_offset(norm) if norm is not None else 0.0
    return writer


def _layer_writers(layer: nn.Module, idx: int, prefix: str, d_model: int) -> list[Writer]:
    """Resolve the attention and feed-forward writers of one decoder layer."""
    children = [name for name, _ in layer.named_children()]
    attn_names = [n for n in ("self_attn.o_proj", "linear_attn.out_proj") if _has(layer, n)]
    if len(attn_names) != 1:
        raise NotImplementedError(
            f"layer {idx}: expected exactly one of self_attn.o_proj / linear_attn.out_proj, "
            f"found {attn_names}; children: {children}"
        )
    attn_norm, ffn_norm = _post_norms(layer, idx, children)
    layer_prefix = f"{prefix}.{idx}"
    attn = layer.get_submodule(attn_names[0])
    writers = [Writer(f"{layer_prefix}.{attn_names[0]}", attn.weight, attn.bias, None, 0.0)]
    ffn = _ffn_writers(layer, layer_prefix, d_model)
    if not ffn:
        raise NotImplementedError(
            f"layer {idx}: no feed-forward writer found; children: {children}"
        )
    # A post-norm after a sum of writers (experts + shared expert) is still one linear map of
    # that sum, so every feed-forward writer is edited against the same post-norm direction.
    return [_with_norm(writers[0], attn_norm), *(_with_norm(w, ffn_norm) for w in ffn)]


def _has(module: nn.Module, dotted: str) -> bool:
    try:
        module.get_submodule(dotted)
    except AttributeError:
        return False
    return True


def resolve_writers(model: PreTrainedModel) -> list[Writer]:
    """List every residual-stream writer (attention output, dense/shared MLP, experts)."""
    prefix = _layers_prefix(model)
    d_model = model.get_input_embeddings().weight.shape[1]
    writers: list[Writer] = []
    for idx, layer in enumerate(decoder_layers(model)):
        writers.extend(_layer_writers(layer, idx, prefix, d_model))
    n_norm = sum(w.post_norm is not None for w in writers)
    n_exp = sum(w.experts for w in writers)
    logger.info(
        "resolved %d writers (%d expert tensors, %d behind post-norms)", len(writers), n_exp, n_norm
    )
    return writers


def untie_embeddings(model: PreTrainedModel) -> bool:
    """Give lm_head its own copy of the embedding if they share storage; return True if untied."""
    emb = model.get_input_embeddings()
    head = model.get_output_embeddings()
    if head is None or head.weight.data_ptr() != emb.weight.data_ptr():
        return False
    head.weight = nn.Parameter(emb.weight.detach().clone())
    model.config.tie_word_embeddings = False
    text_config = getattr(model.config, "text_config", None)
    if text_config is not None:
        text_config.tie_word_embeddings = False
    logger.info("untied lm_head from the input embedding (tie_word_embeddings=False)")
    return True
