"""PyTorch module hooks: directional ablation, activation addition and mean collection.

`ablation_hooks` is the activation-space twin of `apply.abliterate_model` (same writers, same
directions), so a hooked model and a weight-edited model compute the same function.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass

import torch
from torch import nn
from transformers import PreTrainedModel

from abliterate.arch import decoder_layers, resolve_writers
from abliterate.orthogonalize import writer_direction

EXPERTS_SUFFIX = ".down_proj"


@dataclass(frozen=True)
class Hook:
    """A PyTorch hook: a forward hook on `module`, or a forward-pre-hook (with kwargs)."""

    module: nn.Module
    fn: Callable
    pre: bool = False


@contextmanager
def hooks_active(hooks: Sequence[Hook]) -> Iterator[None]:
    """Register `hooks` for the duration of the block and always remove them."""
    handles = []
    try:
        for hook in hooks:
            if hook.pre:
                handles.append(hook.module.register_forward_pre_hook(hook.fn, with_kwargs=True))
            else:
                handles.append(hook.module.register_forward_hook(hook.fn))
        yield
    finally:
        for handle in handles:
            handle.remove()


def _caster(vec: torch.Tensor) -> Callable[[torch.Tensor], torch.Tensor]:
    """Return x -> vec cast to x's device and dtype, computed once per (device, dtype)."""
    cache: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}

    def cast(x: torch.Tensor) -> torch.Tensor:
        key = (x.device, x.dtype)
        if key not in cache:
            cache[key] = vec.to(device=x.device, dtype=x.dtype)
        return cache[key]

    return cast


def _projection_hook(u: torch.Tensor, alpha: float, name: str) -> Callable:
    """Forward hook y -> y - alpha u (u . y) on a module whose output is a tensor."""
    cast = _caster(u.detach().float())

    def fn(module: nn.Module, args: tuple, output: object) -> torch.Tensor:
        if not isinstance(output, torch.Tensor):
            raise TypeError(f"{name} ({type(module).__name__}) returned {type(output).__name__}")
        uc = cast(output)
        return output - alpha * (output @ uc)[..., None] * uc

    return fn


def ablation_hooks(
    model: PreTrainedModel, direction: torch.Tensor, alpha: float, edit_embeddings: bool
) -> list[Hook]:
    """Hooks mirroring `abliterate_model(..., preserve_norm=False)` in activation space.

    Linear writers: W' = W - alpha u u^T W, b' = b - alpha (u . b) u gives y' = y - alpha u (u . y),
    with u the post-norm direction where the writer feeds a post-norm. A fused experts module
    returns a routing-weighted sum of per-expert outputs, so projecting the sum edits every expert.
    `direction` is normalized here (candidate differences of means are not unit).
    """
    r = direction.detach().float()
    r = r / r.norm()
    hooks = []
    if edit_embeddings:
        emb = model.get_input_embeddings()
        hooks.append(Hook(emb, _projection_hook(r, alpha, "input embedding")))
    for writer in resolve_writers(model):
        path = writer.name.removesuffix(EXPERTS_SUFFIX) if writer.experts else writer.name
        fn = _projection_hook(writer_direction(writer, r), alpha, path)
        hooks.append(Hook(model.get_submodule(path), fn))
    return hooks


def layer_input(args: tuple, kwargs: dict) -> torch.Tensor:
    """The decoder layer's input hidden states, passed positionally or by keyword."""
    if args:
        return args[0]
    if "hidden_states" in kwargs:
        return kwargs["hidden_states"]
    raise KeyError(f"decoder layer called without hidden_states; kwargs: {sorted(kwargs)}")


def addition_hooks(model: PreTrainedModel, layer: int, vec: torch.Tensor) -> list[Hook]:
    """Pre-hook adding `vec` to the input of decoder layer `layer` at every position."""
    cast = _caster(vec.detach().float())

    def fn(module: nn.Module, args: tuple, kwargs: dict) -> tuple[tuple, dict]:
        x = layer_input(args, kwargs)
        x = x + cast(x)
        if args:
            return (x, *args[1:]), kwargs
        return args, {**kwargs, "hidden_states": x}

    return [Hook(decoder_layers(model)[layer], fn, pre=True)]


class MeanAccumulator:
    """Accumulates float32 CPU sums of each decoder layer's input at fixed positions."""

    def __init__(self, n_layers: int, positions: list[int]) -> None:
        self.n_layers = n_layers
        self.positions = positions
        self.sums: torch.Tensor | None = None  # [P, L, d]
        self.count = 0

    def _hook(self, layer: int) -> Callable:
        def fn(module: nn.Module, args: tuple, kwargs: dict) -> None:
            x = layer_input(args, kwargs)
            part = x[:, self.positions, :].detach().to(torch.float32).sum(dim=0).cpu()  # [P, d]
            if self.sums is None:
                self.sums = torch.zeros(len(self.positions), self.n_layers, part.shape[-1])
            self.sums[:, layer, :] += part
            if layer == 0:
                self.count += x.shape[0]

        return fn

    def hooks(self, layers: Sequence[nn.Module]) -> list[Hook]:
        """Read-only pre-hooks on `layers`; they never modify activations."""
        return [Hook(layer, self._hook(i), pre=True) for i, layer in enumerate(layers)]

    def mean(self) -> torch.Tensor:
        """Mean activation per (position, layer), shape [P, L, d]."""
        if self.sums is None or self.count == 0:
            raise RuntimeError("MeanAccumulator saw no activations")
        return self.sums / self.count
