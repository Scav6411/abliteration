"""Pure tensor math for removing a direction from weights that write to the residual stream."""

from __future__ import annotations

import torch

from abliterate.arch import Writer

_TINY = 1e-30


def _rescale(new: torch.Tensor, old: torch.Tensor, dim: int) -> torch.Tensor:
    """Scale `new` along `dim` (a vector-norm axis) so its norms match those of `old`."""
    old_norm = old.norm(dim=dim, keepdim=True)
    new_norm = new.norm(dim=dim, keepdim=True).clamp_min(_TINY)
    return new * (old_norm / new_norm)


def project_out_linear(
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    u: torch.Tensor,
    alpha: float,
    preserve_norm: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Return W' = W - alpha u (u^T W) and b' = b - alpha (u.b) u for W of shape [d_model, d_in].

    With preserve_norm each column of W' (one input feature's write vector) is rescaled to its
    original norm. Computed in float32, returned in the input dtype; inputs are not mutated.
    """
    w = weight.float()
    u = u.float().to(w.device)
    new_w = w - alpha * torch.outer(u, u @ w)
    if preserve_norm:
        new_w = _rescale(new_w, w, dim=0)
    new_b = None
    if bias is not None:
        b = bias.float()
        new_b = (b - alpha * (u @ b) * u).to(bias.dtype)
    return new_w.to(weight.dtype), new_b


def project_out_embedding(
    emb: torch.Tensor, u: torch.Tensor, alpha: float, preserve_norm: bool
) -> torch.Tensor:
    """Return E' = E - alpha (E u) u^T for E of shape [V, d_model]; preserve_norm rescales rows."""
    e = emb.float()
    u = u.float().to(e.device)
    new_e = e - alpha * torch.outer(e @ u, u)
    if preserve_norm:
        new_e = _rescale(new_e, e, dim=1)
    return new_e.to(emb.dtype)


def postnorm_direction(r: torch.Tensor, norm_weight: torch.Tensor, offset: float) -> torch.Tensor:
    """Return normalize((offset + w) * r): the pre-norm direction whose removal makes the
    post-norm output orthogonal to r.

    A post-norm computes y = x / rms(x) * (offset + w), so y . r = 0 iff x . ((offset + w) * r) = 0.
    """
    v = (offset + norm_weight.float().to(r.device)) * r.float()
    norm = v.norm()
    if norm == 0:
        raise ValueError("post-norm scaling annihilates the direction (all (offset + w) r == 0)")
    return v / norm


def writer_direction(writer: Writer, r: torch.Tensor) -> torch.Tensor:
    """Direction to remove from `writer`'s output: r, or its post-norm pre-image if it has one.

    Shared by the weight edit and the activation hooks so the two cannot diverge.
    """
    if writer.post_norm is None:
        return r
    return postnorm_direction(r, writer.post_norm.weight.detach(), writer.offset)


def residual_ratio(before: torch.Tensor, after: torch.Tensor, u: torch.Tensor, axis: int) -> float:
    """Return ||component of `after` along u|| / ||same for `before`||, in float32.

    `axis` is the d_model axis: 0 for linear weights [d_model, d_in] (u^T W), 1 for embeddings
    [V, d_model] (E u).
    """
    u = u.float().to(before.device)

    def component(x: torch.Tensor) -> torch.Tensor:
        x = x.float()
        return u @ x if axis == 0 else x @ u

    denom = component(before).norm().item()
    if denom <= 1e-6 * before.float().norm().item():
        raise ValueError("original weight has no component along u; nothing to verify")
    return component(after).norm().item() / denom
