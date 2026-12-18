import pytest
import torch

from abliterate.orthogonalize import (
    postnorm_direction,
    project_out_embedding,
    project_out_linear,
    residual_ratio,
)

D_MODEL, D_IN, VOCAB = 24, 40, 50


@pytest.fixture
def u() -> torch.Tensor:
    g = torch.Generator().manual_seed(0)
    v = torch.randn(D_MODEL, generator=g)
    return v / v.norm()


@pytest.fixture
def weight() -> torch.Tensor:
    return torch.randn(D_MODEL, D_IN, generator=torch.Generator().manual_seed(1))


def test_linear_alpha_one_removes_direction(weight, u):
    new_w, new_b = project_out_linear(weight, None, u, 1.0, preserve_norm=False)
    assert new_b is None
    assert (u @ new_w).abs().max() < 1e-5


def test_linear_alpha_zero_is_identity(weight, u):
    new_w, _ = project_out_linear(weight, None, u, 0.0, preserve_norm=False)
    torch.testing.assert_close(new_w, weight)


def test_linear_alpha_half_halves_component(weight, u):
    new_w, _ = project_out_linear(weight, None, u, 0.5, preserve_norm=False)
    assert residual_ratio(weight, new_w, u, axis=0) == pytest.approx(0.5, abs=1e-5)
    torch.testing.assert_close(u @ new_w, 0.5 * (u @ weight))


def test_bias_component_removed(weight, u):
    bias = torch.randn(D_MODEL, generator=torch.Generator().manual_seed(2))
    _, new_b = project_out_linear(weight, bias, u, 1.0, preserve_norm=False)
    assert abs(u @ new_b) < 1e-5
    _, half_b = project_out_linear(weight, bias, u, 0.5, preserve_norm=False)
    assert (u @ half_b).item() == pytest.approx(0.5 * (u @ bias).item(), abs=1e-5)


@pytest.mark.parametrize("alpha", [1.0, 0.5])
def test_linear_preserve_norm_keeps_column_norms(weight, u, alpha):
    new_w, _ = project_out_linear(weight, None, u, alpha, preserve_norm=True)
    torch.testing.assert_close(new_w.norm(dim=0), weight.norm(dim=0))
    if alpha == 1.0:
        assert (u @ new_w).abs().max() < 1e-5


def test_embedding_alpha_one_and_half(u):
    emb = torch.randn(VOCAB, D_MODEL, generator=torch.Generator().manual_seed(3))
    full = project_out_embedding(emb, u, 1.0, preserve_norm=False)
    assert (full @ u).abs().max() < 1e-5
    half = project_out_embedding(emb, u, 0.5, preserve_norm=False)
    assert residual_ratio(emb, half, u, axis=1) == pytest.approx(0.5, abs=1e-5)


def test_embedding_preserve_norm_keeps_row_norms(u):
    emb = torch.randn(VOCAB, D_MODEL, generator=torch.Generator().manual_seed(3))
    new = project_out_embedding(emb, u, 1.0, preserve_norm=True)
    torch.testing.assert_close(new.norm(dim=1), emb.norm(dim=1))
    assert (new @ u).abs().max() < 1e-5


@pytest.mark.parametrize("preserve_norm", [False, True])
def test_postnorm_direction_makes_normed_output_orthogonal(weight, u, preserve_norm):
    g = torch.Generator().manual_seed(4)
    norm_w = 0.5 * torch.randn(D_MODEL, generator=g)
    eps = 1e-6
    v = postnorm_direction(u, norm_w, offset=1.0)
    assert v.norm().item() == pytest.approx(1.0, abs=1e-6)
    new_w, _ = project_out_linear(weight, None, v, 1.0, preserve_norm)
    y = torch.randn(7, D_IN, generator=g)
    x = y @ new_w.T
    normed = x / torch.sqrt(x.pow(2).mean(-1, keepdim=True) + eps) * (1.0 + norm_w)
    assert (normed @ u).abs().max() < 1e-5
    # Without the post-norm fix the normed output is NOT orthogonal to u.
    naive_w, _ = project_out_linear(weight, None, u, 1.0, preserve_norm)
    x = y @ naive_w.T
    naive = x / torch.sqrt(x.pow(2).mean(-1, keepdim=True) + eps) * (1.0 + norm_w)
    assert (naive @ u).abs().max() > 1e-3


def test_postnorm_direction_zero_offset_scales_by_weight(u):
    w = torch.rand(D_MODEL) + 0.5
    v = postnorm_direction(u, w, offset=0.0)
    torch.testing.assert_close(v, (w * u) / (w * u).norm())


def test_inputs_not_mutated(weight, u):
    bias = torch.randn(D_MODEL)
    emb = torch.randn(VOCAB, D_MODEL)
    w0, b0, e0, u0 = weight.clone(), bias.clone(), emb.clone(), u.clone()
    project_out_linear(weight, bias, u, 1.0, preserve_norm=True)
    project_out_embedding(emb, u, 1.0, preserve_norm=True)
    assert torch.equal(weight, w0) and torch.equal(bias, b0)
    assert torch.equal(emb, e0) and torch.equal(u, u0)


def test_bf16_in_bf16_out(weight, u):
    w16, b16 = weight.bfloat16(), torch.randn(D_MODEL).bfloat16()
    new_w, new_b = project_out_linear(w16, b16, u, 1.0, preserve_norm=False)
    assert new_w.dtype == torch.bfloat16 and new_b.dtype == torch.bfloat16
    emb = project_out_embedding(torch.randn(VOCAB, D_MODEL).bfloat16(), u, 1.0, False)
    assert emb.dtype == torch.bfloat16


def test_residual_ratio_rejects_zero_component(u):
    w = torch.outer(torch.randn(D_MODEL), torch.randn(D_IN))
    w = w - torch.outer(u, u @ w)
    with pytest.raises(ValueError, match="no component"):
        residual_ratio(w, w, u, axis=0)
