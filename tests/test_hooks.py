"""Hook tests on tiny random models: ablation math, addition, cleanup, mean accumulation."""

import pytest
import torch

from abliterate.hooks import (
    Hook,
    MeanAccumulator,
    ablation_hooks,
    addition_hooks,
    hooks_active,
)
from abliterate.modeling import forward_logits, generate_completions, left_pad
from test_apply import random_direction
from tiny_models import tiny_lm, tiny_model


@pytest.fixture
def model():
    return tiny_model("llama")


def hook_counts(model) -> int:
    return sum(len(m._forward_hooks) + len(m._forward_pre_hooks) for m in model.modules())


def batch(lm, lengths=(4, 7)):
    g = torch.Generator().manual_seed(0)
    seqs = [torch.randint(1, 100, (n,), generator=g).tolist() for n in lengths]
    return left_pad(seqs, lm.pad_id, lm.device)


def test_ablation_makes_every_writer_output_orthogonal(model) -> None:
    lm = tiny_lm(model)
    r = random_direction(32)
    worst: list[float] = []
    probes = [
        Hook(m, lambda mod, args, out: worst.append((out @ r).abs().max().item()))
        for name, m in model.named_modules()
        if name.endswith(("o_proj", "down_proj")) or name == "model.embed_tokens"
    ]
    ids, mask = batch(lm)
    with hooks_active([*ablation_hooks(model, r, 1.0, True), *probes]):
        # the probes were registered after the ablation hooks, so they see the edited outputs
        model(input_ids=ids, attention_mask=mask)
    assert len(worst) == 1 + 2 * model.config.num_hidden_layers
    assert max(worst) < 1e-5


def test_ablation_hook_math_and_alpha(model) -> None:
    r = random_direction(32)
    x = torch.randn(2, 3, 32)
    hook = ablation_hooks(model, 5 * r, 0.5, edit_embeddings=True)[0]  # input is normalized
    assert hook.module is model.get_input_embeddings() and not hook.pre
    y = hook.fn(hook.module, (), x)
    assert torch.allclose(y, x - 0.5 * (x @ r)[..., None] * r, atol=1e-5)


def test_ablation_hooks_cover_embedding_and_writers(model) -> None:
    n = model.config.num_hidden_layers
    assert len(ablation_hooks(model, random_direction(32), 1.0, True)) == 1 + 2 * n
    hooks = ablation_hooks(model, random_direction(32), 1.0, False)
    assert len(hooks) == 2 * n
    assert model.get_input_embeddings() not in [h.module for h in hooks]


def test_ablation_hook_casts_to_output_dtype_and_caches(model) -> None:
    hook = ablation_hooks(model, random_direction(32), 0.5, True)[0]
    assert hook.fn(hook.module, (), torch.randn(1, 2, 32, dtype=torch.bfloat16)).dtype == (
        torch.bfloat16
    )
    assert hook.fn(hook.module, (), torch.randn(1, 2, 32)).dtype == torch.float32


def test_ablation_hook_rejects_non_tensor_output(model) -> None:
    hook = ablation_hooks(model, random_direction(32), 1.0, True)[0]
    with pytest.raises(TypeError, match="input embedding"):
        hook.fn(hook.module, (), (torch.zeros(1, 2, 32),))


def test_addition_hook_positional_and_keyword_hidden_states(model) -> None:
    vec = torch.arange(32, dtype=torch.float32)
    (hook,) = addition_hooks(model, 1, vec)
    assert hook.pre and hook.module is model.model.layers[1]
    x = torch.zeros(1, 2, 32)
    args, kwargs = hook.fn(hook.module, (x, "other"), {"k": 1})
    assert torch.equal(args[0], vec.expand(1, 2, 32)) and args[1] == "other" and kwargs == {"k": 1}
    args, kwargs = hook.fn(hook.module, (), {"hidden_states": x, "k": 1})
    assert args == () and torch.equal(kwargs["hidden_states"], vec.expand(1, 2, 32))
    with pytest.raises(KeyError, match="hidden_states"):
        hook.fn(hook.module, (), {})


def test_addition_hook_equals_adding_to_embeddings_for_layer_zero(model) -> None:
    lm = tiny_lm(model)
    vec = torch.randn(32)
    ids, mask = batch(lm)
    added = forward_logits(lm, ids, mask, addition_hooks(model, 0, vec), keep=1)
    emb_add = Hook(model.get_input_embeddings(), lambda m, a, out: out + vec)
    reference = forward_logits(lm, ids, mask, [emb_add], keep=1)
    assert torch.allclose(added, reference, atol=1e-6)
    assert not torch.allclose(added, forward_logits(lm, ids, mask, [], keep=1), atol=1e-3)


def test_hooks_removed_after_context_even_on_exception(model) -> None:
    hooks = ablation_hooks(model, random_direction(32), 1.0, True) + addition_hooks(
        model, 1, torch.zeros(32)
    )
    with hooks_active(hooks):
        assert hook_counts(model) == len(hooks)
    assert hook_counts(model) == 0
    with pytest.raises(RuntimeError, match="boom"), hooks_active(hooks):
        raise RuntimeError("boom")
    assert hook_counts(model) == 0


def test_hooks_removed_when_registration_fails(model) -> None:
    bad = Hook(object(), lambda *a: None)  # type: ignore[arg-type]
    with (
        pytest.raises(AttributeError),
        hooks_active([*addition_hooks(model, 0, torch.zeros(32)), bad]),
    ):
        pass
    assert hook_counts(model) == 0


def test_mean_accumulator_matches_hidden_states(model) -> None:
    lm = tiny_lm(model)
    ids = torch.randint(1, 100, (3, 6), generator=torch.Generator().manual_seed(2))
    mask = torch.ones_like(ids)
    positions = [-2, -1]
    acc = MeanAccumulator(lm.n_layers, positions)
    forward_logits(lm, ids, mask, acc.hooks(lm.layers), keep=1)
    forward_logits(lm, ids[:1], mask[:1], acc.hooks(lm.layers), keep=1)
    with torch.no_grad():
        hs = model(input_ids=ids, output_hidden_states=True).hidden_states
    assert len(hs) == lm.n_layers + 1
    layer_inputs = torch.stack(hs[: lm.n_layers], dim=0)  # [L, B, T, d]; the last entry is normed
    total = layer_inputs[:, :, positions].sum(1) + layer_inputs[:, :1, positions].sum(1)
    expected = (total / 4).permute(1, 0, 2)  # [P, L, d]
    assert acc.count == 4
    assert acc.mean().dtype == torch.float32 and acc.mean().shape == (2, lm.n_layers, 32)
    assert torch.allclose(acc.mean(), expected, atol=1e-5)


def test_mean_accumulator_without_data_raises() -> None:
    with pytest.raises(RuntimeError, match="no activations"):
        MeanAccumulator(2, [-1]).mean()


def test_hooks_fire_during_kv_cached_generation(model) -> None:
    lm = tiny_lm(model)
    seen: list[int] = []
    probe = Hook(model.model.layers[0], lambda m, a, kw: seen.append(a[0].shape[1]), pre=True)
    generate_completions(lm, ["1 2 3 4 5"], max_new_tokens=4, batch_size=1, hooks=[probe])
    assert seen == [5, 1, 1, 1] and hook_counts(model) == 0
