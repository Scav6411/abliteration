import json
import logging

import pytest
import torch
from transformers import AutoModelForCausalLM

from abliterate.apply import METADATA_FILE, _prepare_model_dir, abliterate_model, stage_apply
from abliterate.artifacts import MODEL_DIR, Direction, save_direction
from abliterate.config import load_config, run_dir
from tiny_models import GEMMA4, MOE_EXTRA, QWEN3_5, tiny_model, tiny_moe

MODELS = [
    ("llama", {}),
    ("llama", {"tie_word_embeddings": True}),
    ("gemma2", {}),
    ("qwen3_5_text", QWEN3_5),
    ("gemma4_text", GEMMA4),  # sandwich norms + layer_scalar
    ("olmo3", {}),  # post-norm only (no pre-norm)
    ("phi3", {"pad_token_id": 0}),
    ("granite", {}),  # embedding/residual multipliers
    ("smollm3", {"pad_token_id": 0}),
    ("hunyuan_v1_dense", {}),
    ("exaone4", {}),
]


def residual_states(model, input_ids) -> list[torch.Tensor]:
    """Residual stream after the embedding and after every decoder layer (pre final norm)."""
    layers = model.model.layers
    captured: list[torch.Tensor] = []
    hooks = [
        layer.register_forward_hook(
            lambda m, i, o: captured.append(o[0] if isinstance(o, tuple) else o)
        )
        for layer in layers
    ]
    try:
        with torch.no_grad():
            out = model(input_ids, output_hidden_states=True)
    finally:
        for h in hooks:
            h.remove()
    # transformers 5.x: hidden_states[0] is the embedding output, [i] the output of layer i-1,
    # and the LAST entry is already passed through the final norm, so use the hook for it.
    assert len(out.hidden_states) == len(layers) + 1
    return [out.hidden_states[0], *captured]


def random_direction(d: int, seed: int = 7) -> torch.Tensor:
    v = torch.randn(d, generator=torch.Generator().manual_seed(seed))
    return v / v.norm()


def _perturb_norms(model) -> None:
    with torch.no_grad():  # make post-norm weights non-trivial
        for p in model.parameters():
            if p.ndim == 1:
                p.add_(0.3 * torch.randn_like(p))


def _assert_stream_orthogonal(model, preserve_norm: bool) -> dict:
    r = random_direction(model.config.hidden_size)
    ids = torch.randint(0, 100, (2, 9), generator=torch.Generator().manual_seed(1))
    before = residual_states(model, ids)
    assert all((h @ r).abs().max() > 1e-2 for h in before)  # the check is not vacuous
    stats = abliterate_model(model, r, 1.0, preserve_norm, edit_embeddings=True)
    for i, h in enumerate(residual_states(model, ids)):
        scale = h.abs().max().clamp_min(1.0)
        assert (h @ r).abs().max() / scale < 1e-4, f"residual state {i} not orthogonal to r"
    assert stats["max_ratio"] < 1e-3
    return stats


@pytest.mark.parametrize(("model_type", "extra"), MODELS)
@pytest.mark.parametrize("preserve_norm", [False, True])
def test_alpha_one_makes_every_residual_state_orthogonal(model_type, extra, preserve_norm):
    model = tiny_model(model_type, **extra)
    _perturb_norms(model)
    tied = model.config.tie_word_embeddings
    stats = _assert_stream_orthogonal(model, preserve_norm)
    assert stats["n_writers"] == 2 * model.config.num_hidden_layers
    assert stats["untied"] is tied


@pytest.mark.parametrize("model_type", list(MOE_EXTRA))
@pytest.mark.parametrize("preserve_norm", [False, True])
def test_moe_every_residual_state_orthogonal(model_type, preserve_norm):
    """Every expert (and shared expert) is edited, so any routing keeps the stream orthogonal."""
    model = tiny_moe(model_type)
    _perturb_norms(model)
    stats = _assert_stream_orthogonal(model, preserve_norm)
    assert stats["n_expert_tensors"] >= 1


def test_standard_alpha_half_ratio_and_stats():
    model = tiny_model("gemma2")
    r = random_direction(model.config.hidden_size)
    stats = abliterate_model(model, r, 0.5, False, edit_embeddings=True)
    assert stats["max_ratio"] == pytest.approx(0.5, abs=1e-3)
    assert stats["max_ratio_error"] < 1e-3


def test_without_embedding_edit_embedding_untouched():
    model = tiny_model("llama")
    emb = model.get_input_embeddings().weight.detach().clone()
    abliterate_model(model, random_direction(32), 1.0, False, edit_embeddings=False)
    assert torch.equal(model.get_input_embeddings().weight, emb)


def test_lm_head_not_edited_when_untying():
    model = tiny_model("llama", tie_word_embeddings=True)
    head = model.get_output_embeddings().weight.detach().clone()
    abliterate_model(model, random_direction(32), 1.0, False, edit_embeddings=True)
    assert torch.equal(model.get_output_embeddings().weight, head)
    assert not torch.equal(model.get_input_embeddings().weight, head)


def test_bf16_model_verifies():
    model = tiny_model("gemma2").to(torch.bfloat16)
    stats = abliterate_model(model, random_direction(32), 1.0, False, edit_embeddings=True)
    assert stats["max_ratio"] < 1e-3
    assert stats["max_stored_ratio_error"] < 0.1  # bf16 rounding of the stored weights
    assert model.model.layers[0].self_attn.o_proj.weight.dtype == torch.bfloat16


def test_wrong_direction_size_fails_loudly():
    model = tiny_model("llama")
    with pytest.raises(ValueError, match="d=16"):
        abliterate_model(model, random_direction(16), 1.0, False, edit_embeddings=True)


def test_verification_failure_raises(monkeypatch):
    model = tiny_model("llama")
    monkeypatch.setattr("abliterate.apply.RATIO_TOL", -1.0)
    with pytest.raises(RuntimeError, match="verification failed"):
        abliterate_model(model, random_direction(32), 1.0, False, edit_embeddings=True)


def test_prepare_model_dir(tmp_path, caplog):
    missing = tmp_path / "model"
    _prepare_model_dir(missing)  # absent: fine
    missing.mkdir()
    _prepare_model_dir(missing)  # empty: fine
    (missing / "foreign.txt").write_text("x")
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        _prepare_model_dir(missing)
    (missing / METADATA_FILE).write_text(json.dumps({}))
    with caplog.at_level(logging.WARNING):
        _prepare_model_dir(missing)
    assert not missing.exists()
    assert "overwriting" in caplog.text


class FakeTokenizer:
    def save_pretrained(self, path) -> None:
        (path / "tokenizer.json").write_text("{}")


def make_cfg(tmp_path, method: str):
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(
        f"run: {{name: t, output_dir: {tmp_path / 'runs'}}}\n"
        "model: {name: tiny}\n"
        f"ablation: {{method: {method}, alpha: 1.0}}\n"
    )
    return load_config(cfg_path, [])


def test_stage_apply_saves_reloadable_model(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "abliterate.apply.load_hf", lambda n, c: (tiny_model("gemma2"), FakeTokenizer(), None)
    )
    cfg = make_cfg(tmp_path, "norm_preserving")
    out = run_dir(cfg)
    r = random_direction(32)
    save_direction(Direction(r, layer=2, position=-1, model="tiny", revision=None), out)

    stage_apply(cfg)
    model_dir = out / MODEL_DIR
    meta = json.loads((model_dir / METADATA_FILE).read_text())
    assert meta["method"] == "norm_preserving" and meta["layer"] == 2 and meta["model"] == "tiny"
    assert meta["stats"]["untied"] is True and len(meta["direction_sha256"]) == 64
    assert (model_dir / "model.safetensors").is_file() and (model_dir / "tokenizer.json").is_file()
    reloaded = AutoModelForCausalLM.from_pretrained(model_dir)
    assert reloaded.config.tie_word_embeddings is False
    emb = reloaded.get_input_embeddings().weight
    assert (emb @ r).abs().max() < 1e-5
    assert not torch.equal(emb, reloaded.get_output_embeddings().weight)

    stage_apply(cfg)  # earlier abliteration output may be overwritten


def test_stage_apply_hooks_writes_nothing(tmp_path):
    cfg = make_cfg(tmp_path, "hooks")
    stage_apply(cfg)
    assert not (run_dir(cfg) / MODEL_DIR).exists()
