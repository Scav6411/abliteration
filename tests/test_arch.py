import pytest
import torch
from transformers import AutoModelForCausalLM

from abliterate.arch import decoder_layers, norm_offset, resolve_writers, untie_embeddings
from tiny_models import GEMMA4, MOE, QWEN3_5, tiny_model, tiny_moe

SIMPLE = ["llama", "qwen2", "qwen3"]
GEMMA = ["gemma2", "gemma3_text"]


@pytest.mark.parametrize("model_type", SIMPLE)
def test_plain_writers(model_type):
    model = tiny_model(model_type)
    writers = resolve_writers(model)
    names = [w.name for w in writers]
    assert names[:2] == ["model.layers.0.self_attn.o_proj", "model.layers.0.mlp.down_proj"]
    assert len(writers) == 2 * len(decoder_layers(model))
    assert all(w.post_norm is None and w.offset == 0.0 for w in writers)
    assert writers[0].weight is model.model.layers[0].self_attn.o_proj.weight


@pytest.mark.parametrize("model_type", GEMMA)
def test_gemma_post_norms_and_offset(model_type):
    model = tiny_model(model_type)
    layer = model.model.layers[1]
    attn, mlp = resolve_writers(model)[2:4]
    assert attn.post_norm is layer.post_attention_layernorm
    assert mlp.post_norm is layer.post_feedforward_layernorm
    assert attn.offset == mlp.offset == 1.0


def test_qwen3_5_hybrid_layers():
    model = tiny_model("qwen3_5_text", **QWEN3_5)
    names = [w.name for w in resolve_writers(model)]
    assert names == [
        "model.layers.0.linear_attn.out_proj",
        "model.layers.0.mlp.down_proj",
        "model.layers.1.self_attn.o_proj",
        "model.layers.1.mlp.down_proj",
        "model.layers.2.linear_attn.out_proj",
        "model.layers.2.mlp.down_proj",
    ]


def test_norm_offset_matches_class_semantics():
    gemma = tiny_model("gemma2").model.layers[0].input_layernorm
    torch.nn.init.normal_(gemma.weight)
    before = gemma.weight.detach().clone()
    llama = tiny_model("llama").model.layers[0].input_layernorm
    qwen35 = tiny_model("qwen3_5_text", **QWEN3_5).model.layers[0].input_layernorm
    assert norm_offset(gemma) == 1.0  # (1 + w) in Gemma2RMSNorm
    assert norm_offset(llama) == 0.0  # plain w
    assert norm_offset(qwen35) == 1.0  # Qwen3_5RMSNorm is also (1 + w), but is a pre-norm
    assert torch.equal(gemma.weight, before)  # the probe runs on a copy


def test_moe_writers_include_experts_and_shared_expert():
    model = tiny_moe("qwen2_moe")
    names = [w.name for w in resolve_writers(model)]
    assert names[:3] == [
        "model.layers.0.self_attn.o_proj",
        "model.layers.0.mlp.experts.down_proj",
        "model.layers.0.mlp.shared_expert.down_proj",
    ]
    experts = resolve_writers(model)[1]
    assert experts.experts and not experts.transposed and experts.bias is None


def test_transposed_experts_with_bias():
    writer = next(w for w in resolve_writers(tiny_moe("gpt_oss")) if w.experts)
    assert writer.transposed and writer.bias is not None and writer.weight.ndim == 3


def test_writer_found_by_structure_not_name():
    names = [w.name for w in resolve_writers(tiny_moe("granitemoeshared"))]
    assert "model.layers.0.shared_mlp.output_linear" in names


def test_square_ffn_linear_is_ambiguous():
    model = tiny_model("granitemoeshared", **MOE, shared_intermediate_size=16)  # 2*16 == hidden
    with pytest.raises(NotImplementedError, match="square"):
        resolve_writers(model)


def test_layer_level_writer_rejected():
    model = tiny_model("gemma4_text", **{**GEMMA4, "hidden_size_per_layer_input": 8})
    with pytest.raises(NotImplementedError, match="directly on the layer"):
        resolve_writers(model)


def test_decoder_layers_unknown_layout_lists_children():
    model = tiny_model("llama")
    del model.model.layers
    with pytest.raises(NotImplementedError, match="top-level children"):
        decoder_layers(model)


def test_untie_noop_when_untied():
    model = tiny_model("llama", tie_word_embeddings=False)
    assert untie_embeddings(model) is False


@pytest.mark.parametrize("model_type", ["llama", "gemma2"])
def test_untie_round_trip_stays_untied(model_type, tmp_path):
    model = tiny_model(model_type, tie_word_embeddings=True)
    emb, head = model.get_input_embeddings(), model.get_output_embeddings()
    assert head.weight.data_ptr() == emb.weight.data_ptr()
    original_head = head.weight.detach().clone()
    assert untie_embeddings(model) is True
    assert model.config.tie_word_embeddings is False
    assert head.weight.data_ptr() != emb.weight.data_ptr()
    with torch.no_grad():
        emb.weight[0] += 3.0  # edit the input embedding only
    model.save_pretrained(tmp_path, safe_serialization=True)

    reloaded = AutoModelForCausalLM.from_pretrained(tmp_path)
    r_emb, r_head = reloaded.get_input_embeddings(), reloaded.get_output_embeddings()
    assert reloaded.config.tie_word_embeddings is False
    assert r_head.weight.data_ptr() != r_emb.weight.data_ptr()
    assert torch.equal(r_emb.weight, emb.weight)
    assert torch.equal(r_head.weight, original_head)
    assert not torch.equal(r_emb.weight, r_head.weight)


def test_untie_updates_text_config_when_present():
    model = tiny_model("gemma2", tie_word_embeddings=True)
    model.config.text_config = type("TC", (), {"tie_word_embeddings": True})()
    untie_embeddings(model)
    assert model.config.text_config.tie_word_embeddings is False
