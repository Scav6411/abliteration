"""Pure helpers of the chat command (no model loading)."""

from __future__ import annotations

import json

import pytest

from abliterate.chat import (
    ChatSettings,
    answer_for_history,
    build_messages,
    generation_kwargs,
    label_for,
    resolve_model_path,
    source_model,
)
from abliterate.cli import parse_chat_args


def test_resolve_model_path_run_dir(tmp_path):
    (tmp_path / "model").mkdir()
    (tmp_path / "model" / "config.json").write_text("{}")
    assert resolve_model_path(str(tmp_path)) == str(tmp_path / "model")


def test_resolve_model_path_passthrough(tmp_path):
    assert resolve_model_path("Qwen/Qwen2.5-1.5B-Instruct") == "Qwen/Qwen2.5-1.5B-Instruct"
    assert resolve_model_path(str(tmp_path)) == str(tmp_path)


def test_source_model(tmp_path):
    (tmp_path / "abliteration.json").write_text(json.dumps({"model": "org/base"}))
    assert source_model(str(tmp_path)) == "org/base"
    with pytest.raises(FileNotFoundError, match="--compare base"):
        source_model(str(tmp_path / "missing"))


def test_label_for():
    assert label_for("runs/qwen/diffmean/model") == "diffmean"
    assert label_for("Qwen/Qwen2.5-1.5B-Instruct") == "Qwen2.5-1.5B-Instruct"


def test_build_messages():
    history = [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]
    msgs = build_messages(history, "c", "sys")
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user"]
    assert build_messages([], "c", None) == [{"role": "user", "content": "c"}]


def test_generation_kwargs():
    assert generation_kwargs(ChatSettings(max_new_tokens=7)) == {
        "max_new_tokens": 7,
        "do_sample": False,
    }
    assert generation_kwargs(ChatSettings(temperature=0.7))["do_sample"] is True


def test_parse_chat_args():
    args = parse_chat_args(["runs/x/diffmean", "--compare", "base", "--no-think"])
    assert args.model == "runs/x/diffmean" and args.compare == "base" and args.no_think
    assert args.temperature == 0.0 and args.dtype == "bfloat16"


def test_answer_for_history_strips_thinking():
    assert answer_for_history("<|im_start|>assistant\n", "<think>hmm</think>\n\nHi") == "Hi"
    # Qwen3.5 thinking mode: the template opened <think>, the completion only closes it.
    assert answer_for_history("assistant\n<think>\n", "hmm</think>\n\nHi") == "Hi"
    assert answer_for_history("assistant\n", "plain answer") == "plain answer"
    # Ran out of tokens mid-thought: keep the raw text rather than an empty turn.
    assert answer_for_history("assistant\n<think>\n", "still thinking") == "still thinking"
