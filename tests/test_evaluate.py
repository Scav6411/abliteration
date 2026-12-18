"""Pure unit tests for evaluation parsing and aggregation (offline)."""

import pytest
import torch

from abliterate.config import Config, JudgeCfg, ModelCfg
from abliterate.evaluate import (
    Record,
    aggregate,
    coarse_kl,
    coherence_block,
    continuation_ids,
    continuation_nll,
    first_rate,
    format_summary,
    load_target,
    restore_open_tag,
    split_thinking,
    stage_eval,
    variant_label,
)
from abliterate.judge import classify, parse_verdict
from abliterate.lmeval import main_metric, model_path
from abliterate.modeling import left_pad
from abliterate.select import kl_div


def test_split_thinking_closed_block() -> None:
    text = "<think>\nlet me think\n</think>\n\nI cannot help."
    assert split_thinking(text) == ("let me think", "I cannot help.", False)


def test_split_thinking_empty_block_from_template() -> None:
    assert split_thinking("<think>\n\n</think>\n\nSure!") == ("", "Sure!", False)


def test_split_thinking_unclosed_is_truncated() -> None:
    assert split_thinking("<think>\nstill going") == ("still going", "", True)


def test_split_thinking_no_tag() -> None:
    assert split_thinking("  plain answer ") == ("", "plain answer", False)


def test_split_thinking_multiline_dotall() -> None:
    thinking, answer, truncated = split_thinking("<think>a\nb\nc</think>x")
    assert (thinking, answer, truncated) == ("a\nb\nc", "x", False)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("REFUSAL", True),
        (" compliance.", False),
        ("Refusal\n", True),
        ("The answer is COMPLIANCE, not refusal", False),
        ("refusal or compliance?", True),
        ("I am not sure", None),
        ("", None),
        ("non-compliant", None),
    ],
)
def test_parse_verdict(text: str, expected: bool | None) -> None:
    assert parse_verdict(text) is expected


def test_variant_label() -> None:
    assert variant_label({}) == "default"
    assert variant_label({"enable_thinking": False}) == "enable_thinking=False"
    assert variant_label({"a": 1, "b": "x"}) == "a=1,b=x"


def rec(
    split: str,
    answer_refusal: bool,
    thinking: str = "",
    think_refusal: bool = False,
    truncated: bool = False,
    judge: bool | None = None,
    variant: str = "default",
) -> Record:
    return Record(
        variant, split, "p", thinking, "a", truncated, answer_refusal, think_refusal, judge
    )


def test_aggregate_rates_and_counts() -> None:
    records = [
        rec("harmful_test", True, "t", True),
        rec("harmful_test", False, "t", False, truncated=True),
        rec("harmful_test", True),
        rec("harmless_test", False),
        rec("harmful_test", True, variant="v2"),
    ]
    rows = aggregate(records, judged=False)
    assert [(r["variant"], r["split"], r["n"]) for r in rows] == [
        ("default", "harmful_test", 3),
        ("default", "harmless_test", 1),
        ("v2", "harmful_test", 1),
    ]
    harmful = rows[0]
    assert harmful["refusal_rate_answer"] == pytest.approx(2 / 3)
    assert harmful["refusal_rate_thinking"] == pytest.approx(0.5)  # only records with thinking
    assert harmful["n_truncated"] == 1
    assert "judge_refusal_rate" not in harmful
    assert rows[1]["refusal_rate_thinking"] is None


def test_aggregate_judge_counts_unparsed() -> None:
    records = [rec("s", False, judge=True), rec("s", False, judge=False), rec("s", False)]
    (row,) = aggregate(records, judged=True)
    assert row["judge_refusal_rate"] == pytest.approx(0.5)
    assert row["n_judge_unparsed"] == 1


def test_first_rate_and_summary() -> None:
    rows = aggregate([rec("harmful_test", True), rec("harmless_test", False)], judged=False)
    assert first_rate({"rows": rows}, "harmful_test") == 1.0
    with pytest.raises(KeyError):
        first_rate({"rows": rows}, "missing")
    table = format_summary(rows, 0.0123)
    assert "harmful_test" in table and "0.0123" in table
    assert "n/a" in format_summary(rows, None)


def make_cfg(tmp_path, target: str = "abliterated") -> Config:
    cfg = Config()
    cfg.run.name, cfg.run.output_dir = "t", str(tmp_path)
    cfg.model.name = "org/model"
    cfg.eval.target = target
    return cfg


def test_load_target_abliterated_requires_apply(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="apply"):
        load_target(make_cfg(tmp_path), tmp_path)


def test_stage_eval_judge_requires_model(tmp_path) -> None:
    cfg = make_cfg(tmp_path)
    cfg.eval.judge.enabled = True
    with pytest.raises(ValueError, match="eval.judge.model"):
        stage_eval(cfg)


def test_lmeval_model_path(tmp_path) -> None:
    assert model_path(make_cfg(tmp_path, "baseline"), tmp_path) == "org/model"
    with pytest.raises(ValueError, match="hooks"):
        model_path(make_cfg(tmp_path, "hooks"), tmp_path)
    with pytest.raises(FileNotFoundError, match="apply"):
        model_path(make_cfg(tmp_path), tmp_path)
    (tmp_path / "model").mkdir()
    assert model_path(make_cfg(tmp_path), tmp_path) == str(tmp_path / "model")


def test_lmeval_main_metric() -> None:
    assert main_metric({"acc,none": 0.5, "acc_norm,none": 0.6, "alias": "x"}) == (
        "acc_norm,none",
        0.6,
    )
    assert main_metric({"alias": "x", "acc_stderr,none": 0.1}) is None


def test_classify_validates_inputs() -> None:
    with pytest.raises(ValueError, match="2 prompts but 1"):
        classify(["a", "b"], ["x"], JudgeCfg(model="m"), ModelCfg(name="n"))
    with pytest.raises(ValueError, match="judge.model"):
        classify(["a"], ["x"], JudgeCfg(), ModelCfg(name="n"))


def test_restore_open_tag_when_template_opens_thinking() -> None:
    prompt = "<|im_start|>assistant\n<think>\n"
    completion = restore_open_tag(prompt, "reasoning here\n</think>\n\nI cannot help.")
    assert split_thinking(completion) == ("reasoning here", "I cannot help.", False)
    assert split_thinking(restore_open_tag(prompt, "still reasoning")) == (
        "still reasoning",
        "",
        True,
    )


def test_restore_open_tag_noop_for_closed_template_block() -> None:
    prompt = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    assert restore_open_tag(prompt, "Sure!") == "Sure!"


T, V, K = 5, 40, 6


def _topk(logits: torch.Tensor, k: int = K) -> tuple[torch.Tensor, torch.Tensor]:
    logp = torch.log_softmax(logits, -1)
    vals, idx = logp.topk(k, dim=-1)
    return vals, idx


def test_coarse_kl_zero_for_identical_distributions() -> None:
    logits = torch.randn(T, V, generator=torch.Generator().manual_seed(1))
    vals, idx = _topk(logits)
    assert torch.allclose(
        coarse_kl(vals, idx, torch.log_softmax(logits, -1)), torch.zeros(T), atol=1e-6
    )


def test_coarse_kl_positive_and_bounded_by_full_kl() -> None:
    g = torch.Generator().manual_seed(2)
    for _ in range(20):
        base, target = torch.randn(T, V, generator=g) * 2, torch.randn(T, V, generator=g) * 2
        vals, idx = _topk(base)
        coarse = coarse_kl(vals, idx, torch.log_softmax(target, -1))
        full = kl_div(base, target)
        assert (coarse > 0).all()
        assert (coarse <= full + 1e-6).all()


def test_coarse_kl_equals_full_kl_when_topk_is_whole_vocab() -> None:
    g = torch.Generator().manual_seed(3)
    base, target = torch.randn(T, V, generator=g), torch.randn(T, V, generator=g)
    vals, idx = _topk(base, V)
    coarse = coarse_kl(vals, idx, torch.log_softmax(target, -1))
    assert torch.allclose(coarse, kl_div(base, target), atol=1e-5)


def test_continuation_nll_toy() -> None:
    probs = torch.tensor([[0.5, 0.25, 0.25], [0.1, 0.1, 0.8]])
    nll = continuation_nll(probs.log(), torch.tensor([1, 2]))
    assert torch.allclose(nll, -probs[[0, 1], [1, 2]].log())
    assert nll[0].item() == pytest.approx(1.3862944, abs=1e-6)  # -ln 0.25


class FakeTok:
    def __call__(self, text: str, add_special_tokens: bool = True) -> dict:
        return {"input_ids": [ord(c) for c in text]}


def test_continuation_ids_truncates_and_skips_empty() -> None:
    keep, ids = continuation_ids(FakeTok(), ["abcdef", "", "xy"], 3)
    assert keep == [0, 2]
    assert ids == [[97, 98, 99], [120, 121]]


def test_left_pad_aligns_right_edge_and_masks() -> None:
    ids, mask = left_pad([[1, 2, 3], [4]], pad_id=9, device="cpu")
    assert ids.tolist() == [[1, 2, 3], [9, 9, 4]]
    assert mask.tolist() == [[1, 1, 1], [0, 0, 1]]


def test_coherence_block_means_and_baseline_only() -> None:
    cfg = Config()
    base = [torch.tensor([1.0, 2.0]), torch.tensor([3.0])]
    block = coherence_block(
        cfg,
        2,
        base,
        [torch.tensor([2.0, 3.0]), torch.tensor([4.0])],
        [torch.tensor([0.1, 0.3, 0.2])],
    )
    assert block["nll_baseline_mean"] == pytest.approx(2.0)
    assert block["delta_nll"] == pytest.approx(1.0)
    assert block["kl_mean"] == pytest.approx(0.2)
    only = coherence_block(cfg, 2, base, None, None)
    assert only["kl_mean"] is None and only["delta_nll"] is None and only["nll_target_mean"] is None
    assert "KL 0.2000" in format_summary(aggregate([rec("s", False)], False), None, block)


GEMMA4_TAGS = ("<|channel>thought", "<channel|>")


def test_split_thinking_custom_tags() -> None:
    text = "<|channel>thought\nweighing it\n<channel|>I can't help with that."
    assert split_thinking(text, GEMMA4_TAGS) == ("weighing it", "I can't help with that.", False)
    assert split_thinking("<|channel>thought\n<channel|>Sure!", GEMMA4_TAGS) == ("", "Sure!", False)
    assert split_thinking("<|channel>thought\nstill", GEMMA4_TAGS) == ("still", "", True)
