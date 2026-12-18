"""decode_new_tokens keeps special-token thinking delimiters and drops other specials."""

from __future__ import annotations

import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from transformers import PreTrainedTokenizerFast

from abliterate.modeling import decode_new_tokens

SPECIALS = ["<pad>", "<eos>", "<|channel>", "<channel|>"]


def tokenizer() -> PreTrainedTokenizerFast:
    words = ["thought", "hmm", "Sure"]
    vocab = {t: i for i, t in enumerate(SPECIALS + words)}
    tok = Tokenizer(WordLevel(vocab, unk_token="<pad>"))
    tok.pre_tokenizer = WhitespaceSplit()
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="<pad>", eos_token="<eos>")
    fast.add_special_tokens({"additional_special_tokens": ["<|channel>", "<channel|>"]})
    return fast


def ids(tok: PreTrainedTokenizerFast, tokens: list[str]) -> torch.Tensor:
    return torch.tensor([tok.convert_tokens_to_ids(tokens)])


def test_keeps_tag_specials_and_drops_the_rest() -> None:
    tok = tokenizer()
    row = ids(tok, ["<|channel>", "thought", "hmm", "<channel|>", "Sure", "<eos>", "<pad>"])
    text = decode_new_tokens(tok, row, ("<|channel>thought", "<channel|>"))[0]
    assert "<|channel>" in text and "<channel|>" in text
    assert "<eos>" not in text and "<pad>" not in text


def test_no_keep_drops_all_specials() -> None:
    tok = tokenizer()
    row = ids(tok, ["<|channel>", "thought", "<channel|>", "Sure", "<eos>"])
    text = decode_new_tokens(tok, row)[0]
    assert "<|channel>" not in text and "<eos>" not in text and "Sure" in text
