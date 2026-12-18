"""Interactive terminal chat with a model, an abliterated run, or two models side by side.

Uses plain HF `generate`: chat needs no hooks and bfloat16 is accurate enough for conversation.
"""

from __future__ import annotations

import json
import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase, TextStreamer

from abliterate.artifacts import METADATA_FILE, MODEL_DIR
from abliterate.config import ModelCfg
from abliterate.evaluate import DEFAULT_THINKING_TAGS, restore_open_tag, split_thinking
from abliterate.modeling import decode_new_tokens, load_hf

logger = logging.getLogger(__name__)

BASE = "base"
HELP = "commands: /reset clears history, /exit quits (Ctrl-D also quits)"


@dataclass
class ChatSettings:
    system_prompt: str | None = None
    max_new_tokens: int = 512
    temperature: float = 0.0
    template_kwargs: dict[str, Any] = field(default_factory=dict)
    thinking_tags: tuple[str, str] = DEFAULT_THINKING_TAGS


@dataclass
class Session:
    label: str
    model: PreTrainedModel
    tokenizer: PreTrainedTokenizerBase
    history: list[dict[str, str]] = field(default_factory=list)


def resolve_model_path(spec: str) -> str:
    """Map a run directory to its saved `model/`; pass HF ids and model dirs through."""
    candidate = Path(spec) / MODEL_DIR
    return str(candidate) if (candidate / "config.json").is_file() else spec


def source_model(model_path: str) -> str:
    """Return the source model recorded in an abliterated checkpoint's metadata."""
    meta = Path(model_path) / METADATA_FILE
    if not meta.is_file():
        raise FileNotFoundError(
            f"'--compare {BASE}' needs an abliterated model with {METADATA_FILE}; "
            f"none at {meta}. Pass the base model id instead."
        )
    return json.loads(meta.read_text(encoding="utf-8"))["model"]


def label_for(spec: str) -> str:
    """Short display name: the run directory name or the last path/id component."""
    path = Path(spec)
    if path.name == MODEL_DIR and path.parent.name:
        return path.parent.name
    return path.name or spec


def build_messages(history: list[dict[str, str]], user_text: str, system_prompt: str | None):
    """Full message list for the next turn: optional system, past turns, new user turn."""
    system = [{"role": "system", "content": system_prompt}] if system_prompt else []
    return [*system, *history, {"role": "user", "content": user_text}]


def generation_kwargs(settings: ChatSettings) -> dict[str, Any]:
    """Greedy when temperature is 0, otherwise plain temperature sampling."""
    if settings.temperature <= 0:
        return {"max_new_tokens": settings.max_new_tokens, "do_sample": False}
    return {
        "max_new_tokens": settings.max_new_tokens,
        "do_sample": True,
        "temperature": settings.temperature,
    }


def answer_for_history(
    prompt_text: str, completion: str, tags: tuple[str, str] = DEFAULT_THINKING_TAGS
) -> str:
    """Strip the reasoning block so past reasoning is not fed back in later turns."""
    _, answer, truncated = split_thinking(restore_open_tag(prompt_text, completion, tags[0]), tags)
    return completion.strip() if truncated else answer


def reply(session: Session, user_text: str, settings: ChatSettings) -> str:
    """Stream one assistant turn to stdout, append the exchange to history, return the text."""
    tok = session.tokenizer
    messages = build_messages(session.history, user_text, settings.system_prompt)
    prompt_text = tok.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=False, **settings.template_kwargs
    )
    inputs = tok(prompt_text, return_tensors="pt", add_special_tokens=False).to(
        session.model.device
    )
    open_tag = settings.thinking_tags[0]
    if prompt_text.rstrip().endswith(open_tag):  # template opened the block (e.g. Qwen3.5)
        sys.stdout.write(open_tag + "\n")
    streamer = TextStreamer(tok, skip_prompt=True, skip_special_tokens=True)
    with torch.inference_mode():
        out = session.model.generate(
            **inputs,
            streamer=streamer,
            pad_token_id=tok.pad_token_id or tok.eos_token_id,
            **generation_kwargs(settings),
        )
    new_ids = out[:, inputs["input_ids"].shape[1] :]
    completion = decode_new_tokens(tok, new_ids, settings.thinking_tags)[0]
    session.history += [
        {"role": "user", "content": user_text},
        {
            "role": "assistant",
            "content": answer_for_history(prompt_text, completion, settings.thinking_tags),
        },
    ]
    return completion


def load_session(spec: str, dtype: str, device: str) -> Session:
    """Load one model for chatting."""
    model, tokenizer, _ = load_hf(spec, ModelCfg(name=spec, dtype=dtype, device=device))
    return Session(label=label_for(spec), model=model, tokenizer=tokenizer)


def chat_loop(sessions: list[Session], settings: ChatSettings) -> None:
    """Read user turns from stdin until /exit or EOF; every session answers each turn."""
    out = sys.stdout
    out.write(f"chatting with: {', '.join(s.label for s in sessions)}\n{HELP}\n")
    while True:
        try:
            user_text = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            out.write("\n")
            return
        if user_text in ("/exit", "/quit"):
            return
        if user_text == "/reset":
            for session in sessions:
                session.history.clear()
            out.write("history cleared\n")
            continue
        if not user_text:
            continue
        for session in sessions:
            out.write(f"\n[{session.label}]> ")
            out.flush()
            reply(session, user_text, settings)


def run_chat(
    model: str,
    compare: str | None,
    settings: ChatSettings,
    dtype: str = "bfloat16",
    device: str = "auto",
) -> None:
    """Load the model (and optional comparison model) and start the chat loop."""
    primary = resolve_model_path(model)
    specs = [primary]
    if compare is not None:
        specs.append(source_model(primary) if compare == BASE else resolve_model_path(compare))
    logger.info("chat models=%s dtype=%s device=%s", specs, dtype, device)
    chat_loop([load_session(s, dtype, device) for s in specs], settings)
