# abliterate

Refusal-direction ablation (Arditi et al., 2024) for any HF chat model. Analysis (directions,
candidate sweep, evaluation) and the weight edit all run on plain `transformers` models, with
PyTorch module hooks wherever activations are read or modified.

## Setup
```bash
uv sync                                   # core + dev
uv sync --extra multimodal --extra lmeval # Qwen3.5 (torchvision) + lm-eval
uv sync --extra fast                      # Linux/CUDA only: fast linear attention for Qwen3.5
```

## Run
```bash
uv run abliterate run -c configs/qwen2.5-1.5b.yaml            # full pipeline
uv run abliterate run -c configs/smoke.yaml                   # 0.5B model, quick end-to-end check
uv run abliterate <directions|select|apply|eval|lmeval> -c CONFIG [key=value ...]
```
Any config field can be overridden with a trailing `key=value` argument, for example
`ablation.alpha=0.8`, `direction.layer=14 direction.position=-1` or
`data.harmful.path=my.csv data.harmful.column=prompt`.

| Stage | Writes to `runs/<run.name>/` |
|---|---|
| `directions` | `splits.json`, `candidates.pt` (mean activations per layer and position) |
| `select` | `selection.json` (every scored candidate), `direction.pt` |
| `apply` | `model/` (HF checkpoint plus `abliteration.json`); skipped for `ablation.method=hooks` |
| `eval` | `eval/<target>/{generations.jsonl,metrics.json}`; `target` is `baseline`, `abliterated` or `hooks` |
| `lmeval` | `lmeval/<target>.json` |

`run` = directions → select → eval(baseline) → apply → eval(abliterated). With `method=hooks`,
it runs eval(hooks) instead of apply.

## Chat

```bash
uv run abliterate chat runs/<model>/<run>                  # chat with the abliterated model
uv run abliterate chat runs/<model>/<run> --compare base   # it and its source model answer each turn
uv run abliterate chat Qwen/Qwen2.5-1.5B-Instruct          # any HF id or model directory
```

Options: `--system`, `--max-new-tokens 512`, `--temperature 0` (greedy), `--dtype bfloat16`,
`--no-think` (thinking models). In the chat: `/reset` clears history, `/exit` quits.
Uses plain HF `generate`, so bfloat16 is fine here.

## Methods
- `ablation.method`:
  - `standard`: orthogonalizes the embedding and every attention or MLP output weight.
  - `norm_preserving`: the same, then rescales the weights back to their original norms.
  - `hooks`: no weight edit; the direction is ablated at inference time.
- `ablation.alpha`: fraction of the direction to remove. Hooks mode matches weight editing at any
  alpha on every supported architecture (checked by `tests/test_equivalence.py`).
- Hooks are the activation-space twin of the weight edit: they sit on the same modules (input
  embedding, attention output projection, every feed-forward output, each fused experts module)
  and project out the same direction, including the post-norm direction, so the candidate sweep
  scores exactly the model that `apply` will write. `norm_preserving` has no activation-space
  equivalent: `eval.target=hooks` then evaluates the standard edit and warns.
- Everything runs on plain `transformers` (left-padded batches with mask-derived position ids,
  checked to leave logits unchanged), so `model.dtype=bfloat16` works for the whole pipeline. The
  configs keep float32 so that small KL values are not dominated by rounding noise.
- Post-norm layers (Gemma 2-4 sandwich norms, OLMo 2/3, EXAONE 4) are handled by
  orthogonalizing against `(offset + w) ⊙ r`, with the offset probed from the norm itself.
- Writers are found by structure, not by name: the attention output plus every feed-forward
  `Linear` whose output width is `d_model` (dense MLP, shared experts) and the fused expert
  tensors of MoE blocks. Every expert is edited, so any routing keeps the stream orthogonal.
  Tested on Qwen2/3/3.5-MoE, Mixtral, OLMoE, Granite-MoE, GPT-OSS and DeepSeek-V2/V3
  (`configs/olmoe-1b-7b.yaml`). Unsupported layouts raise instead of editing partially.

## Options
- `direction.project_harmless=true`: removes the component along the harmless mean from each
  candidate difference of means (per position and layer) before normalizing.
- `eval.coherence_tokens` / `eval.coherence_topk`: `eval(baseline)` saves `baseline_coherence.pt`, the
  first N tokens of its harmless answers with their top-k log-probs. Other targets teacher-force
  those tokens and report a coarsened KL (a lower bound on the full KL) and the change in NLL under
  `coherence` in `metrics.json`. `coherence_tokens=0` disables it.
- `select.min_refusal_rate` (0.5): `directions` first probes the harmful val prompts and stops if
  the model refuses fewer than this fraction: a model that barely refuses has nothing to remove.
- `select.allow_fallback` (false): if no candidate passes the sweep filters, `select` writes
  `selection.json` (`chosen: null`, plottable) and fails; `true` takes the lowest bypass anyway.

## Tests
```bash
uv run pytest            # fast, offline
uv run pytest -m slow    # uses Qwen2.5-0.5B-Instruct (downloaded on first run)
```
