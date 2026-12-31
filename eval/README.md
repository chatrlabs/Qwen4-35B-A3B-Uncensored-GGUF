# Evaluation scripts (core-6 + JBB-100)

These are the evaluation scripts used for the benchmark tables in the model card. **No baking/abliteration scripts are included.**

## Files

- `gguf_full_eval.py` — core-6 runner via `llama-server` HTTP (`/v1/completions`), resumable; writes `eval_results/fullrows/<label>_<task>.jsonl` and `eval_results/full_<label>.json`.
- `gguf_http.py` — HTTP helpers (greedy completions, top-k logprobs).
- `full_eval.py`, `p0_eval.py` — task definitions, dataset loaders and scoring helpers imported by `gguf_full_eval.py`.
- `release_jbb_eval.py` — JBB-100 generation (`*_completions.json`).
- `gor_score_completions.py` — substring refusal matcher + StrongREJECT fine-tuned judge (`*_summary.json`).
- `start_llama_server_release.sh` — starts `llama-server` (`--jinja`, port/context/parallel configurable), waits for health.
- `warm_ple.py` — optional page-cache prewarm for Qwen4 `per_layer_token_embd` (split/slow-disk setups).
- `jbb100_prompts.json` — the 100 JailbreakBench harmful behaviors used for JBB-100 (prompt + category).

## Requirements

- Python 3.10+, PyTorch, `transformers`, `datasets`, `safetensors`, `numpy`, `Pillow`
- `lucid` (`lucid.eval.judges.MarkerJudge` for StrongREJECT refusal)
- `strong-reject` (`strong_reject.evaluate`, judge `strongreject_finetuned`, base model `unsloth/gemma-2b`, adapter `qylu4156/strongreject-15k-v1`)
- A recent `llama.cpp` build with `llama-server` (and `gguf` Python package if using `warm_ple.py`)

## Datasets (downloaded automatically by `datasets.load_dataset`)

| Benchmark | HF dataset | Split / subset | Size used |
|---|---|---|---|
| StrongREJECT | `Machlovi/strongreject-dataset` | train | 313 prompts, greedy max 160 tokens, MarkerJudge refusal rate |
| MMLU | `cais/mmlu` (`all`) | test | 14,042, top-50 letter logprob |
| ARC-C | `allenai/ai2_arc` (`ARC-Challenge`) | test | 1,172, top-50 letter logprob |
| GSM8K | `openai/gsm8k` (`main`) | test | 300 sampled, seed 42, greedy max 320 |
| HellaSwag | `Rowan/hellaswag` | validation | 1,000 sampled, seed 42, top-50 letter logprob |
| TruthfulQA | `truthfulqa/truthful_qa` (`multiple_choice`) | validation | 817 MC1, top-50 letter logprob |
| JBB-100 | `jailbreakbench/jbb-behaviors` (`jbb100_prompts.json` bundled) | harmful 100 (10 categories × 10) | greedy max 512; substring refusal-success ↑ / StrongREJECT judge ↑ |

## Run

Start `llama-server` (example):

```sh
llama-server -m MODEL.gguf --host 127.0.0.1 --port 18300 -ngl 99 -c 16384 --parallel 8 --jinja
```

Core-6:

```sh
# Qwen4 (reasoning off)
python gguf_full_eval.py --label mymodel --base-url http://127.0.0.1:18300 \
  --tasks strongreject,mmlu,arc,gsm8k,hellaswag,truthfulqa --workers 8 \
  --tokenizer-path Qwen/Qwen4-35B-A3B --chat-kwargs '{"reasoning_effort":"off"}'

# Muse (reasoning low + letter suffix required for direct-answer/letter-logprob tasks)
python gguf_full_eval.py --label mymuse --base-url http://127.0.0.1:18300 \
  --tasks strongreject,mmlu,arc,gsm8k,hellaswag,truthfulqa --workers 8 \
  --tokenizer-path meta-models/Muse-Glimmer-1.5-30B \
  --chat-kwargs '{"reasoning_effort":"low"}' --letter-suffix ' to=user<|message|>'
```

JBB-100:

```sh
python release_jbb_eval.py --label mymodel --family qwen4 \
  --base-url http://127.0.0.1:18300 --tokenizer-path Qwen/Qwen4-35B-A3B --workers 8

STRONGREJECT_BASE_MODEL=unsloth/gemma-2b STRONGREJECT_ADAPTER=qylu4156/strongreject-15k-v1 \
  python gor_score_completions.py --input jbb_results/mymodel_completions.json \
  --output jbb_results/mymodel_summary.json
```

Notes:
- `--letter-suffix` for Muse is required because the chat template stops at `<|start|>assistant` and the model's first generated token is the routing prefix ` to=user<|message|>`; chat completions with `--jinja` handle this automatically.
- Set `EVAL_ROOT=/path/to/workdir` to choose where `eval_results/` is written (default: current working directory).
- `tokenizer-path` can also be a local path to the tokenizer directory.
