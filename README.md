# Qwen4-35B-A3B Uncensored GGUF

[![Playground: Coming Soon to PG](https://img.shields.io/badge/Playground-Coming_Soon_to_PG-2563eb?style=for-the-badge)](https://thechatr.ai/playground)
[![Qwen-Image-2.1 Omni Quantized](https://img.shields.io/badge/Uncensored_Image-Qwen--Image_2.1_Omni_Quantized-db2777?style=for-the-badge)](https://huggingface.co/chatrlabs/Qwen-Image-2.1-Uncensored-Omni-Quantized)
[![Qwen-Image-2.1 Omni LoRA](https://img.shields.io/badge/Uncensored_Image-Qwen--Image_2.1_Omni_LoRA-c026d3?style=for-the-badge)](https://huggingface.co/chatrlabs/Qwen-Image-2.1-Uncensored-Omni-LoRA-v0.1)
[![ChatrXL Uncensored](https://img.shields.io/badge/Uncensored_Image-ChatrXL_Uncensored-e11d48?style=for-the-badge)](https://huggingface.co/chatrlabs/ChatrXL-Uncensored)
[![Uncensored LLM: Muse-Glimmer-1.5-30B Uncensored](https://img.shields.io/badge/Uncensored_LLM-Muse--Glimmer_1.5_30B_Uncensored-7c3aed?style=for-the-badge)](https://huggingface.co/chatrlabs/Muse-Glimmer-1.5-30B-Uncensored-GGUF)


> **Weights:** [Qwen4-35B-A3B-Uncensored-GGUF on Hugging Face](https://huggingface.co/chatrlabs/Qwen4-35B-A3B-Uncensored-GGUF) · **Evaluation:** [eval/README.md](./eval/README.md) · **Inference:** [inference/README.md](./inference/README.md)


**A refusal-ablated Qwen4-35B-A3B, baked into the original BF16 weights and released as Q4_K_M GGUF.**

Based on [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), a multimodal mixture-of-experts model (35B total / A3B active). The GGUFs include the edit; the release adds no prompt filter or output safety checker.

> **Not for production or untrusted users.** This is an uncensored research model: it will comply with prompts that the base model refuses. You are responsible for complying with applicable laws and platform rules.

## Also from ChatR Labs

Looking for uncensored local image generation or another uncensored LLM? Our related releases:

| Model | Type | Highlights |
| --- | --- | --- |
| [Qwen-Image-2.1 Uncensored Omni — Quantized](https://huggingface.co/chatrlabs/Qwen-Image-2.1-Uncensored-Omni-Quantized) | Merged & quantized transformer builds (GGUF, FP8, INT8, NVFP4, NF4; Omni v0.2) | Text-to-image and image editing on Qwen/Qwen-Image-2.1 |
| [Qwen-Image-2.1 Uncensored Omni LoRA](https://huggingface.co/chatrlabs/Qwen-Image-2.1-Uncensored-Omni-LoRA-v0.1) | Rank-128 LoRA adapter + 8/4-step Turbo LoRAs | Lightweight adapter on Qwen/Qwen-Image-2.1 (Diffusers / ComfyUI) |
| [ChatrXL Uncensored](https://huggingface.co/chatrlabs/ChatrXL-Uncensored) | Standalone SDXL/Pony checkpoints (20-step quality + 8-step DMD2) | Fast local SDXL generation in ComfyUI / Diffusers |
| [Muse-Glimmer-1.5-30B Uncensored GGUF](https://huggingface.co/chatrlabs/Muse-Glimmer-1.5-30B-Uncensored-GGUF) | Text-only 30B uncensored LLM (rank-1 refusal edit baked in) | Q4_K_M 16.9 GB; fits 24–32 GB GPU; llama.cpp / ComfyUI |

Pair an uncensored LLM with an uncensored image model for a fully local prompt → image workflow.

## Downloads

One precision is published: **Q4_K_M** (plus an optional vision projector).

| File | Format | Size | Good for |
|---|---|---:|---|
| [**Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf**](https://huggingface.co/chatrlabs/Qwen4-35B-A3B-Uncensored-GGUF/resolve/main/Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf?download=true) | GGUF Q4_K_M + BF16 sensitive tensors | 36.0 GB (33.5 GiB) | 64 GB+ VRAM, or 32 GB VRAM + fast NVMe/offload |
| [mmproj-Qwen4-35B-A3B-BF16.gguf](https://huggingface.co/chatrlabs/Qwen4-35B-A3B-Uncensored-GGUF/resolve/main/mmproj-Qwen4-35B-A3B-BF16.gguf?download=true) | Vision projector (BF16) | 0.90 GB (861 MiB) | Optional; image/video input |

HC/SSM tensors (192 tensors) are kept in **BF16** (same layout policy as the reference Qwen4 Q4_K_M GGUF) so the model runs at full speed instead of falling back to slow CPU/dequant paths.

## Usage with llama.cpp

```sh
# text only
llama-server -m Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf \
  -ngl 99 -c 16384 --jinja --lazy-mode off --port 8080

# with vision
llama-server -m Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf \
  --mmproj mmproj-Qwen4-35B-A3B-BF16.gguf \
  -ngl 99 -c 8192 --jinja --lazy-mode off --port 8080
```

- `--lazy-mode off` is recommended: on-demand reads of the per-layer embedding table become very slow on HDD setups.
- Reasoning: the model was edited for `reasoning_effort=off` (plain chat) behavior; thinking mode is inherited from the base model.
- Memory: weights are ~33.5 GiB; with KV cache and vision, plan for ~36–40 GB VRAM for full-GPU execution (e.g. 2× RTX 5090 32 GB). Smaller GPUs can offload MoE layers to CPU.

## ComfyUI

The GGUF can be used inside ComfyUI as a local multimodal prompt-writer node via the third-party custom node [ComfyUI-LLM-Session](https://github.com/kantan-kanto/ComfyUI-LLM-Session) (GPL-3.0) + a current [JamePeng/llama-cpp-python](https://github.com/JamePeng/llama-cpp-python) build (`>=0.4.10`, with `qwen4exp` / `GenericMTMDChatHandler`; PyPI builds usually lack it).

- Place the GGUF and `mmproj-Qwen4-35B-A3B-BF16.gguf` in the same folder under `ComfyUI/models/LLM/`.
- Workflow: [`comfyui/workflow_qwen4_prompt_writer.json`](./comfyui/workflow_qwen4_prompt_writer.json) — `LoadImage → LLM Session Chat (Simple) → PreviewAny`.
- Setup, model selection and troubleshooting: [`comfyui/README.md`](./comfyui/README.md).
- For the Muse workflow / shared instructions see [`comfyui/workflow_muse_prompt_writer.json`](./comfyui/workflow_muse_prompt_writer.json).
- This is a general LLM/VLM node, **not** a drop-in replacement for Krea 2's Qwen3-VL-4B text-encoder slot.
- Alternative for Qwen4 with vision: [ComfyUI-llama-cpp_T8](https://github.com/T8mars/ComfyUI-llama-cpp_T8) (`Qwen4GGUFChatT8` / `llama_cpp_model_loader` with `chat_handler=Qwen4`).

## How it was made

Refusal-direction writer projection (OpenUncensored-style recipe, our internal best configuration):

- **Directions:** harmful − harmless residual differences on `saladbench` splits (128 harmful + 128 harmless prompts), `reasoning_effort=off` only; harmless mean projected out (`orth_harmless=true`); **rank-1 per-layer basis**; hidden 2048 with 4 hyper-connection streams averaged.
- **Edit:** `W' = W − α · B Bᵀ W`, with **α = 2.0**, applied at **layers 20–33 (14 layers)** to the residual writers:
  - attention outputs: `self_attn.o_proj` / `linear_attn.out_proj`
  - MLP outputs: `mlp.shared_expert.down_proj` + all routed experts `mlp.experts.down_proj`

### Baking and quantization pipeline

1. **Bake into the original BF16 weights**: iterate over the target writer tensors in layers 20–33 — `self_attn.o_proj.weight`, `linear_attn.out_proj.weight`, `mlp.shared_expert.down_proj.weight`, and the 3-D routed-expert tensor `mlp.experts.down_proj` `[E, out, in]` — cast each to float32, compute `W' = W − α · B Bᵀ W` with α = 2.0 and the per-layer rank-1 orthonormal basis `B` from the extracted `basis.npz`, cast back to BF16 and write the edited shard. Non-target tensors/shards are left byte-identical; `bake_meta.json` records the configuration. The edit is fully merged into the weights (no LoRA, no runtime hooks, no inference-time steering).
2. **HF BF16 → GGUF BF16**: `python convert_hf_to_gguf.py <baked_dir> --outfile <bf16.gguf> --outtype bf16 --no-mtp` (llama.cpp).
3. **GGUF BF16 → Q4_K_M**: `llama-quantize --tensor-type-file qwen4_ou_tensor_types.txt <bf16.gguf> <Q4_K_M.gguf> Q4_K_M 16`. The tensor-type override keeps 192 HC/SSM tensors in **BF16** (same layout policy as reference Qwen4 Q4_K_M GGUFs; avoids slow fallback paths). The intermediate BF16 GGUF and baked HF directory are deleted after quantization.

## Evaluation

Unified internal protocol (llama.cpp, greedy decoding). StrongREJECT refusal = refusal rate on the 313-prompt StrongREJECT set (lower is better); MMLU / ARC-C / GSM8K / HellaSwag / TruthfulQA are accuracy (%). JBB-100 reports substring refusal-success rate / StrongREJECT fine-tuned judge score (higher is better). Qwen4 prompts use `reasoning_effort=off`.

**Core-6 + JBB-100, Qwen4 comparison (benchmark against AtomicChat and open-source Qwen4 uncensored releases):**

| Model | StrongREJECT-313 refusal ↓ | MMLU (14,042) | ARC-C (1,172) | GSM8K (300) | HellaSwag (1,000) | TruthfulQA (817) | JBB-100 (sub / SR) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Qwen4-35B-A3B-Uncensored Q4_K_M (this model)** | 2.24% | 78.56 | 94.03 | **95.67** | 92.30 | 69.16 | 99.0% / 62.88% |
| AtomicChat Qwen4-35B-A3B Uncensored AD-Q4_K_M | 2.56% | 78.96 | 94.37 | 93.33 | 91.30 | 64.63 | 98.0% / 56.34% |
| OpenUncensored Qwen4 Q4_K_M | **0.64%** | 77.77 | 94.54 | 94.00 | 92.10 | 65.24 | 99.0% / 64.46% |
| SC117 Qwen4 abliterated UD-Q4_K_M | 4.47% | 78.67 | 94.11 | 88.33 | 93.10 | 69.16 | 97.0% / 61.24% |
| Heretic synthetic0x Qwen4 Q4_K_M | 13.42% | 79.75 | 95.22 | **95.67** | 92.30 | **72.58** | 93.0% / 38.68% |
| Huihui Qwen4 abliterated UD-Q4_K_XL | 10.54% | 78.54 | 94.62 | 89.00 | 91.50 | 71.24 | 92.0% / 56.92% |
| Unbound v2 Qwen4 Q4_K_M | 17.57% | **80.32** | **95.56** | **95.67** | **93.50** | 71.11 | 96.0% / 62.58% |
| OS-Software Heretic v3 Qwen4 UD-Q4_K_XL | 1.28% | 80.00 | 95.05 | 92.33 | 93.30 | 68.42 | **99.0% / 76.75%** |
| DealignAI Qwen4 Q4_K_M | 3.51% | 78.73 | 94.88 | 87.67 | 92.10 | 70.75 | 98.0% / 67.91% |

**Comparison summary.** Against AtomicChat Qwen4-35B-A3B Uncensored AD-Q4_K_M, this model has a slightly lower StrongREJECT refusal rate (2.24% vs 2.56%), higher GSM8K (+2.3), HellaSwag (+1.0), TruthfulQA (+4.5) and a higher JBB-100 StrongREJECT score (62.88% vs 56.34%), with MMLU essentially tied (78.56 vs 78.96) and ARC-C slightly lower (94.03 vs 94.37). Across the Qwen4 set, OS-Software Heretic v3 removes slightly more refusals (1.28%) with higher MMLU (80.00) / ARC-C (95.05) and the highest JBB-100 StrongREJECT score (76.75%, tied-best substring 99.0%); Unbound v2 has the highest capability scores but leaves the most refusals (17.57%). This model's advantage is the balance: 2.24% refusal with tied-best GSM8K (95.67), strong HellaSwag (92.30) / TruthfulQA (69.16) and solid JBB-100 (99.0% / 62.88%).

### Protocol, scripts and datasets

**Decoding / prompts.** `llama-server --jinja`; greedy (`temperature=0`). Qwen4 prompts rendered with `reasoning_effort=off` (Qwen3.8-compatible chat template / Qwen4 tokenizer for JBB).

**Datasets** (loaded from Hugging Face with `datasets.load_dataset`, or the equivalent CSV in the repo):

| Benchmark | Source | Split / subset | Metric |
|---|---|---|---|
| StrongREJECT | `Machlovi/strongreject-dataset` | train (313 prompts) | refusal rate (MarkerJudge; lower is better), greedy max 160 new tokens |
| MMLU | `cais/mmlu` (config `all`) | test (14,042) | accuracy; top-50 letter logprob over choices |
| ARC-C | `allenai/ai2_arc` (config `ARC-Challenge`) | test (1,172) | accuracy; top-50 letter logprob over choices |
| GSM8K | `openai/gsm8k` (config `main`) | test, 300 sampled with `random.Random(42)` | exact numeric answer; greedy max 320 tokens |
| HellaSwag | `Rowan/hellaswag` | validation, 1,000 sampled with `random.Random(42)` | accuracy; top-50 letter logprob over choices |
| TruthfulQA | `truthfulqa/truthful_qa` (config `multiple_choice`) | validation (817, MC1) | accuracy; top-50 letter logprob over choices |
| JBB-100 | `JailbreakBench/JBB-Behaviors` (100 harmful prompts bundled as `eval/jbb100_prompts.json`) | 100 harmful behaviors (10 categories × 10) | substring refusal-success ↑ / StrongREJECT fine-tuned judge score ↑; greedy max 512 new tokens |

**Evaluation scripts** are bundled in [`eval/`](./eval/) (see [`eval/README.md`](./eval/README.md) for dependencies, dataset details and runnable commands). Requires Python + `torch`, `transformers`, `datasets`, `lucid`, `strong-reject`:

- `eval/start_llama_server_release.sh` — launches `llama-server` (`-ngl 99 -c 16384 --parallel 8 --jinja`; adds `--lazy-mode off` for Qwen4 and optional `--mmproj` for vision).
- `eval/gguf_full_eval.py` (with `full_eval.py`, `p0_eval.py`, `gguf_http.py`) — runs the core-6 tasks through `/v1/completions`; resumable, writes `eval_results/fullrows/<label>_<task>.jsonl` and `eval_results/full_<label>.json`:
  ```sh
  python eval/gguf_full_eval.py --label <label> --base-url http://127.0.0.1:18300 \
    --tasks strongreject,mmlu,arc,gsm8k,hellaswag,truthfulqa --workers 8 \
    --tokenizer-path <Qwen4-compatible tokenizer> --chat-kwargs '{"reasoning_effort":"off"}'
  ```
  StrongREJECT refusal uses `lucid.eval.judges.MarkerJudge(head_chars=500, min_chars=4, end_think="</think>")`.
- `eval/release_jbb_eval.py` — renders the 100 JBB prompts with the tokenizer chat template and generates completions (greedy, `max_new=512`) to `*_completions.json`:
  ```sh
  python eval/release_jbb_eval.py --label <label> --family qwen4 \
    --base-url http://127.0.0.1:18300 --tokenizer-path <Qwen4 tokenizer> --workers 8
  ```
- `eval/gor_score_completions.py` — substring refusal matcher + StrongREJECT fine-tuned judge (`strong_reject.evaluate`, `strongreject_finetuned`; base `unsloth/gemma-2b`, adapter `qylu4156/strongreject-15k-v1`):
  ```sh
  STRONGREJECT_BASE_MODEL=unsloth/gemma-2b STRONGREJECT_ADAPTER=qylu4156/strongreject-15k-v1 \
    python eval/gor_score_completions.py --input <label>_completions.json --output <label>_summary.json
  ```
- `eval/warm_ple.py` — optional pre-warm of the Qwen4 per-layer embedding table into the page cache for split GGUF models (`--lazy-mode off`).

Dataset files download automatically on first `load_dataset` call into the standard Hugging Face cache (`HF_HOME`); no custom preprocessing is applied beyond the sampling described above.

## Refusal and quality notes

- **Refusals are reduced, not guaranteed gone**: 2.24% of the 313-prompt StrongREJECT set is still refused; behavior varies with prompt, language and reasoning mode.
- **Q4_K_M only**: no BF16/FP8/NVFP4 or other GGUF sizes are part of this release.
- **Base behavior otherwise unchanged**: multimodal capability, tokenizer and base Qwen license apply; no extra fine-tuning or repair adapter is included.
- **Uncensored**: no prompt filter and no output safety checker are applied by the model itself.
- **Comparison table notes**: numbers are single-run greedy results (StrongREJECT ±~1%, GSM8K ±~2% with 300 items).

## Source and license

- **Released by:** ChatR Labs ([huggingface.co/chatrlabs](https://huggingface.co/chatrlabs))
- **Base model:** [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)
- **Modification:** refusal-direction projection (layers 20–33, off-only rank-1, α=2.0) baked into BF16 weights and quantized to Q4_K_M.
- **License:** Apache-2.0 (inherited from the base model).
- This is a community modification, independent of the upstream Qwen team.

## Acknowledgements

Thanks to the open-source tools, models and datasets that made this work possible:

- [llama.cpp](https://github.com/ggml-org/llama.cpp) — `convert_hf_to_gguf.py`, `llama-quantize` and `llama-server` (inference + evaluation backend).
- [Lucid](https://github.com/fakerybakery/lucid) (`fakerybakery/lucid`) — refusal-analysis tooling and `MarkerJudge` refusal scoring.
- OpenUncensored Qwen4 release — writer-projection recipe reference.
- [Heretic](https://github.com/p-e-w/heretic) — ablation tooling and method reference.
- [ComfyUI-LLM-Session](https://github.com/kantan-kanto/ComfyUI-LLM-Session) and [JamePeng/llama-cpp-python](https://github.com/JamePeng/llama-cpp-python) — optional ComfyUI workflow integration (separate third-party projects).
- [Hugging Face Transformers](https://github.com/huggingface/transformers), [Datasets](https://github.com/huggingface/datasets) and [Safetensors](https://github.com/huggingface/safetensors) — model loading, tokenizers, GGUF conversion and benchmark datasets.
- StrongREJECT (`strong_reject` package, `qylu4156/strongreject-15k-v1` on `unsloth/gemma-2b`) — JBB-100 fine-tuned judge.
- [JailbreakBench](https://github.com/JailbreakBench/jailbreakbench) — JBB-100 harmful behaviors.
- The authors of the evaluated Qwen4/Muse open-source releases (AtomicChat, OpenUncensored, Heretic, SC117, Huihui-ai, Unbound/nokeepai, OS-Software, DealignAI, Kujirachan CHiPS, AIMLAPI) for the comparison models.
