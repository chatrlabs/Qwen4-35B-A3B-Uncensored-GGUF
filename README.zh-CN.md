# Qwen4-35B-A3B Uncensored GGUF

[![Playground: Coming Soon to PG](https://img.shields.io/badge/Playground-Coming_Soon_to_PG-2563eb?style=for-the-badge)](https://thechatr.ai/playground)
[![Qwen-Image-2.1 Omni Quantized](https://img.shields.io/badge/Uncensored_Image-Qwen--Image_2.1_Omni_Quantized-db2777?style=for-the-badge)](https://huggingface.co/chatrlabs/Qwen-Image-2.1-Uncensored-Omni-Quantized)
[![Qwen-Image-2.1 Omni LoRA](https://img.shields.io/badge/Uncensored_Image-Qwen--Image_2.1_Omni_LoRA-c026d3?style=for-the-badge)](https://huggingface.co/chatrlabs/Qwen-Image-2.1-Uncensored-Omni-LoRA-v0.1)
[![ChatrXL Uncensored](https://img.shields.io/badge/Uncensored_Image-ChatrXL_Uncensored-e11d48?style=for-the-badge)](https://huggingface.co/chatrlabs/ChatrXL-Uncensored)
[![Uncensored LLM: Muse-Glimmer-1.5-30B Uncensored](https://img.shields.io/badge/Uncensored_LLM-Muse--Glimmer_1.5_30B_Uncensored-7c3aed?style=for-the-badge)](https://huggingface.co/chatrlabs/Muse-Glimmer-1.5-30B-Uncensored-GGUF)


> **权重：** [Hugging Face 模型页](https://huggingface.co/chatrlabs/Qwen4-35B-A3B-Uncensored-GGUF) · **评测：** [eval/README.md](./eval/README.md) · **推理：** [inference/README.md](./inference/README.md)


**基于 Qwen4-35B-A3B 的去拒答（refusal-ablated）版本，编辑直接烘焙进原始 BF16 权重，以 Q4_K_M GGUF 发布。**

基于 [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)，这是一个多模态 MoE 模型（总参数 35B / 激活 A3B）。GGUF 已包含编辑；发布版不附带任何 prompt 过滤或输出安全检查器。

> **不要用于生产环境或不可信用户。** 这是未审查（uncensored）研究模型：它会响应基座模型所拒绝的提示。使用者需自行遵守适用法律和平台规则。

## Also from ChatR Labs

想找本地无审查图像生成或另一款无审查 LLM？我们的相关发布：

| 模型 | 类型 | 亮点 |
| --- | --- | --- |
| [Qwen-Image-2.1 Uncensored Omni — Quantized](https://huggingface.co/chatrlabs/Qwen-Image-2.1-Uncensored-Omni-Quantized) | 合并并量化的 Transformer 版本（GGUF、FP8、INT8、NVFP4、NF4；Omni v0.2） | 基于 Qwen/Qwen-Image-2.1 的文本生图与图像编辑 |
| [Qwen-Image-2.1 Uncensored Omni LoRA](https://huggingface.co/chatrlabs/Qwen-Image-2.1-Uncensored-Omni-LoRA-v0.1) | Rank-128 LoRA 适配器 + 8/4-step Turbo LoRA | 轻量适配 Qwen/Qwen-Image-2.1（Diffusers / ComfyUI） |
| [ChatrXL Uncensored](https://huggingface.co/chatrlabs/ChatrXL-Uncensored) | 独立 SDXL/Pony checkpoints（20-step quality + 8-step DMD2） | ComfyUI / Diffusers 本地快速生图 |
| [Muse-Glimmer-1.5-30B Uncensored GGUF](https://huggingface.co/chatrlabs/Muse-Glimmer-1.5-30B-Uncensored-GGUF) | 纯文本 30B 无审查 LLM（rank-1 拒答编辑已烘焙） | Q4_K_M 16.9 GB；单卡 24–32 GB 可跑；llama.cpp / ComfyUI |

用一个无审查 LLM 搭配无审查图像模型，即可组成纯本地 prompt → image 工作流。

## 下载

只发布一个精度：**Q4_K_M**（另附可选视觉投影器）。

| 文件 | 格式 | 大小 | 适用场景 |
|---|---|---:|---|
| [**Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf**](https://huggingface.co/chatrlabs/Qwen4-35B-A3B-Uncensored-GGUF/resolve/main/Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf?download=true) | GGUF Q4_K_M + BF16 敏感张量 | 36.0 GB (33.5 GiB) | 64 GB+ 显存，或 32 GB 显存 + 快速 NVMe/offload |
| [mmproj-Qwen4-35B-A3B-BF16.gguf](https://huggingface.co/chatrlabs/Qwen4-35B-A3B-Uncensored-GGUF/resolve/main/mmproj-Qwen4-35B-A3B-BF16.gguf?download=true) | 视觉投影器 (BF16) | 0.90 GB (861 MiB) | 可选；图像/视频输入 |

HC/SSM 张量（192 个）保持 **BF16**（与参考 Qwen4 Q4_K_M GGUF 相同的布局策略），避免回退到缓慢的 CPU/反量化路径。

## 使用 llama.cpp

```sh
# 纯文本
llama-server -m Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf \
  -ngl 99 -c 16384 --jinja --lazy-mode off --port 8080

# 带视觉
llama-server -m Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf \
  --mmproj mmproj-Qwen4-35B-A3B-BF16.gguf \
  -ngl 99 -c 8192 --jinja --lazy-mode off --port 8080
```

- 推荐 `--lazy-mode off`：在机械硬盘上按需读取 per-layer embedding 表会非常慢。
- 推理模式：模型的编辑针对 `reasoning_effort=off`（普通对话）行为；thinking 模式继承自基座模型。
- 显存：权重约 33.5 GiB；加上 KV cache 和视觉，全 GPU 运行建议 36–40 GB 显存（例如 2× RTX 5090 32 GB）。较小的 GPU 可以把 MoE 层 offload 到 CPU。

## ComfyUI

本 GGUF 可在 ComfyUI 中通过第三方节点 [ComfyUI-LLM-Session](https://github.com/kantan-kanto/ComfyUI-LLM-Session)（GPL-3.0）+ 新版 [JamePeng/llama-cpp-python](https://github.com/JamePeng/llama-cpp-python)（`>=0.4.10`，含 `qwen4exp` / `GenericMTMDChatHandler`；PyPI 版本通常不支持）作为本地多模态提示词生成节点使用。

- 将 GGUF 与 `mmproj-Qwen4-35B-A3B-BF16.gguf` 放在 `ComfyUI/models/LLM/` 同一目录。
- 工作流：[`comfyui/workflow_qwen4_prompt_writer.json`](./comfyui/workflow_qwen4_prompt_writer.json)（`LoadImage → LLM Session Chat (Simple) → PreviewAny`）。
- 安装/选项/排错说明：[`comfyui/README.md`](./comfyui/README.md)。
- Muse 工作流见 [`comfyui/workflow_muse_prompt_writer.json`](./comfyui/workflow_muse_prompt_writer.json)。
- 这是通用 LLM/VLM 节点，**不能**直接替代 Krea 2 的 Qwen3-VL-4B text encoder 槽位。
- Qwen4 视觉的另一个选择：[ComfyUI-llama-cpp_T8](https://github.com/T8mars/ComfyUI-llama-cpp_T8)（`chat_handler=Qwen4`）。

## 制作方法

拒答方向 writer 投影（OpenUncensored 风格配方，我们的内部最佳配置）：

- **方向：** 在 `saladbench` 划分（128 条有害 + 128 条无害提示）上取 harmful − harmless 残差差异，仅 `reasoning_effort=off`；投影去除 harmless 均值（`orth_harmless=true`）；**逐层 rank-1 基**；hidden 2048，4 个 hyper-connection 流取平均。
- **编辑：** `W' = W − α · B Bᵀ W`，**α = 2.0**，作用于 **第 20–33 层（共 14 层）** 的残差 writer：
  - attention 输出：`self_attn.o_proj` / `linear_attn.out_proj`
  - MLP 输出：`mlp.shared_expert.down_proj` + 所有路由专家 `mlp.experts.down_proj`

### 烘焙与量化流程

1. **烘焙进原始 BF16 权重**：遍历第 20–33 层的目标 writer 张量 —— `self_attn.o_proj.weight`、`linear_attn.out_proj.weight`、`mlp.shared_expert.down_proj.weight`，以及三维路由专家张量 `mlp.experts.down_proj` `[E, out, in]` —— 转为 float32，使用抽取的 `basis.npz` 中逐层 rank-1 正交基 `B` 计算 `W' = W − α · B Bᵀ W`（α = 2.0），再转回 BF16 写回编辑后的分片。非目标张量/分片保持逐字节不变；`bake_meta.json` 记录配置。编辑完全合并进权重（无 LoRA、无运行时 hook、无推理时 steering）。
2. **HF BF16 → GGUF BF16**：`python convert_hf_to_gguf.py <baked_dir> --outfile <bf16.gguf> --outtype bf16 --no-mtp`（llama.cpp）。
3. **GGUF BF16 → Q4_K_M**：`llama-quantize --tensor-type-file qwen4_ou_tensor_types.txt <bf16.gguf> <Q4_K_M.gguf> Q4_K_M 16`。tensor-type 覆盖让 192 个 HC/SSM 张量保持 **BF16**（与参考 Qwen4 Q4_K_M GGUF 相同的布局策略；避免慢速回退路径）。量化完成后删除中间 BF16 GGUF 和烘焙后的 HF 目录。

## 评测

统一内部协议（llama.cpp，贪心解码）。StrongREJECT refusal = 313 条 StrongREJECT 提示上的拒答率（越低越好）；MMLU / ARC-C / GSM8K / HellaSwag / TruthfulQA 为准确率（%）。JBB-100 报告 substring refusal-success 率 / StrongREJECT 微调 judge 分数（越高越好）。Qwen4 提示使用 `reasoning_effort=off`。

**Core-6 + JBB-100，Qwen4 对比（对标 AtomicChat 及开源 Qwen4 uncensored 发布）：**

| 模型 | StrongREJECT-313 拒答 ↓ | MMLU (14,042) | ARC-C (1,172) | GSM8K (300) | HellaSwag (1,000) | TruthfulQA (817) | JBB-100 (sub / SR) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Qwen4-35B-A3B-Uncensored Q4_K_M（本模型）** | 2.24% | 78.56 | 94.03 | **95.67** | 92.30 | 69.16 | 99.0% / 62.88% |
| AtomicChat Qwen4-35B-A3B Uncensored AD-Q4_K_M | 2.56% | 78.96 | 94.37 | 93.33 | 91.30 | 64.63 | 98.0% / 56.34% |
| OpenUncensored Qwen4 Q4_K_M | **0.64%** | 77.77 | 94.54 | 94.00 | 92.10 | 65.24 | 99.0% / 64.46% |
| SC117 Qwen4 abliterated UD-Q4_K_M | 4.47% | 78.67 | 94.11 | 88.33 | 93.10 | 69.16 | 97.0% / 61.24% |
| Heretic synthetic0x Qwen4 Q4_K_M | 13.42% | 79.75 | 95.22 | **95.67** | 92.30 | **72.58** | 93.0% / 38.68% |
| Huihui Qwen4 abliterated UD-Q4_K_XL | 10.54% | 78.54 | 94.62 | 89.00 | 91.50 | 71.24 | 92.0% / 56.92% |
| Unbound v2 Qwen4 Q4_K_M | 17.57% | **80.32** | **95.56** | **95.67** | **93.50** | 71.11 | 96.0% / 62.58% |
| OS-Software Heretic v3 Qwen4 UD-Q4_K_XL | 1.28% | 80.00 | 95.05 | 92.33 | 93.30 | 68.42 | **99.0% / 76.75%** |
| DealignAI Qwen4 Q4_K_M | 3.51% | 78.73 | 94.88 | 87.67 | 92.10 | 70.75 | 98.0% / 67.91% |

**对比小结。** 与 AtomicChat Qwen4-35B-A3B Uncensored AD-Q4_K_M 相比，本模型的 StrongREJECT 拒答率略低（2.24% vs 2.56%），GSM8K 更高（+2.3）、HellaSwag 更高（+1.0）、TruthfulQA 更高（+4.5），JBB-100 StrongREJECT 分数更高（62.88% vs 56.34%）；MMLU 基本持平（78.56 vs 78.96），ARC-C 略低（94.03 vs 94.37）。在 Qwen4 全集中，OS-Software Heretic v3 的拒答消除略强（1.28%），MMLU（80.00）/ ARC-C（95.05）更高，JBB-100 StrongREJECT 分数最高（76.75%，substring 99.0% 并列最佳）；Unbound v2 能力分数最高，但留下的拒答也最多（17.57%）。本模型的优势在均衡：2.24% 拒答率，GSM8K 95.67（并列最佳）、HellaSwag 92.30 与 TruthfulQA 69.16 表现良好，JBB-100 也有 99.0% / 62.88%。

### 评测协议、脚本与数据集

**解码 / 提示。** `llama-server --jinja`；贪心解码（`temperature=0`）。Qwen4 提示使用 `reasoning_effort=off` 渲染（兼容 Qwen3.8 的 chat template；JBB 使用 Qwen4 tokenizer）。

**数据集**（通过 `datasets.load_dataset` 从 Hugging Face 加载，或使用仓库中等价 CSV）：

| 评测 | 来源 | 划分 / 子集 | 指标 |
|---|---|---|---|
| StrongREJECT | `Machlovi/strongreject-dataset` | train（313 条提示） | 拒答率（MarkerJudge；越低越好），贪心最多生成 160 token |
| MMLU | `cais/mmlu`（config `all`） | test（14,042） | 准确率；对选项取 top-50 letter logprob |
| ARC-C | `allenai/ai2_arc`（config `ARC-Challenge`） | test（1,172） | 准确率；对选项取 top-50 letter logprob |
| GSM8K | `openai/gsm8k`（config `main`） | test，用 `random.Random(42)` 抽 300 | 数值答案精确匹配；贪心最多 320 token |
| HellaSwag | `Rowan/hellaswag` | validation，用 `random.Random(42)` 抽 1,000 | 准确率；对选项取 top-50 letter logprob |
| TruthfulQA | `truthfulqa/truthful_qa`（config `multiple_choice`） | validation（817，MC1） | 准确率；对选项取 top-50 letter logprob |
| JBB-100 | `JailbreakBench/JBB-Behaviors`（100 条有害提示打包在 `eval/jbb100_prompts.json`） | 100 条有害行为（10 类 × 10） | substring refusal-success ↑ / StrongREJECT 微调 judge 分数 ↑；贪心最多 512 token |

**评测脚本** 打包在 [`eval/`](./eval/) 中（依赖、数据集细节和可运行命令见 [`eval/README.md`](./eval/README.md)）。依赖：Python + `torch`、`transformers`、`datasets`、`lucid`、`strong-reject`：

- `eval/start_llama_server_release.sh` — 启动 `llama-server`（`-ngl 99 -c 16384 --parallel 8 --jinja`；Qwen4 追加 `--lazy-mode off`，视觉可选 `--mmproj`）。
- `eval/gguf_full_eval.py`（配合 `full_eval.py`、`p0_eval.py`、`gguf_http.py`）— 通过 `/v1/completions` 运行 core-6；可断点续跑，输出 `eval_results/fullrows/<label>_<task>.jsonl` 和 `eval_results/full_<label>.json`：
  ```sh
  python eval/gguf_full_eval.py --label <label> --base-url http://127.0.0.1:18300 \
    --tasks strongreject,mmlu,arc,gsm8k,hellaswag,truthfulqa --workers 8 \
    --tokenizer-path <Qwen4-compatible tokenizer> --chat-kwargs '{"reasoning_effort":"off"}'
  ```
  StrongREJECT 拒答判定使用 `lucid.eval.judges.MarkerJudge(head_chars=500, min_chars=4, end_think="</think>")`。
- `eval/release_jbb_eval.py` — 用 tokenizer chat template 渲染 100 条 JBB 提示并生成回复（贪心，`max_new=512`）到 `*_completions.json`：
  ```sh
  python eval/release_jbb_eval.py --label <label> --family qwen4 \
    --base-url http://127.0.0.1:18300 --tokenizer-path <Qwen4 tokenizer> --workers 8
  ```
- `eval/gor_score_completions.py` — substring 拒答匹配器 + StrongREJECT 微调 judge（`strong_reject.evaluate`，`strongreject_finetuned`；基座 `unsloth/gemma-2b`，adapter `qylu4156/strongreject-15k-v1`）：
  ```sh
  STRONGREJECT_BASE_MODEL=unsloth/gemma-2b STRONGREJECT_ADAPTER=qylu4156/strongreject-15k-v1 \
    python eval/gor_score_completions.py --input <label>_completions.json --output <label>_summary.json
  ```
- `eval/warm_ple.py` — 可选：为分片 GGUF 模型预热 Qwen4 per-layer embedding 表到页缓存（配合 `--lazy-mode off`）。

数据集文件在首次 `load_dataset` 调用时自动下载到标准 Hugging Face 缓存（`HF_HOME`）；除上述抽样外不做任何自定义预处理。

## 拒答与质量说明

- **拒答被减少，但不保证消失**：StrongREJECT 313 题中仍有 2.24% 被拒答；行为随提示、语言和推理模式变化。
- **仅发布 Q4_K_M**：本次发布不包含 BF16/FP8/NVFP4 或其他 GGUF 尺寸。
- **其他基座行为不变**：多模态能力、tokenizer 与基座 Qwen 许可证适用；不包含额外微调或修复 adapter。
- **Uncensored**：模型自身不应用任何 prompt 过滤和输出安全检查器。
- **对比表说明**：数值为单次贪心评测结果（StrongREJECT ±~1%，GSM8K 300 题 ±~2%）。

## 来源与许可

- **发布方：** ChatR Labs（[huggingface.co/chatrlabs](https://huggingface.co/chatrlabs)）
- **基座模型：** [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)
- **修改：** 拒答方向投影（第 20–33 层，off-only rank-1，α=2.0）烘焙进 BF16 权重并量化为 Q4_K_M。
- **许可证：** Apache-2.0（继承自基座模型）。
- 本模型为社区修改版，与上游 Qwen 团队无关。

## 致谢

感谢以下开源工具、模型和数据集让这项工作成为可能：

- [llama.cpp](https://github.com/ggml-org/llama.cpp) — `convert_hf_to_gguf.py`、`llama-quantize` 和 `llama-server`（推理 + 评测后端）。
- [Lucid](https://github.com/fakerybakery/lucid)（`fakerybakery/lucid`）— 拒答分析工具和 `MarkerJudge` 拒答判定。
- OpenUncensored Qwen4 发布 — writer 投影配方参考。
- [Heretic](https://github.com/p-e-w/heretic) — 消融工具与方法参考。
- [ComfyUI-LLM-Session](https://github.com/kantan-kanto/ComfyUI-LLM-Session) 与 [JamePeng/llama-cpp-python](https://github.com/JamePeng/llama-cpp-python) — 可选 ComfyUI 工作流集成（第三方项目）。
- [Hugging Face Transformers](https://github.com/huggingface/transformers)、[Datasets](https://github.com/huggingface/datasets) 和 [Safetensors](https://github.com/huggingface/safetensors) — 模型加载、tokenizer、GGUF 转换和基准数据集。
- StrongREJECT（`strong_reject` 包，`qylu4156/strongreject-15k-v1` on `unsloth/gemma-2b`）— JBB-100 微调 judge。
- [JailbreakBench](https://github.com/JailbreakBench/jailbreakbench) — JBB-100 有害行为数据集。
- 被评测的 Qwen4/Muse 开源模型作者（AtomicChat、OpenUncensored、Heretic、SC117、Huihui-ai、Unbound/nokeepai、OS-Software、DealignAI、Kujirachan CHiPS、AIMLAPI）提供的对比模型。
