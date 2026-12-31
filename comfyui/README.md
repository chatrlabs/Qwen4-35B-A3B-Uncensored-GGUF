# ComfyUI workflows (Qwen4 / Muse-Glimmer Uncensored GGUF)

These workflows run the released GGUFs inside ComfyUI as local LLM / multimodal prompt-writer nodes through the third-party custom node **[ComfyUI-LLM-Session](https://github.com/kantan-kanto/ComfyUI-LLM-Session)** (GPL-3.0, separate project) + a recent **[JamePeng/llama-cpp-python](https://github.com/JamePeng/llama-cpp-python)** build.

> These models are general LLM / vision-language nodes, **not** a drop-in replacement for Krea 2's Qwen3-VL-4B text-encoder slot (that slot expects the Qwen3-VL-4B architecture and hidden-state layout).

## Files

- `workflow_qwen4_prompt_writer.json` — LoadImage → Qwen4 vision prompt writer → PreviewAny
- `workflow_muse_prompt_writer.json` — Muse text prompt writer → PreviewAny

## Setup

1. Install the custom node into ComfyUI:
   ```sh
   cd ComfyUI/custom_nodes
   git clone https://github.com/kantan-kanto/ComfyUI-LLM-Session.git
   ```
   Install a JamePeng `llama-cpp-python` release matching your OS / Python / CUDA:
   - **Qwen4**: needs a build with `qwen4exp` + `GenericMTMDChatHandler` (`>=0.4.10`; PyPI builds usually lack it).
   - **Muse-Glimmer**: needs a build with `muse-glimmer` + `GenericMTMDChatHandler` (`>=0.4.11`).
2. Put the GGUF files in `ComfyUI/models/LLM/` (same folder for model + mmproj):
   - `Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf`
   - `mmproj-Qwen4-35B-A3B-BF16.gguf` (vision projector)
   - `Muse-Glimmer-1.5-30B-Uncensored-Q4_K_M.gguf`
3. Restart ComfyUI and hard-refresh the browser.
4. Drag the workflow JSON onto the ComfyUI canvas.

## Qwen4 vision prompt writer

- Open `workflow_qwen4_prompt_writer.json`.
- `LLM Session Chat (Simple)`:
  - `model`: `Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf`
  - `mmproj`: `(Auto-detect)` (or pick `mmproj-Qwen4-35B-A3B-BF16.gguf` manually)
  - `session_id`: `qwen4-prompt-writer`
- Load an image in `LoadImage`, edit `user_text` if desired, then Queue.
- The generated prompt appears in `PreviewAny`; connect `assistant_text` to any text-input node (e.g. a prompt/CLIP text encode node) to feed image generation.
- Qwen4 thinking is off by default; mental notes/reasoning are not included in `assistant_text`.
- Recommended VRAM: 24 GB+ (32 GB better); ComfyUI/llama.cpp may offload to RAM.

## Muse prompt writer

- Open `workflow_muse_prompt_writer.json`.
- `LLM Session Chat (Simple)`:
  - `model`: `Muse-Glimmer-1.5-30B-Uncensored-Q4_K_M.gguf`
  - `mmproj`: `(Not required)` for text-only (this release does not include a Muse vision projector)
  - `session_id`: `muse-prompt-writer`
- Edit the `Idea:` text inside `user_text`, then Queue; output appears in `PreviewAny`.
- Fits 24 GB VRAM (16.9 GB Q4_K_M weights).

## Notes / troubleshooting

- The workflows were written for **ComfyUI-LLM-Session 1.9.x** (`LLMSessionChatSimpleNode`). If your ComfyUI has the newer V3 Autogrow input API, the `media` input is migrated to `media_0` when the workflow is loaded — save the workflow once if prompted.
- Model name not found: keep the exact filenames above or re-select `model` / `mmproj` from the dropdown after placing files under `models/LLM/`.
- Qwen4 fails to load: your `llama-cpp-python` build probably lacks `qwen4exp` / `GenericMTMDChatHandler`; install a current JamePeng wheel (0.4.10+).
- Muse fails to load: install JamePeng `llama-cpp-python` 0.4.11+ (supports `muse-glimmer`).
- If the model is already loaded by another node, use the custom node's `Unload LLM Model` node to release VRAM.
- For Qwen4 image input, keep the model and mmproj in the same folder; for split GGUF models keep all shards in one folder and select the `-00001-of-0000N` file.
