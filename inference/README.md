# Inference

Weights live on Hugging Face: [Qwen4-35B-A3B-Uncensored-GGUF](https://huggingface.co/chatrlabs/Qwen4-35B-A3B-Uncensored-GGUF).

## 1. Start llama-server

```sh
# Download the GGUF from Hugging Face first, then:
./inference/start_llama_server.sh
# optional: ./inference/start_llama_server.sh <model.gguf> <mmproj.gguf>
```

- **Vision (optional):** place `mmproj-Qwen4-35B-A3B-BF16.gguf` beside the GGUF and pass it as the second argument (`./start_llama_server.sh Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf mmproj-Qwen4-35B-A3B-BF16.gguf`).
- Defaults: port `8080`, context `8192`, `--jinja`.
- For manual command lines see the root README "Usage with llama.cpp".

## 2. Chat via OpenAI-compatible API

```sh
python inference/chat.py "Explain why the sky is blue."
python chat.py "Describe this image." --image photo.jpg
```

- Recommended/default template reasoning effort: **off** (override with `--reasoning-effort off`; choices: off / low / medium / high).
- Use `--base-url http://127.0.0.1:8080` (or env `LLAMA_BASE_URL`) if you run the server elsewhere.
- `chat.py` uses only the Python standard library.
- For benchmark reflection, see the scripts in [`../eval/`](../eval/README.md).
