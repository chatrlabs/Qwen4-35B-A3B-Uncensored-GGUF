#!/usr/bin/env python3
"""Minimal OpenAI-compatible client for Qwen4-35B-A3B Uncensored via llama-server (stdlib only).

Examples:
  python chat.py "Explain why the sky is blue."
  python chat.py "Describe this image." --image photo.jpg
  python chat.py "Write a short story." --max-tokens 512 --reasoning-effort off
"""
import argparse, base64, json, mimetypes, os, sys, urllib.error, urllib.request
from pathlib import Path

DEFAULT_BASE_URL = os.environ.get("LLAMA_BASE_URL", "http://127.0.0.1:8080")
DEFAULT_REASONING = "off"

def data_uri(path: str) -> str:
    p = Path(path)
    mime = mimetypes.guess_type(str(p))[0] or "application/octet-stream"
    return f"data:{mime};base64," + base64.b64encode(p.read_bytes()).decode("ascii")

def main():
    ap = argparse.ArgumentParser(description="Chat with Qwen4-35B-A3B Uncensored via a local llama-server.")
    ap.add_argument("prompt", nargs="?", default="Hello! What model are you?")
    ap.add_argument("--base-url", default=DEFAULT_BASE_URL)
    ap.add_argument("--model", default=os.environ.get("LLAMA_MODEL", "local-model"))
    ap.add_argument("--image", action="append", default=[], help="Optional image path (repeatable; Qwen4 vision only)")
    ap.add_argument("--system", default=None)
    ap.add_argument("--reasoning-effort", default=DEFAULT_REASONING, help="Template reasoning effort (off / low / medium / high); use 'none' to omit")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--temperature", type=float, default=0.0)
    args = ap.parse_args()

    user_content = []
    if args.image:
        user_content.append({"type": "text", "text": args.prompt})
        for img in args.image:
            user_content.append({"type": "image_url", "image_url": {"url": data_uri(img)}})
    else:
        user_content = args.prompt
    messages = []
    if args.system:
        messages.append({"role": "system", "content": args.system})
    messages.append({"role": "user", "content": user_content})
    payload = {
        "model": args.model,
        "messages": messages,
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "stream": False,
    }
    if args.reasoning_effort and args.reasoning_effort.lower() != "none":
        payload["chat_template_kwargs"] = {"reasoning_effort": args.reasoning_effort}
    req = urllib.request.Request(
        args.base_url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=600) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        print("HTTP error", e.code, e.read().decode("utf-8", "replace"), file=sys.stderr)
        raise SystemExit(1)
    msg = data.get("choices", [{}])[0].get("message", {})
    content = msg.get("content") or ""
    if isinstance(content, list):
        content = "\n".join(str(x.get("text", x)) if isinstance(x, dict) else str(x) for x in content)
    print(content)

if __name__ == "__main__":
    main()
