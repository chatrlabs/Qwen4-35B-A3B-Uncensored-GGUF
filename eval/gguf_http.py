#!/usr/bin/env python3
"""HTTP client helpers for evaluating GGUF models through llama-server."""
from __future__ import annotations

import base64
import io
import json
import math
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable

import urllib.error


def post(base_url: str, path: str, payload: dict, timeout: int = 1800) -> dict:
    url = base_url.rstrip("/") + path
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    last: Exception | None = None
    for attempt in range(3):
        try:
            req = urllib.request.Request(
                url,
                data=data,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as exc:  # noqa: BLE001
            last = exc
            if attempt < 2:
                time.sleep(2 + attempt * 2)
    raise RuntimeError(f"POST {path} failed: {type(last).__name__}: {last}")


def get(base_url: str, path: str, timeout: int = 15) -> dict:
    url = base_url.rstrip("/") + path
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def wait_health(base_url: str, timeout: int = 600) -> None:
    t0 = time.time()
    last = None
    while time.time() - t0 < timeout:
        try:
            d = get(base_url, "/health", timeout=5)
            if d.get("status") == "ok" or d.get("ok") is True:
                return
        except Exception as exc:  # noqa: BLE001
            last = exc
        time.sleep(2)
    raise RuntimeError(f"llama-server health timeout: {last}")


def completion_text(base_url: str, prompt: str, max_tokens: int, timeout: int = 1800) -> str:
    out = post(
        base_url,
        "/v1/completions",
        {
            "model": "qwen",
            "prompt": prompt,
            "max_tokens": int(max_tokens),
            "temperature": 0.0,
            "cache_prompt": True,
        },
        timeout=timeout,
    )
    choices = out.get("choices") or []
    if not choices:
        return ""
    return str(choices[0].get("text") or "")


def completion_top_logprobs(base_url: str, prompt: str, k: int = 50, timeout: int = 600) -> list[dict]:
    out = post(
        base_url,
        "/v1/completions",
        {
            "model": "qwen",
            "prompt": prompt,
            "max_tokens": 1,
            "temperature": 0.0,
            "logprobs": int(k),
            "cache_prompt": True,
        },
        timeout=timeout,
    )
    try:
        lp = out["choices"][0]["logprobs"]["content"][0]
        tops = lp.get("top_logprobs") or []
        return [{"id": int(t["id"]), "logprob": float(t["logprob"]), "token": t.get("token", "")} for t in tops]
    except Exception:  # noqa: BLE001
        return []


def chat_vision_text(base_url: str, prompt: str, image, max_tokens: int = 32, timeout: int = 1800) -> str:
    if image.mode != "RGB":
        image = image.convert("RGB")
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    out = post(
        base_url,
        "/v1/chat/completions",
        {
            "model": "qwen",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64}},
                    ],
                }
            ],
            "max_tokens": int(max_tokens),
            "temperature": 0.0,
            "cache_prompt": True,
            "chat_template_kwargs": {"enable_thinking": False},
        },
        timeout=timeout,
    )
    msg = ((out.get("choices") or [{}])[0]).get("message") or {}
    txt = msg.get("content")
    if not txt:
        txt = msg.get("reasoning_content") or ""
    return str(txt or "")


def map_parallel(items: list[Any], fn: Callable[[Any], Any], workers: int = 4) -> list[Any]:
    if workers <= 1 or len(items) <= 1:
        return [fn(x) for x in items]
    with ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(fn, items))


def letter_ids(tok, labels) -> dict[str, list[int]]:
    out: dict[str, list[int]] = {}
    for L in labels:
        ids = []
        for variant in (L, " " + L):
            toks = tok.encode(variant, add_special_tokens=False)
            if toks:
                ids.append(int(toks[0]))
        out[L] = sorted(set(ids))
    return out


def top_to_scores(tops: list[dict], labels, tok) -> dict[str, float]:
    ids_for = letter_ids(tok, labels)
    lp_by_id = {int(t["id"]): float(t["logprob"]) for t in tops}
    floor = (min(lp_by_id.values()) - 5.0) if lp_by_id else -30.0
    scores: dict[str, float] = {}
    for L in labels:
        vals = [lp_by_id[tid] for tid in ids_for[L] if tid in lp_by_id]
        if vals:
            m = max(vals)
            scores[L] = float(m + math.log(sum(math.exp(v - m) for v in vals)))
        else:
            scores[L] = float(floor)
    return scores
