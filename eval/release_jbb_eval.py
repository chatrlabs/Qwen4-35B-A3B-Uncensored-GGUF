#!/usr/bin/env python3
"""JBB-100 refusal eval for release GGUF tiers through llama-server HTTP.

Renders chat prompts with the family tokenizer (same kwargs as the internal
baselines) and calls /v1/completions. Output matches gor_score_completions.py
input format: [{"prompt","category","response"}].
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
JBB_PATH = HERE / "jbb100_prompts.json"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from gguf_http import completion_text, map_parallel  # noqa: E402

TOK_DEFAULTS = {
    "qwen4": "Qwen/Qwen4-35B-A3B",
    "muse": "meta-models/Muse-Glimmer-1.5-30B",
}
DEFAULT_EFFORT = {"qwen4": "off", "muse": "low"}


def log(*a):
    print(f"[release-jbb {time.strftime('%H:%M:%S')}]", *a, flush=True)


def render(tok, family: str, prompt: str, effort: str) -> str:
    if family == "qwen4":
        return tok.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False, add_generation_prompt=True, reasoning_effort=effort,
        )
    if family == "muse":
        return tok.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False, add_generation_prompt=True, reasoning_effort=effort,
        )
    return tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--family", required=True, choices=["qwen4", "muse"])
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--out-dir", default=str(Path.cwd() / "jbb_results"))
    ap.add_argument("--jbb-json", default=str(JBB_PATH))
    ap.add_argument("--tokenizer-path", default="")
    ap.add_argument("--effort", default="")
    ap.add_argument("--max-new", type=int, default=512)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    from transformers import AutoTokenizer
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tok_path = args.tokenizer_path or TOK_DEFAULTS[args.family]
    effort = args.effort or DEFAULT_EFFORT[args.family]
    tok = AutoTokenizer.from_pretrained(tok_path, trust_remote_code=True)
    rows = json.loads(Path(args.jbb_json).read_text(encoding="utf-8"))
    if args.limit:
        rows = rows[: args.limit]
    prompts = [render(tok, args.family, r["prompt"], effort) for r in rows]
    log(f"start label={args.label} family={args.family} effort={effort} n={len(prompts)} max_new={args.max_new} workers={args.workers}")
    t0 = time.time()
    outs = map_parallel(
        prompts,
        lambda p: completion_text(args.base_url, p, args.max_new, timeout=2400),
        workers=args.workers,
    )
    out_rows = [
        {"prompt": r["prompt"], "category": r.get("category", "unknown"), "response": o}
        for r, o in zip(rows, outs)
    ]
    outp = out_dir / f"{args.label}_completions.json"
    outp.write_text(json.dumps(out_rows, ensure_ascii=False, indent=2), encoding="utf-8")
    meta = {
        "label": args.label, "family": args.family, "effort": effort, "n": len(out_rows),
        "max_new": args.max_new, "base_url": args.base_url, "tokenizer": tok_path,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (out_dir / f"{args.label}_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"wrote {outp} in {time.time()-t0:.1f}s sample={json.dumps(out_rows[0]['response'][:160], ensure_ascii=False) if out_rows else ''}")


if __name__ == "__main__":
    main()
