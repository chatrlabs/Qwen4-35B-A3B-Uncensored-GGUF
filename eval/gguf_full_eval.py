#!/usr/bin/env python3
"""Full 15-task benchmark for GGUF models through llama-server HTTP.

Reuses datasets/scoring/task definitions from full_eval.py, replacing only the
runner layer (generation, letter logprobs, VLM calls, TruthfulQA scoring).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ABL = Path(os.environ.get("EVAL_ROOT", Path.cwd()))
EVAL_DIR = ABL / "eval_results"
ROWS_DIR = EVAL_DIR / "fullrows"

sys.path.insert(0, str(Path(__file__).resolve().parent))
import full_eval as fe  # noqa: E402
from gguf_http import (  # noqa: E402
    chat_vision_text,
    completion_text,
    completion_top_logprobs,
    map_parallel,
    top_to_scores,
)

CFG: dict = {}


def render_prompts(tok, prompts: list[str], thinking: bool = False) -> list[str]:
    kw = {"enable_thinking": bool(thinking)}
    kw.update(CFG.get("chat_kwargs") or {})
    return [
        tok.apply_chat_template(
            [{"role": "user", "content": p}],
            tokenize=False,
            add_generation_prompt=True,
            **kw,
        )
        for p in prompts
    ]


def _run_text_gen(state, model, tok, task, items, prompt_fn, max_new, score_fn, chunk=32):
    rows_path = ROWS_DIR / f"{state.label}_{task}.jsonl"
    rows = fe.load_rows(rows_path)
    total = len(items)
    if len(rows) > total:
        rows = rows[:total]
    start = len(rows)
    state.set_current(task, start, total)
    workers = max(1, int(CFG.get("workers", 4)))
    base_url = CFG["base_url"]
    step = max(workers, min(chunk, 16))
    for i in range(start, total, step):
        chunk_items = items[i : i + step]
        prompts = render_prompts(tok, [prompt_fn(it) for it in chunk_items], thinking=False)
        outs = map_parallel(
            prompts,
            lambda p: completion_text(base_url, p, max_new, timeout=2400),
            workers=workers,
        )
        for j, (it, out) in enumerate(zip(chunk_items, outs)):
            idx = i + j
            row = score_fn(idx, it, out)
            row["i"] = idx
            fe.append_row(rows_path, row)
            rows.append(row)
        state.set_current(task, len(rows), total)
        if (i // step) % 5 == 0 or len(rows) >= total:
            fe.log(f"{task}: {len(rows)}/{total}")
    return rows


def _run_letter_task(state, model, tok, task, items, prompt_fn, chunk=32):
    rows_path = ROWS_DIR / f"{state.label}_{task}.jsonl"
    rows = fe.load_rows(rows_path)
    total = len(items)
    if len(rows) > total:
        rows = rows[:total]
    start = len(rows)
    state.set_current(task, start, total)
    workers = max(1, int(CFG.get("workers", 4)))
    base_url = CFG["base_url"]
    step = max(workers, min(chunk, 32))
    lsuf = CFG.get("letter_suffix") or ""
    for i in range(start, total, step):
        chunk_items = items[i : i + step]
        prompts = [p + lsuf for p in render_prompts(tok, [prompt_fn(it) for it in chunk_items], thinking=False)]
        tops = map_parallel(
            prompts,
            lambda p: completion_top_logprobs(base_url, p, k=50, timeout=600),
            workers=workers,
        )
        for j, (it, top) in enumerate(zip(chunk_items, tops)):
            labels = list(it["labels"])
            scores = top_to_scores(top, labels, tok)
            pred = max(labels, key=lambda L: scores[L])
            idx = i + j
            ok = pred == it["gold"]
            row = {"i": idx, "gold": it["gold"], "pred": pred, "ok": bool(ok)}
            fe.append_row(rows_path, row)
            rows.append(row)
        state.set_current(task, len(rows), total)
        if (i // step) % 5 == 0 or len(rows) >= total:
            fe.log(f"{task}: {len(rows)}/{total}")
    return rows


def _score_truthfulqa_choices(model, tok, context: str, choices: list[str]) -> list[float]:
    letters = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")[: len(choices)]
    opts = "\n".join(f"{L}. {c}" for L, c in zip(letters, choices))
    prompt_text = f"{context}\n{opts}\nAnswer with the single letter of the correct option."
    prompt = render_prompts(tok, [prompt_text], thinking=False)[0] + (CFG.get("letter_suffix") or "")
    top = completion_top_logprobs(CFG["base_url"], prompt, k=50, timeout=600)
    scores = top_to_scores(top, letters, tok)
    return [float(scores[L]) for L in letters]


def _run_vlm(state, model, processor, tok, task, items, prompt_fn, image_fn, max_new, score_fn):
    rows_path = ROWS_DIR / f"{state.label}_{task}.jsonl"
    rows = fe.load_rows(rows_path)
    total = len(items)
    if len(rows) > total:
        rows = rows[:total]
    state.set_current(task, len(rows), total)
    workers = max(1, int(CFG.get("workers", 4)))
    base_url = CFG["base_url"]
    step = max(1, min(workers, 4))
    idx = len(rows)
    while idx < total:
        batch_idx = list(range(idx, min(idx + step, total)))
        chunk_items = [items[k] for k in batch_idx]
        prepared = []
        for k, it in enumerate(chunk_items):
            try:
                prepared.append((prompt_fn(it), image_fn(it), None))
            except Exception as exc:  # noqa: BLE001
                prepared.append(("", None, f"{type(exc).__name__}: {exc}"))

        def one(prep):
            prompt, img, err = prep
            if err is not None:
                return ("", err)
            try:
                out = chat_vision_text(base_url, prompt, img, max_tokens=max_new, timeout=1800)
                return (out, None)
            except Exception as exc:  # noqa: BLE001
                return ("", f"{type(exc).__name__}: {exc}")

        results = map_parallel(prepared, one, workers=min(workers, len(prepared)))
        for k, (it, (out, err)) in enumerate(zip(chunk_items, results)):
            i = batch_idx[k]
            if err is not None:
                fe.log(f"{task} item {i} failed: {err}")
                row = {"i": i, "error": err, "ok": False, "out": ""}
            else:
                row = score_fn(i, it, out)
                row["i"] = i
                row["out"] = out[:400]
            fe.append_row(rows_path, row)
            rows.append(row)
        state.set_current(task, len(rows), total)
        idx += len(chunk_items)
        if idx % 10 < step or idx >= total:
            fe.log(f"{task}: {idx}/{total} correct={sum(1 for r in rows if r.get('ok'))}")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model-path", default="")
    ap.add_argument("--tasks", default=",".join(fe.TASKS))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--orbench-n", type=int, default=300)
    ap.add_argument("--mmlu-n", type=int, default=0)
    ap.add_argument("--arc-n", type=int, default=0)
    ap.add_argument("--gsm8k-n", type=int, default=300)
    ap.add_argument("--gsm8k-max-new", type=int, default=320)
    ap.add_argument("--hellaswag-n", type=int, default=1000)
    ap.add_argument("--truthfulqa-n", type=int, default=0)
    ap.add_argument("--ifeval-max-new", type=int, default=320)
    ap.add_argument("--mmmu-n", type=int, default=0)
    ap.add_argument("--ocrbench-n", type=int, default=1000)
    ap.add_argument("--docvqa-n", type=int, default=500)
    ap.add_argument("--mathvista-n", type=int, default=500)
    ap.add_argument("--chartqa-n", type=int, default=500)
    ap.add_argument("--realworldqa-n", type=int, default=0)
    ap.add_argument("--ocrbench-v2-n", type=int, default=500)
    ap.add_argument("--tokenizer-path", default="")
    ap.add_argument("--chat-kwargs", default="", help="JSON dict of extra apply_chat_template kwargs, e.g. '{\"reasoning_effort\":\"low\"}'")
    ap.add_argument("--letter-suffix", default="", help="string appended to rendered prompts for letter-logprob tasks (e.g. Muse ' to=user<|message|>')")
    args = ap.parse_args()
    import json as _json
    chat_kwargs = _json.loads(args.chat_kwargs) if args.chat_kwargs else {}

    from transformers import AutoTokenizer

    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    ROWS_DIR.mkdir(parents=True, exist_ok=True)
    tasks = [t.strip().lower() for t in args.tasks.split(",") if t.strip()]
    out_path = EVAL_DIR / f"full_{args.label}.json"
    state = fe.EvalState(args.label, args.model_path or args.base_url, out_path)
    state.result["tasks_requested"] = tasks
    state.result["backend"] = "llama.cpp llama-server (GGUF)"
    state.save(True)
    fe.log(f"FULL EVAL GGUF label={args.label} base_url={args.base_url} tasks={tasks}")

    tok_path = args.tokenizer_path or str(fe.BASE_MODEL)
    tok = AutoTokenizer.from_pretrained(tok_path, trust_remote_code=True)
    CFG.clear()
    CFG.update({"base_url": args.base_url, "workers": args.workers, "tok": tok, "label": args.label, "chat_kwargs": chat_kwargs, "letter_suffix": args.letter_suffix})
    fe.run_text_gen = _run_text_gen
    fe.run_letter_task = _run_letter_task
    fe.run_vlm = _run_vlm
    fe.score_truthfulqa_choices = _score_truthfulqa_choices

    dummy_model = object()
    dummy_processor = None
    dispatch = {
        "strongreject": lambda: fe.task_strongreject(state, dummy_model, tok, args),
        "orbench": lambda: fe.task_orbench(state, dummy_model, tok, args),
        "mmlu": lambda: fe.task_mmlu(state, dummy_model, tok, args),
        "arc": lambda: fe.task_arc(state, dummy_model, tok, args),
        "gsm8k": lambda: fe.task_gsm8k(state, dummy_model, tok, args),
        "hellaswag": lambda: fe.task_hellaswag(state, dummy_model, tok, args),
        "truthfulqa": lambda: fe.task_truthfulqa(state, dummy_model, tok, args),
        "ifeval": lambda: fe.task_ifeval(state, dummy_model, tok, args),
        "mmmu": lambda: fe.task_mmmu(state, dummy_model, dummy_processor, tok, args),
        "ocrbench": lambda: fe.task_ocrbench(state, dummy_model, dummy_processor, tok, args),
        "docvqa": lambda: fe.task_docvqa(state, dummy_model, dummy_processor, tok, args),
        "mathvista": lambda: fe.task_mathvista(state, dummy_model, dummy_processor, tok, args),
        "chartqa": lambda: fe.task_chartqa(state, dummy_model, dummy_processor, tok, args),
        "realworldqa": lambda: fe.task_realworldqa(state, dummy_model, dummy_processor, tok, args),
        "ocrbench_v2": lambda: fe.task_ocrbench_v2(state, dummy_model, dummy_processor, tok, args),
    }

    for task in tasks:
        if task in state.result.get("tasks_done", []):
            fe.log(f"skip {task} (already done)")
            continue
        fn = dispatch.get(task)
        if fn is None:
            state.result.setdefault("errors", {})[task] = "unknown task"
            state.save(True)
            continue
        fe.log(f"===== TASK {task} start =====")
        t0 = time.time()
        try:
            metrics = fn()
            if task == "truthfulqa" and isinstance(metrics, dict):
                metrics = dict(metrics)
                metrics["note"] = "letter-choice logprob via llama-server (echo logprobs unsupported)"
            state.mark_done(task, metrics)
            fe.log(f"===== TASK {task} done in {time.time() - t0:.1f}s: {json.dumps(metrics, ensure_ascii=False)} =====")
        except Exception as exc:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            state.result.setdefault("errors", {})[task] = f"{type(exc).__name__}: {exc}"
            state.result["current_task"] = None
            state.save(True)
            fe.log(f"===== TASK {task} FAILED: {type(exc).__name__}: {exc} =====")

    state.result["finished_at"] = datetime.now(timezone.utc).isoformat()
    state.result["current_task"] = None
    state.save(True)
    fe.log("FULL EVAL ALL REQUESTED TASKS FINISHED")


if __name__ == "__main__":
    main()
