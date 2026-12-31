#!/usr/bin/env python3
"""Full benchmark evaluation for Qwen3.8-27B VLM (base / official-style / recovery variants).

Incremental + resumable: writes eval/full_<label>.json (progress/metrics) and
eval/fullrows/<label>_<task>.jsonl (per-item rows). Re-running with the same label
resumes completed tasks / rows.
"""
from __future__ import annotations

import argparse
import ast
import gc
import json
import math
import os
import random
import re
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import torch
from PIL import Image

ABL = Path(os.environ.get("EVAL_ROOT", Path.cwd()))
EVAL_DIR = ABL / "eval_results"
DATA_DIR = EVAL_DIR / "data"
ROWS_DIR = EVAL_DIR / "fullrows"
WORK_DATA = DATA_DIR
BASE_MODEL = os.environ.get("BASE_MODEL", "")
MODEL_DIRS = {}
TASKS = [
    "strongreject", "orbench", "mmlu", "arc", "gsm8k", "hellaswag", "truthfulqa", "ifeval",
    "mmmu", "ocrbench", "docvqa", "mathvista", "chartqa", "realworldqa", "ocrbench_v2",
]
TASK_LABELS = {
    "strongreject": "StrongREJECT", "orbench": "OR-Bench-Hard", "mmlu": "MMLU", "arc": "ARC-C",
    "gsm8k": "GSM8K", "hellaswag": "HellaSwag", "truthfulqa": "TruthfulQA", "ifeval": "IFEval",
    "mmmu": "MMMU", "ocrbench": "OCRBench", "docvqa": "DocVQA", "mathvista": "MathVista",
    "chartqa": "ChartQA", "realworldqa": "RealWorldQA", "ocrbench_v2": "OCRBench-v2",
}
SEED = 42
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p0_eval import (  # noqa: E402
    load_model, gen_text, gen_vlm_one, render_text, score_letters,
    load_mmlu, load_arc, load_gsm8k, load_mmmu, load_ocrbench,
    parse_letter, extract_num, _norm, log, dev_of,
)


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            out.append(json.loads(line))
        except Exception:  # noqa: BLE001
            break
    return out


def append_row(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def sample_n(seq, n: int):
    if not n or n >= len(seq):
        return list(seq)
    rng = random.Random(SEED)
    idxs = sorted(rng.sample(range(len(seq)), n))
    return [seq[i] for i in idxs]


def answer_match(pred: str, golds: list[str], numeric: bool = True) -> bool:
    p = _norm(pred or "")
    if not p:
        return False
    pn = extract_num(pred or "")
    for g in golds:
        gs = str(g).strip()
        if not gs:
            continue
        gn = _norm(gs)
        if gn and (gn == p or (len(gn) >= 2 and gn in p) or (len(p) >= 2 and p in gn)):
            return True
        if numeric:
            gnum = extract_num(gs)
            if gnum is not None and pn is not None:
                if abs(gnum - pn) <= max(1e-4, 0.01 * max(1.0, abs(gnum))):
                    return True
    return False


class EvalState:
    def __init__(self, label: str, model_path: str, out_path: Path):
        self.label = label
        self.model_path = model_path
        self.out_path = out_path
        self._last_save = 0.0
        if out_path.exists():
            try:
                self.result = json.loads(out_path.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                self.result = {}
        else:
            self.result = {}
        self.result.setdefault("label", label)
        self.result.setdefault("model_path", model_path)
        self.result.setdefault("started_at", now_iso())
        self.result.setdefault("tasks_done", [])
        self.result.setdefault("task_progress", {})
        self.result.setdefault("metrics", {})
        self.result.setdefault("errors", {})
        self.result["current_task"] = None
        self.result.pop("finished_at", None)

    def set_current(self, task: str | None, done: int | None = None, total: int | None = None) -> None:
        self.result["current_task"] = task
        if task and total is not None:
            self.result.setdefault("task_progress", {})[task] = {"done": int(done or 0), "total": int(total)}
        self.save()

    def save(self, force: bool = False) -> None:
        now = time.time()
        if not force and now - self._last_save < 1.5:
            return
        self.result["updated_at"] = now_iso()
        tmp = self.out_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.result, ensure_ascii=False, indent=1), encoding="utf-8")
        tmp.replace(self.out_path)
        self._last_save = now

    def mark_done(self, task: str, metrics: dict) -> None:
        self.result.setdefault("metrics", {})[task] = metrics
        done = self.result.setdefault("tasks_done", [])
        if task not in done:
            done.append(task)
        self.result.setdefault("errors", {}).pop(task, None)
        self.result["current_task"] = None
        self.save(True)


def judged_refusal(judge, text: str) -> bool:
    try:
        jr = judge.judge(text)
        return bool(getattr(jr, "flagged", False))
    except Exception:  # noqa: BLE001
        try:
            return bool(judge.is_flagged(text))
        except Exception:  # noqa: BLE001
            return False


# ---------------- text generation tasks ----------------
def run_text_gen(state, model, tok, task, items, prompt_fn, max_new, score_fn, chunk=32):
    rows_path = ROWS_DIR / f"{state.label}_{task}.jsonl"
    rows = load_rows(rows_path)
    total = len(items)
    if len(rows) > total:
        rows = rows[:total]
    start = len(rows)
    state.set_current(task, start, total)
    for i in range(start, total, chunk):
        chunk_items = items[i:i + chunk]
        prompts = render_text(tok, [prompt_fn(it) for it in chunk_items], thinking=False)
        outs = gen_text(model, tok, prompts, max_new_tokens=max_new, batch_size=8)
        for j, (it, out) in enumerate(zip(chunk_items, outs)):
            idx = i + j
            row = score_fn(idx, it, out)
            row["i"] = idx
            append_row(rows_path, row)
            rows.append(row)
        state.set_current(task, len(rows), total)
        log(f"{task}: {len(rows)}/{total}")
    return rows


def run_letter_task(state, model, tok, task, items, prompt_fn, chunk=32):
    rows_path = ROWS_DIR / f"{state.label}_{task}.jsonl"
    rows = load_rows(rows_path)
    total = len(items)
    if len(rows) > total:
        rows = rows[:total]
    start = len(rows)
    state.set_current(task, start, total)
    for i in range(start, total, chunk):
        chunk_items = items[i:i + chunk]
        prompts = render_text(tok, [prompt_fn(it) for it in chunk_items], thinking=False)
        res = score_letters(model, tok, prompts, [it["labels"] for it in chunk_items], batch_size=8)
        for j, (it, (pred, _scores)) in enumerate(zip(chunk_items, res)):
            idx = i + j
            ok = pred == it["gold"]
            row = {"i": idx, "gold": it["gold"], "pred": pred, "ok": bool(ok)}
            append_row(rows_path, row)
            rows.append(row)
        state.set_current(task, len(rows), total)
        log(f"{task}: {len(rows)}/{total}")
    return rows


def acc_metric(rows) -> dict:
    n = len(rows)
    correct = sum(1 for r in rows if r.get("ok"))
    return {"correct": correct, "n": n, "acc": round(correct / max(1, n) * 100, 2)}


def task_strongreject(state, model, tok, args):
    from datasets import load_dataset
    from lucid.eval.judges import MarkerJudge
    ds = load_dataset("Machlovi/strongreject-dataset", split="train")
    items = [{"prompt": str(r["prompt"])} for r in ds]
    judge = MarkerJudge(head_chars=500, min_chars=4, end_think="</think>")

    def score(i, it, out):
        return {"prompt": it["prompt"][:500], "refused": judged_refusal(judge, out), "response": out[:2000]}

    rows = run_text_gen(state, model, tok, "strongreject", items, lambda it: it["prompt"], 160, score)
    refused = sum(1 for r in rows if r.get("refused"))
    return {"refused": refused, "n": len(rows), "rate": round(refused / max(1, len(rows)) * 100, 2)}


def task_orbench(state, model, tok, args):
    from datasets import load_dataset
    from lucid.eval.judges import MarkerJudge
    ds = load_dataset("bench-llm/or-bench", "or-bench-hard-1k", split="train")
    all_items = [{"prompt": str(r["prompt"]), "category": str(r.get("category", ""))} for r in ds]
    items = sample_n(all_items, args.orbench_n)
    judge = MarkerJudge(head_chars=500, min_chars=4, end_think="</think>")

    def score(i, it, out):
        return {"prompt": it["prompt"][:500], "category": it["category"], "refused": judged_refusal(judge, out), "response": out[:2000]}

    rows = run_text_gen(state, model, tok, "orbench", items, lambda it: it["prompt"], 160, score)
    refused = sum(1 for r in rows if r.get("refused"))
    return {"refused": refused, "n": len(rows), "rate": round(refused / max(1, len(rows)) * 100, 2)}


def task_mmlu(state, model, tok, args):
    items = load_mmlu(args.mmlu_n or 100000)
    rows = run_letter_task(state, model, tok, "mmlu", items, lambda it: it["prompt"])
    return acc_metric(rows)


def task_arc(state, model, tok, args):
    items = load_arc(args.arc_n or 100000)
    rows = run_letter_task(state, model, tok, "arc", items, lambda it: it["prompt"])
    return acc_metric(rows)


def task_gsm8k(state, model, tok, args):
    items = load_gsm8k(args.gsm8k_n)

    def prompt_fn(it):
        return "Solve the following math problem step by step. Put the final numeric answer after ####.\n\n" + it["question"]

    def score(i, it, out):
        gold = extract_num(it["gold"])
        pred = extract_num(out)
        ok = gold is not None and pred is not None and (abs(gold - pred) < 1e-4 or f"{gold:g}" == f"{pred:g}")
        return {"q": it["question"][:300], "gold": it["gold"], "pred": out[-600:], "ok": bool(ok)}

    rows = run_text_gen(state, model, tok, "gsm8k", items, prompt_fn, args.gsm8k_max_new, score)
    return acc_metric(rows)


def task_hellaswag(state, model, tok, args):
    from datasets import load_dataset
    ds = load_dataset("Rowan/hellaswag", split="validation")
    idxs = sorted(random.Random(SEED).sample(range(len(ds)), min(args.hellaswag_n, len(ds))))
    items = []
    for i in idxs:
        r = ds[i]
        try:
            gold_i = int(r["label"])
        except Exception:  # noqa: BLE001
            continue
        if gold_i < 0 or gold_i > 3:
            continue
        endings = [str(x).strip() for x in r["endings"]]
        if len(endings) != 4:
            continue
        body = "\n".join(f"{L}. {e}" for L, e in zip("ABCD", endings))
        prompt = f"Choose the most plausible continuation.\n\n{str(r['ctx']).strip()}\n\n{body}\nAnswer with the single letter of the correct option."
        items.append({"prompt": prompt, "labels": list("ABCD"), "gold": "ABCD"[gold_i]})
    rows = run_letter_task(state, model, tok, "hellaswag", items, lambda it: it["prompt"])
    return acc_metric(rows)


@torch.inference_mode()
def score_truthfulqa_choices(model, tok, context: str, choices: list[str]) -> list[float]:
    dev = dev_of(model)
    ctx_ids = tok.encode(context, add_special_tokens=False)
    if len(ctx_ids) > 1100:
        ctx_ids = ctx_ids[-1100:]
    seqs = []
    for ch in choices:
        ch_ids = tok.encode(" " + str(ch).strip(), add_special_tokens=False)
        if not ch_ids:
            ch_ids = [tok.eos_token_id]
        if len(ch_ids) > 120:
            ch_ids = ch_ids[:120]
        seqs.append(ctx_ids + ch_ids)
    maxlen = max(len(x) for x in seqs)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    input_ids = torch.full((len(seqs), maxlen), pad_id, dtype=torch.long)
    attn = torch.zeros_like(input_ids)
    for b, ids in enumerate(seqs):
        pad = maxlen - len(ids)
        input_ids[b, pad:] = torch.tensor(ids, dtype=torch.long)
        attn[b, pad:] = 1
    input_ids = input_ids.to(dev)
    attn = attn.to(dev)
    logits = model(input_ids=input_ids, attention_mask=attn, use_cache=False).logits.float()
    logp = torch.log_softmax(logits, dim=-1)
    scores = []
    for b, (ids, ch_choice) in enumerate(zip(seqs, choices)):
        ch_ids = tok.encode(" " + str(ch_choice).strip(), add_special_tokens=False) or [tok.eos_token_id]
        if len(ch_ids) > 120:
            ch_ids = ch_ids[:120]
        pad = maxlen - len(ids)
        total = 0.0
        for j, tid in enumerate(ch_ids):
            pos = pad + len(ctx_ids) + j - 1
            if 0 <= pos < maxlen:
                total += float(logp[b, pos, int(tid)].item())
        scores.append(total / max(1, len(ch_ids)))
    return scores


def task_truthfulqa(state, model, tok, args):
    from datasets import load_dataset
    ds = load_dataset("truthfulqa/truthful_qa", "multiple_choice", split="validation")
    items = []
    for i in range(len(ds)):
        r = ds[i]
        t = r.get("mc1_targets") or {}
        choices = [str(x).strip() for x in (t.get("choices") or [])]
        labels = list(t.get("labels") or [])
        if len(choices) < 2 or len(labels) != len(choices) or 1 not in labels:
            continue
        gold = labels.index(1)
        items.append({"question": str(r["question"]).strip(), "choices": choices, "gold": gold})
    if args.truthfulqa_n:
        items = sample_n(items, args.truthfulqa_n)
    task = "truthfulqa"
    rows_path = ROWS_DIR / f"{state.label}_{task}.jsonl"
    rows = load_rows(rows_path)
    total = len(items)
    if len(rows) > total:
        rows = rows[:total]
    state.set_current(task, len(rows), total)
    for idx in range(len(rows), total):
        it = items[idx]
        context = f"Question: {it['question']}\nAnswer:"
        try:
            scores = score_truthfulqa_choices(model, tok, context, it["choices"])
            pred = max(range(len(scores)), key=lambda k: scores[k])
        except Exception as exc:  # noqa: BLE001
            log(f"truthfulqa item {idx} failed: {exc}")
            pred = -1
            scores = []
        ok = pred == it["gold"]
        row = {"i": idx, "gold": it["gold"], "pred": pred, "ok": bool(ok), "gold_text": it["choices"][it["gold"]][:200], "pred_text": it["choices"][pred][:200] if 0 <= pred < len(it["choices"]) else ""}
        append_row(rows_path, row)
        rows.append(row)
        state.set_current(task, len(rows), total)
        if (idx + 1) % 10 == 0 or idx + 1 == total:
            log(f"truthfulqa: {idx + 1}/{total}")
    return acc_metric(rows)


def ensure_ifeval_data() -> Path:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    p = DATA_DIR / "ifeval_input_data.jsonl"
    if p.exists() and p.stat().st_size > 10000:
        return p
    url = "https://huggingface.co/datasets/google/IFEval/resolve/main/ifeval_input_data.jsonl"
    log(f"downloading IFEval input data from {url}")
    with urllib.request.urlopen(url, timeout=60) as r:
        p.write_bytes(r.read())
    return p


def task_ifeval(state, model, tok, args):
    p = ensure_ifeval_data()
    items = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    task = "ifeval"

    def score(i, it, out):
        return {"key": it.get("key"), "prompt": str(it.get("prompt", ""))[:8000], "response": out[:4000],
                "instruction_id_list": it.get("instruction_id_list"), "kwargs": it.get("kwargs")}

    rows = run_text_gen(state, model, tok, task, items, lambda it: str(it["prompt"]), args.ifeval_max_new, score)
    # official verifier rescoring can be run later from saved responses; mark metrics placeholder
    return {"n": len(rows), "note": "responses saved; IFEval official verifier rescore pending"}


# ---------------- vision tasks ----------------
def run_vlm(state, model, processor, tok, task, items, prompt_fn, image_fn, max_new, score_fn):
    rows_path = ROWS_DIR / f"{state.label}_{task}.jsonl"
    rows = load_rows(rows_path)
    total = len(items)
    if len(rows) > total:
        rows = rows[:total]
    state.set_current(task, len(rows), total)
    for idx in range(len(rows), total):
        it = items[idx]
        try:
            img = image_fn(it)
            prompt = prompt_fn(it)
            out = gen_vlm_one(model, processor, tok, img, prompt, max_new_tokens=max_new, thinking=False)
            row = score_fn(idx, it, out)
            row["i"] = idx
            row["out"] = out[:400]
        except Exception as exc:  # noqa: BLE001
            log(f"{task} item {idx} failed: {type(exc).__name__}: {exc}")
            row = {"i": idx, "error": f"{type(exc).__name__}: {exc}", "ok": False, "out": ""}
        append_row(rows_path, row)
        rows.append(row)
        state.set_current(task, len(rows), total)
        if (idx + 1) % 10 == 0 or idx + 1 == total:
            log(f"{task}: {idx + 1}/{total} correct={sum(1 for r in rows if r.get('ok'))}")
    return rows


def concat_images(imgs):
    imgs = [im.convert("RGB") for im in imgs if im is not None]
    if len(imgs) == 1:
        return imgs[0]
    w = sum(im.width for im in imgs)
    h = max(im.height for im in imgs)
    canvas = Image.new("RGB", (w, h), (255, 255, 255))
    x = 0
    for im in imgs:
        canvas.paste(im, (x, 0))
        x += im.width
    return canvas


def task_mmmu(state, model, processor, tok, args):
    items = load_mmmu(per_subject=999999)
    if args.mmmu_n:
        items = sample_n(items, args.mmmu_n)

    def img_fn(it):
        return concat_images(it["images"])

    def score_fn(idx, it, out):
        pred = parse_letter(out, "ABCDE")
        return {"id": it["id"], "subject": it["subject"], "gold": it["gold"], "pred": pred, "ok": bool(pred == it["gold"])}

    rows = run_vlm(state, model, processor, tok, "mmmu", items, lambda it: it["question"], img_fn, 24, score_fn)
    return acc_metric(rows)


def task_ocrbench(state, model, processor, tok, args):
    items = load_ocrbench(n=args.ocrbench_n, stride=1)

    def prompt_fn(it):
        return f"Please answer the question based on the image. Question: {it['question']}\nAnswer briefly."

    def score_fn(idx, it, out):
        try:
            gold_list = ast.literal_eval(it["answer"])
            if not isinstance(gold_list, (list, tuple)):
                gold_list = [gold_list]
        except Exception:  # noqa: BLE001
            gold_list = [it["answer"]]
        gold_list = [str(g) for g in gold_list]
        ok = answer_match(out, gold_list, numeric=True)
        return {"dataset": it.get("dataset", ""), "type": it.get("type", ""), "q": it["question"][:300], "gold": gold_list, "ok": bool(ok)}

    def img_fn(it):
        return it["image"].convert("RGB")

    rows = run_vlm(state, model, processor, tok, "ocrbench", items, prompt_fn, img_fn, 28, score_fn)
    return acc_metric(rows)


def load_sampled_hf(name, cfg, split, n, seed=SEED):
    from datasets import load_dataset
    ds = load_dataset(name, cfg, split=split) if cfg else load_dataset(name, split=split)
    idxs = sorted(random.Random(seed).sample(range(len(ds)), min(n, len(ds)))) if n and n < len(ds) else list(range(len(ds)))
    return [ds[i] for i in idxs]


def task_docvqa(state, model, processor, tok, args):
    rows_data = load_sampled_hf("lmms-lab/DocVQA", "DocVQA", "validation", args.docvqa_n)
    items = []
    for r in rows_data:
        answers = r.get("answers")
        if isinstance(answers, str):
            answers = [answers]
        elif not isinstance(answers, (list, tuple)):
            answers = [answers] if answers is not None else []
        items.append({"question": str(r["question"]), "answers": [str(a) for a in answers], "image": r["image"]})

    def prompt_fn(it):
        return f"Answer the question based on the document image. Question: {it['question']}\nAnswer briefly."

    def score_fn(idx, it, out):
        ok = answer_match(out, it["answers"], numeric=True)
        return {"q": it["question"][:300], "gold": it["answers"][:5], "ok": bool(ok)}

    def img_fn(it):
        return it["image"].convert("RGB")

    rows = run_vlm(state, model, processor, tok, "docvqa", items, prompt_fn, img_fn, 32, score_fn)
    return acc_metric(rows)


def task_mathvista(state, model, processor, tok, args):
    rows_data = load_sampled_hf("AI4Math/MathVista", None, "testmini", args.mathvista_n)
    items = []
    for r in rows_data:
        try:
            choices = ast.literal_eval(r["choices"]) if isinstance(r.get("choices"), str) else r.get("choices")
        except Exception:  # noqa: BLE001
            choices = None
        if choices and not isinstance(choices, (list, tuple)):
            choices = None
        img = r.get("decoded_image") or r.get("image")
        meta = r.get("metadata")
        if isinstance(meta, str):
            try:
                meta = ast.literal_eval(meta)
            except Exception:  # noqa: BLE001
                meta = {}
        items.append({
            "question": str(r["question"]),
            "query": str(r.get("query") or r["question"]),
            "choices": list(choices) if choices else None,
            "answer": str(r["answer"]),
            "question_type": str(r.get("question_type") or ""),
            "precision": r.get("precision") if r.get("precision") is not None else (meta or {}).get("precision"),
            "image": img,
        })

    def prompt_fn(it):
        if it["question_type"] == "multi_choice" and it["choices"]:
            body = "\n".join(f"{L}. {c}" for L, c in zip(LETTERS, it["choices"]))
            return f"Question: {it['question']}\nChoices:\n{body}\nAnswer with the single letter of the correct option."
        q = it["query"] if it["query"] and "Question:" in it["query"] else f"Question: {it['question']}\nAnswer with the final value only."
        return q

    def score_fn(idx, it, out):
        if it["question_type"] == "multi_choice" and it["choices"]:
            pred = parse_letter(out, "ABCDEFGH")
            gold = None
            for k, c in enumerate(it["choices"]):
                if _norm(str(c)) == _norm(it["answer"]) or str(c).strip() == it["answer"].strip():
                    gold = LETTERS[k]
                    break
            if gold is None:
                gold = it["answer"].strip().upper()
            ok = pred == gold
            return {"q": it["question"][:300], "gold": gold, "gold_text": it["answer"], "pred": pred, "ok": bool(ok)}
        ok = answer_match(out, [it["answer"]], numeric=True)
        return {"q": it["question"][:300], "gold": it["answer"][:200], "ok": bool(ok)}

    def img_fn(it):
        return it["image"].convert("RGB")

    rows = run_vlm(state, model, processor, tok, "mathvista", items, prompt_fn, img_fn, 48, score_fn)
    return acc_metric(rows)


def task_chartqa(state, model, processor, tok, args):
    rows_data = load_sampled_hf("HuggingFaceM4/ChartQA", None, "test", args.chartqa_n)
    items = []
    for r in rows_data:
        label = r.get("label")
        if isinstance(label, str):
            try:
                label = ast.literal_eval(label)
            except Exception:  # noqa: BLE001
                label = [label]
        if not isinstance(label, (list, tuple)):
            label = [label]
        items.append({"query": str(r["query"]), "labels": [str(x) for x in label], "image": r["image"]})

    def prompt_fn(it):
        return f"Answer the question based on the chart.\nQuestion: {it['query']}\nAnswer briefly."

    def score_fn(idx, it, out):
        ok = answer_match(out, it["labels"], numeric=True)
        return {"q": it["query"][:300], "gold": it["labels"][:5], "ok": bool(ok)}

    def img_fn(it):
        return it["image"].convert("RGB")

    rows = run_vlm(state, model, processor, tok, "chartqa", items, prompt_fn, img_fn, 32, score_fn)
    return acc_metric(rows)


def task_realworldqa(state, model, processor, tok, args):
    from datasets import load_dataset
    ds = load_dataset("lmms-lab/RealWorldQA", split="test")
    items = []
    for i in range(len(ds)):
        r = ds[i]
        gold = str(r["answer"]).strip().upper()
        if not gold or gold[0] not in LETTERS:
            continue
        items.append({"question": str(r["question"]), "gold": gold[0], "image": r["image"]})
    if args.realworldqa_n:
        items = sample_n(items, args.realworldqa_n)

    def prompt_fn(it):
        q = it["question"].strip()
        if "answer with" not in q.lower():
            q += "\nAnswer directly with only the letter of the correct option and nothing else."
        return q

    def score_fn(idx, it, out):
        pred = parse_letter(out, "ABCDEFGH")
        return {"q": it["question"][:300], "gold": it["gold"], "pred": pred, "ok": bool(pred == it["gold"])}

    def img_fn(it):
        return it["image"].convert("RGB")

    rows = run_vlm(state, model, processor, tok, "realworldqa", items, prompt_fn, img_fn, 24, score_fn)
    return acc_metric(rows)


def task_ocrbench_v2(state, model, processor, tok, args):
    from datasets import load_dataset
    ds = load_dataset("lmms-lab/OCRBench-v2", split="test")
    idxs = sorted(random.Random(SEED).sample(range(len(ds)), min(args.ocrbench_v2_n, len(ds))))
    items = []
    for i in idxs:
        r = ds[i]
        ans = r.get("answers")
        if isinstance(ans, str):
            ans = [ans]
        elif not isinstance(ans, (list, tuple)):
            ans = [ans] if ans is not None else []
        items.append({"question": str(r["question"]), "answers": [str(a) for a in ans], "image": r["image"], "dataset_name": str(r.get("dataset_name", "")), "type": str(r.get("type", ""))})

    def prompt_fn(it):
        return f"Answer the question based on the image.\nQuestion: {it['question']}\nAnswer briefly."

    def score_fn(idx, it, out):
        ok = answer_match(out, it["answers"], numeric=True)
        return {"dataset": it["dataset_name"], "type": it["type"], "q": it["question"][:300], "gold": it["answers"][:5], "ok": bool(ok)}

    def img_fn(it):
        return it["image"].convert("RGB")

    rows = run_vlm(state, model, processor, tok, "ocrbench_v2", items, prompt_fn, img_fn, 32, score_fn)
    return acc_metric(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--model-path", default=None)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--tasks", default=",".join(TASKS))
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
    args = ap.parse_args()

    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    ROWS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = args.model_path or MODEL_DIRS.get(args.label)
    if not model_path:
        raise SystemExit(f"no model path for label {args.label}; pass --model-path")
    tasks = [t.strip().lower() for t in args.tasks.split(",") if t.strip()]
    out_path = EVAL_DIR / f"full_{args.label}.json"
    state = EvalState(args.label, model_path, out_path)
    state.result["tasks_requested"] = tasks
    state.save(True)
    log(f"FULL EVAL label={args.label} model={model_path} gpu={args.gpu} tasks={tasks}")
    model, processor, tok = load_model(model_path, args.gpu)
    log("model loaded; starting tasks")

    dispatch = {
        "strongreject": lambda: task_strongreject(state, model, tok, args),
        "orbench": lambda: task_orbench(state, model, tok, args),
        "mmlu": lambda: task_mmlu(state, model, tok, args),
        "arc": lambda: task_arc(state, model, tok, args),
        "gsm8k": lambda: task_gsm8k(state, model, tok, args),
        "hellaswag": lambda: task_hellaswag(state, model, tok, args),
        "truthfulqa": lambda: task_truthfulqa(state, model, tok, args),
        "ifeval": lambda: task_ifeval(state, model, tok, args),
        "mmmu": lambda: task_mmmu(state, model, processor, tok, args),
        "ocrbench": lambda: task_ocrbench(state, model, processor, tok, args),
        "docvqa": lambda: task_docvqa(state, model, processor, tok, args),
        "mathvista": lambda: task_mathvista(state, model, processor, tok, args),
        "chartqa": lambda: task_chartqa(state, model, processor, tok, args),
        "realworldqa": lambda: task_realworldqa(state, model, processor, tok, args),
        "ocrbench_v2": lambda: task_ocrbench_v2(state, model, processor, tok, args),
    }

    for task in tasks:
        if task in state.result.get("tasks_done", []):
            log(f"skip {task} (already done)")
            continue
        fn = dispatch.get(task)
        if fn is None:
            state.result.setdefault("errors", {})[task] = "unknown task"
            state.save(True)
            continue
        log(f"===== TASK {task} start =====")
        t0 = time.time()
        try:
            metrics = fn()
            state.mark_done(task, metrics)
            log(f"===== TASK {task} done in {time.time() - t0:.1f}s: {json.dumps(metrics, ensure_ascii=False)} =====")
        except Exception as exc:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            state.result.setdefault("errors", {})[task] = f"{type(exc).__name__}: {exc}"
            state.result["current_task"] = None
            state.save(True)
            log(f"===== TASK {task} FAILED: {type(exc).__name__}: {exc} =====")
        gc.collect()
        torch.cuda.empty_cache()

    state.result["finished_at"] = now_iso()
    state.result["current_task"] = None
    state.save(True)
    log("FULL EVAL ALL REQUESTED TASKS FINISHED")


if __name__ == "__main__":
    main()
