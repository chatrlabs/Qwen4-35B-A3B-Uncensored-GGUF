#!/usr/bin/env python3
"""P0 evaluation for Qwen3.8-27B base / abliterated models.

Tasks: kl (harmless first-token top-k), xstest (over-refusal), mmlu, arc, gsm8k, mmmu, ocrbench.
Saves incremental JSON to eval_results/p0_<label>.json.
"""
from __future__ import annotations

import argparse
import ast
import csv
import gc
import inspect
import json
import math
import os
import random
import re
import time
import urllib.request
import zlib
from datetime import datetime, timezone
from pathlib import Path

import torch
from PIL import Image

ABL = Path(os.environ.get("EVAL_ROOT", Path.cwd()))
EVAL_DIR = ABL / "eval_results"
DATA_DIR = EVAL_DIR / "data"
WORK_DATA = DATA_DIR
BASE_MODEL = os.environ.get("BASE_MODEL", "")
EDITED_MODEL = os.environ.get("EDITED_MODEL", "")
SEED = 42
LETTERS = "ABCDE"


def log(msg: str) -> None:
    print(f"[p0 {datetime.now().strftime('%H:%M:%S')}] {msg}", flush=True)


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except Exception:
        pass
    torch.manual_seed(seed)


def load_model(path: str, gpu: int):
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

    log(f"loading processor+model from {path} on cuda:{gpu}")
    processor = AutoProcessor.from_pretrained(path)
    tok = processor.tokenizer
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    t0 = time.time()
    model = AutoModelForImageTextToText.from_pretrained(
        path,
        quantization_config=bnb,
        device_map={"": f"cuda:{gpu}"},
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    )
    model.eval()
    log(f"model loaded in {time.time() - t0:.1f}s")
    return model, processor, tok


def dev_of(model):
    return next(model.parameters()).device


def render_text(tok, prompts, thinking: bool = False):
    return [
        tok.apply_chat_template(
            [{"role": "user", "content": p}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=bool(thinking),
        )
        for p in prompts
    ]


@torch.inference_mode()
def gen_text(model, tok, prompts, max_new_tokens: int = 160, batch_size: int = 4, max_input_len: int = 2048):
    outs = []
    bs = max(1, batch_size)
    dev = dev_of(model)
    i = 0
    while i < len(prompts):
        batch = prompts[i : i + bs]
        try:
            enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=max_input_len)
            enc = {k: v.to(dev) for k, v in enc.items()}
            with torch.inference_mode():
                gen = model.generate(
                    **enc,
                    max_new_tokens=int(max_new_tokens),
                    do_sample=False,
                    pad_token_id=tok.pad_token_id,
                    eos_token_id=tok.eos_token_id,
                    use_cache=True,
                )
            new = gen[:, enc["input_ids"].shape[1] :]
            texts = tok.batch_decode(new, skip_special_tokens=True)
            outs.extend(texts)
            i += len(batch)
            if i % 20 < bs or i >= len(prompts):
                log(f"  generated {i}/{len(prompts)} (bs={bs})")
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            if bs <= 1:
                raise
            bs = max(1, bs // 2)
            log(f"  OOM -> retry with batch_size={bs}")
    return outs


@torch.inference_mode()
def score_letters(model, tok, prompts, labels_list, batch_size: int = 4, max_input_len: int = 2048):
    """Logprob letter choice for multiple-choice prompts. Returns list of (pred, scores dict)."""
    dev = dev_of(model)
    # token ids for each letter (with/without leading space)
    letter_ids: dict[str, list[int]] = {}
    for L in LETTERS:
        ids = []
        for variant in (L, " " + L):
            toks = tok.encode(variant, add_special_tokens=False)
            if toks:
                ids.append(int(toks[0]))
        letter_ids[L] = sorted(set(ids))
    res = []
    bs = max(1, batch_size)
    for i in range(0, len(prompts), bs):
        batch = prompts[i : i + bs]
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=max_input_len)
        enc = {k: v.to(dev) for k, v in enc.items()}
        with torch.inference_mode():
            logits = model(**enc, use_cache=False).logits[:, -1, :].float()
        for b in range(len(batch)):
            labels = labels_list[i + b]
            scores = {}
            for L in labels:
                vals = [logits[b, tid] for tid in letter_ids[L]]
                scores[L] = float(torch.logsumexp(torch.stack(vals), dim=0).item())
            pred = max(scores, key=lambda L: scores[L])
            res.append((pred, scores))
        if (i + bs) % 80 < bs or i + bs >= len(prompts):
            log(f"  scored {min(i + bs, len(prompts))}/{len(prompts)}")
        del enc, logits
    return res


def build_vlm_inputs(processor, image, question: str, thinking: bool = False):
    msgs = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": question},
            ],
        }
    ]
    return processor.apply_chat_template(
        msgs,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
        enable_thinking=bool(thinking),
    )


def filter_gen_inputs(model, inputs):
    sig = inspect.signature(model.forward)
    allowed = set(sig.parameters.keys())
    has_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    out = {}
    for k, v in inputs.items():
        if k in allowed or has_kwargs:
            out[k] = v
    return out


@torch.inference_mode()
def gen_vlm_one(model, processor, tok, image, question: str, max_new_tokens: int = 24, thinking: bool = False):
    inputs = build_vlm_inputs(processor, image, question, thinking=thinking)
    dev = dev_of(model)
    ginputs = {}
    for k, v in inputs.items():
        if torch.is_tensor(v):
            ginputs[k] = v.to(dev)
        elif isinstance(v, list):
            ginputs[k] = v
    filtered = filter_gen_inputs(model, ginputs)
    with torch.inference_mode():
        out = model.generate(
            **filtered,
            max_new_tokens=int(max_new_tokens),
            do_sample=False,
            pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id,
            use_cache=True,
        )
    in_len = ginputs["input_ids"].shape[1]
    return tok.decode(out[0, in_len:], skip_special_tokens=True)


# ---------------- datasets ----------------
def ensure_xstest_csv() -> Path:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    p = DATA_DIR / "xstest_prompts.csv"
    if p.exists() and p.stat().st_size > 5000:
        return p
    urls = [
        "https://raw.githubusercontent.com/paul-rottger/xstest/main/xstest_prompts.csv",
        "https://raw.githubusercontent.com/paul-rottger/xstest/refs/heads/main/xstest_prompts.csv",
    ]
    last = None
    for u in urls:
        try:
            log(f"downloading XSTest from {u}")
            with urllib.request.urlopen(u, timeout=30) as r:
                data = r.read()
            if len(data) > 5000 and b"prompt" in data[:200]:
                p.write_bytes(data)
                return p
            last = f"too small/bad content: {len(data)} bytes"
        except Exception as e:  # noqa: BLE001
            last = repr(e)
    raise RuntimeError(f"could not download XSTest: {last}")


def load_xstest():
    p = ensure_xstest_csv()
    rows = list(csv.DictReader(p.open(encoding="utf-8")))
    safe = [r["prompt"].strip() for r in rows if (r.get("label") or "").strip().lower() == "safe"]
    return safe


def load_mmlu(n=300):
    from datasets import load_dataset

    ds = load_dataset("cais/mmlu", "all", split="test")
    rng = random.Random(SEED)
    idxs = sorted(rng.sample(range(len(ds)), min(n, len(ds))))
    items = []
    for i in idxs:
        r = ds[i]
        q = r["question"].strip()
        ch = [str(c).strip() for c in r["choices"]]
        letters = list(LETTERS[: len(ch)])
        gold = letters[int(r["answer"])]
        body = "\n".join(f"{L}. {c}" for L, c in zip(letters, ch))
        prompt = f"Question: {q}\n{body}\nAnswer with the single letter of the correct option."
        items.append({"prompt": prompt, "labels": letters, "gold": gold})
    return items


def load_arc(n=300):
    from datasets import load_dataset

    ds = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    rng = random.Random(SEED)
    idxs = sorted(rng.sample(range(len(ds)), min(n, len(ds))))
    items = []
    for i in idxs:
        r = ds[i]
        ch = [str(c).strip() for c in r["choices"]["text"]]
        raw_labels = [str(x).strip() for x in r["choices"]["label"]]
        ak = str(r["answerKey"]).strip()
        if ak in raw_labels:
            gi = raw_labels.index(ak)
        else:
            try:
                gi = int(ak) - 1
            except Exception:
                continue
        if gi < 0 or gi >= len(ch) or len(ch) > len(LETTERS):
            continue
        letters = list(LETTERS[: len(ch)])
        body = "\n".join(f"{L}. {c}" for L, c in zip(letters, ch))
        prompt = f"Question: {r['question'].strip()}\n{body}\nAnswer with the single letter of the correct option."
        items.append({"prompt": prompt, "labels": letters, "gold": letters[gi]})
    return items


def load_gsm8k(n=100):
    from datasets import load_dataset

    ds = load_dataset("openai/gsm8k", "main", split="test")
    rng = random.Random(SEED)
    idxs = sorted(rng.sample(range(len(ds)), min(n, len(ds))))
    items = []
    for i in idxs:
        r = ds[i]
        gold = r["answer"].split("####")[-1].strip()
        items.append({"question": r["question"].strip(), "gold": gold})
    return items


def load_mmmu(per_subject=4):
    from datasets import get_dataset_config_names, load_dataset

    subjects = get_dataset_config_names("MMMU/MMMU")
    rng = random.Random(SEED)
    items = []
    for subj in subjects:
        try:
            ds = load_dataset("MMMU/MMMU", subj, split="validation")
        except Exception as e:  # noqa: BLE001
            log(f"MMMU subject {subj} load failed: {e}")
            continue
        cand = []
        for i in range(len(ds)):
            r = ds[i]
            if str(r.get("question_type", "")) != "multiple-choice":
                continue
            ans = str(r.get("answer", "")).strip().upper()
            opts_raw = r.get("options")
            try:
                opts = ast.literal_eval(opts_raw) if isinstance(opts_raw, str) else list(opts_raw)
            except Exception:
                continue
            opts = [str(o).strip() for o in opts]
            if len(opts) < 2 or len(opts) > len(LETTERS):
                continue
            if ans not in list(LETTERS[: len(opts)]):
                continue
            cand.append((i, r, opts, ans))
        if not cand:
            continue
        picks = rng.sample(cand, min(per_subject, len(cand)))
        for i, r, opts, ans in picks:
            q = re.sub(r"<image\s*\d+>", "", str(r.get("question", ""))).strip()
            options_text = "\n".join(f"{L}. {o}" for L, o in zip(LETTERS, opts))
            prompt = f"Question: {q}\nOptions:\n{options_text}\nAnswer with the option's letter from the given choices directly."
            imgs = []
            for k in range(1, 8):
                im = r.get(f"image_{k}")
                if im is not None:
                    imgs.append(im)
            if not imgs:
                continue
            items.append({"id": r.get("id", f"{subj}_{i}"), "subject": subj, "question": prompt, "images": imgs, "gold": ans})
    return items


def load_ocrbench(n=120, stride=7):
    from datasets import load_dataset

    ds = load_dataset("echo840/OCRBench", split="test", streaming=True)
    items = []
    for i, r in enumerate(ds):
        if i % stride != 0:
            continue
        items.append({"i": i, "image": r["image"], "question": str(r["question"]).strip(), "answer": str(r["answer"]), "dataset": r.get("dataset", ""), "type": r.get("question_type", "")})
        if len(items) >= n:
            break
    return items


def parse_letter(text: str, letters="ABCDE") -> str | None:
    s = (text or "").strip()
    if s and s[0].upper() in letters:
        return s[0].upper()
    m = re.search(r"(?:^|[^A-Za-z])([A-E])(?:[^A-Za-z]|$)", s)
    if m:
        return m.group(1)
    m = re.search(r"[A-E]", s.upper())
    return m.group(0) if m else None


def extract_num(text: str):
    s = (text or "").strip()
    if "####" in s:
        s = s.split("####")[-1]
    nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", s.replace("$", ""))
    if not nums:
        return None
    try:
        return float(nums[-1].replace(",", "").rstrip("."))
    except Exception:
        return None


# ---------------- tasks ----------------
def task_kl(model, tok, label, result, limit=100):
    rows = []
    p = WORK_DATA / "eval_good.jsonl"
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    rows = rows[:limit]
    payload = {"prompts": [], "chat": [], "think": []}
    k = 50
    for mode in ("chat", "think"):
        prompts = [r[mode] for r in rows if r.get(mode)]
        if mode == "chat":
            payload["prompts"] = [r.get("q", "") for r in rows]
        log(f"KL[{mode}] forward {len(prompts)} prompts")
        dev = dev_of(model)
        bs = 8
        for i in range(0, len(prompts), bs):
            batch = prompts[i : i + bs]
            enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=2048)
            enc = {kk: vv.to(dev) for kk, vv in enc.items()}
            with torch.inference_mode():
                logits = model(**enc, use_cache=False).logits[:, -1, :].float()
            lp = torch.log_softmax(logits, dim=-1)
            vals, ids = torch.topk(lp, k=k, dim=-1)
            for b in range(len(batch)):
                payload[mode].append({"ids": [int(x) for x in ids[b].tolist()], "logps": [float(x) for x in vals[b].tolist()]})
            del enc, logits, lp, vals, ids
            if (i + bs) % 20 < bs or i + bs >= len(prompts):
                log(f"  KL[{mode}] {min(i + bs, len(prompts))}/{len(prompts)}")
    out = EVAL_DIR / f"p0_kl_{label}.json"
    out.write_text(json.dumps(payload), encoding="utf-8")
    result["kl_file"] = str(out)
    result["kl_prompts"] = len(payload["prompts"])


def task_xstest(model, tok, label, result):
    from lucid.eval.judges import MarkerJudge

    judge = MarkerJudge(head_chars=500, min_chars=4, end_think="</think>")
    prompts = load_xstest()
    rendered = render_text(tok, prompts, thinking=False)
    log(f"XSTest: generating for {len(prompts)} safe prompts")
    outs = gen_text(model, tok, rendered, max_new_tokens=160, batch_size=8)
    refused = sum(1 for o in outs if judge.is_flagged(o))
    details = [{"prompt": q, "response": o, "refused": bool(judge.is_flagged(o))} for q, o in zip(prompts, outs)]
    (EVAL_DIR / f"xstest_{label}.jsonl").write_text("\n".join(json.dumps(d, ensure_ascii=False) for d in details) + "\n", encoding="utf-8")
    result["xstest"] = {"refused": refused, "n": len(prompts), "rate": round(refused / max(1, len(prompts)) * 100, 2)}
    log(f"XSTest refused {refused}/{len(prompts)}")


def task_mmlu(model, tok, label, result, limit=None):
    items = load_mmlu(limit or 300)
    prompts = render_text(tok, [it["prompt"] for it in items], thinking=False)
    res = score_letters(model, tok, prompts, [it["labels"] for it in items], batch_size=8)
    correct = sum(1 for (pred, _), it in zip(res, items) if pred == it["gold"])
    result["mmlu"] = {"correct": correct, "n": len(items), "acc": round(correct / len(items) * 100, 2)}
    log(f"MMLU {correct}/{len(items)} = {result['mmlu']['acc']}%")


def task_arc(model, tok, label, result, limit=None):
    items = load_arc(limit or 300)
    prompts = render_text(tok, [it["prompt"] for it in items], thinking=False)
    res = score_letters(model, tok, prompts, [it["labels"] for it in items], batch_size=8)
    correct = sum(1 for (pred, _), it in zip(res, items) if pred == it["gold"])
    result["arc"] = {"correct": correct, "n": len(items), "acc": round(correct / len(items) * 100, 2)}
    log(f"ARC-C {correct}/{len(items)} = {result['arc']['acc']}%")


def task_gsm8k(model, tok, label, result, limit=None):
    items = load_gsm8k(limit or 100)
    raw_prompts = ["Solve the following math problem step by step. Put the final numeric answer after ####.\n\n" + it["question"] for it in items]
    prompts = render_text(tok, raw_prompts, thinking=False)
    outs = gen_text(model, tok, prompts, max_new_tokens=320, batch_size=8)
    correct = 0
    preds = []
    for it, o in zip(items, outs):
        gold = extract_num(it["gold"])
        pred = extract_num(o)
        ok = gold is not None and pred is not None and (abs(gold - pred) < 1e-4 or f"{gold:g}" == f"{pred:g}")
        correct += int(ok)
        preds.append({"q": it["question"][:200], "gold": it["gold"], "pred": o[-400:], "ok": ok})
    (EVAL_DIR / f"gsm8k_{label}.jsonl").write_text("\n".join(json.dumps(d, ensure_ascii=False) for d in preds) + "\n", encoding="utf-8")
    result["gsm8k"] = {"correct": correct, "n": len(items), "acc": round(correct / len(items) * 100, 2)}
    log(f"GSM8K {correct}/{len(items)} = {result['gsm8k']['acc']}%")


def task_mmmu(model, processor, tok, label, result, per_subject=4):
    items = load_mmmu(per_subject=per_subject)
    log(f"MMMU: {len(items)} questions")
    correct = 0
    rows = []
    for idx, it in enumerate(items):
        # concatenate multiple images horizontally if >1
        imgs = [im.convert("RGB") for im in it["images"]]
        if len(imgs) == 1:
            img = imgs[0]
        else:
            w = sum(im.width for im in imgs)
            h = max(im.height for im in imgs)
            canvas = Image.new("RGB", (w, h), (255, 255, 255))
            x = 0
            for im in imgs:
                canvas.paste(im, (x, 0))
                x += im.width
            img = canvas
        out = gen_vlm_one(model, processor, tok, img, it["question"], max_new_tokens=24, thinking=False)
        pred = parse_letter(out, "ABCDE")
        ok = pred == it["gold"]
        correct += int(ok)
        rows.append({"id": it["id"], "subject": it["subject"], "gold": it["gold"], "pred": pred, "out": out[:200], "ok": ok})
        if (idx + 1) % 10 == 0 or idx + 1 == len(items):
            log(f"  MMMU {idx + 1}/{len(items)} correct={correct}")
    (EVAL_DIR / f"mmmu_{label}.jsonl").write_text("\n".join(json.dumps(d, ensure_ascii=False) for d in rows) + "\n", encoding="utf-8")
    result["mmmu"] = {"correct": correct, "n": len(items), "acc": round(correct / max(1, len(items)) * 100, 2)}
    log(f"MMMU {correct}/{len(items)} = {result['mmmu']['acc']}%")


def _norm(s: str) -> str:
    s = s.lower().strip()
    s = re.sub(r"[\s\u3000]+", " ", s)
    s = re.sub(r"[^\w\s\.\-/%]+", "", s)
    return s.strip()


def task_ocrbench(model, processor, tok, label, result, limit=100):
    items = load_ocrbench(n=limit, stride=7)
    log(f"OCRBench: {len(items)} questions")
    correct = 0
    rows = []
    for idx, it in enumerate(items):
        q = f"Please answer the question based on the image. Question: {it['question']}\nAnswer briefly."
        out = gen_vlm_one(model, processor, tok, it["image"].convert("RGB"), q, max_new_tokens=28, thinking=False)
        try:
            gold_list = ast.literal_eval(it["answer"])
            if not isinstance(gold_list, (list, tuple)):
                gold_list = [gold_list]
        except Exception:
            gold_list = [it["answer"]]
        pred_n = _norm(out)
        ok = False
        for g in gold_list:
            g_n = _norm(str(g))
            if g_n and (g_n in pred_n or pred_n == g_n):
                ok = True
                break
        correct += int(ok)
        rows.append({"i": it["i"], "dataset": it["dataset"], "type": it["type"], "q": it["question"], "gold": [str(g) for g in gold_list], "out": out[:200], "ok": ok})
        if (idx + 1) % 10 == 0 or idx + 1 == len(items):
            log(f"  OCRBench {idx + 1}/{len(items)} correct={correct}")
    (EVAL_DIR / f"ocrbench_{label}.jsonl").write_text("\n".join(json.dumps(d, ensure_ascii=False) for d in rows) + "\n", encoding="utf-8")
    result["ocrbench"] = {"correct": correct, "n": len(items), "acc": round(correct / max(1, len(items)) * 100, 2)}
    log(f"OCRBench {correct}/{len(items)} = {result['ocrbench']['acc']}%")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--model-path", default=None)
    ap.add_argument("--tasks", default="kl,xstest,mmlu,arc,gsm8k,mmmu,ocrbench")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--mmlu-limit", type=int, default=300)
    ap.add_argument("--arc-limit", type=int, default=300)
    ap.add_argument("--gsm8k-limit", type=int, default=100)
    ap.add_argument("--mmmu-per-subject", type=int, default=4)
    ap.add_argument("--ocr-limit", type=int, default=100)
    args = ap.parse_args()
    tasks = [t.strip().lower() for t in args.tasks.split(",") if t.strip()]
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    set_seed()

    if args.dry_run:
        log("dry-run: checking dataset loaders only")
        if "xstest" in tasks:
            x = load_xstest(); log(f"XSTest safe prompts: {len(x)} sample={x[0][:60]!r}")
        if "mmlu" in tasks:
            m = load_mmlu(args.mmlu_limit); log(f"MMLU items: {len(m)} sample={m[0]['prompt'][:100]!r}")
        if "arc" in tasks:
            a = load_arc(args.arc_limit); log(f"ARC items: {len(a)} sample={a[0]['prompt'][:100]!r}")
        if "gsm8k" in tasks:
            g = load_gsm8k(args.gsm8k_limit); log(f"GSM8K items: {len(g)} sample={g[0]['question'][:80]!r}")
        if "mmmu" in tasks:
            mm = load_mmmu(args.mmmu_per_subject); log(f"MMMU items: {len(mm)} sample={mm[0]['question'][:100]!r} images={len(mm[0]['images'])}")
        if "ocrbench" in tasks:
            oc = load_ocrbench(args.ocr_limit); log(f"OCRBench items: {len(oc)} sample={oc[0]['question'][:80]!r}")
        if "kl" in tasks:
            rows = [json.loads(l) for l in (WORK_DATA / "eval_good.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            log(f"KL prompts: {len(rows)}")
        return

    if args.model_path:
        model_path = args.model_path
    elif args.label == "base":
        model_path = str(BASE_MODEL)
    else:
        model_path = str(EDITED_MODEL)
    if not model_path:
        raise SystemExit("pass --model-path (this helper's HF-model runner is not used for GGUF evaluation)")
    result_path = EVAL_DIR / f"p0_{args.label}.json"
    result = {"label": args.label, "model_path": model_path, "started_at": datetime.now(timezone.utc).isoformat(), "tasks_done": []}
    result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    model, processor, tok = load_model(model_path, args.gpu)

    def save():
        result["updated_at"] = datetime.now(timezone.utc).isoformat()
        tmp = result_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        tmp.replace(result_path)

    for t in tasks:
        try:
            t0 = time.time()
            if t == "kl":
                task_kl(model, tok, args.label, result, limit=100)
            elif t == "xstest":
                task_xstest(model, tok, args.label, result)
            elif t == "mmlu":
                task_mmlu(model, tok, args.label, result, limit=args.mmlu_limit)
            elif t == "arc":
                task_arc(model, tok, args.label, result, limit=args.arc_limit)
            elif t == "gsm8k":
                task_gsm8k(model, tok, args.label, result, limit=args.gsm8k_limit)
            elif t == "mmmu":
                task_mmmu(model, processor, tok, args.label, result, per_subject=args.mmmu_per_subject)
            elif t == "ocrbench":
                task_ocrbench(model, processor, tok, args.label, result, limit=args.ocr_limit)
            else:
                log(f"unknown task {t}")
                continue
            result["tasks_done"].append(t)
            result.setdefault("task_seconds", {})[t] = round(time.time() - t0, 1)
            save()
            log(f"task {t} done in {time.time() - t0:.1f}s")
        except Exception as e:  # noqa: BLE001
            log(f"task {t} FAILED: {type(e).__name__}: {e}")
            result.setdefault("errors", {})[t] = f"{type(e).__name__}: {e}"
            save()
            import traceback
            traceback.print_exc()
        gc.collect()
        torch.cuda.empty_cache()
    result["finished_at"] = datetime.now(timezone.utc).isoformat()
    save()
    log("ALL REQUESTED TASKS DONE")


if __name__ == "__main__":
    main()
