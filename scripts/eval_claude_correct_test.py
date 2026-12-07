#!/usr/bin/env python3
"""
在 claude_correct_test.jsonl 上评测优化后的 Qwen4-35B-A3B UD-IQ4_XS (Strata + DFlash2 + 16-Warp CUDA Kernels)。
"""
import argparse
import ctypes
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from tqdm import tqdm

try:
    ctypes.CDLL(None).prctl(41, 1, 0, 0, 0)
except Exception:
    pass

INPUT  = "/data/yihongzhu/qwen4_bench_20261207/claude_correct_test.jsonl"
OUTPUT = "/data/yihongzhu/qwen4_bench_20261207/claude_correct_test.qwen4_eval.jsonl"

QWEN_BASE_URL = "http://127.0.0.1:18097/v1"
QWEN_MODEL    = "qwen4-35b-a3b-ud-iq4_xs"
QWEN_WORKERS  = 1

CODE_NAMES = {
    "5001": "方位不符", "5002": "性别错误", "5003": "计量单位错误",
    "5004": "项目矛盾", "5005": "部位错误", "5006": "漏写部位",
    "5007": "语言矛盾", "5008": "前列腺未分类", "5009": "乳腺未分类",
    "5010": "错别字", "5011": "其他", "5012": "优化建议", "5050": "危急值",
}

IGNORED_CODES = {"5010"}


def strip_md(t):
    t = (t or "").strip()
    if t.startswith("```"):
        t = t.strip("`\n ")
        if t.lower().startswith("json"):
            t = t[4:].strip()
    return t


def extract_codes_result(text):
    codes = set()
    if not text:
        return codes
    text = strip_md(text)
    obj = None
    try:
        obj = json.loads(text)
    except Exception:
        m = re.search(r'\{[\s\S]*"result"[\s\S]*\}', text)
        if m:
            try:
                obj = json.loads(m.group())
            except Exception:
                pass
    if obj is not None and isinstance(obj, dict):
        for it in obj.get("result", []) or []:
            if isinstance(it, dict):
                c = str(it.get("code", "")).strip()
                if c:
                    codes.add(c)
        return codes
    for c in re.findall(r'"code"\s*:\s*"?(\d{4})"?', text):
        codes.add(c)
    return codes


class Counters:
    def __init__(self):
        self.errors = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.decode_tps_sum = 0.0
        self.decode_tps_cnt = 0
        self.lock = threading.Lock()


def call_qwen(base_url, sys_prompt, user_input, counters):
    body = json.dumps({
        "model": QWEN_MODEL,
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_input},
        ],
        "temperature": 0.0,
        "top_k": 1,
        "max_tokens": 2048,
        "chat_template_kwargs": {"enable_thinking": False},
    }).encode("utf-8")
    for attempt in range(3):
        try:
            req = urllib.request.Request(
                f"{base_url}/chat/completions",
                data=body,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=180) as r:
                resp = json.loads(r.read().decode("utf-8"))
            content = resp["choices"][0]["message"].get("content") or ""
            tm = resp.get("timings", {})
            usage = resp.get("usage", {})
            p_n = tm.get("prompt_n", usage.get("prompt_tokens", 0))
            c_n = tm.get("predicted_n", usage.get("completion_tokens", 0))
            c_tps = tm.get("predicted_per_second", 0.0)
            with counters.lock:
                counters.prompt_tokens += p_n
                counters.completion_tokens += c_n
                if c_tps > 0:
                    counters.decode_tps_sum += c_tps
                    counters.decode_tps_cnt += 1
            return content
        except Exception:
            if attempt == 2:
                with counters.lock:
                    counters.errors += 1
                return ""
            time.sleep(0.5)
    return ""


def f1_of(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0
    r = tp / (tp + fn) if tp + fn else 0
    f = 2 * p * r / (p + r) if p + r else 0
    return p, r, f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=INPUT)
    ap.add_argument("--output", default=OUTPUT)
    ap.add_argument("--base_url", default=QWEN_BASE_URL)
    ap.add_argument("--max_samples", type=int, default=None)
    ap.add_argument("--workers", type=int, default=QWEN_WORKERS)
    args = ap.parse_args()

    rows = []
    with open(args.input, "r", encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if ln:
                rows.append(json.loads(ln))
    if args.max_samples:
        rows = rows[:args.max_samples]
    print(f"Total: {len(rows)}", flush=True)

    gt_list = [extract_codes_result(r["output"]) - IGNORED_CODES for r in rows]
    n_no_err = sum(1 for g in gt_list if not g)
    print(f"  含错误 GT: {len(rows)-n_no_err}    无错 GT: {n_no_err}", flush=True)

    counters = Counters()
    raws = [None] * len(rows)

    # Sort indices by (instruction, input) to maximize Strata KV prefix cache + DFlash2 ring cache reuse
    sorted_indices = sorted(range(len(rows)), key=lambda i: (rows[i]["instruction"], rows[i]["input"]))

    def run(i):
        return i, call_qwen(args.base_url, rows[i]["instruction"], rows[i]["input"], counters)

    print(f"\nInfer with {QWEN_MODEL} (Optimized Strata + DFlash2 + 16-Warp CUDA Kernels), workers={args.workers}, prefix-sorted", flush=True)
    t_start = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(run, i) for i in sorted_indices]
        with tqdm(total=len(rows), desc="qwen4-strata", mininterval=2.0) as bar:
            for f in as_completed(futs):
                i, raw = f.result()
                raws[i] = raw
                bar.update(1)
    wall_s = time.time() - t_start

    pred_list = [extract_codes_result(t) - IGNORED_CODES for t in raws]

    with open(args.output, "w", encoding="utf-8") as f:
        for i, r in enumerate(rows):
            entry = {
                "index": i,
                "source_file": r["source_file"],
                "prompt_type": r["prompt_type"],
                "gt_codes":   sorted(gt_list[i]),
                "pred_codes": sorted(pred_list[i]),
                "match":      pred_list[i] == gt_list[i],
                "input":      r["input"],
                "qwen_raw":   raws[i],
            }
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    print(f"\nDetails: {args.output}", flush=True)

    all_codes = set()
    for g in gt_list:
        all_codes.update(g)
    for p in pred_list:
        all_codes.update(p)
    per = defaultdict(lambda: {"TP": 0, "FP": 0, "FN": 0})
    em = 0
    ne_tp = ne_fp = ne_fn = 0
    for gt, pr in zip(gt_list, pred_list):
        if gt == pr:
            em += 1
        for c in all_codes:
            ig, ip = c in gt, c in pr
            if ig and ip:
                per[c]["TP"] += 1
            elif ip:
                per[c]["FP"] += 1
            elif ig:
                per[c]["FN"] += 1
        ge, pe = len(gt) == 0, len(pr) == 0
        if ge and pe:
            ne_tp += 1
        elif not ge and pe:
            ne_fp += 1
        elif ge and not pe:
            ne_fn += 1

    n = len(rows)
    avg_decode_tps = counters.decode_tps_sum / max(1, counters.decode_tps_cnt)
    print(f"\n{'='*94}")
    print(f"  {QWEN_MODEL} (Optimized Strata + DFlash2) on {args.input}  (Total={n})")
    print(f"  Wall time: {wall_s:.2f}s ({n/wall_s:.2f} samples/s) | Generated: {counters.completion_tokens} tok | Avg Decode Speed: {avg_decode_tps:.2f} tok/s")
    print("=" * 94)
    print(f"{'Code':<10}{'TP':>5}{'FP':>5}{'FN':>5}{'  Prec':>10}{'  Rec':>10}{'   F1':>10}  名称")
    print("-" * 94)
    tot_tp = tot_fp = tot_fn = 0
    for c in sorted(all_codes):
        s = per[c]
        tot_tp += s["TP"]
        tot_fp += s["FP"]
        tot_fn += s["FN"]
        p, r, fl = f1_of(s["TP"], s["FP"], s["FN"])
        print(f"{c:<10}{s['TP']:>5}{s['FP']:>5}{s['FN']:>5}{p:>10.4f}{r:>10.4f}{fl:>10.4f}  {CODE_NAMES.get(c, '')}")
    p, r, fl = f1_of(ne_tp, ne_fp, ne_fn)
    print(f"{'no_error':<10}{ne_tp:>5}{ne_fp:>5}{ne_fn:>5}{p:>10.4f}{r:>10.4f}{fl:>10.4f}  无错误报告")
    print("-" * 94)
    cp, cr, cf = f1_of(tot_tp, tot_fp, tot_fn)
    gp, gr, gf = f1_of(tot_tp + ne_tp, tot_fp + ne_fp, tot_fn + ne_fn)
    print(f"{'CodeOnly':<10}{tot_tp:>5}{tot_fp:>5}{tot_fn:>5}{cp:>10.4f}{cr:>10.4f}{cf:>10.4f}")
    print(f"{'Overall':<10}{tot_tp+ne_tp:>5}{tot_fp+ne_fp:>5}{tot_fn+ne_fn:>5}{gp:>10.4f}{gr:>10.4f}{gf:>10.4f}")
    print(f"\nExact-Match: {em}/{n} ({100*em/n:.2f}%)")
    print(f"qwen errors: {counters.errors}", flush=True)


if __name__ == "__main__":
    main()
