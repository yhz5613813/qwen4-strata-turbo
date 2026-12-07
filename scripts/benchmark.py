#!/usr/bin/env python3
"""5-task end-to-end benchmark suite for Qwen4-35B-A3B UD-IQ4_XS (Strata + DFlash2 + 16-Warp CUDA Kernels)."""
import argparse
import ctypes
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

try:
    ctypes.CDLL(None).prctl(41, 1, 0, 0, 0)
except Exception:
    pass

PROMPTS = [
    ("short_prose", "Explain the key architectural differences between standard Transformer attention, Gated DeltaNet linear attention, and Sparse Attention in 250 words.", 256),
    ("code_gen", "Write a complete, well-structured Python implementation of an LRU cache using a doubly linked list and hash map, including type annotations and unit tests.", 384),
    ("long_4k", ("The following is a technical reference text.\n" + ("In modern computer architecture and distributed systems, memory bandwidth, cache hierarchy, and speculative execution play critical roles in throughput optimization. " * 180) + "\nBased on the text above, summarize the main performance bottlenecks and optimization strategies in 200 words."), 256),
    ("code_edit_lookup", (
        "Refactor the following Python module by adding type annotations, docstrings, and keeping all method bodies and test assertions intact:\n"
        "```python\n"
        "class RingBuffer:\n"
        "    def __init__(self, capacity):\n"
        "        self.capacity = capacity\n"
        "        self.buffer = [None] * capacity\n"
        "        self.head = 0\n"
        "        self.tail = 0\n"
        "        self.size = 0\n"
        "    def push(self, item):\n"
        "        if self.size == self.capacity:\n"
        "            self.head = (self.head + 1) % self.capacity\n"
        "        else:\n"
        "            self.size += 1\n"
        "        self.buffer[self.tail] = item\n"
        "        self.tail = (self.tail + 1) % self.capacity\n"
        "    def pop(self):\n"
        "        if self.size == 0:\n"
        "            raise IndexError(\"pop from empty RingBuffer\")\n"
        "        item = self.buffer[self.head]\n"
        "        self.buffer[self.head] = None\n"
        "        self.head = (self.head + 1) % self.capacity\n"
        "        self.size -= 1\n"
        "        return item\n"
        "    def to_list(self):\n"
        "        return [self.buffer[(self.head + i) % self.capacity] for i in range(self.size)]\n"
        "```\n"
        "Output the complete refactored code block first, then output a JSON array of 25 test cases where each object has keys `case_id` (1 to 25), `capacity` (10), `pushed_value` (10 to 250 step 10), and `expected_size` (1 to 25)."
    ), 512),
    ("structured_json_sql", (
        "Convert the following 30 telemetry records into a JSON array where each element has `{\"record_id\": i, \"node\": \"gpu-node-01\", \"rack\": \"rack-A\", \"status\": \"healthy\", \"latency_ms\": i * 5, \"throughput_gbps\": 100 + i * 2}` for `i` from 1 to 30, followed by the corresponding SQL INSERT statement:\n"
        "Template row 1: `{\"record_id\": 1, \"node\": \"gpu-node-01\", \"rack\": \"rack-A\", \"status\": \"healthy\", \"latency_ms\": 5, \"throughput_gbps\": 102}`"
    ), 512),
]


def get_vram_mib(gpu_id: int) -> int:
    out = subprocess.check_output(
        ["nvidia-smi", "-i", str(gpu_id), "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        text=True,
    ).strip()
    return int(out)


def wait_ready(port: int, proc: subprocess.Popen, timeout: int = 240) -> float:
    t0 = time.time()
    url = f"http://127.0.0.1:{port}/health"
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"Strata server exited early with code {proc.returncode}")
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                if r.status == 200:
                    data = json.loads(r.read().decode())
                    if data.get("status") == "ok" or data.get("ready") is True:
                        return time.time() - t0
        except Exception:
            pass
        time.sleep(1)
    raise TimeoutError("Strata server did not become ready in time")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=str(Path(__file__).resolve().parent.parent / "strata_cfg_final_opt.json"))
    ap.add_argument("--runs", type=int, default=2)
    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    cfg_path = Path(args.config).resolve()
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    port = int(cfg.get("port", 18095))
    gpu_id = int(cfg.get("gpu", 0))

    start_py = repo_root / "scripts" / "start_server.py"
    log_path = repo_root / "strata_server_bench.log"
    with open(log_path, "w") as logf:
        proc = subprocess.Popen([sys.executable, "-u", str(start_py), "--config", str(cfg_path), "--host", "127.0.0.1"], stdout=logf, stderr=subprocess.STDOUT)
        try:
            wait_ready(port, proc)
            req_body = json.dumps({"model": "qwen4-35b-a3b-ud-iq4_xs", "messages": [{"role": "user", "content": "Say hello."}], "max_tokens": 16, "temperature": 0.0}).encode("utf-8")
            for _ in range(30):
                try:
                    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=req_body, headers={"Content-Type": "application/json"})
                    with urllib.request.urlopen(req, timeout=120) as r:
                        _ = json.loads(r.read().decode())
                    break
                except urllib.error.HTTPError as e:
                    if e.code == 503:
                        time.sleep(2)
                        continue
                    raise
            vram_mib = get_vram_mib(gpu_id)
            print(f"[Benchmark] Warmup complete | GPU {gpu_id} VRAM used: {vram_mib} MiB")
            results = []
            for pname, prompt, max_tok in PROMPTS:
                runs = []
                for run_idx in range(args.runs):
                    p_text = f"[Bench-{pname}-run{run_idx+1}-{time.time():.3f}] " + prompt
                    body = json.dumps({
                        "model": "qwen4-35b-a3b-ud-iq4_xs",
                        "messages": [{"role": "user", "content": p_text}],
                        "max_tokens": max_tok,
                        "temperature": 0.0,
                        "top_k": 1,
                    }).encode("utf-8")
                    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
                    t0 = time.time()
                    with urllib.request.urlopen(req, timeout=180) as r:
                        resp = json.loads(r.read().decode())
                    wall = time.time() - t0
                    tm = resp.get("timings", {})
                    p_n = tm.get("prompt_n", 0)
                    p_tps = tm.get("prompt_per_second", 0.0)
                    c_n = tm.get("predicted_n", 0)
                    c_tps = tm.get("predicted_per_second", 0.0)
                    print(f"  {pname:20s} run#{run_idx+1}: prefill={p_n:4d} tok ({p_tps:6.1f} tok/s) | decode={c_n:3d} tok ({c_tps:6.2f} tok/s) | wall={wall:.2f}s", flush=True)
                    runs.append({"prompt_tokens": p_n, "prompt_tps": p_tps, "decode_tokens": c_n, "decode_tps": c_tps, "wall_s": wall})
                results.append({"task": pname, "runs": runs})
            out_json = repo_root / "benchmark_results.json"
            out_json.write_text(json.dumps({"gpu": gpu_id, "vram_mib": vram_mib, "results": results}, indent=2), encoding="utf-8")
            print(f"[Benchmark] Saved results to {out_json}")
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except Exception:
                proc.kill()
            subprocess.run(["pkill", "-9", "-f", str(cfg["exe"])], check=False)
            time.sleep(1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
