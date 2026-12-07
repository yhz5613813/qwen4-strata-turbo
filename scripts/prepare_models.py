#!/usr/bin/env python3
"""Automated downloader, converter, packer, and config generator for Qwen4-35B-A3B UD-IQ4_XS + DFlash2."""
import argparse
import json
import os
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path


def detect_gpu_info(requested_gpu: str) -> tuple[int, str, int]:
    """Returns (gpu_id, compute_cap_str, total_vram_mib). Handles DGX Spark UMA ([N/A] VRAM) and multi-GPU DGX nodes."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.free,memory.total,compute_cap,name", "--format=csv,noheader,nounits"],
            text=True,
        ).strip()
        rows = []
        for line in out.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 4:
                idx = int(parts[0])
                # On DGX Spark (GB10 UMA), memory.free / memory.total may report [N/A]
                try:
                    free_mib = int(float(parts[1]))
                except ValueError:
                    free_mib = 128000
                try:
                    tot_mib = int(float(parts[2]))
                except ValueError:
                    tot_mib = 128000
                cc = parts[3].replace(".", "").strip() or "89"
                rows.append((idx, free_mib, tot_mib, cc))
        if not rows:
            return (0 if requested_gpu.lower() == "auto" else int(requested_gpu)), "89", 24564
        if requested_gpu.lower() == "auto":
            best = max(rows, key=lambda x: x[1])
            return best[0], best[3], best[2]
        target = int(requested_gpu)
        for r in rows:
            if r[0] == target:
                return r[0], r[3], r[2]
        return target, rows[0][3], rows[0][2]
    except Exception:
        return (0 if requested_gpu.lower() == "auto" else int(requested_gpu)), "89", 24564


def detect_cuda_lib_dirs() -> list[str]:
    candidates = [
        "/usr/local/cuda/targets/sbsa-linux/lib",
        "/usr/local/cuda/lib64",
        "/usr/local/cuda-12.4/targets/x86_64-linux/lib",
        "/usr/local/cuda/targets/x86_64-linux/lib",
    ]
    found = [p for p in candidates if Path(p).is_dir()]
    return found if found else ["/usr/local/cuda/lib64"]


def pick_hf_endpoint() -> str:
    env_ep = os.environ.get("HF_ENDPOINT", "").strip()
    if env_ep:
        return env_ep.rstrip("/")
    try:
        req = urllib.request.Request("https://huggingface.co", method="HEAD")
        with urllib.request.urlopen(req, timeout=3):
            return "https://huggingface.co"
    except Exception:
        return "https://hf-mirror.com"


def download_hf_file(repo_id: str, filename: str, dest: Path) -> None:
    if dest.is_file() and dest.stat().st_size > 0:
        print(f"  [SKIP] {dest} already exists ({dest.stat().st_size / (1024**2):.1f} MiB)")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    endpoint = pick_hf_endpoint()
    url = f"{endpoint}/{repo_id}/resolve/main/{filename}"
    print(f"  [DOWNLOAD] {url} -> {dest}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    cmd = ["curl", "-L", "--retry", "5", "--retry-delay", "3", "-C", "-", "-o", str(tmp), url]
    subprocess.run(cmd, check=True)
    tmp.replace(dest)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo-root", default=str(Path(__file__).resolve().parent.parent))
    ap.add_argument("--models-dir", default="")
    ap.add_argument("--exe", default="")
    ap.add_argument("--gpu", default="auto")
    ap.add_argument("--port", type=int, default=18095)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--vocab", choices=["en", "cjk"], default="cjk")
    ap.add_argument("--effort", choices=["off", "low", "high", "xhigh"], default="low")
    args = ap.parse_args()

    repo_root = Path(args.repo_root).resolve()
    control_root = repo_root / "strata-control"
    sys.path.insert(0, str(control_root))
    sys.path.insert(0, str(control_root / "tools"))
    from strata_control import qwen4_family

    # Auto-detect existing model directory if not specified
    if args.models_dir:
        models_dir = Path(args.models_dir).resolve()
    elif (repo_root.parent / "UD-IQ4_XS").is_dir():
        models_dir = repo_root.parent.resolve()
    else:
        models_dir = (repo_root / "models").resolve()
    models_dir.mkdir(parents=True, exist_ok=True)

    exe_path = Path(args.exe).resolve() if args.exe else (repo_root / "build-strata-q4lite" / "strata").resolve()
    gpu_id, cc_str, total_vram_mib = detect_gpu_info(str(args.gpu))

    print(f"=== Preparing Qwen4-35B-A3B UD-IQ4_XS + DFlash2 in {models_dir} (GPU {gpu_id}, sm_{cc_str}, VRAM ~{total_vram_mib} MiB) ===")

    # 1. Download GGUF shards if missing
    shard1 = models_dir / "UD-IQ4_XS" / "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
    shard2 = models_dir / "UD-IQ4_XS" / "Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf"
    download_hf_file("unsloth/Qwen4-35B-A3B-GGUF", "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf", shard1)
    download_hf_file("unsloth/Qwen4-35B-A3B-GGUF", "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf", shard2)

    # 2. Download DFlash2 drafter if missing
    df2_dir = models_dir / "dflash2-qwen4"
    download_hf_file("RadixArk/Qwen4-35B-A3B-Dflash2", "config.json", df2_dir / "config.json")
    download_hf_file("RadixArk/Qwen4-35B-A3B-Dflash2", "model.safetensors", df2_dir / "model.safetensors")

    # 3. Split 40-layer trunk GGUF
    trunk_gguf = models_dir / "qwen4_trunk40.gguf"
    if trunk_gguf.is_file() and trunk_gguf.stat().st_size > 10_000_000_000:
        print(f"  [SKIP] Trunk GGUF already exists: {trunk_gguf}")
    else:
        print(f"  [BUILD] Splitting 40-layer trunk GGUF -> {trunk_gguf}")
        subprocess.run(
            [sys.executable, str(control_root / "tools" / "qwen4_split_gguf.py"), "--gguf", str(shard1), "--out", str(trunk_gguf)],
            check=True,
        )

    # 4. Build Strata native pack (pack-UD-IQ4_XS)
    pack_dir = models_dir / "pack-UD-IQ4_XS"
    if (pack_dir / "native_experts.txt").is_file() and (pack_dir / "dense.bin").is_file():
        print(f"  [SKIP] Native pack already exists: {pack_dir}")
    else:
        print(f"  [BUILD] Building Strata native pack -> {pack_dir}")
        subprocess.run(
            [sys.executable, str(control_root / "tools" / "iq_pack.py"), "--gguf", str(trunk_gguf), "--out", str(pack_dir), "--compat-bf16"],
            check=True,
        )

    # 5. Build uniform 40x256 expert profile
    profile_bin = models_dir / "expert-profile-40x256.bin"
    if profile_bin.is_file() and profile_bin.stat().st_size > 0:
        print(f"  [SKIP] Expert profile already exists: {profile_bin}")
    else:
        print(f"  [BUILD] Writing 40x256 expert profile -> {profile_bin}")
        qwen4_family.write_uniform_profile(profile_bin, n_layer=40, n_expert=256)

    # 6. Build DFlash2 q4_0-selq4 pack
    df2_pack = df2_dir / "qwen4-dflash2.q4_0-selq4.pack"
    if df2_pack.is_file() and df2_pack.stat().st_size > 100_000_000:
        print(f"  [SKIP] DFlash2 pack already exists: {df2_pack}")
    else:
        print(f"  [BUILD] Packing DFlash2 drafter (q4_0 + q4_0-selector) -> {df2_pack}")
        subprocess.run(
            [
                sys.executable,
                str(control_root / "tools" / "dflash2_pack.py"),
                "--src",
                str(df2_dir),
                "--out",
                str(df2_pack),
                "--q4_0",
                "--q4_0-selector",
            ],
            check=True,
        )

    vocab_file = control_root / "data" / ("draft_vocab_en.bin" if args.vocab == "en" else "draft_vocab.bin")
    cuda_lib_dirs = detect_cuda_lib_dirs()

    env_cfg = {
        "STRATA_NO_ARENA_THP": "1",
        "STRATA_PREFILL_WARM": "0",
        "STRATA_EMBED_VRAM": "1",
        "STRATA_DF2_GEMM_TC": "1",
        "STRATA_QFUSE": "1",
        "STRATA_DF_PLE": "1",
        "STRATA_PLE_BATCH": "1",
        "STRATA_GU_NT512": "1",
        "STRATA_SUFFIX_DIGIT0": "15",
        "STRATA_DF2_LOOKUP_SKIP": "4",
        "STRATA_SPEC_FIXED": "1",
        "STRATA_SPEC_FIXED_TABLE": "4.8,4.9,5.1,5.4,5.8,6.2,6.6,7.0,7.5,8.0,8.5,9.0",
    }
    # On DGX Spark (GB10, sm_121), keep STRATA_SM121_PERF=1 and do not force STRATA_SMALL_UNR=3 (per sm120_series.hpp kGb10SmallUnr=false)
    if cc_str == "121":
        env_cfg["STRATA_SM121_PERF"] = "1"
        env_cfg["STRATA_PF_FUSED"] = "1"
        env_cfg["STRATA_HC_UPMIX"] = "1"
        env_cfg["STRATA_SIDE_MIXER"] = "2"
    else:
        env_cfg["STRATA_SMALL_UNR"] = "3"
    engine_args = [
        "--pack", str(pack_dir),
        "--native", str(trunk_gguf),
        "--native-dense-gguf", str(trunk_gguf),
        "--ple-gguf", str(shard2),
        "--expert-profile", str(profile_bin),
        "--expert-cache", "auto",
        "--prefill", "4096",
        "--vram-reserve-mib", "512",
        "--kv", "int8",
        "--max-context", "16384",
        "--draft", "dflash2",
        "--draft-model", str(df2_pack),
        "--draft-fallback", "none",
        "--draft-tap", "block-input",
        "--mtp-draft-vocab", str(vocab_file),
        "--spec", "8",
        "--draft-conf", "0.25",
        "--lookup-max-t", "16",
        "--lookup-sizes", "10,12,16",
        "--lookup-chain", "8",
    ]
    cfg = {
        "exe": str(exe_path),
        "args": engine_args,
        "cwd": str(control_root),
        "tokenizer": str(pack_dir / "tokenizer"),
        "model_name": "qwen4-35b-a3b-ud-iq4_xs",
        "arch": qwen4_family.ARCH,
        "log": str(repo_root / "strata_engine.log"),
        "lib_dirs": cuda_lib_dirs,
        "port": args.port,
        "host": args.host,
        "gpu": gpu_id,
        "gpus_asked": True,
        "drafting": "dflash2",
        "dflash2": {"pack": str(df2_pack), "family": "qwen4", "tap": "block-input"},
        "user_args": [
            "--spec", "8",
            "--draft-conf", "0.25",
            "--mtp-draft-vocab", str(vocab_file),
            "--lookup-max-t", "16",
            "--lookup-sizes", "10,12,16",
            "--lookup-chain", "8",
        ],
        "env": env_cfg,
        **qwen4_family.effort_keys(args.effort),
    }
    cfg_path = repo_root / "strata_cfg_final_opt.json"
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    print(f"=== Wrote optimized runtime config: {cfg_path} (GPU {gpu_id}, port {args.port}) ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
