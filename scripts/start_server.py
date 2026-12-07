#!/usr/bin/env python3
"""Launch the optimized Qwen4-35B-A3B UD-IQ4_XS Strata + DFlash2 OpenAI-compatible server."""
import argparse
import ctypes
import json
import os
import sys
from pathlib import Path


def main() -> int:
    # Disable Transparent Hugepages (PR_SET_THP_DISABLE = 41) for deterministic latency
    try:
        ctypes.CDLL(None).prctl(41, 1, 0, 0, 0)
    except Exception:
        pass

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=str(Path(__file__).resolve().parent.parent / "strata_cfg_final_opt.json"))
    ap.add_argument("--host", default="")
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--gpu", default="")
    args = ap.parse_args()

    cfg_path = Path(args.config).resolve()
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    if args.host:
        cfg["host"] = args.host
    if args.port > 0:
        cfg["port"] = args.port
    if args.gpu != "":
        cfg["gpu"] = int(args.gpu)
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    env = os.environ.copy()
    env.update(cfg.get("env", {}))
    env["CUDA_VISIBLE_DEVICES"] = str(cfg.get("gpu", 0))
    lib_dirs = ":".join(cfg.get("lib_dirs", []))
    if lib_dirs:
        env["LD_LIBRARY_PATH"] = f"{lib_dirs}:{env.get('LD_LIBRARY_PATH', '')}"

    control_root = Path(cfg["cwd"]).resolve()
    server_py = control_root / "serve" / "server.py"
    cmd = [
        sys.executable,
        "-u",
        str(server_py),
        "--engine",
        "strata",
        "--config",
        str(cfg_path),
        "--host",
        str(cfg.get("host", "0.0.0.0")),
        "--port",
        str(cfg.get("port", 18095)),
    ]
    print(f"=== Starting Qwen4-Strata-Turbo Server on http://{cfg.get('host')}:{cfg.get('port')}/v1 (GPU {cfg.get('gpu')}) ===", flush=True)
    os.execve(sys.executable, cmd, env)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
