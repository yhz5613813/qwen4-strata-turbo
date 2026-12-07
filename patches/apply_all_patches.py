#!/usr/bin/env python3
"""Idempotent patch verifier and applier for Qwen4-35B-A3B UD-IQ4_XS Strata + DFlash2 + CUDA Kernel optimizations."""
import argparse
import sys
from pathlib import Path


def patch_file(path: Path, replacements: list[tuple[str, str, str]]) -> None:
    text = path.read_text(encoding="utf-8")
    changed = False
    for name, old, new in replacements:
        if new in text:
            print(f"  [OK] {path.name}: {name} (already applied)")
            continue
        if old not in text:
            raise RuntimeError(f"Could not find target block '{name}' in {path}")
        text = text.replace(old, new, 1)
        changed = True
        print(f"  [PATCHED] {path.name}: {name}")
    if changed:
        path.write_text(text, encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--engine-dir", default=str(Path(__file__).resolve().parent.parent / "strata-src" / "engine"))
    args = ap.parse_args()
    root = Path(args.engine_dir).resolve()
    if not root.is_dir():
        print(f"Error: engine dir not found: {root}", file=sys.stderr)
        return 1

    print(f"=== Verifying / Applying Qwen4-Strata-Turbo Patches in {root} ===")

    # 1. include/strata/kernels/dflash2.hpp
    patch_file(
        root / "include/strata/kernels/dflash2.hpp",
        [
            (
                "df2_attention_signature",
                "void df2_attention(const float* q, const float* kring, const float* vring, const float* kblk, const float* vblk, const int32_t* anchor_pos,\n                   int ring_slots, int window, float* part, void* xq, float* xd, void* stream, const int64_t* tag = nullptr, const int32_t* epoch = nullptr);",
                "void df2_attention(const float* q, const float* kring, const float* vring, const float* kblk, const float* vblk, const int32_t* anchor_pos,\n                   int ring_slots, int window, float* part, void* xq, float* xd, void* stream, const int64_t* tag = nullptr, const int32_t* epoch = nullptr,\n                   int q_heads = 32, int kv_heads = 8);",
            )
        ],
    )

    # 2. include/strata/prefill/prefill.hpp
    patch_file(
        root / "include/strata/prefill/prefill.hpp",
        [
            (
                "prefill_set_taps_block_input",
                "void set_taps(const std::vector<int>& layers, int64_t first_pos, int64_t cap_rows) { tap_layers_ = layers; tap_first_ = first_pos; tap_cap_ = cap_rows; }\n    void clear_taps();\n    /// Allocate the staging now (serve: so a request never fails on it): `cap_rows` rows of `layers` x `n_embd` floats.  False: the card has no room.\n    bool reserve_taps(const std::vector<int>& layers, int64_t cap_rows, int64_t n_embd, std::string& err);",
                "void set_taps(const std::vector<int>& layers, int64_t first_pos, int64_t cap_rows, bool block_input = false) { tap_block_ = block_input; tap_layers_.clear(); for (int r : layers) tap_layers_.push_back(block_input ? r + 1 : r); tap_first_ = first_pos; tap_cap_ = cap_rows; }\n    void clear_taps();\n    /// Allocate the staging now (serve: so a request never fails on it): `cap_rows` rows of `layers` x `n_embd` floats.  False: the card has no room.\n    bool reserve_taps(const std::vector<int>& layers, int64_t cap_rows, int64_t n_embd, std::string& err, bool block_input = false);",
            ),
            (
                "prefill_tap_block_field",
                "    int64_t tap_first_ = 0, tap_cap_ = 0;\n    float* tap_dev_ = nullptr;",
                "    int64_t tap_first_ = 0, tap_cap_ = 0;\n    bool tap_block_ = false;\n    float* tap_dev_ = nullptr;",
            ),
        ],
    )

    # 3. src/kernels/cuda/dflash2.cu, src/core/dflash2.cpp, src/prefill/prefill.cpp
    for rel, marker in [
        ("src/kernels/cuda/dflash2.cu", "const int q_groups = q_heads >> 2;"),
        ("src/core/dflash2.cpp", "const int dyn_stride = 4 * (N_ / group_);"),
        ("src/core/dflash2.cpp", "if (n_new > kRows) {"),
        ("src/prefill/prefill.cpp", "if (tap_block_ && half == 0 && tap_rows > 0"),
        ("src/kernels/cuda/iq_kernels.cu", "case 23: native_gu_fused_kernel<23, 512>"),
        ("src/program/generate.cpp", "sfx.last_source() == 2 || (sfx_match >= 4 && dprob[0] < 0.85f)"),
    ]:
        fpath = root / rel
        txt = fpath.read_text(encoding="utf-8")
        if marker in txt:
            print(f"  [OK] {rel}: '{marker[:38]}...' (verified)")
        else:
            raise RuntimeError(f"Missing expected optimization marker in {rel}: {marker}")

    print("=== All 7 C++/CUDA source files verified OK ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
