#!/usr/bin/env bash
set -euo pipefail

# ==============================================================================
# Qwen4-35B-A3B UD-IQ4_XS (Strata + DFlash2 + 16-Warp CUDA Kernels)
# One-Click Installer, Model Builder & Server / Benchmark Launcher
# ==============================================================================

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODE="serve"          # serve | bench | install-only
GPU_ID="auto"
PORT=18095
HOST="0.0.0.0"
MODELS_DIR=""
VOCAB="cjk"
EFFORT="low"
PYTHON_BIN=""
JOBS="$(nproc 2>/dev/null || echo 8)"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --serve)        MODE="serve"; shift ;;
        --bench)        MODE="bench"; shift ;;
        --install-only) MODE="install-only"; shift ;;
        --rebuild)      REBUILD=1; shift ;;
        --gpu)          GPU_ID="$2"; shift 2 ;;
        --port)         PORT="$2"; shift 2 ;;
        --host)         HOST="$2"; shift 2 ;;
        --models-dir)   MODELS_DIR="$2"; shift 2 ;;
        --vocab)        VOCAB="$2"; shift 2 ;;
        --effort)       EFFORT="$2"; shift 2 ;;
        --python)       PYTHON_BIN="$2"; shift 2 ;;
        -h|--help)
            echo "Usage: bash install_and_run.sh [--serve|--bench|--install-only] [--gpu auto|0..7] [--port 18095] [--models-dir DIR] [--vocab cjk|en] [--effort low|high|off]"
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            exit 1
            ;;
    esac
done

# 1. Auto-detect Python environment
if [[ -z "$PYTHON_BIN" ]]; then
    if [[ -x "/data/yihongzhu/lzt/conda/envs/gzy_vllm/bin/python" ]]; then
        PYTHON_BIN="/data/yihongzhu/lzt/conda/envs/gzy_vllm/bin/python"
    elif command -v python3 >/dev/null 2>&1; then
        PYTHON_BIN="$(command -v python3)"
    else
        PYTHON_BIN="$(command -v python)"
    fi
fi
export PATH="$(dirname "$PYTHON_BIN"):/usr/local/cuda-12.4/bin:/usr/local/cuda/bin:$PATH"
echo "[1/4] Using Python: $PYTHON_BIN"

# Ensure required Python packages (numpy, gguf, safetensors) are available
"$PYTHON_BIN" -c "import numpy, gguf, safetensors" 2>/dev/null || {
    echo "  Installing required Python packages (numpy, gguf, safetensors, huggingface_hub)..."
    "$PYTHON_BIN" -m pip install -q numpy gguf safetensors huggingface_hub
}

# 2. Verify / apply C++ & CUDA kernel patches
echo "[2/4] Verifying C++/CUDA source patches..."
"$PYTHON_BIN" "$REPO_ROOT/patches/apply_all_patches.py" --engine-dir "$REPO_ROOT/strata-src/engine"

# 3. Compile Strata CUDA engine (q4_lite geometry)
EXE_PATH="$REPO_ROOT/build-strata-q4lite/strata"
if [[ -x "$EXE_PATH" && "${REBUILD:-0}" != "1" ]]; then
    echo "[3/4] Strata binary already built: $EXE_PATH (skipping build; pass --rebuild to recompile)"
else
    echo "[3/4] Configuring & building Strata CUDA engine..."
    rm -rf "$REPO_ROOT/build-strata-q4lite"
    if command -v nvcc >/dev/null 2>&1; then
        NVCC_BIN="$(command -v nvcc)"
    elif [[ -x "/usr/local/cuda/bin/nvcc" ]]; then
        NVCC_BIN="/usr/local/cuda/bin/nvcc"
    elif [[ -x "/usr/local/cuda-12.4/bin/nvcc" ]]; then
        NVCC_BIN="/usr/local/cuda-12.4/bin/nvcc"
    else
        echo "Error: nvcc (CUDA toolkit) not found in PATH or /usr/local/cuda*" >&2
        exit 1
    fi

    CUDA_VER="$("$NVCC_BIN" --version | sed -n 's/.*release \([0-9][0-9]*\.[0-9][0-9]*\).*/\1/p' | head -n1)"
    CUDA_MAJOR="${CUDA_VER%%.*}"

    # For CUDA 12.x on older Ubuntu, prefer gcc-11/12; for CUDA 13+ (e.g. DGX Spark), use system default gcc/g++
    if [[ "$CUDA_MAJOR" -ge 13 ]]; then
        CC_BIN="$(command -v gcc)"
        CXX_BIN="$(command -v g++)"
    elif [[ -x "/usr/bin/g++-11" ]]; then
        CC_BIN="/usr/bin/gcc-11"
        CXX_BIN="/usr/bin/g++-11"
    elif [[ -x "/usr/bin/g++-12" ]]; then
        CC_BIN="/usr/bin/gcc-12"
        CXX_BIN="/usr/bin/g++-12"
    else
        CC_BIN="$(command -v gcc)"
        CXX_BIN="$(command -v g++)"
    fi

    CUDA_ARCH="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n1 | tr -d '. ' || echo "89")"
    [[ -z "$CUDA_ARCH" ]] && CUDA_ARCH="89"

    # Format CMAKE_CUDA_ARCHITECTURES (DGX Spark GB10 sm_121 / Blackwell sm_120/100 use real+virtual PTX)
    if [[ "$CUDA_ARCH" -ge 100 ]]; then
        CMAKE_ARCH_STR="${CUDA_ARCH}-real;${CUDA_ARCH}-virtual"
    else
        CMAKE_ARCH_STR="$CUDA_ARCH"
    fi

    EXTRA_CMAKE_FLAGS=()
    HOST_ARCH="$(uname -m)"
    if [[ "$HOST_ARCH" == "aarch64" || "$HOST_ARCH" == "arm64" ]]; then
        echo "  Detected ARM64 ($HOST_ARCH, e.g. NVIDIA DGX Spark Grace-Blackwell / GH200): enabling STRATA_PORTABLE=ON"
        EXTRA_CMAKE_FLAGS+=(-DSTRATA_PORTABLE=ON -DSTRATA_Q6K_EXPERTS=ON)
    fi

    GEN_ARGS=()
    if command -v ninja >/dev/null 2>&1; then
        GEN_ARGS=(-G Ninja)
    fi

    echo "  Building for GPU compute_cap=$CUDA_ARCH (CMAKE_CUDA_ARCHITECTURES=$CMAKE_ARCH_STR, CUDA=$CUDA_VER, host=$HOST_ARCH)"
    cmake -S "$REPO_ROOT/strata-src/engine" -B "$REPO_ROOT/build-strata-q4lite" "${GEN_ARGS[@]}" \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_C_COMPILER="$CC_BIN" \
        -DCMAKE_CXX_COMPILER="$CXX_BIN" \
        -DCMAKE_CUDA_HOST_COMPILER="$CXX_BIN" \
        -DCMAKE_CUDA_COMPILER="$NVCC_BIN" \
        -DSTRATA_ENABLE_CUDA=ON \
        -DSTRATA_NATIVE_EXPERTS=ON \
        -DSTRATA_BUILD_TESTS=OFF \
        -DCMAKE_CUDA_ARCHITECTURES="$CMAKE_ARCH_STR" \
        -DSTRATA_GEOMETRY=q4_lite \
        "${EXTRA_CMAKE_FLAGS[@]}"
    cmake --build "$REPO_ROOT/build-strata-q4lite" --target strata -j "$JOBS"
fi

# 4. Prepare models (download if missing, split trunk, pack IQ4_XS + DFlash2, write config)
echo "[4/4] Preparing models & generating strata_cfg_final_opt.json..."
PREP_ARGS=(
    --repo-root "$REPO_ROOT"
    --exe "$EXE_PATH"
    --gpu "$GPU_ID"
    --port "$PORT"
    --host "$HOST"
    --vocab "$VOCAB"
    --effort "$EFFORT"
)
if [[ -n "$MODELS_DIR" ]]; then
    PREP_ARGS+=(--models-dir "$MODELS_DIR")
fi
"$PYTHON_BIN" "$REPO_ROOT/scripts/prepare_models.py" "${PREP_ARGS[@]}"

if [[ "$MODE" == "install-only" ]]; then
    echo ""
    echo "=== Installation & Model Configuration Complete! ==="
    echo "To start the server:"
    echo "  bash \"$REPO_ROOT/install_and_run.sh\" --serve --port $PORT"
    echo "To run the 5-task benchmark:"
    echo "  bash \"$REPO_ROOT/install_and_run.sh\" --bench"
    exit 0
elif [[ "$MODE" == "bench" ]]; then
    exec "$PYTHON_BIN" -u "$REPO_ROOT/scripts/benchmark.py" --config "$REPO_ROOT/strata_cfg_final_opt.json"
else
    exec "$PYTHON_BIN" -u "$REPO_ROOT/scripts/start_server.py" --config "$REPO_ROOT/strata_cfg_final_opt.json"
fi
