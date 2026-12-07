# Qwen4-35B-A3B UD-IQ4_XS — Strata + DFlash2 + 16-Warp CUDA Kernel 一键部署仓库

本仓库包含针对单卡 **NVIDIA RTX 4090 (24 GB)** 深度优化的 **`Qwen4-35B-A3B UD-IQ4_XS` 无损加速推理引擎**完整源码、投机解码器打包工具链与一键安装/配置/启动脚本。

在保证**主干模型输出 100% 无损（Greedy 验证逐 Token 精确一致）**的前提下，单卡显存占用比官方 MTP 版本**降低 1.43 GiB（仅占 21,198 MiB）**，单流 Decode 速度从 `308–364 tok/s` 提升至 **`328.6 – 623.1 tok/s`**（相比 Unsloth `llama.cpp` 默认配置提速 **7.2x – 8.5x**）。

---

## 一键安装、模型配置与启动命令

将本仓库克隆到任意配有 RTX 4090（或 Ada/Ampere/Hopper GPU）的 Linux 服务器后，只需执行一条命令：

```bash
git clone <你的GitHub仓库地址> qwen4-strata-turbo
cd qwen4-strata-turbo

# 一键编译 CUDA 引擎 + 自动下载/转换 Qwen4-UD-IQ4_XS 与 DFlash2 模型 + 启动 OpenAI API 服务
bash install_and_run.sh
```

### 常用运行模式与参数

```bash
# 1. 仅执行编译与模型自动下载/打包配置（不启动常驻服务）
bash install_and_run.sh --install-only

# 2. 启动 OpenAI 兼容 API 服务（默认自动选择最空闲 GPU，监听 0.0.0.0:18095）
bash install_and_run.sh --serve --gpu auto --port 18095

# 3. 若服务器上已有下载好的模型目录，通过 --models-dir 直接秒级复用（无需重复下载）
bash install_and_run.sh --serve --models-dir /data/yihongzhu/qwen4_bench_20261207 --gpu 6 --port 18095

# 4. 一键运行 5 项标准任务（短文本、代码生成、4.4K 长文、代码重构、JSON+SQL）测速并输出显存与吞吐报告
bash install_and_run.sh --bench --models-dir /data/yihongzhu/qwen4_bench_20261207 --gpu 6
```

---

## 核心无损优化列表

1. **`RadixArk/Qwen4-35B-A3B-Dflash2` 8-Token 并行块扩散投机解码器适配**
   - 替换原有的 2B MoE `blk.40` MTP 层（占 2,107 MiB 显存，每次仅串行草拟 2 个 Token），采用 5 层稠密 `DFlash2`（`q4_0-selq4` 打包后仅 **222.7 MB**，显存占用仅 **303 MiB**，立省 **1.8 GiB** 显存）。
   - 修改 `strata-src/engine/src/kernels/cuda/dflash2.cu`、`src/core/dflash2.cpp`、`src/prefill/prefill.cpp`：将 Tensor Core Attention 从 `32:8` 头泛化至 `Qwen4-35B-A3B` 的 `16:2` GQA 头（2048 维），补全 `--draft-tap block-input` 隐藏层特征抓取与大窗口（`T > 8`）自动分块上下文更新。
2. **MoE 路由专家 16-Warp (`NT=512`) 单趟 4 行融合 CUDA Kernel (`iq_kernels.cu`)**
   - 将 `UD-IQ4_XS` 的 `type 23 (IQ4_XS)` 门控/上投影专家纳入 16-warp 融合 Kernel，并重写 `native_gu_fused_kernel<23, 512>` 与 `native_down_lds_kernel<12, 512>` 的内层循环：单趟同时加载 4 行专家权重并复用共享内存中的激活，访存并行度翻倍且浮点归约树逐位一致（bit-exact）。
3. **Embedding 显存常驻与算子级融合**
   - 开启 `STRATA_EMBED_VRAM=1`（将 333 MiB `token_embd.weight` 放入显存，消除 PCIe 读取延迟，总显存仍比原版 MTP 少 1.43 GiB）、`STRATA_QFUSE=1`（将 `q8_1` 激活量化融合进 Hyper-Connection `gr_read`）、`STRATA_DF2_GEMM_TC=1`（INT8 Tensor Core DFlash2 矩阵乘）、`STRATA_DF_PLE=1` + `STRATA_PLE_BATCH=1`（批量 PLE 投影）以及 `STRATA_DF2_LOOKUP_SKIP=4` + `STRATA_SUFFIX_DIGIT0=15`（Prompt Lookup 与数值递推投机异步重叠）。

---

## 单卡 RTX 4090 实测性能对比

| 版本 | 单卡显存占用 | 短文本问答 | 从零写代码 (`code_gen`) | 4.4K 长文摘要 | 代码重构 (`code_edit`) | 结构化 JSON+SQL |
|---|---:|---:|---:|---:|---:|---:|
| **Unsloth (`llama-server`) 默认** | 20,522 MiB | 45.6 tok/s | 73.2 tok/s | 48.5 tok/s | — | — |
| **Unsloth (`llama-server`) 锁页+MTP** | 20,522 MiB | 152.3 tok/s | 190.9 tok/s | 157.2 tok/s | — | — |
| **Strata 原版 (`MTP spec=3`)** | 22,626 MiB | 308.8 tok/s | 364.1 tok/s | 334.5 tok/s | 436.2 tok/s | — |
| **本仓库 (`DFlash2 + 算子融合`)** | **21,198 MiB** | **328.6 tok/s** | **504.9 – 555.2 tok/s** | **365.9 – 380.0 tok/s** | **564.4 – 586.6 tok/s** | **605.9 – 623.1 tok/s** |
