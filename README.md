# Qwen4-35B-A3B UD-IQ4_XS — Strata + DFlash2 + 16-Warp CUDA Kernel 一键部署仓库

本仓库包含针对单卡 **NVIDIA RTX 4090 (24 GB)** 深度优化的 **`Qwen4-35B-A3B UD-IQ4_XS` 无损加速推理引擎**完整源码、投机解码器打包工具链、评测脚本与一键安装/配置/启动脚本。

在保证**主干模型输出 100% 无损（Greedy 验证逐 Token 精确一致）**的前提下：
- 单卡显存占用比官方 MTP 版本**降低 1.20 – 1.43 GiB（仅占 `21,198 – 21,525 MiB`）**；
- 单流 Decode 速度从 `308–364 tok/s` 提升至 **`384.5 – 623.1 tok/s`**（相比 Unsloth `llama.cpp` 默认配置提速 **7.2x – 8.5x**）；
- 默认开启精炼思考模式（`--effort low`），在 1,271 条医学影像质控基准集 `claude_correct_test.jsonl` 上 **Exact-Match 达 `91.74%`、`CodeOnly F1` 达 `0.9412`（Precision `98.00%`）**，单卡平均 Decode 速度 **`416.33 tok/s`（峰值 `498.00 tok/s`）**，单条请求端到端平均耗时仅 **`0.959 秒`**。

---

## 一、 一键克隆、安装、配置模型与启动服务

支持 **RTX 4090 / 3090 / 5090**、**NVIDIA DGX Spark (Grace Blackwell GB10, `aarch64`, `sm_121`, 128 GB 统一内存)** 以及 **DGX A100 / A800 / H100 / H800 / B200 (`sm_80` / `sm_90` / `sm_100`)** 全系列 Linux 服务器。只需执行以下命令：

```bash
git clone https://github.com/yhz5613813/qwen4-strata-turbo.git
cd qwen4-strata-turbo

# 一键自动探测架构 (x86_64 / aarch64 DGX Spark, sm_80/89/90/100/120/121) -> 编译 CUDA 引擎 -> 下载/打包模型 -> 启动服务
bash install_and_run.sh
```

### 常用运行模式与参数

```bash
# 1. 仅执行编译与模型自动下载/打包配置（不立即启动常驻服务）
bash install_and_run.sh --install-only

# 2. 指定 GPU 与端口启动 OpenAI 兼容服务（--effort 可选 low | high | off）
bash install_and_run.sh --serve --gpu 7 --port 18095 --effort low --vocab cjk

# 3. 若服务器上已有下载好的模型目录，通过 --models-dir 直接秒级复用（无需重复下载 28 GB 权重）
bash install_and_run.sh --serve --models-dir /data/yihongzhu/qwen4_bench_20261207 --gpu 7 --port 18095

# 4. 后台常驻启动服务
nohup bash install_and_run.sh --serve --gpu 7 --port 18095 > strata_server.log 2>&1 &

# 5. 一键运行 5 项标准生成任务（短文本、代码生成、4.4K 长文、代码重构、JSON+SQL）测速报告
bash install_and_run.sh --bench
```

---

## 二、 客户端调用方式（OpenAI 兼容接口）

服务端默认已开启思考模式（`effort="low"`），返回结果中会自动将 `<think>...</think>` 思考过程拆分到 `message.reasoning_content`，将最终答案放入 `message.content`。

### 1. Python `OpenAI` SDK 调用

```python
from openai import OpenAI

client = OpenAI(
    api_key="EMPTY",
    base_url="http://127.0.0.1:18095/v1",
)

resp = client.chat.completions.create(
    model="qwen4-35b-a3b-ud-iq4_xs",
    messages=[
        {"role": "system", "content": "你是一个资深的影像学质控医生，请检查以下报告并返回JSON。"},
        {"role": "user", "content": "性别:F | 所见:前列腺大小形态正常 | 结论:未见异常 | 检查名称:盆腔CT平扫"},
    ],
    temperature=0.0,
    max_tokens=4096,
    extra_body={
        "top_k": 1,
        "reasoning_effort": "low",  # 可选 "low"(默认推荐) | "high" | "off"(关闭思考)
    },
)

print("思考过程:", getattr(resp.choices[0].message, "reasoning_content", ""))
print("最终输出:", resp.choices[0].message.content)
```

### 2. `curl` 调用

```bash
curl http://127.0.0.1:18095/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen4-35b-a3b-ud-iq4_xs",
    "messages": [
      {"role": "system", "content": "你是一个资深的影像学质控医生，请检查以下报告并返回JSON。"},
      {"role": "user", "content": "性别:F | 所见:前列腺大小形态正常 | 结论:未见异常 | 检查名称:盆腔CT平扫"}
    ],
    "temperature": 0.0,
    "top_k": 1,
    "max_tokens": 4096,
    "reasoning_effort": "low"
  }'
```

---

## 三、 核心无损优化列表

1. **`RadixArk/Qwen4-35B-A3B-Dflash2` 8-Token 并行块扩散投机解码器适配**
   - 替换原有的 2B MoE `blk.40` MTP 层（占 2,107 MiB 显存，每次仅串行草拟 2 个 Token），采用 5 层稠密 `DFlash2`（`q4_0-selq4` 打包后仅 **222.7 MB**，显存占用仅 **303–410 MiB**，立省 **1.7–1.8 GiB** 显存）。
   - 修改 `strata-src/engine/src/kernels/cuda/dflash2.cu`、`src/core/dflash2.cpp`、`src/prefill/prefill.cpp`：将 Tensor Core Attention 从 `32:8` 头泛化至 `Qwen4-35B-A3B` 的 `16:2` GQA 头（2048 维），补全 `--draft-tap block-input` 隐藏层特征抓取与大窗口（`T > 8`）自动分块上下文更新。
2. **MoE 路由专家 16-Warp (`NT=512`) 单趟 4 行融合 CUDA Kernel (`iq_kernels.cu`)**
   - 将 `UD-IQ4_XS` 的 `type 23 (IQ4_XS)` 门控/上投影专家纳入 16-warp 融合 Kernel，并重写 `native_gu_fused_kernel<23, 512>` 与 `native_down_lds_kernel<12, 512>` 的内层循环：单趟同时加载 4 行专家权重并复用共享内存中的激活，访存并行度翻倍且浮点归约树逐位一致（bit-exact）。
3. **Embedding 显存常驻与算子级融合**
   - 开启 `STRATA_EMBED_VRAM=1`（将 333 MiB `token_embd.weight` 放入显存，消除 PCIe 读取延迟）、`STRATA_QFUSE=1`（将 `q8_1` 激活量化融合进 Hyper-Connection `gr_read`）、`STRATA_DF2_GEMM_TC=1`（INT8 Tensor Core DFlash2 矩阵乘）、`STRATA_DF_PLE=1` + `STRATA_PLE_BATCH=1`（批量 PLE 投影）以及 `STRATA_DF2_LOOKUP_SKIP=4` + `STRATA_SUFFIX_DIGIT0=15`（Prompt Lookup 与数值递推投机异步重叠）。

---

## 四、 单卡 RTX 4090 实测性能与评测结果

### 1. 通用生成与代码任务速度对比

| 版本 | 单卡显存占用 | 短文本问答 | 从零写代码 (`code_gen`) | 4.4K 长文摘要 | 代码重构 (`code_edit`) | 结构化 JSON+SQL |
|---|---:|---:|---:|---:|---:|---:|
| **Unsloth (`llama-server`) 默认** | 20,522 MiB | 45.6 tok/s | 73.2 tok/s | 48.5 tok/s | — | — |
| **Unsloth (`llama-server`) 锁页+MTP** | 20,522 MiB | 152.3 tok/s | 190.9 tok/s | 157.2 tok/s | — | — |
| **Strata 原版 (`MTP spec=3`)** | 22,626 MiB | 308.8 tok/s | 364.1 tok/s | 334.5 tok/s | 436.2 tok/s | — |
| **本仓库 (`DFlash2 + 算子融合`)** | **21,198 MiB** | **328.6 tok/s** | **504.9 – 555.2 tok/s** | **365.9 – 380.0 tok/s** | **564.4 – 586.6 tok/s** | **605.9 – 623.1 tok/s** |

### 2. `claude_correct_test.jsonl`（1,271 条医学影像质控）评测对比

| 模式 | Exact-Match | CodeOnly Prec / Rec / F1 | Overall Prec / Rec / F1 | 单卡平均 Decode 速度 | 单卡峰值 Decode 速度 | 单条请求平均耗时 |
|---|---:|---:|---:|---:|---:|---:|
| **关闭思考 (`effort=off`)** | 83.40% (1060/1271) | 0.9339 / 0.8138 / `0.8697` | 0.8673 / 0.8477 / `0.8574` | 384.51 tok/s | 602.40 tok/s | 0.17s (纯JSON) / 0.63s (全集) |
| **开启思考 (`effort=low`, 默认)** | **91.74% (1166/1271)** | **0.9800 / 0.9053 / `0.9412`** | **0.9480 / 0.9308 / `0.9393`** | **416.33 tok/s** | **498.00 tok/s** | **0.959 秒 / 条** |
