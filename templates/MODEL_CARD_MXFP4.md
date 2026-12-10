---
license: apache-2.0
base_model: {{SOURCE_MODEL_ID}}
base_model_relation: quantized
datasets:
  - IteraCompute/IteraCoder-Adaptive-Agent-SFT-ORPO
library_name: compressed-tensors
pipeline_tag: image-text-to-text
language:
  - en
  - zh
tags:
  - mxfp4
  - ocp-mxfp4
  - fp4
  - compressed-tensors
  - vllm
  - marlin
  - rocm
  - blackwell
  - qwen3.5
  - coding
  - swe-agent
  - tool-use
  - adaptive-reasoning
  - iteracompute
---

<div align="center">

# IteraCoder-4B-Adaptive — OCP MXFP4 Mixed-Precision

**Cross-vendor `compressed-tensors` `OCP MXFP4` (`group_size=32`, per-block 3-candidate MSE E8M0 scales) 4-bit quantization of [`{{SOURCE_MODEL_ID}}`](https://huggingface.co/{{SOURCE_MODEL_ID}}) by [IteraCompute](https://iteracompute.com/).**  
**`-{{VRAM_SAVINGS_PCT}}%` footprint (`{{SOURCE_GIB}} GiB` → `{{TOTAL_GIB}} GiB`) · `{{MEAN_SQNR_DB}} dB` mean SQNR · 100% native BF16 Vision, DeltaNet Gates & MTP**

[![Weights](https://img.shields.io/badge/Weights-{{TOTAL_GIB}}_GiB-087DFF?style=flat-square)](https://huggingface.co/IteraCompute/IteraCoder-4B-Adaptive-MXFP4)
[![Savings](https://img.shields.io/badge/Size--{{VRAM_SAVINGS_PCT}}%25_vs_BF16-090D16?style=flat-square)](#quantization-summary-quantization-runjson)
[![Mean SQNR](https://img.shields.io/badge/Mean_SQNR-{{MEAN_SQNR_DB}}_dB-0055FF?style=flat-square)](#quantization-summary-quantization-runjson)
[![BF16 Parent](https://img.shields.io/badge/BF16_Parent-IteraCoder--4B--Adaptive-6366F1?style=flat-square)](https://huggingface.co/{{SOURCE_MODEL_ID}})
[![NVFP4 Twin](https://img.shields.io/badge/NVFP4_Twin-IteraCoder--4B--Adaptive--NVFP4-087DFF?style=flat-square)](https://huggingface.co/IteraCompute/IteraCoder-4B-Adaptive-NVFP4)
[![HF Collection](https://img.shields.io/badge/HF_Collection-IteraCoder_Family-F59E0B?style=flat-square&logo=huggingface&logoColor=white)](https://huggingface.co/collections/IteraCompute/iteracoder-adaptive-release-family-08b-2b-4b-6b18fca94c0b2c3f98c28deb)

[Download & Verify](#download--verify) · [vLLM Deployment](#vllm-deployment-blackwell-hopperampere-marlin--amd-rocm) · [Quantization Summary](#quantization-summary-quantization-runjson) · [中文说明](#中文说明)

</div>

---

## Quantization Summary (`quantization-run.json`)

| Metric | Value |
| --- | --- |
| Upstream BF16 Checkpoint | [`{{SOURCE_MODEL_ID}}`](https://huggingface.co/{{SOURCE_MODEL_ID}}) (`{{SOURCE_REVISION_SHORT}}`) |
| Format | `compressed-tensors` `mxfp4-pack-quantized` (OCP MXFP4, `group_size=32`, E8M0 `uint8` block scales via 3-candidate MSE search) |
| BF16 Source Size | `{{SOURCE_GIB}} GiB` (`{{SOURCE_GB}} GB`) |
| **MXFP4 Export Size** | **`{{TOTAL_GIB}} GiB` (`{{TOTAL_GB}} GB`, `-{{VRAM_SAVINGS_PCT}}%`)** |
| Quantized Language Matrices (`{{QUANTIZED_MATRICES}}`) | `{{QUANT_SHARDS_GIB}} GiB` |
| Protected Native BF16 Subsystems | `{{PROTECTED_BF16_GIB}} GiB` (`model.visual.*`, `mtp.*`, `embed_tokens`, norms, DeltaNet `in_proj_a/b`, `conv1d`, `A_log`, `dt_bias`) |
| **Mean Linear Reconstruction SQNR** | **`{{MEAN_SQNR_DB}} dB`** *(min `{{MIN_SQNR_DB}} dB`, ~`{{RMSE_PCT}}%` relative RMSE)* |
| Output Shards & Integrity | `{{OUTPUT_SHARDS}}` shard(s), `{{TOTAL_OUTPUT_TENSORS}}` tensors, verified `SHA256SUMS` |

### Parent Fine-Tune Capability & Adaptive `<think>` Efficiency (`eval_comparison.json`)

Inherited from [`{{SOURCE_MODEL_ID}}`](https://huggingface.co/{{SOURCE_MODEL_ID}}) (two-stage `LoRA SFT + ORPO` over [`Qwen/Qwen3.5-4B`](https://huggingface.co/Qwen/Qwen3.5-4B)):
- **36-Task Deterministic Benchmark Pass@1 (`max_new_tokens=512`):** **{{AFTER_OVERALL_ACC}}%** (vs `{{BASE_OVERALL_ACC}}%` on base `Qwen/Qwen3.5-4B`, `{{DELTA_OVERALL_ACC}}`)
- **Mean `<think>` Token Overhead:** **-{{THINK_TOK_REDUCTION_PCT}}%** overall (`-{{FAST_THINK_REDUCTION_PCT}}%` on `fast` single-step tool/code tasks), yielding **{{LATENCY_SPEEDUP_X}}×** faster single-request completion latency.

---

## Download & Verify

```bash
hf download IteraCompute/IteraCoder-4B-Adaptive-MXFP4 --local-dir ./IteraCoder-4B-Adaptive-MXFP4
cd IteraCoder-4B-Adaptive-MXFP4
sha256sum -c SHA256SUMS
```

---

## vLLM Deployment (Blackwell, Hopper/Ampere Marlin, & AMD ROCm)

```bash
vllm serve IteraCompute/IteraCoder-4B-Adaptive-MXFP4 \
  --quantization compressed-tensors \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_xml \
  --reasoning-parser qwen3 \
  --max-model-len 32768
```

- **Broadest Hardware Support:** Runs native W4A4 on NVIDIA Blackwell (SM100+), W4A16 Marlin kernels on NVIDIA Ampere / Ada / Hopper (RTX 30/40-series, L4, A100, H100), and AMD Instinct MI300/MI350 ROCm GPUs inside **8 GB+ VRAM**. For maximum FP4 block-scale fidelity (`+1.5 dB` SQNR) on Blackwell, see [`IteraCompute/IteraCoder-4B-Adaptive-NVFP4`](https://huggingface.co/IteraCompute/IteraCoder-4B-Adaptive-NVFP4).

---

## 中文说明

**`IteraCompute/IteraCoder-4B-Adaptive-MXFP4`** 是 [`{{SOURCE_MODEL_ID}}`](https://huggingface.co/{{SOURCE_MODEL_ID}})（固定 Commit `{{SOURCE_REVISION}}`）的开放标准 **`OCP MXFP4`**（`group_size=32`，E8M0 三候选 MSE 最优块缩放）4-bit 量化版本：
- 兼顾跨硬件生态部署（NVIDIA Blackwell 原生 W4A4、RTX 30/40/A100/H100 vLLM Marlin W4A16 内核及 AMD ROCm），实测平均重建信噪比 **`{{MEAN_SQNR_DB}} dB`**；
- 100% 原生 BF16 保留视觉编码器、Gated-DeltaNet 状态门控、词表与 `mtp.*` 投机解码层，总体积 **`{{TOTAL_GIB}} GiB`（节省 `{{VRAM_SAVINGS_PCT}}%`）**，8 GB 显存即可本地部署自适应低延迟代码智能体。

---

<div align="center">

Maintained by **[IteraCompute](https://iteracompute.com/)** · [Hugging Face Org](https://huggingface.co/IteraCompute) · [IteraCoder Family Collection](https://huggingface.co/collections/IteraCompute/iteracoder-adaptive-release-family-08b-2b-4b-6b18fca94c0b2c3f98c28deb) · [Open-Source Training & Eval Repo](https://github.com/IteraCompute/iteracoder-4b-adaptive)

</div>
