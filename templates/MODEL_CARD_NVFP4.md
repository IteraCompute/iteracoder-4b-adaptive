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
  - nvfp4
  - fp4
  - compressed-tensors
  - vllm
  - blackwell
  - qwen3.5
  - coding
  - swe-agent
  - tool-use
  - adaptive-reasoning
  - iteracompute
---

<div align="center">

# IteraCoder-4B-Adaptive — NVFP4 Mixed-Precision

**Production `compressed-tensors` `NVFP4` (`group_size=16`, shared vLLM co-fused global scales) 4-bit quantization of [`{{SOURCE_MODEL_ID}}`](https://huggingface.co/{{SOURCE_MODEL_ID}}) by [IteraCompute](https://iteracompute.com/).**  
**`-{{VRAM_SAVINGS_PCT}}%` footprint (`{{SOURCE_GIB}} GiB` → `{{TOTAL_GIB}} GiB`) · `{{MEAN_SQNR_DB}} dB` mean SQNR · 100% native BF16 Vision, DeltaNet Gates & MTP**

[![Weights](https://img.shields.io/badge/Weights-{{TOTAL_GIB}}_GiB-087DFF?style=flat-square)](https://huggingface.co/IteraCompute/IteraCoder-4B-Adaptive-NVFP4)
[![Savings](https://img.shields.io/badge/Size--{{VRAM_SAVINGS_PCT}}%25_vs_BF16-090D16?style=flat-square)](#quantization-summary-quantization-runjson)
[![Mean SQNR](https://img.shields.io/badge/Mean_SQNR-{{MEAN_SQNR_DB}}_dB-0055FF?style=flat-square)](#quantization-summary-quantization-runjson)
[![BF16 Parent](https://img.shields.io/badge/BF16_Parent-IteraCoder--4B--Adaptive-6366F1?style=flat-square)](https://huggingface.co/{{SOURCE_MODEL_ID}})
[![OCP MXFP4 Twin](https://img.shields.io/badge/OCP_MXFP4_Twin-IteraCoder--4B--Adaptive--MXFP4-087DFF?style=flat-square)](https://huggingface.co/IteraCompute/IteraCoder-4B-Adaptive-MXFP4)
[![HF Collection](https://img.shields.io/badge/HF_Collection-IteraCoder_Family-F59E0B?style=flat-square&logo=huggingface&logoColor=white)](https://huggingface.co/collections/IteraCompute/iteracoder-adaptive-release-family-08b-2b-4b-6b18fca94c0b2c3f98c28deb)

[Download & Verify](#download--verify) · [vLLM Deployment](#vllm-deployment) · [Quantization Summary](#quantization-summary-quantization-runjson) · [中文说明](#中文说明)

</div>

---

## Quantization Summary (`quantization-run.json`)

| Metric | Value |
| --- | --- |
| Upstream BF16 Checkpoint | [`{{SOURCE_MODEL_ID}}`](https://huggingface.co/{{SOURCE_MODEL_ID}}) (`{{SOURCE_REVISION_SHORT}}`) |
| Format | `compressed-tensors` `nvfp4-pack-quantized` (W4A16, `group_size=16`, FP8-E4M3 block scales + shared FP32 global scales) |
| BF16 Source Size | `{{SOURCE_GIB}} GiB` (`{{SOURCE_GB}} GB`) |
| **NVFP4 Export Size** | **`{{TOTAL_GIB}} GiB` (`{{TOTAL_GB}} GB`, `-{{VRAM_SAVINGS_PCT}}%`)** |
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
hf download IteraCompute/IteraCoder-4B-Adaptive-NVFP4 --local-dir ./IteraCoder-4B-Adaptive-NVFP4
cd IteraCoder-4B-Adaptive-NVFP4
sha256sum -c SHA256SUMS
```

---

## vLLM Deployment

```bash
vllm serve IteraCompute/IteraCoder-4B-Adaptive-NVFP4 \
  --quantization compressed-tensors \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_xml \
  --reasoning-parser qwen3 \
  --max-model-len 32768
```

- **Recommended Hardware:** NVIDIA Blackwell GPUs (RTX 5060 Ti / 5070 / 5080 / 5090, RTX PRO 6000, B200/GB200 — comfortably fits inside **8 GB+ VRAM** with generous KV cache headroom). For RTX 30/40-series Ampere/Ada Marlin or AMD ROCm GPUs, use the sibling [`IteraCompute/IteraCoder-4B-Adaptive-MXFP4`](https://huggingface.co/IteraCompute/IteraCoder-4B-Adaptive-MXFP4).

---

## 中文说明

**`IteraCompute/IteraCoder-4B-Adaptive-NVFP4`** 是 [`{{SOURCE_MODEL_ID}}`](https://huggingface.co/{{SOURCE_MODEL_ID}})（固定 Commit `{{SOURCE_REVISION}}`）的 `compressed-tensors` **`NVFP4`**（`group_size=16`）混合精度量化权重：
- 语言主干 `{{QUANTIZED_MATRICES}}` 个线性层采用 NVFP4 量化并对 vLLM 融合算子（`gate_up_proj`、`qkv_proj`、`in_proj_qkvz`）共享精确全局 FP32 缩放因子，实测平均重建信噪比达 **`{{MEAN_SQNR_DB}} dB`**；
- 全部视觉编码器（`model.visual.*`）、Gated-DeltaNet 状态衰减门控、词嵌入与 `mtp.*` 投机解码层 **100% 保持原始 BF16 精度**，总权重体积降至 **`{{TOTAL_GIB}} GiB`（节省 `{{VRAM_SAVINGS_PCT}}%`）**，可在 **8 GB+ 显存**的桌面/服务器 GPU 上流畅运行高并发代码与工具调用 Agent。

---

<div align="center">

Maintained by **[IteraCompute](https://iteracompute.com/)** · [Hugging Face Org](https://huggingface.co/IteraCompute) · [IteraCoder Family Collection](https://huggingface.co/collections/IteraCompute/iteracoder-adaptive-release-family-08b-2b-4b-6b18fca94c0b2c3f98c28deb) · [Open-Source Training & Eval Repo](https://github.com/IteraCompute/iteracoder-4b-adaptive)

</div>
