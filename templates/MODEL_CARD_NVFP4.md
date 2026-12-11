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
thumbnail: https://huggingface.co/{{NVFP4_MODEL_REPO_ID}}/resolve/main/assets/iteracompute-cover.png
---

<div align="center">



<!-- ITERACOMPUTE_HERO_START -->
<p align="center">
  <a href="https://iteracompute.com/models/">
    <img src="assets/iteracompute-cover.png" alt="{{MODEL_NAME}} — IteraCompute" width="100%" />
  </a>
</p>
<!-- ITERACOMPUTE_HERO_END -->

# IteraCoder-4B-Adaptive — NVFP4 Mixed-Precision

**Production `compressed-tensors` `NVFP4` (`group_size=16`, shared vLLM co-fused global scales) 4-bit quantization of [`{{SOURCE_MODEL_ID}}`](https://huggingface.co/{{SOURCE_MODEL_ID}}) by [IteraCompute](https://iteracompute.com/).**  
**`-{{VRAM_SAVINGS_PCT}}%` footprint (`{{SOURCE_GIB}} GiB` → `{{TOTAL_GIB}} GiB`) · `{{MEAN_SQNR_DB}} dB` mean SQNR · 100% native BF16 Vision, DeltaNet Gates & MTP**

[![Weights](https://img.shields.io/badge/Weights-{{TOTAL_GIB}}_GiB-087DFF?style=flat-square)](https://huggingface.co/IteraCompute/IteraCoder-4B-Adaptive-NVFP4)
[![Savings](https://img.shields.io/badge/Size--{{VRAM_SAVINGS_PCT}}%25_vs_BF16-090D16?style=flat-square)](#quantization-summary-quantization-runjson)
[![Mean SQNR](https://img.shields.io/badge/Mean_SQNR-{{MEAN_SQNR_DB}}_dB-0055FF?style=flat-square)](#quantization-summary-quantization-runjson)
[![BF16 Parent](https://img.shields.io/badge/BF16_Parent-IteraCoder--4B--Adaptive-6366F1?style=flat-square)](https://huggingface.co/{{SOURCE_MODEL_ID}})
[![OCP MXFP4 Twin](https://img.shields.io/badge/OCP_MXFP4_Twin-IteraCoder--4B--Adaptive--MXFP4-087DFF?style=flat-square)](https://huggingface.co/IteraCompute/IteraCoder-4B-Adaptive-MXFP4)
[![HF Collection](https://img.shields.io/badge/HF_Collection-IteraCoder_Family-F59E0B?style=flat-square&logo=huggingface&logoColor=white)](https://huggingface.co/collections/IteraCompute/iteracoder-adaptive-release-family-08b-2b-4b-6b18fca94c0b2c3f98c28deb)
[![IteraCompute API](https://img.shields.io/badge/API-iteracompute.com-087DFF?style=flat-square)](https://iteracompute.com/models/)
[![IteraBot Desktop](https://img.shields.io/badge/IteraBot-Desktop_AI_Assistant-10B981?style=flat-square)](https://iteracompute.com/harness/)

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

<!-- ITERACOMPUTE_ECOSYSTEM_START -->
---

## IteraCompute Ecosystem & More Open-Weight Releases

Want to skip local GPU setup or run frontier open-weight models inside a local-first desktop agent?

| Platform / Product | What It Offers | Quick Links |
| --- | --- | --- |
| **[IteraCompute API Platform](https://iteracompute.com/)** | Unified OpenAI & Anthropic-compatible API (`https://api.iteracompute.com/v1`) for DeepSeek, GLM, Kimi, Qwen & video models with `Auto` routing, prompt caching, Reserved throughput, and Dedicated GPU clusters. | [Live Model Catalog](https://iteracompute.com/models/) · [Auto Routing](https://iteracompute.com/auto/) · [Pricing](https://iteracompute.com/pricing/) · [API Docs](https://iteracompute.com/docs.html) |
| **[IteraBot](https://iteracompute.com/harness/)** | **Desktop AI Assistant** — local-first multi-agent workspace with parallel workers, inline human approval, local memory, and native MCP & Skill support. | [Overview](https://iteracompute.com/harness/) · [Microsoft Store](https://apps.microsoft.com/detail/9MT45W3LQC6N) · [GitHub Releases](https://github.com/IteraCompute/IteraBot-Releases) |
| **Open-Source Agent & Quantization Toolkits** | Streaming `NVFP4` / `OCP MXFP4` quantizer, `IteraCoder` two-stage SFT + ORPO training pipeline, `707+` audited Agent Skills, and `agent-connect`. | [`qwen4-35b-a3b-quant`](https://github.com/IteraCompute/qwen4-35b-a3b-quant) · [`iteracoder-4b-adaptive`](https://github.com/IteraCompute/iteracoder-4b-adaptive) · [`agent-skills-mcp`](https://github.com/IteraCompute/agent-skills-mcp) |

### More Open-Weight Releases by IteraCompute

| Model Release | Category | Verified Highlights |
| --- | --- | --- |
| [**`IteraCoder-4B-Adaptive`**](https://huggingface.co/IteraCompute/IteraCoder-4B-Adaptive) | First-Party Flagship Fine-Tune | `+11.1 pp` Pass@1 · `-32.6%` fast `<think>` · `100%` tool-use · BF16 / NVFP4 / MXFP4 |
| [**`IteraCoder-0.8B-Adaptive`**](https://huggingface.co/IteraCompute/IteraCoder-0.8B-Adaptive) | Sub-1 GiB Edge Coding Agent | `+2.8 pp` Pass@1 · `Python/SWE +16.7 pp` · `0.96 GiB` NVFP4 · Vision & MTP intact |
| [**`Qwen4-35B-A3B-NVFP4`**](https://huggingface.co/IteraCompute/Qwen4-35B-A3B-NVFP4) | 56.8B Sparse MoE + FP8 PLE | `24.58 GiB` GPU weights (`-63.7%`) · `20.48 dB` SQNR · Single 32 GB RTX 5090 |
| [**`SOV-Omni-1-Mini-NVFP4`**](https://huggingface.co/IteraCompute/SOV-Omni-1-Mini-NVFP4) | 31.4B Audio-Native Voice Agent | `19.26 GiB` (`-67.1%`) · `20.47 dB` SQNR · BF16 Whisper + SwiGLU Projector |
| [**`MiniCPM5-15B-A2.5B-NVFP4`**](https://huggingface.co/IteraCompute/MiniCPM5-15B-A2.5B-NVFP4) | 15B 512K Sparse MoE Reasoning | `9.69 GiB` (`-65.3%`) · `20.45 dB` SQNR · Single 12–16 GB GPU |
| [**`Lumine2-NVFP4`**](https://huggingface.co/IteraCompute/Lumine2-NVFP4) | 9.65B Real-Time Multimodal VLM | `8.73 GiB` (`-51.5%`) · `20.47 dB` SQNR · BF16 27-Block Vision & DeltaNet SASH |

Browse the full catalog: [IteraCoder Adaptive Family (0.8B / 2B / 4B / 9B)](https://huggingface.co/collections/IteraCompute/iteracoder-adaptive-release-family-08b-2b-4b-6b18fca94c0b2c3f98c28deb) · [All 37 Verified NVFP4 & MXFP4 Quantizations](https://huggingface.co/collections/IteraCompute/nvfp4-and-mxfp4-open-weight-quantizations-6b17b7402d966c3919ccd775) · [IteraCompute Organization Hub](https://huggingface.co/IteraCompute)
<!-- ITERACOMPUTE_ECOSYSTEM_END -->

---

<div align="center">

Maintained by **[IteraCompute](https://iteracompute.com/)** · [Hugging Face Org](https://huggingface.co/IteraCompute) · [IteraCoder Family Collection](https://huggingface.co/collections/IteraCompute/iteracoder-adaptive-release-family-08b-2b-4b-6b18fca94c0b2c3f98c28deb) · [Open-Source Training & Eval Repo](https://github.com/IteraCompute/iteracoder-4b-adaptive)

</div>

<!-- ITERACOMPUTE_QUANT_CHART_START -->
<p align="center">
  <img src="assets/iteracompute-quant-chart.png" alt="{{MODEL_NAME}} VRAM Compression & SQNR Telemetry" width="100%" />
</p>
<!-- ITERACOMPUTE_QUANT_CHART_END -->

<!-- ITERACOMPUTE_EVAL_CHART_START -->
<p align="center">
  <img src="assets/iteracompute-eval-chart.png" alt="{{MODEL_NAME}} Training & 36-Task Deterministic Benchmark" width="100%" />
</p>
<!-- ITERACOMPUTE_EVAL_CHART_END -->
