---
license: apache-2.0
task_categories:
  - text-generation
language:
  - en
  - zh
tags:
  - code
  - agent
  - tool-use
  - swe
  - adaptive-reasoning
  - sft
  - orpo
  - qwen3.5
  - iteracompute
pretty_name: IteraCoder Adaptive Agent SFT & ORPO Dataset
size_categories:
  - 1K<n<10K
configs:
  - config_name: default
    data_files:
      - split: sft
        path: data/sft-*.parquet
      - split: orpo
        path: data/orpo-*.parquet
thumbnail: https://huggingface.co/datasets/{{DATASET_REPO_ID}}/resolve/main/assets/iteracompute-cover.png
---

<div align="center">



<!-- ITERACOMPUTE_HERO_START -->
<p align="center">
  <a href="https://iteracompute.com/models/">
    <img src="assets/iteracompute-cover.png" alt="IteraCoder-Adaptive-Agent-SFT-ORPO — IteraCompute" width="100%" />
  </a>
</p>
<!-- ITERACOMPUTE_HERO_END -->

# IteraCoder-Adaptive-Agent-SFT-ORPO

**Open-licensed two-stage post-training dataset (`SFT` + `ORPO`) for adaptive `<think>` token gating, multi-turn repository SWE debugging, and structured function calling — curated by [IteraCompute](https://iteracompute.com/).**

[![HF Collection](https://img.shields.io/badge/HF_Collection-IteraCoder_0.8B_%E2%80%93_9B-F59E0B?style=flat-square&logo=huggingface&logoColor=white)](https://huggingface.co/collections/IteraCompute/iteracoder-adaptive-release-family-08b-2b-4b-6b18fca94c0b2c3f98c28deb)
[![BF16 Model](https://img.shields.io/badge/BF16_Model-IteraCoder--4B--Adaptive-087DFF?style=flat-square)](https://huggingface.co/{{MERGED_MODEL_REPO_ID}})
[![NVFP4 Model](https://img.shields.io/badge/NVFP4_4bit-IteraCoder--4B--Adaptive--NVFP4-0055FF?style=flat-square)](https://huggingface.co/{{NVFP4_MODEL_REPO_ID}})
[![MXFP4 Model](https://img.shields.io/badge/OCP_MXFP4-IteraCoder--4B--Adaptive--MXFP4-090D16?style=flat-square)](https://huggingface.co/{{MXFP4_MODEL_REPO_ID}})
[![GitHub Pipeline](https://img.shields.io/badge/GitHub-Reproducible_Pipeline-090D16?style=flat-square&logo=github)]({{GITHUB_REPO_URL}})
[![IteraCompute API](https://img.shields.io/badge/API-iteracompute.com-087DFF?style=flat-square)](https://iteracompute.com/models/)
[![IteraBot Desktop](https://img.shields.io/badge/IteraBot-Desktop_AI_Assistant-10B981?style=flat-square)](https://iteracompute.com/harness/)

[Why This Dataset](#why-this-dataset-exists-eliminating-the-reasoning-harness-tax) · [Splits & Stats](#dataset-splits--measured-statistics) · [Quick Usage](#quick-usage) · [Download & Verify](#download--verify) · [中文说明](#中文说明)

</div>

---

## Why This Dataset Exists: Eliminating the Reasoning "Harness Tax"

Standard reasoning LLMs spend 300–900 `<think>` tokens ruminating before executing unambiguous single-step tool invocations (`read_file`, `kubectl_logs`, `fetch_weather`) or 5-line helper functions. In multi-turn coding agents, this "Harness Tax" inflates end-to-end latency and context consumption without improving accuracy.

`{{DATASET_REPO_ID}}` teaches **bimodal adaptive thinking** natively compatible with [`{{BASE_MODEL_ID}}`](https://huggingface.co/{{BASE_MODEL_ID}})'s `<think>...</think>` and `<tool_call><function=...>` grammar:

- **`fast` Tier ({{FAST_TIER_ROWS}} SFT rows · {{FAST_TIER_PCT}}%)** — Unambiguous single-step tool invocations, directory/file lookups, and concise utility functions close `</think>` immediately (`0`–`16` words of reasoning) and emit exact structured `<tool_call>` XML or executable Python.
- **`deep` Tier ({{DEEP_TIER_ROWS}} SFT rows · {{DEEP_TIER_PCT}}%)** — Multi-file SWE root-cause localization, subtle edge-case bug fixes, multi-tool disambiguation, and algorithmic synthesis retain dense surgical `<think>` plans (`25`–`135` words) stripped of repetitive filler loops.

---

## Dataset Splits & Measured Statistics

<!-- ITERACOMPUTE_DATASET_CHART_START -->
<p align="center">
  <img src="assets/iteracompute-dataset-chart.png" alt="IteraCoder-Adaptive-Agent-SFT-ORPO Two-Stage SFT & ORPO Data Architecture" width="100%" />
</p>
<!-- ITERACOMPUTE_DATASET_CHART_END -->

| Split | Rows | Purpose | Mean Chosen `<think>` Words | Mean Rejected `<think>` Words | Reasoning Compression |
| --- | ---: | --- | ---: | ---: | ---: |
| `sft` | **{{SFT_ROWS}}** | Stage-1 Supervised Fine-Tuning on complete, un-truncated Qwen3.5 chat windows | **{{SFT_MEAN_THINK_WORDS}}** | — | Adaptive `fast` / `deep` gating |
| `orpo` | **{{ORPO_ROWS}}** | Stage-2 Monolithic Odds-Ratio Preference Optimization `(prompt, chosen, rejected)` | **{{ORPO_CHOSEN_THINK_WORDS}}** | **{{ORPO_REJECTED_THINK_WORDS}}** | **-{{ORPO_REDUCTION_PCT}}%** vs bloated teacher monologue |

### Schema

Every Parquet row uses a uniform Arrow schema for zero-error loading in `datasets`, `pyarrow`, and Hugging Face Dataset Viewer:

- `id` (`string`): Deterministic SHA-1 content identifier
- `split_type` (`string`): `"sft"` or `"orpo"`
- `source_dataset` / `source_revision` / `license` (`string`): Full upstream provenance
- `domain` (`string`): `"swe_agent"`, `"tool_use"`, `"code_reasoning"`, or `"concise_direct"`
- `complexity_tier` (`string`): `"fast"` or `"deep"`
- `messages` (`list<struct<role, content, reasoning_content, tool_calls_json>>`): Normalized vendor-neutral conversation turns
- `tools_json` (`string`): OpenAI JSON function-tool schemas (auto-synthesized when omitted upstream)
- `prompt_rendered` (`string`): Exact Qwen3.5 chat-templated prompt prefix prior to the supervised assistant turn
- `chosen_rendered` (`string`): Exact Qwen3.5 assistant completion (`<think>...</think>` + content / `<tool_call>` + `<|im_end|>`)
- `rejected_rendered` (`string`): Verbatim bloated over-thinking completion for `orpo` preference alignment

---

## Upstream Provenance & Licensing

All rows derive exclusively from permissive open-licensed sources with third-party model self-identifications neutralized:

1. [`openbmb/UltraData-SFT-Agent-2609`](https://huggingface.co/datasets/openbmb/UltraData-SFT-Agent-2609) (`Code_Agent`, `Tool_Use`, `Search_Agent` — pinned SHA `{{ULTRADATA_REVISION}}`, `Apache-2.0`)
2. [`nvidia/Nemotron-SFT-SWE-v3`](https://huggingface.co/datasets/nvidia/Nemotron-SFT-SWE-v3) (filtered strictly to permissive row licenses `cc-by-4.0`, `apache-2.0`, `mit`, `bsd-*` — pinned SHA `{{NEMOTRON_REVISION}}`)
3. [`MoreThought/Fable-5.1-Max-Reasoning-Filtered-10000x`](https://huggingface.co/datasets/MoreThought/Fable-5.1-Max-Reasoning-Filtered-10000x) (`5k/train.jsonl`, excluding meta seed-authoring prompts — pinned SHA `{{FABLE_REVISION}}`, `Apache-2.0`)
4. `IteraCompute/curated-zero-tax-tool-anchors` (`Apache-2.0`, disjoint from all evaluation tasks)

---

## Quick Usage

```python
from datasets import load_dataset

sft_ds = load_dataset("{{DATASET_REPO_ID}}", split="sft")
orpo_ds = load_dataset("{{DATASET_REPO_ID}}", split="orpo")
print(sft_ds[0]["complexity_tier"], sft_ds[0]["chosen_think_words"])
```

## Download & Verify

```bash
hf download {{DATASET_REPO_ID}} --repo-type dataset --local-dir ./IteraCoder-Adaptive-Agent-SFT-ORPO
cd IteraCoder-Adaptive-Agent-SFT-ORPO
sha256sum -c SHA256SUMS
```

---

## 中文说明

`{{DATASET_REPO_ID}}` 是由 [IteraCompute](https://iteracompute.com/) 构建的开源自适应推理与代码智能体双阶段后训练数据集（`Apache-2.0`），用于训练 [`{{MERGED_MODEL_REPO_ID}}`](https://huggingface.co/{{MERGED_MODEL_REPO_ID}}) 及其 `NVFP4` / `MXFP4` 4-bit 量化版本。数据集针对常规推理模型在简单工具调用中产生大量冗余 `<think>` Token 的痛点，将样本划分为 **`fast` 零冗余直出层**与 **`deep` 紧凑深度推理层**，并提供 `{{SFT_ROWS}}` 条 SFT 样本与 `{{ORPO_ROWS}}` 对真实分布匹配的 ORPO 偏好对齐样本（平均压缩 `{{ORPO_REDUCTION_PCT}}%` 冗余思考词数）。构建脚本与训练流水线详见 [GitHub 开源仓库]({{GITHUB_REPO_URL}})。

*Built at `{{CREATED_AT_UTC}}` with verified `SHA256SUMS`.*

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

Maintained by **[IteraCompute](https://iteracompute.com/)** · [Hugging Face Org](https://huggingface.co/IteraCompute) · [IteraCoder Family Collection](https://huggingface.co/collections/IteraCompute/iteracoder-adaptive-release-family-08b-2b-4b-6b18fca94c0b2c3f98c28deb) · [Open-Source Training & Eval Repo]({{GITHUB_REPO_URL}})

</div>
