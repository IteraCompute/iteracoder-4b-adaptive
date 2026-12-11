---
license: apache-2.0
base_model: {{BASE_MODEL_ID}}
base_model_relation: finetune
datasets:
  - {{DATASET_REPO_ID}}
library_name: transformers
pipeline_tag: image-text-to-text
language:
  - en
  - zh
tags:
  - qwen3.5
  - qwen3_5
  - coding
  - swe-agent
  - tool-use
  - function-calling
  - adaptive-reasoning
  - orpo
  - lora
  - multimodal
  - mtp
  - iteracompute
thumbnail: https://huggingface.co/{{MERGED_MODEL_REPO_ID}}/resolve/main/assets/iteracompute-cover.png
---

<div align="center">



<!-- ITERACOMPUTE_HERO_START -->
<p align="center">
  <a href="https://iteracompute.com/models/">
    <img src="assets/iteracompute-cover.png" alt="{{MODEL_NAME}} — IteraCompute" width="100%" />
  </a>
</p>
<!-- ITERACOMPUTE_HERO_END -->

# {{MODEL_NAME}}

**Adaptive-reasoning SWE, coding, and structured tool-use fine-tune of [`{{BASE_MODEL_ID}}`](https://huggingface.co/{{BASE_MODEL_ID}}) (`Apache-2.0`) by [IteraCompute](https://iteracompute.com/) — cutting `<think>` token overhead by {{THINK_TOK_REDUCTION_PCT}}% while preserving 100% of the native Vision Encoder and Multi-Token Prediction (`mtp.*`) speculative decoding head.**

[![Weights](https://img.shields.io/badge/BF16_Weights-{{TOTAL_GIB}}_GiB-087DFF?style=flat-square)](https://huggingface.co/{{MERGED_MODEL_REPO_ID}})
[![NVFP4 4-bit](https://img.shields.io/badge/NVFP4_W4A16-{{NVFP4_BADGE_NAME}}-0055FF?style=flat-square)](https://huggingface.co/{{NVFP4_MODEL_REPO_ID}})
[![OCP MXFP4 4-bit](https://img.shields.io/badge/OCP_MXFP4-{{MXFP4_BADGE_NAME}}-090D16?style=flat-square)](https://huggingface.co/{{MXFP4_MODEL_REPO_ID}})
[![Training Dataset](https://img.shields.io/badge/HF_Dataset-SFT_%2B_ORPO-6366F1?style=flat-square)](https://huggingface.co/datasets/{{DATASET_REPO_ID}})
[![HF Collection](https://img.shields.io/badge/HF_Collection-IteraCoder_Family-F59E0B?style=flat-square&logo=huggingface&logoColor=white)](https://huggingface.co/collections/IteraCompute/iteracoder-adaptive-release-family-08b-2b-4b-6b18fca94c0b2c3f98c28deb)
[![GitHub Repo](https://img.shields.io/badge/GitHub-Training_%26_Eval_Code-090D16?style=flat-square&logo=github)]({{GITHUB_REPO_URL}})
[![IteraCompute API](https://img.shields.io/badge/API-iteracompute.com-087DFF?style=flat-square)](https://iteracompute.com/models/)
[![IteraBot Desktop](https://img.shields.io/badge/IteraBot-Desktop_AI_Assistant-10B981?style=flat-square)](https://iteracompute.com/harness/)

[Key Highlights](#key-highlights) · [36-Task Benchmark](#measured-before-vs-after-benchmark-iteracoder-36-deterministic-eval-v1) · [Release Family](#release-family) · [Download & Verify](#download--verify) · [Quickstart](#quickstart) · [中文说明](#中文说明)

</div>

---

## Key Highlights

1. **Adaptive `<think>` Discipline (Zero Harness Tax on Fast Actions):** Under `Qwen3.5`'s default `enable_thinking=True` chat template, `{{MODEL_NAME}}` closes `</think>` promptly on straightforward single-step tool invocations (`-{{FAST_THINK_REDUCTION_PCT}}%` `<think>` tokens on `fast`-tier tasks) while engaging structured, surgical reasoning on multi-constraint SWE bug fixes and algorithmic problems.
2. **100% Bit-Exact Multimodal Vision & MTP Speculative Decoding Preservation:** Unlike standard `transformers` `merge_and_unload().save_pretrained()` exports (which silently strip uninstantiated `mtp.*` speculative decoding weights), `{{MODEL_NAME}}` attaches LoRA (`r={{LORA_R}}, alpha={{LORA_ALPHA}}`) exclusively to the `{{MERGED_LINEAR_TENSORS}}` language-backbone projections and merges deltas directly over raw `safetensors` shards — preserving all **`{{VISUAL_TENSORS}}` `model.visual.*`** tensors and all **`{{MTP_TENSORS}}` `mtp.*`** tensors bit-for-bit (`{{TOTAL_TENSORS}}` total tensors, `{{TOTAL_GIB}} GiB`).
3. **Two-Stage `LoRA SFT + Monolithic ORPO` Post-Training:** Trained on [`{{DATASET_REPO_ID}}`](https://huggingface.co/datasets/{{DATASET_REPO_ID}}) (`{{SFT_EXAMPLES}}` SFT windows + `{{ORPO_PAIRS}}` contrastive length-efficiency ORPO pairs) from pinned commit `{{BASE_MODEL_REVISION}}` of `{{BASE_MODEL_ID}}`.
4. **Complete Release Family:** Available in full **BF16** (`{{MERGED_MODEL_REPO_ID}}`), NVIDIA Blackwell **NVFP4** ([`{{NVFP4_MODEL_REPO_ID}}`](https://huggingface.co/{{NVFP4_MODEL_REPO_ID}})), and cross-vendor **OCP MXFP4** ([`{{MXFP4_MODEL_REPO_ID}}`](https://huggingface.co/{{MXFP4_MODEL_REPO_ID}})), all verified with `SHA256SUMS`.

---

## Measured Before-vs-After Benchmark (`IteraCoder-36-Deterministic-Eval-v1`)

<!-- ITERACOMPUTE_EVAL_CHART_START -->
<p align="center">
  <img src="assets/iteracompute-eval-chart.png" alt="{{MODEL_NAME}} Training & 36-Task Deterministic Benchmark" width="100%" />
</p>
<!-- ITERACOMPUTE_EVAL_CHART_END -->

Evaluated deterministically (`do_sample=False`, `max_new_tokens=512`, default `enable_thinking=True`) across 36 held-out tasks strictly disjoint from training data (`12` OpenAI-schema `<tool_call>` tasks, `12` subprocess-executed Python/SWE unit-test tasks, and `12` quantitative systems/algorithmic math tasks; full per-task trace shipped in `eval_comparison.json`):

| Metric | `{{BASE_MODEL_ID}}` *(Base)* | **`{{MERGED_MODEL_REPO_ID}}`** | Change |
| --- | ---: | ---: | ---: |
| **Overall Pass@1 / Accuracy (36 tasks)** | {{BASE_OVERALL_ACC}}% | **{{AFTER_OVERALL_ACC}}%** | **{{DELTA_OVERALL_ACC}}** |
| Structured Tool-Use Accuracy (12 tasks) | {{BASE_TOOL_ACC}}% | **{{AFTER_TOOL_ACC}}%** | **{{DELTA_TOOL_ACC}}** |
| Executable Python & SWE Bug-Fix Pass@1 (12 tasks) | {{BASE_CODE_ACC}}% | **{{AFTER_CODE_ACC}}%** | **{{DELTA_CODE_ACC}}** |
| Systems & Algorithmic Math Accuracy (12 tasks) | {{BASE_MATH_ACC}}% | **{{AFTER_MATH_ACC}}%** | **{{DELTA_MATH_ACC}}** |
| **Mean `<think>` Tokens (All Tasks)** | {{BASE_MEAN_THINK_TOK}} | **{{AFTER_MEAN_THINK_TOK}}** | **-{{THINK_TOK_REDUCTION_PCT}}%** |
| Mean `<think>` Tokens (`fast` Direct Tier) | {{BASE_FAST_THINK_TOK}} | **{{AFTER_FAST_THINK_TOK}}** | **-{{FAST_THINK_REDUCTION_PCT}}%** |
| Mean `<think>` Tokens (`deep` SWE / Algo Tier) | {{BASE_DEEP_THINK_TOK}} | **{{AFTER_DEEP_THINK_TOK}}** | Surgical budget |
| **Mean Single-Request Wall-Clock Latency** | {{BASE_LATENCY_SEC}} s | **{{AFTER_LATENCY_SEC}} s** | **{{LATENCY_SPEEDUP_X}}× faster** |

---

## Release Family

| Checkpoint | Format | Precision & Protection | Best Deployment Target |
| --- | --- | --- | --- |
| [**`{{MERGED_MODEL_REPO_ID}}`**](https://huggingface.co/{{MERGED_MODEL_REPO_ID}}) | `BF16` (`{{TOTAL_GIB}} GiB`) | Full BF16 (`{{TOTAL_TENSORS}}` tensors incl. `visual` + `mtp`) | Reference BF16 Serving & Further Fine-Tuning |
| [**`{{NVFP4_MODEL_REPO_ID}}`**](https://huggingface.co/{{NVFP4_MODEL_REPO_ID}}) | `NVFP4` (`group_size=16`) | FP4 language linears + 100% BF16 Vision, DeltaNet Gates & MTP | NVIDIA Blackwell (RTX 50-series / B200) |
| [**`{{MXFP4_MODEL_REPO_ID}}`**](https://huggingface.co/{{MXFP4_MODEL_REPO_ID}}) | `OCP MXFP4` (`group_size=32`) | E8M0 MSE FP4 language linears + 100% BF16 Vision, Gates & MTP | Blackwell W4A4 · Hopper/Ampere Marlin · AMD ROCm |

---

## Download & Verify

```bash
hf download {{MERGED_MODEL_REPO_ID}} --local-dir ./{{MODEL_NAME}}
cd {{MODEL_NAME}}
sha256sum -c SHA256SUMS
```

---

## Quickstart

### vLLM (OpenAI-Compatible Server with Tool Calling & MTP Speculative Decoding)

```bash
vllm serve {{MERGED_MODEL_REPO_ID}} \
  --dtype bfloat16 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_xml \
  --reasoning-parser qwen3 \
  --max-model-len 32768
```

### Transformers (Python)

```python
import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer

model_id = "{{MERGED_MODEL_REPO_ID}}"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=torch.bfloat16, device_map="auto")

tools = [{
    "type": "function",
    "function": {
        "name": "scale_k8s_deployment",
        "description": "Scale a Kubernetes deployment.",
        "parameters": {
            "type": "object",
            "properties": {
                "deployment": {"type": "string"},
                "namespace": {"type": "string"},
                "replicas": {"type": "integer"},
            },
            "required": ["deployment", "namespace", "replicas"],
        },
    },
}]
messages = [{"role": "user", "content": "Scale deployment `kv-router` in namespace `inference-eu` to 6 replicas."}]
prompt = tokenizer.apply_chat_template(messages, tools=tools, tokenize=False, add_generation_prompt=True)
inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
eos_ids = [tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|im_end|>")]
out = model.generate(**inputs, max_new_tokens=512, do_sample=False, eos_token_id=eos_ids)
print(tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=False))
```

---

## Training Provenance (`training-run.json`)

- **Base Backbone:** [`{{BASE_MODEL_ID}}`](https://huggingface.co/{{BASE_MODEL_ID}}) @ `{{BASE_MODEL_REVISION}}` (`Qwen3_5ForConditionalGeneration`, hybrid Gated-DeltaNet + Full-Attention, native ViT, 1-layer MTP)
- **Hardware:** Google Colab `{{GPU_NAME}}` (peak allocated VRAM `{{PEAK_VRAM_GIB}} GiB`)
- **LoRA Geometry:** `r={{LORA_R}}`, `lora_alpha={{LORA_ALPHA}}`, `{{MERGED_LINEAR_TENSORS}}` targeted language linear projections (`mean ||ΔW|| / ||W|| = {{MEAN_REL_DELTA}}`)
- **Stage 1 (LoRA SFT):** `{{SFT_EXAMPLES}}` adaptive windows, `{{SFT_STEPS}}` optimizer steps (`loss: {{SFT_LOSS_START}} → {{SFT_LOSS_END}}`)
- **Stage 2 (Monolithic ORPO):** `{{ORPO_PAIRS}}` contrastive preference pairs, `{{ORPO_STEPS}}` optimizer steps (`preference accuracy: {{ORPO_PREF_ACC}}%`, `log-odds margin: {{ORPO_MARGIN}}`)
- **Reproducible Code & 1-Click Colab Notebook:** [{{GITHUB_REPO_URL}}]({{GITHUB_REPO_URL}})

---

## 中文说明

**`{{MERGED_MODEL_REPO_ID}}`** 是 [IteraCompute](https://iteracompute.com/) 基于 [`{{BASE_MODEL_ID}}`](https://huggingface.co/{{BASE_MODEL_ID}})（固定 Commit `{{BASE_MODEL_REVISION}}`）训练并开源的**自适应推理与代码/工具调用智能体模型**（`Apache-2.0`）：

- **自适应 `<think>` 门控**：在保持默认 `enable_thinking=True` 模板不变的前提下，面对明确的单步工具调用与轻量函数任务快速闭合 `</think>`（`fast` 任务思考 Token 减少 **{{FAST_THINK_REDUCTION_PCT}}%**，整体平均思考 Token 减少 **{{THINK_TOK_REDUCTION_PCT}}%**，单请求端到端延迟提速 **{{LATENCY_SPEEDUP_X}}×**），36 题确定性评测（`max_new_tokens=512`）总准确率 **{{BASE_OVERALL_ACC}}% → {{AFTER_OVERALL_ACC}}%**。
- **100% 完整保留多模态视觉与 MTP 投机解码权重**：采用分片级 `safetensors` 无损增量合并（`scripts/merge_lora_preserve_vlm_mtp.py`），逐比特完整保留全部 `{{VISUAL_TENSORS}}` 个 `model.visual.*` 视觉张量与 `{{MTP_TENSORS}}` 个 `mtp.*` 多 Token 投机解码张量，可直接用于 vLLM / SGLang 生产部署。
- **完整开源矩阵**：同步提供 [训练数据集](https://huggingface.co/datasets/{{DATASET_REPO_ID}})、[NVFP4 量化版](https://huggingface.co/{{NVFP4_MODEL_REPO_ID}})、[OCP MXFP4 量化版](https://huggingface.co/{{MXFP4_MODEL_REPO_ID}}) 以及 [GitHub 完整训练评测代码与一键复现 Colab Notebook]({{GITHUB_REPO_URL}})。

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
