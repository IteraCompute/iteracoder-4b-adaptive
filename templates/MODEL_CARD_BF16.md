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
---

# IteraCoder-4B-Adaptive

**Adaptive-reasoning SWE, coding, and structured tool-use fine-tune of [`{{BASE_MODEL_ID}}`](https://huggingface.co/{{BASE_MODEL_ID}}) (`Apache-2.0`) by [IteraCompute](https://iteracompute.com/) — cutting `<think>` token overhead by {{THINK_TOK_REDUCTION_PCT}}% while preserving 100% of the native 27-block Vision Encoder and Multi-Token Prediction (`mtp.*`) speculative decoding head.**

[![NVFP4 4-bit](https://img.shields.io/badge/NVFP4_W4A16-IteraCoder--4B--Adaptive--NVFP4-087DFF?style=flat-square)](https://huggingface.co/{{NVFP4_MODEL_REPO_ID}})
[![OCP MXFP4 4-bit](https://img.shields.io/badge/OCP_MXFP4-IteraCoder--4B--Adaptive--MXFP4-0055FF?style=flat-square)](https://huggingface.co/{{MXFP4_MODEL_REPO_ID}})
[![Training Dataset](https://img.shields.io/badge/HF_Dataset-SFT_%2B_ORPO-087DFF?style=flat-square)](https://huggingface.co/datasets/{{DATASET_REPO_ID}})
[![GitHub Repo](https://img.shields.io/badge/GitHub-Training_%26_Eval_Code-090D16?style=flat-square)]({{GITHUB_REPO_URL}})

---

## Key Highlights

1. **Adaptive `<think>` Discipline (Zero Harness Tax on Fast Actions)**: Under `Qwen3.5`'s default `enable_thinking=True` chat template, `IteraCoder-4B-Adaptive` closes `</think>` immediately on straightforward single-step tool invocations (`-{{FAST_THINK_REDUCTION_PCT}}%` `<think>` tokens on `fast`-tier tasks) while engaging structured, surgical reasoning on multi-constraint SWE bug fixes and algorithmic problems.
2. **100% Bit-Exact Multimodal Vision & MTP Speculative Decoding Preservation**: Unlike standard `transformers` `merge_and_unload().save_pretrained()` exports (which silently strip uninstantiated `mtp.*` speculative decoding weights), `IteraCoder-4B-Adaptive` attaches LoRA (`r={{LORA_R}}, alpha={{LORA_ALPHA}}`) exclusively to the `{{MERGED_LINEAR_TENSORS}}` language-backbone projections and merges deltas directly over raw `safetensors` shards — preserving all **`{{VISUAL_TENSORS}}` `model.visual.*`** tensors and all **`{{MTP_TENSORS}}` `mtp.*`** tensors bit-for-bit (`{{TOTAL_TENSORS}}` total tensors, `{{TOTAL_GIB}} GiB`).
3. **Two-Stage `LoRA SFT + Monolithic ORPO` Post-Training**: Trained on [`{{DATASET_REPO_ID}}`](https://huggingface.co/datasets/{{DATASET_REPO_ID}}) (`{{SFT_EXAMPLES}}` SFT windows + `{{ORPO_PAIRS}}` contrastive length-efficiency ORPO pairs) from pinned commit `{{BASE_MODEL_REVISION}}` of `{{BASE_MODEL_ID}}`.
4. **Complete Release Family**: Available in full **BF16** (`{{MERGED_MODEL_REPO_ID}}`), NVIDIA Blackwell **NVFP4** ([`{{NVFP4_MODEL_REPO_ID}}`](https://huggingface.co/{{NVFP4_MODEL_REPO_ID}})), and cross-vendor **OCP MXFP4** ([`{{MXFP4_MODEL_REPO_ID}}`](https://huggingface.co/{{MXFP4_MODEL_REPO_ID}})), all verified with `SHA256SUMS`.

---

## Measured Before-vs-After Benchmark (`IteraCoder-36-Deterministic-Eval-v1`)

Evaluated deterministically (`do_sample=False`, `max_new_tokens=768`, default `enable_thinking=True`) across 36 held-out tasks strictly disjoint from training data (`12` OpenAI-schema `<tool_call>` tasks, `12` subprocess-executed Python/SWE unit-test tasks, and `12` quantitative systems/algorithmic math tasks; full per-task trace shipped in `eval_comparison.json`):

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
| [**`{{MERGED_MODEL_REPO_ID}}`**](https://huggingface.co/{{MERGED_MODEL_REPO_ID}}) | `BF16` (`{{TOTAL_GIB}} GiB`) | Full BF16 (`{{TOTAL_TENSORS}}` tensors incl. `visual` + `mtp`) | 16–24 GB+ GPUs, Reference & Further Fine-Tuning |
| [**`{{NVFP4_MODEL_REPO_ID}}`**](https://huggingface.co/{{NVFP4_MODEL_REPO_ID}}) | `NVFP4` (`group_size=16`) | FP4 language linears + 100% BF16 Vision, DeltaNet Gates & MTP | 8–12 GB+ NVIDIA Blackwell (RTX 50-series / B200) |
| [**`{{MXFP4_MODEL_REPO_ID}}`**](https://huggingface.co/{{MXFP4_MODEL_REPO_ID}}) | `OCP MXFP4` (`group_size=32`) | E8M0 MSE FP4 language linears + 100% BF16 Vision, Gates & MTP | Blackwell W4A4 · Hopper/Ampere Marlin · AMD ROCm |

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

- **Base Backbone**: [`{{BASE_MODEL_ID}}`](https://huggingface.co/{{BASE_MODEL_ID}}) @ `{{BASE_MODEL_REVISION}}` (`Qwen3_5ForConditionalGeneration`, 24 Gated-DeltaNet + 8 Full-Attention layers, 27-block ViT, 1-layer MTP)
- **Hardware**: Google Colab `{{GPU_NAME}}` (peak allocated VRAM `{{PEAK_VRAM_GIB}} GiB`)
- **LoRA Geometry**: `r={{LORA_R}}`, `lora_alpha={{LORA_ALPHA}}`, `{{MERGED_LINEAR_TENSORS}}` targeted language linear projections (`mean ||ΔW|| / ||W|| = {{MEAN_REL_DELTA}}`)
- **Stage 1 (LoRA SFT)**: `{{SFT_EXAMPLES}}` adaptive windows, `{{SFT_STEPS}}` optimizer steps (`loss: {{SFT_LOSS_START}} -> {{SFT_LOSS_END}}`)
- **Stage 2 (Monolithic ORPO)**: `{{ORPO_PAIRS}}` contrastive preference pairs, `{{ORPO_STEPS}}` optimizer steps (`preference accuracy: {{ORPO_PREF_ACC}}%`, `log-odds margin: {{ORPO_MARGIN}}`)
- **Reproducible Code & 1-Click Colab Notebook**: [{{GITHUB_REPO_URL}}]({{GITHUB_REPO_URL}})

---

## 中文说明

**`{{MERGED_MODEL_REPO_ID}}`** 是 [IteraCompute](https://iteracompute.com/) 基于 [`{{BASE_MODEL_ID}}`](https://huggingface.co/{{BASE_MODEL_ID}})（固定 Commit `{{BASE_MODEL_REVISION}}`）训练并开源的**自适应推理与代码/工具调用智能体模型**（`Apache-2.0`）：

- **自适应 `<think>` 门控**：在保持默认 `enable_thinking=True` 模板不变的前提下，面对明确的单步工具调用与轻量函数任务自动秒关 `</think>`（`fast` 任务思考 Token 减少 **{{FAST_THINK_REDUCTION_PCT}}%**，整体平均思考 Token 减少 **{{THINK_TOK_REDUCTION_PCT}}%**，单请求端到端延迟提速 **{{LATENCY_SPEEDUP_X}}×**），面对复杂多约束 SWE 缺陷修复与算法推理则保持紧凑高密度的结构化思考（36 题确定性评测总准确率 **{{BASE_OVERALL_ACC}}% -> {{AFTER_OVERALL_ACC}}%**）。
- **100% 完整保留多模态视觉与 MTP 投机解码权重**：采用分片级 `safetensors` 无损增量合并（`scripts/merge_lora_preserve_vlm_mtp.py`），逐比特完整保留全部 `{{VISUAL_TENSORS}}` 个 `model.visual.*` 视觉张量与 `{{MTP_TENSORS}}` 个 `mtp.*` 多 Token 投机解码张量，可直接用于 vLLM / SGLang 生产部署。
- **完整开源矩阵**：同步提供 [训练数据集](https://huggingface.co/datasets/{{DATASET_REPO_ID}})、[NVFP4 量化版](https://huggingface.co/{{NVFP4_MODEL_REPO_ID}})、[OCP MXFP4 量化版](https://huggingface.co/{{MXFP4_MODEL_REPO_ID}}) 以及 [GitHub 完整训练评测代码与一键复现 Colab Notebook]({{GITHUB_REPO_URL}})。
