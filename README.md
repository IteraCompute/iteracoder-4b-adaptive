<div align="center">

# IteraCoder-4B-Adaptive — Post-Training, Merge & FP4 Release Pipeline

**Open-source two-stage `LoRA SFT + Monolithic ORPO` post-training, surgical Vision & MTP-preserving `safetensors` merger, 36-task deterministic evaluator, and 1-click Colab GPU pipeline by [IteraCompute](https://iteracompute.com/).**

[![HF Collection](https://img.shields.io/badge/HF_Collection-IteraCoder--4B--Adaptive_Family-087DFF?style=flat-square)](https://huggingface.co/collections/IteraCompute/iteracoder-4b-adaptive-release-family-6b18fca94c0b2c3f98c28deb)
[![BF16 Model](https://img.shields.io/badge/BF16_8.68_GiB-IteraCoder--4B--Adaptive-087DFF?style=flat-square)](https://huggingface.co/IteraCompute/IteraCoder-4B-Adaptive)
[![NVFP4 4-bit](https://img.shields.io/badge/NVFP4_3.91_GiB_|_20.46_dB-IteraCoder--4B--Adaptive--NVFP4-087DFF?style=flat-square)](https://huggingface.co/IteraCompute/IteraCoder-4B-Adaptive-NVFP4)
[![OCP MXFP4 4-bit](https://img.shields.io/badge/MXFP4_3.80_GiB_|_18.97_dB-IteraCoder--4B--Adaptive--MXFP4-0055FF?style=flat-square)](https://huggingface.co/IteraCompute/IteraCoder-4B-Adaptive-MXFP4)
[![Training Dataset](https://img.shields.io/badge/HF_Dataset-1199_SFT_%2B_505_ORPO-087DFF?style=flat-square)](https://huggingface.co/datasets/IteraCompute/IteraCoder-Adaptive-Agent-SFT-ORPO)
[![License](https://img.shields.io/badge/License-Apache_2.0-090D16?style=flat-square)](LICENSE)

[HF Release Collection](https://huggingface.co/collections/IteraCompute/iteracoder-4b-adaptive-release-family-6b18fca94c0b2c3f98c28deb) · [BF16 Model](https://huggingface.co/IteraCompute/IteraCoder-4B-Adaptive) · [NVFP4 Model](https://huggingface.co/IteraCompute/IteraCoder-4B-Adaptive-NVFP4) · [MXFP4 Model](https://huggingface.co/IteraCompute/IteraCoder-4B-Adaptive-MXFP4) · [SFT + ORPO Dataset](https://huggingface.co/datasets/IteraCompute/IteraCoder-Adaptive-Agent-SFT-ORPO) · [1-Click Colab GPU Notebook](https://colab.research.google.com/github/IteraCompute/iteracoder-4b-adaptive/blob/main/notebooks/01_colab_train_iteracoder_4b_adaptive_family.ipynb) · [中文说明](#中文说明)

</div>

---

## Design Thesis: Adaptive `<think>` Efficiency + Preserved Multimodal & MTP Architecture

Recent high-traction open-weight models converge on three decisive practical capabilities:

1. **Zero "Harness Tax" Adaptive Reasoning**: Standard reasoning models spend 300–900 `<think>` tokens deliberating on trivial single-step tool invocations (`kubectl_logs`, `read_file`, `fetch_weather`), multiplying agent loop latency. **`IteraCoder-4B-Adaptive`** trains a bimodal `<think>` gate directly under [`Qwen/Qwen3.5-4B`](https://huggingface.co/Qwen/Qwen3.5-4B)'s native `chat_template.jinja` (`enable_thinking=True`):
   - **`fast` tier**: Closes `</think>` immediately on unambiguous single-step tool calls and concise utility helpers.
   - **`deep` tier**: Allocates dense surgical `<think>` plans (`25–135` words) on multi-constraint SWE bug fixes, multi-tool disambiguation, and algorithmic reasoning.
2. **100% Bit-Exact Vision & Multi-Token Prediction (`mtp.*`) Preservation**: Naive `transformers` `merge_and_unload().save_pretrained()` exports drop uninstantiated `mtp.*` speculative decoding layers from `Qwen/Qwen3.5-4B`. Our shard-level merger (`scripts/merge_lora_preserve_vlm_mtp.py`) applies FP32 LoRA deltas strictly to the `200` language-backbone linear matrices while copying all **`297` `model.visual.*`** tensors and all **`15` `mtp.*`** tensors bit-for-bit (`738` total tensors).
3. **Day-0 Microscaling 4-Bit Deployment (`NVFP4` & `OCP MXFP4`)**: Ships alongside structurally verified `compressed-tensors` `NVFP4` (`group_size=16`, shared fused vLLM scales) and `OCP MXFP4` (`group_size=32`, E8M0 3-candidate MSE scales) twins for 8 GB+ NVIDIA Blackwell, Ampere/Ada/Hopper Marlin, and AMD ROCm GPUs.

---

## Published Hugging Face Release Family

All 4 public repositories are indexed in the official [**IteraCoder-4B-Adaptive Release Family Collection**](https://huggingface.co/collections/IteraCompute/iteracoder-4b-adaptive-release-family-6b18fca94c0b2c3f98c28deb), ship full verified **`SHA256SUMS`** manifests, and include complete run provenance (`dataset_stats.json`, `training-run.json`, `eval_comparison.json`, `quantization-run.json`).

| Artifact | Type & Commit | Footprint / Volume | Measured Fidelity & Highlights |
| --- | --- | ---: | --- |
| [**`IteraCompute/IteraCoder-Adaptive-Agent-SFT-ORPO`**](https://huggingface.co/datasets/IteraCompute/IteraCoder-Adaptive-Agent-SFT-ORPO) | `Dataset` (`40e28715`) | `1,199` SFT · `505` ORPO | Balanced `582` fast + `617` deep rows; `-96.9%` think words on ORPO pairs |
| [**`IteraCompute/IteraCoder-4B-Adaptive`**](https://huggingface.co/IteraCompute/IteraCoder-4B-Adaptive) | `Model (BF16)` (`f5f2f178`) | **8.68 GiB** (`738` tensors) | `200` merged LoRA linears + **297 bit-exact `visual` + 15 bit-exact `mtp`** |
| [**`IteraCompute/IteraCoder-4B-Adaptive-NVFP4`**](https://huggingface.co/IteraCompute/IteraCoder-4B-Adaptive-NVFP4) | `Model (NVFP4)` (`8e7b64ef`) | **3.91 GiB** *(-55.0%)* | **20.456 dB** mean SQNR · `group_size=16`, shared fused vLLM scales, 1 shard |
| [**`IteraCompute/IteraCoder-4B-Adaptive-MXFP4`**](https://huggingface.co/IteraCompute/IteraCoder-4B-Adaptive-MXFP4) | `Model (MXFP4)` (`63ec7a8c`) | **3.80 GiB** *(-56.2%)* | **18.974 dB** mean SQNR · `OCP MXFP4` (`group_size=32`, E8M0 MSE), 1 shard |

---

## Measured Before-vs-After Benchmark (`IteraCoder-36-Deterministic-Eval-v1`)

Trained on a single Google Colab **Tesla T4 (`14.56 GiB` VRAM, peak `13.08 GiB` allocated)** using our 256-token activation-checkpointed cross-entropy & SM75 FP16 Tensor Core fast path (`Stage-1 SFT` loss `0.5567 -> 0.2419`; `Stage-2 ORPO` loss `0.4191 -> 0.2751`, **`96.2%` preference accuracy**, **`+2.298` log-odds margin**). Evaluated deterministically (`do_sample=False`, `max_new_tokens=512`, default `enable_thinking=True`) across 36 held-out tasks strictly disjoint from training data (`eval_comparison.json`):

| Metric | `Qwen/Qwen3.5-4B` *(Base)* | **`IteraCompute/IteraCoder-4B-Adaptive`** | Measured Delta |
| --- | ---: | ---: | ---: |
| **Overall Pass@1 / Accuracy (36 tasks)** | 41.7% | **52.8%** | **+11.1 pp** |
| Structured Tool-Use Accuracy (12 tasks) | 100.0% | **100.0%** | **Maintained 100%** |
| Executable Python & SWE Bug-Fix Pass@1 (12 tasks) | 8.3% | **16.7%** | **+8.3 pp (2.0×)** |
| Systems & Algorithmic Math Accuracy (12 tasks) | 16.7% | **41.7%** | **+25.0 pp (2.5×)** |
| `fast`-Tier Task Accuracy (14 tasks) | 57.1% | **85.7%** | **+28.6 pp** |
| `<think>` Clean Closure Rate (within 512-tok cap) | 58.3% | **69.4%** | **+11.1 pp** |
| **Mean `<think>` Tokens (`fast` Direct Tier)** | 262.5 | **176.8** | **-32.7%** |
| Mean `<think>` Tokens (All 36 Tasks) | 347.5 | **293.3** | **-15.6%** |
| Mean Single-Request Latency (T4 FP16) | 27.27 s | **24.44 s** | **1.12× faster** |

---

## Repository Architecture

```text
scripts/
  common.py                         # Pinned SHAs, Qwen3.5 chat renderer, vendor scrubber, adaptive thinker
  build_dataset.py                  # Streaming SFT + ORPO dataset builder & Hugging Face publisher
  train_sft_orpo.py                 # Two-stage LoRA SFT + reference-free ORPO trainer (256-tok chunked CE)
  merge_lora_preserve_vlm_mtp.py    # Surgical shard-level safetensors merger preserving 297 visual + 15 MTP tensors
  eval_benchmark.py                 # 36-task deterministic Before-vs-After benchmark (tool_use, python_swe, algo_math)
templates/
  DATASET_CARD.md                   # Hugging Face Dataset Card template
  MODEL_CARD_BF16.md                # BF16 Model Card template with measured benchmark placeholders
  MODEL_CARD_NVFP4.md               # NVFP4 Model Card template
  MODEL_CARD_MXFP4.md               # OCP MXFP4 Model Card template
notebooks/
  01_colab_train_iteracoder_4b_adaptive_family.ipynb  # 1-click end-to-end Google Colab GPU pipeline
tests/
  test_training_pipeline.py         # Offline unit & integration tests (chat template, ORPO math, surgical merge, eval)
```

---

## Reproducing Locally or on Google Colab

### Option A — 1-Click Google Colab GPU Run (~45 Minutes on H100 / A100)

Open [`notebooks/01_colab_train_iteracoder_4b_adaptive_family.ipynb`](https://colab.research.google.com/github/IteraCompute/iteracoder-4b-adaptive/blob/main/notebooks/01_colab_train_iteracoder_4b_adaptive_family.ipynb) on a Colab GPU runtime (`H100`, `A100`, or `L4`) with an `HF_TOKEN` secret configured, then select **Runtime -> Run all**.

### Option B — CLI Step-by-Step

```bash
# 1. Build SFT + ORPO Parquet dataset
python scripts/build_dataset.py --output-dir ./work/dataset --target-sft 2400 --target-orpo 800

# 2. Run baseline 36-task deterministic benchmark on Qwen/Qwen3.5-4B
python scripts/eval_benchmark.py run --model ./work/base_qwen35_4b --output ./work/eval_base.json --label base

# 3. Run two-stage LoRA SFT + Monolithic ORPO post-training
python scripts/train_sft_orpo.py --base-model ./work/base_qwen35_4b --dataset-dir ./work/dataset --output-dir ./work/train_out

# 4. Merge LoRA deltas directly onto raw safetensors shards (preserving 100% visual + MTP weights)
python scripts/merge_lora_preserve_vlm_mtp.py merge \
  --base-model-dir ./work/base_qwen35_4b \
  --adapter-dir ./work/train_out/lora_adapter \
  --output-dir ./work/merged_bf16

# 5. Evaluate merged checkpoint and bundle training-run.json + Model Card + SHA256SUMS
python scripts/eval_benchmark.py run --model ./work/merged_bf16 --output ./work/eval_after.json --label iteracoder
python scripts/eval_benchmark.py compare --base-json ./work/eval_base.json --after-json ./work/eval_after.json --output ./work/eval_comparison.json
python scripts/merge_lora_preserve_vlm_mtp.py finalize \
  --merged-dir ./work/merged_bf16 \
  --training-metrics ./work/train_out/training_metrics.json \
  --eval-comparison ./work/eval_comparison.json

# 6. Run offline unit tests
pytest -q
```

---

## 中文说明

**`IteraCoder-4B-Adaptive`** 是 [IteraCompute](https://iteracompute.com/) 开源的端到端大模型后训练与 4-bit 微缩量化项目，基于 [`Qwen/Qwen3.5-4B`](https://huggingface.co/Qwen/Qwen3.5-4B)（固定 Commit `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`）训练并发布完整模型家族：

1. **自适应 `<think>` 门控（两阶段 `LoRA SFT + ORPO`）**：单卡 Tesla T4 完成两阶段训练（Stage-1 SFT Loss `0.5567 -> 0.2419`；Stage-2 ORPO 偏好准确率 `96.2%`），36 题确定性评测总准确率从 `41.7%` 提升至 **`52.8%`（`+11.1 pp`）**，`fast` 层准确率从 `57.1%` 升至 **`85.7%`** 且 `<think>` Token 减少 **`32.7%`**，工具调用保持 **`100.0%`**。
2. **分片级无损合并（100% 保留多模态视觉与 `mtp.*` 投机解码层）**：绕开常规 `transformers` 导出丢失未实例化 `mtp.*` 投机解码权重的缺陷，直接对原始 `safetensors` 分片执行 FP32 矩阵增量合并，逐比特保留全部 `297` 个视觉编码器张量与 `15` 个 MTP 投机解码张量（共 `738` 张量，`8.68 GiB`）。
3. **全套可复现开源资产**：已全部公开收录于 [IteraCoder-4B-Adaptive Release Family Collection](https://huggingface.co/collections/IteraCompute/iteracoder-4b-adaptive-release-family-6b18fca94c0b2c3f98c28deb)，包含 [双阶段数据集](https://huggingface.co/datasets/IteraCompute/IteraCoder-Adaptive-Agent-SFT-ORPO)（`1,199` SFT + `505` ORPO）、[BF16 主模型](https://huggingface.co/IteraCompute/IteraCoder-4B-Adaptive)、[NVFP4 量化模型](https://huggingface.co/IteraCompute/IteraCoder-4B-Adaptive-NVFP4)（`3.91 GiB` / `20.456 dB`）、[OCP MXFP4 量化模型](https://huggingface.co/IteraCompute/IteraCoder-4B-Adaptive-MXFP4)（`3.80 GiB` / `18.974 dB`）、36 题确定性评测套件以及单卡 Colab GPU 一键训练量化 Notebook。

---

## License

Apache License 2.0. Copyright 2026 IteraCompute.
