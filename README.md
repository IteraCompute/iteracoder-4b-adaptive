<div align="center">

<p align="center">
  <a href="https://iteracompute.com">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/IteraCompute/.github/main/assets/brand/iteracompute-wordmark-dark.svg">
      <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/IteraCompute/.github/main/assets/brand/iteracompute-wordmark-light.svg">
      <img alt="IteraCompute" src="https://raw.githubusercontent.com/IteraCompute/.github/main/assets/brand/iteracompute-wordmark-light.svg" width="250">
    </picture>
  </a>
</p>

# IteraCoder-Adaptive (`0.8B / 2B / 4B / 9B`) — Post-Training, Merge & FP4 Pipeline

**Open-source two-stage `LoRA SFT + Monolithic ORPO` post-training, surgical Vision & MTP-preserving `safetensors` merger, 36-task deterministic evaluator, and 1-click Colab GPU pipeline by [IteraCompute](https://iteracompute.com/).**

[![CI](https://github.com/IteraCompute/iteracoder-4b-adaptive/actions/workflows/ci.yml/badge.svg)](https://github.com/IteraCompute/iteracoder-4b-adaptive/actions/workflows/ci.yml)
[![HF Collection](https://img.shields.io/badge/HF_Collection-13_Public_Repos-F59E0B?style=flat-square&logo=huggingface&logoColor=white)](https://huggingface.co/collections/IteraCompute/iteracoder-adaptive-release-family-08b-2b-4b-6b18fca94c0b2c3f98c28deb)
[![Flagship 4B](https://img.shields.io/badge/Flagship_4B-+11.1_pp_Pass%401_|_-32.6%25_Fast_Think-087DFF?style=flat-square)](https://huggingface.co/IteraCompute/IteraCoder-4B-Adaptive)
[![Edge 0.8B](https://img.shields.io/badge/Edge_0.8B-0.96_GiB_FP4_|_1.18x_Faster-0055FF?style=flat-square)](https://huggingface.co/IteraCompute/IteraCoder-0.8B-Adaptive)
[![Dataset](https://img.shields.io/badge/HF_Dataset-1199_SFT_%2B_505_ORPO-6366F1?style=flat-square)](https://huggingface.co/datasets/IteraCompute/IteraCoder-Adaptive-Agent-SFT-ORPO)
[![License](https://img.shields.io/badge/License-Apache_2.0-090D16?style=flat-square)](LICENSE)

[HF Release Collection](https://huggingface.co/collections/IteraCompute/iteracoder-adaptive-release-family-08b-2b-4b-6b18fca94c0b2c3f98c28deb) · [4B Flagship](https://huggingface.co/IteraCompute/IteraCoder-4B-Adaptive) · [0.8B Edge](https://huggingface.co/IteraCompute/IteraCoder-0.8B-Adaptive) · [9B Exp. v1](https://huggingface.co/IteraCompute/IteraCoder-9B-Adaptive) · [2B Exp. v2](https://huggingface.co/IteraCompute/IteraCoder-2B-Adaptive) · [SFT + ORPO Dataset](https://huggingface.co/datasets/IteraCompute/IteraCoder-Adaptive-Agent-SFT-ORPO) · [Colab 4B](https://colab.research.google.com/github/IteraCompute/iteracoder-4b-adaptive/blob/main/notebooks/01_colab_train_iteracoder_4b_adaptive_family.ipynb) · [Colab 9B & 2B v2](https://colab.research.google.com/github/IteraCompute/iteracoder-4b-adaptive/blob/main/notebooks/02_colab_train_iteracoder_9b_and_2b_v2.ipynb) · [中文说明](#中文说明)

</div>

---

## Design Thesis: Adaptive `<think>` Efficiency + Preserved Multimodal & MTP Architecture

Practical coding and tool-use agents demand three tightly coupled capabilities:

1. **Zero "Harness Tax" Adaptive Reasoning**: Standard reasoning models spend 300–900 `<think>` tokens deliberating on unambiguous single-step tool invocations (`kubectl_logs`, `read_file`, `fetch_weather`), multiplying agent loop latency. **`IteraCoder-Adaptive`** trains a bimodal `<think>` gate directly under [`Qwen/Qwen3.5`](https://huggingface.co/Qwen)'s native `chat_template.jinja` (`enable_thinking=True`):
   - **`fast` tier**: Closes `</think>` promptly on unambiguous single-step tool calls and concise utility helpers.
   - **`deep` tier**: Allocates compact, surgical `<think>` plans (`25–135` words) on multi-constraint SWE bug fixes, multi-tool disambiguation, and algorithmic reasoning.
2. **100% Bit-Exact Vision & Multi-Token Prediction (`mtp.*`) Preservation**: Standard `transformers` `merge_and_unload().save_pretrained()` exports silently strip uninstantiated `mtp.*` speculative decoding layers from `Qwen3.5`. Our shard-level merger (`scripts/merge_lora_preserve_vlm_mtp.py`) applies FP32 LoRA deltas strictly to language-backbone linear matrices (`200` on `9B` / `4B`, `150` on `2B` / `0.8B`) while copying every **`model.visual.*`** tensor (`333` on `9B`, `297` on `4B`/`2B`, `153` on `0.8B`) and all **`15` `mtp.*`** tensors bit-for-bit.
3. **Day-0 Microscaling 4-Bit Deployment (`NVFP4` & `OCP MXFP4`)**: Every parameter tier ships alongside structurally verified `compressed-tensors` `NVFP4` (`group_size=16`, shared fused vLLM scales) and `OCP MXFP4` (`group_size=32`, E8M0 3-candidate MSE scales) twins for NVIDIA Blackwell, Hopper/Ampere Marlin, and AMD ROCm GPUs.

---

## Published Hugging Face Release Family (`0.8B / 2B / 4B / 9B`)

All **13 public repositories** (`1` dataset + `4` parameter tiers × `BF16 / NVFP4 / MXFP4`) are indexed in the official [**IteraCoder Adaptive Release Family Collection**](https://huggingface.co/collections/IteraCompute/iteracoder-adaptive-release-family-08b-2b-4b-6b18fca94c0b2c3f98c28deb), ship verified **`SHA256SUMS`** manifests, and include full provenance (`dataset_stats.json`, `training-run.json`, `eval_comparison.json`, `quantization-run.json`).

| Artifact | Type & Base | Footprint / Volume | Measured Fidelity & Highlights |
| --- | --- | ---: | --- |
| [**`IteraCompute/IteraCoder-Adaptive-Agent-SFT-ORPO`**](https://huggingface.co/datasets/IteraCompute/IteraCoder-Adaptive-Agent-SFT-ORPO) | `Dataset` (`40e28715`) | `1,199` SFT · `505` ORPO | Balanced `582` fast + `617` deep rows; `-96.9%` think words on ORPO pairs |
| [**`IteraCompute/IteraCoder-4B-Adaptive`**](https://huggingface.co/IteraCompute/IteraCoder-4B-Adaptive) | `BF16` (`Qwen3.5-4B`) | **8.68 GiB** (`738` tensors) | **Flagship**: `41.7%` to `52.8%` (`+11.1 pp`), fast `<think>` `-32.6%`, `297` visual + `15` MTP intact |
| [**`IteraCompute/IteraCoder-4B-Adaptive-NVFP4`**](https://huggingface.co/IteraCompute/IteraCoder-4B-Adaptive-NVFP4) | `NVFP4` (`group_size=16`) | **3.91 GiB** *(-55.0%)* | **20.456 dB** mean SQNR · shared fused vLLM scales, 1 shard |
| [**`IteraCompute/IteraCoder-4B-Adaptive-MXFP4`**](https://huggingface.co/IteraCompute/IteraCoder-4B-Adaptive-MXFP4) | `MXFP4` (`group_size=32`) | **3.80 GiB** *(-56.2%)* | **18.974 dB** mean SQNR · `OCP MXFP4` E8M0 MSE, Blackwell / Marlin / ROCm |
| [**`IteraCompute/IteraCoder-0.8B-Adaptive`**](https://huggingface.co/IteraCompute/IteraCoder-0.8B-Adaptive) | `BF16` (`Qwen3.5-0.8B`) | **1.63 GiB** (`488` tensors) | **Edge**: `30.6%` to `33.3%` (`+2.8 pp`), Python/SWE `+16.7 pp`, fast `<think>` `-32.8%`, `153` visual + `15` MTP intact |
| [**`IteraCompute/IteraCoder-0.8B-Adaptive-NVFP4`**](https://huggingface.co/IteraCompute/IteraCoder-0.8B-Adaptive-NVFP4) | `NVFP4` (`group_size=16`) | **0.96 GiB** *(-40.9%)* | **20.476 dB** mean SQNR · Sub-1 GiB multimodal + MTP edge agent |
| [**`IteraCompute/IteraCoder-0.8B-Adaptive-MXFP4`**](https://huggingface.co/IteraCompute/IteraCoder-0.8B-Adaptive-MXFP4) | `MXFP4` (`group_size=32`) | **0.95 GiB** *(-41.8%)* | **18.917 dB** mean SQNR · Sub-1 GiB `OCP MXFP4` E8M0 MSE |
| [**`IteraCompute/IteraCoder-9B-Adaptive`**](https://huggingface.co/IteraCompute/IteraCoder-9B-Adaptive) | `BF16` (`Qwen3.5-9B`) | **17.98 GiB** (`775` tensors) | Experimental v1 `9B`: `100.0%` tool-use, `98.8%` ORPO pref acc, `333` visual + `15` MTP bit-exact (`9.91 GiB` L4 QLoRA) |
| [**`IteraCompute/IteraCoder-9B-Adaptive-NVFP4`**](https://huggingface.co/IteraCompute/IteraCoder-9B-Adaptive-NVFP4) | `NVFP4` (`group_size=16`) | **8.73 GiB** *(-51.5%)* | **20.470 dB** mean SQNR · `5.11 GiB` protected BF16 Vision, DeltaNet Gates & MTP |
| [**`IteraCompute/IteraCoder-9B-Adaptive-MXFP4`**](https://huggingface.co/IteraCompute/IteraCoder-9B-Adaptive-MXFP4) | `MXFP4` (`group_size=32`) | **8.53 GiB** *(-52.6%)* | **18.935 dB** mean SQNR · `OCP MXFP4` E8M0 MSE, Blackwell / Marlin / ROCm |
| [**`IteraCompute/IteraCoder-2B-Adaptive`**](https://huggingface.co/IteraCompute/IteraCoder-2B-Adaptive) | `BF16` (`Qwen3.5-2B`) | **4.24 GiB** (`632` tensors) | Experimental v2 `2B`: `91.7%` tool-use, `98.8%` ORPO pref acc, `297` visual + `15` MTP intact |
| [**`IteraCompute/IteraCoder-2B-Adaptive-NVFP4`**](https://huggingface.co/IteraCompute/IteraCoder-2B-Adaptive-NVFP4) | `NVFP4` (`group_size=16`) | **2.40 GiB** *(-43.4%)* | **20.490 dB** mean SQNR · `1.68 GiB` protected BF16 Vision & MTP |
| [**`IteraCompute/IteraCoder-2B-Adaptive-MXFP4`**](https://huggingface.co/IteraCompute/IteraCoder-2B-Adaptive-MXFP4) | `MXFP4` (`group_size=32`) | **2.36 GiB** *(-44.3%)* | **18.875 dB** mean SQNR · `OCP MXFP4` E8M0 MSE |

---

## Measured Before-vs-After Benchmark (`IteraCoder-36-Deterministic-Eval-v1`)

All parameter tiers were trained on single Google Colab GPUs (`Tesla T4` for `0.8B` & `4B` at `max_new_tokens=512`; `NVIDIA L4` for `2B v2` & `9B v1` QLoRA at `max_new_tokens=768`, with `ORPO preference accuracy: 96.2%–98.8%` and peak `9.91 GiB` VRAM on `9B` via chunked `lm_head` + decoupled ORPO) and evaluated deterministically across 36 held-out tasks strictly disjoint from training data (`eval_comparison.json`):

### Multi-Size Family Overview

| Model Tier | Overall Pass@1 (Base vs Tuned) | Tool-Use Acc | `</think>` Closure | Overall `<think>` Delta | `fast` `<think>` Delta | Latency Speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`IteraCoder-4B-Adaptive`** *(Flagship, 512-cap)* | 41.7% vs **52.8%** (**+11.1 pp**) | **100.0%** | 58.3% vs **69.4%** | **-15.6%** | **-32.6%** | **1.12×** |
| **`IteraCoder-0.8B-Adaptive`** *(Edge, 512-cap)* | 30.6% vs **33.3%** (**+2.8 pp**) | **91.7%** | 33.3% vs **61.1%** | **-26.4%** | **-32.8%** | **1.18×** |
| **`IteraCoder-9B-Adaptive`** *(Exp. v1, 768-cap)* | 55.6% vs 47.2% (-8.3 pp) | **100.0%** | 72.2% vs 55.6% | +7.0% | +8.7% | 1.00× |
| **`IteraCoder-2B-Adaptive`** *(Exp. v2, 768-cap)* | 44.4% vs 38.9% (-5.6 pp) | **91.7%** | 50.0% vs 50.0% | +0.1% | **-1.1%** | **1.01×** |

### Flagship `IteraCoder-4B-Adaptive` Category Breakdown

| Metric | `Qwen/Qwen3.5-4B` *(Base)* | **`IteraCompute/IteraCoder-4B-Adaptive`** | Measured Delta |
| --- | ---: | ---: | ---: |
| **Overall Pass@1 / Accuracy (36 tasks)** | 41.7% | **52.8%** | **+11.1 pp** |
| Structured Tool-Use Accuracy (12 tasks) | 100.0% | **100.0%** | **Maintained 100%** |
| Executable Python & SWE Bug-Fix Pass@1 (12 tasks) | 8.3% | **16.7%** | **+8.3 pp (2.0×)** |
| Systems & Algorithmic Math Accuracy (12 tasks) | 16.7% | **41.7%** | **+25.0 pp (2.5×)** |
| `fast`-Tier Task Accuracy (14 tasks) | 57.1% | **85.7%** | **+28.6 pp** |
| `<think>` Clean Closure Rate (within 512-tok cap) | 58.3% | **69.4%** | **+11.1 pp** |
| **Mean `<think>` Tokens (`fast` Direct Tier)** | 262.5 | **176.8** | **-32.6%** |
| Mean `<think>` Tokens (All 36 Tasks) | 347.5 | **293.3** | **-15.6%** |
| Mean Single-Request Latency (T4 FP16) | 27.27 s | **24.44 s** | **1.12× faster** |

---

## Repository Architecture

```text
scripts/
  common.py                         # Pinned SHAs, Qwen3.5 chat renderer, vendor scrubber, adaptive thinker
  build_dataset.py                  # Streaming SFT + ORPO dataset builder & Hugging Face publisher
  train_sft_orpo.py                 # Two-stage LoRA SFT + reference-free ORPO trainer (256-tok chunked CE)
  merge_lora_preserve_vlm_mtp.py    # Surgical shard-level safetensors merger preserving visual + MTP tensors
  eval_benchmark.py                 # 36-task deterministic Before-vs-After benchmark (tool_use, python_swe, algo_math)
  run_live_colab_wave.py            # End-to-end multi-size training, merge, eval, quantization & publish runner
templates/
  DATASET_CARD.md                   # Hugging Face Dataset Card template
  MODEL_CARD_BF16.md                # BF16 Model Card template with measured benchmark placeholders
  MODEL_CARD_NVFP4.md               # NVFP4 Model Card template
  MODEL_CARD_MXFP4.md               # OCP MXFP4 Model Card template
notebooks/
  01_colab_train_iteracoder_4b_adaptive_family.ipynb  # 1-click end-to-end Google Colab GPU pipeline (4B flagship)
  02_colab_train_iteracoder_9b_and_2b_v2.ipynb        # 1-click Colab GPU pipeline for IteraCoder-9B-Adaptive + 2B v2
tests/
  test_training_pipeline.py         # Offline unit & integration tests (chat template, ORPO math, surgical merge, eval)
```

---

## Reproducing Locally or on Google Colab

### Option A — 1-Click Google Colab GPU Run

- **4B Flagship (`01`)**: Open [`notebooks/01_colab_train_iteracoder_4b_adaptive_family.ipynb`](https://colab.research.google.com/github/IteraCompute/iteracoder-4b-adaptive/blob/main/notebooks/01_colab_train_iteracoder_4b_adaptive_family.ipynb) on a Colab GPU runtime (`T4`, `L4`, `A100`, or `H100`).
- **9B Flagship + 2B v2 (`02`)**: Open [`notebooks/02_colab_train_iteracoder_9b_and_2b_v2.ipynb`](https://colab.research.google.com/github/IteraCompute/iteracoder-4b-adaptive/blob/main/notebooks/02_colab_train_iteracoder_9b_and_2b_v2.ipynb) (auto NF4 QLoRA on `T4`/`L4`, native BF16 on `A100`/`H100`, plus anti-overfit `2B v2` tuning `r=16, sft_lr=1.0e-4, orpo_lr=3.0e-5, beta=0.15`).
- In an existing connected Colab runtime, you can also run `python /content/iteracoder-4b-adaptive/scripts/run_live_colab_wave.py --wave train-9b-and-2b-v2` directly.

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

**`IteraCoder-Adaptive`（`0.8B / 2B / 4B / 9B`）** 是 [IteraCompute](https://iteracompute.com/) 开源的端到端大模型后训练与 4-bit 微缩量化家族项目，基于 [`Qwen/Qwen3.5`](https://huggingface.co/Qwen)（`0.8B / 2B / 4B / 9B`）训练并发布完整 **`13` 个公开 Hugging Face 仓库**：

1. **自适应 `<think>` 门控（两阶段 `LoRA SFT + ORPO`）**：单卡即可完成训练（ORPO 偏好准确率 `96.2%–98.8%`；9B 采用轻量化 k-bit 准备 + 分片 `lm_head` 交叉熵 + 逐序列解耦 ORPO，单卡 L4 峰值显存仅 **`9.91 GiB`**）。在 36 题确定性评测上，旗舰 **`IteraCoder-4B-Adaptive`** 总准确率由 `41.7%` 提升至 **`52.8%`（`+11.1 pp`）**，`fast` 层准确率由 `57.1%` 升至 **`85.7%`** 且 `<think>` Token 减少 **`32.6%`**，工具调用保持 **`100.0%`**；端侧 **`IteraCoder-0.8B-Adaptive`** 总准确率由 `30.6%` 升至 **`33.3%`（`+2.8 pp`）**、Python/SWE 提升 **`+16.7 pp`**、`fast` 思考 Token 减少 **`32.8%`** 并提速 **`1.18×`**；实验版 `9B`（v1，`100.0%` 工具调用）与 `2B`（v2，`91.7%` 工具调用）同步公开完整对比数据与三格式权重。
2. **分片级无损合并（100% 保留多模态视觉与 `mtp.*` 投机解码层）**：绕开常规 `transformers` 导出丢失未实例化 `mtp.*` 投机解码权重的缺陷，直接对原始 `safetensors` 分片执行 FP32 矩阵增量合并，逐比特保留全部 `model.visual.*` 视觉张量（`9B` 为 `333` 个，`4B/2B` 为 `297` 个，`0.8B` 为 `153` 个）与全部 `15` 个 `mtp.*` 投机解码张量。
3. **全套可复现开源资产**：已全部公开收录于 [IteraCoder Adaptive Release Family](https://huggingface.co/collections/IteraCompute/iteracoder-adaptive-release-family-08b-2b-4b-6b18fca94c0b2c3f98c28deb)，包含 [双阶段数据集](https://huggingface.co/datasets/IteraCompute/IteraCoder-Adaptive-Agent-SFT-ORPO)（`1,199` SFT + `505` ORPO）、四档尺寸的 `BF16`、`NVFP4` 与 `OCP MXFP4` 权重（`9B` 量化后 `8.53–8.73 GiB`，端侧 `0.8B` 仅 `0.95–0.96 GiB`）、36 题确定性评测套件以及单卡 Colab GPU 一键训练量化 Notebook。

---

## License

Apache License 2.0. Copyright 2026 IteraCompute.

---

<div align="center">

Maintained by **[IteraCompute](https://iteracompute.com/)** · [Hugging Face Organization](https://huggingface.co/IteraCompute) · [IteraCoder HF Collection](https://huggingface.co/collections/IteraCompute/iteracoder-adaptive-release-family-08b-2b-4b-6b18fca94c0b2c3f98c28deb) · [Quantization Toolkit](https://github.com/IteraCompute/qwen4-35b-a3b-quant)

</div>
