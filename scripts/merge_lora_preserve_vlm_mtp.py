"""Surgical shard-level safetensors LoRA merger for Qwen3.5 hybrid VLM + MTP checkpoints.

Standard `peft_model.merge_and_unload().save_pretrained()` in `transformers` drops
uninstantiated `mtp.*` (Multi-Token Prediction speculative decoding) tensors from
`Qwen/Qwen3.5-4B`. This script merges LoRA deltas directly over the raw base safetensors
shards in FP32 -> native BF16 while copying every `model.visual.*` (297 tensors) and
`mtp.*` (15 tensors) tensor bit-for-bit.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from common import (
    BASE_MODEL_ID,
    BASE_MODEL_REVISION,
    DATASET_REPO_ID,
    GITHUB_REPO_URL,
    MERGED_MODEL_REPO_ID,
    MXFP4_MODEL_REPO_ID,
    NVFP4_MODEL_REPO_ID,
    render_template,
    write_sha256sums,
)

SKIP_BASE_COPY_NAMES = {
    ".gitattributes",
    "README.md",
    "SHA256SUMS",
    "model.safetensors",
    "model.safetensors.index.json",
}

LORA_KEY_RE = re.compile(r"^(?:base_model\.model\.)+(.+)\.(lora_[AB])(?:\.default)?\.weight$")


def parse_lora_adapter(adapter_dir: Path) -> tuple[dict[str, tuple[torch.Tensor, torch.Tensor]], float, dict[str, Any]]:
    cfg_path = adapter_dir / "adapter_config.json"
    weights_path = adapter_dir / "adapter_model.safetensors"
    if not cfg_path.is_file() or not weights_path.is_file():
        raise FileNotFoundError(f"Expected adapter_config.json and adapter_model.safetensors in {adapter_dir}")

    adapter_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    r = int(adapter_cfg["r"])
    alpha = float(adapter_cfg["lora_alpha"])
    scaling = alpha / float(r)

    a_map: dict[str, torch.Tensor] = {}
    b_map: dict[str, torch.Tensor] = {}
    with safe_open(str(weights_path), framework="pt", device="cpu") as f:
        for key in f.keys():
            m = LORA_KEY_RE.match(key)
            if not m:
                raise ValueError(f"Unrecognized PEFT LoRA tensor key format: {key!r}")
            module_path, ab_kind = m.group(1), m.group(2)
            base_weight_key = f"{module_path}.weight"
            if ".visual." in base_weight_key or base_weight_key.startswith("mtp."):
                raise ValueError(f"Refusing to merge LoRA key targeting protected visual/MTP tensor: {base_weight_key}")
            if ab_kind == "lora_A":
                a_map[base_weight_key] = f.get_tensor(key)
            else:
                b_map[base_weight_key] = f.get_tensor(key)

    if set(a_map.keys()) != set(b_map.keys()) or not a_map:
        raise ValueError("Mismatched or empty lora_A / lora_B tensor sets in adapter_model.safetensors")

    pairs = {k: (a_map[k], b_map[k]) for k in sorted(a_map.keys())}
    return pairs, scaling, adapter_cfg


def _tensor_raw_sha256(t: torch.Tensor) -> str:
    import ctypes

    u8 = t.detach().cpu().contiguous().view(torch.uint8)
    raw_bytes = ctypes.string_at(u8.data_ptr(), u8.numel()) if u8.numel() > 0 else b""
    return hashlib.sha256(raw_bytes).hexdigest()


def merge_checkpoint_shards(
    *,
    base_model_dir: Path,
    adapter_dir: Path,
    output_dir: Path,
    device: str = "auto",
    base_model_id: str = BASE_MODEL_ID,
    base_model_revision: str = BASE_MODEL_REVISION,
) -> dict[str, Any]:
    """Merge PEFT LoRA weights onto base safetensors shards, preserving VLM & MTP bit-for-bit."""
    if device == "auto":
        merge_device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    else:
        merge_device = torch.device(device)

    lora_pairs, scaling, adapter_cfg = parse_lora_adapter(adapter_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    index_path = base_model_dir / "model.safetensors.index.json"
    single_path = base_model_dir / "model.safetensors"

    if index_path.is_file():
        base_index = json.loads(index_path.read_text(encoding="utf-8"))
        base_weight_map: dict[str, str] = base_index["weight_map"]
        ordered_base_shards = sorted(set(base_weight_map.values()))
    elif single_path.is_file():
        with safe_open(str(single_path), framework="pt", device="cpu") as f:
            base_weight_map = {k: "model.safetensors" for k in f.keys()}
        base_index = {"metadata": {}, "weight_map": base_weight_map}
        ordered_base_shards = ["model.safetensors"]
    else:
        raise FileNotFoundError(f"No model.safetensors.index.json or model.safetensors found in {base_model_dir}")

    missing_targets = sorted(set(lora_pairs.keys()) - set(base_weight_map.keys()))
    if missing_targets:
        raise KeyError(
            f"{len(missing_targets)} LoRA target weights not found in base checkpoint (first 5): {missing_targets[:5]}"
        )

    num_shards = len(ordered_base_shards)
    shard_rename_map: dict[str, str] = {}
    for idx, orig_shard in enumerate(ordered_base_shards, start=1):
        if num_shards == 1:
            shard_rename_map[orig_shard] = "model.safetensors"
        else:
            shard_rename_map[orig_shard] = f"model-{idx:05d}-of-{num_shards:05d}.safetensors"

    new_weight_map: dict[str, str] = {}
    total_bytes = 0
    merged_count = 0
    visual_count = 0
    mtp_count = 0
    unchanged_lm_count = 0
    rel_delta_norms: list[float] = []

    for orig_shard in ordered_base_shards:
        src_shard_path = base_model_dir / orig_shard
        dst_shard_name = shard_rename_map[orig_shard]
        dst_shard_path = output_dir / dst_shard_name
        out_tensors: dict[str, torch.Tensor] = {}

        with safe_open(str(src_shard_path), framework="pt", device="cpu") as reader:
            shard_meta = reader.metadata() or {}
            for key in reader.keys():
                base_tensor = reader.get_tensor(key)
                if key in lora_pairs:
                    lora_a, lora_b = lora_pairs[key]
                    w_f32 = base_tensor.to(device=merge_device, dtype=torch.float32)
                    a_f32 = lora_a.to(device=merge_device, dtype=torch.float32)
                    b_f32 = lora_b.to(device=merge_device, dtype=torch.float32)
                    delta = (b_f32 @ a_f32) * scaling
                    base_norm = float(torch.linalg.norm(w_f32).item())
                    delta_norm = float(torch.linalg.norm(delta).item())
                    if base_norm > 0:
                        rel_delta_norms.append(delta_norm / base_norm)
                    merged_tensor = (w_f32 + delta).to(dtype=base_tensor.dtype).cpu().contiguous()
                    out_tensors[key] = merged_tensor
                    merged_count += 1
                else:
                    # Bit-exact preservation of visual, MTP, embeddings, norms, and recurrent state gates
                    if key.startswith("model.visual."):
                        visual_count += 1
                        src_hash = _tensor_raw_sha256(base_tensor)
                        copied = base_tensor.clone()
                        if _tensor_raw_sha256(copied) != src_hash:
                            raise AssertionError(f"Bit-exact copy verification failed on {key}")
                        out_tensors[key] = copied
                    elif key.startswith("mtp."):
                        mtp_count += 1
                        src_hash = _tensor_raw_sha256(base_tensor)
                        copied = base_tensor.clone()
                        if _tensor_raw_sha256(copied) != src_hash:
                            raise AssertionError(f"Bit-exact copy verification failed on {key}")
                        out_tensors[key] = copied
                    else:
                        unchanged_lm_count += 1
                        out_tensors[key] = base_tensor

                t_saved = out_tensors[key]
                total_bytes += t_saved.numel() * t_saved.element_size()
                new_weight_map[key] = dst_shard_name

        out_meta = {**shard_meta, "format": "pt"}
        save_file(out_tensors, str(dst_shard_path), metadata=out_meta)
        del out_tensors

    if num_shards > 1:
        out_index = {
            "metadata": {**(base_index.get("metadata") or {}), "total_size": total_bytes},
            "weight_map": dict(sorted(new_weight_map.items())),
        }
        (output_dir / "model.safetensors.index.json").write_text(
            json.dumps(out_index, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    # Copy companion config, tokenizer, chat template, vision/video preprocessor, and license files
    copied_companions: list[str] = []
    for item in sorted(base_model_dir.iterdir()):
        if not item.is_file():
            continue
        if item.name.startswith(".") or item.name in SKIP_BASE_COPY_NAMES:
            continue
        if ".safetensors" in item.name:
            continue
        shutil.copy2(item, output_dir / item.name)
        copied_companions.append(item.name)

    if merged_count != len(lora_pairs):
        raise RuntimeError(f"Expected to merge {len(lora_pairs)} LoRA layers, merged {merged_count}")
    if len(new_weight_map) != len(base_weight_map):
        raise RuntimeError(
            f"Tensor count mismatch: merged={len(new_weight_map)} vs base={len(base_weight_map)}"
        )

    mean_rel_delta = sum(rel_delta_norms) / max(1, len(rel_delta_norms))
    max_rel_delta = max(rel_delta_norms) if rel_delta_norms else 0.0

    summary = {
        "merged_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "base_model_id": base_model_id,
        "base_model_revision": base_model_revision,
        "total_tensors": len(new_weight_map),
        "merged_language_linear_tensors": merged_count,
        "preserved_visual_tensors_bit_exact": visual_count,
        "preserved_mtp_tensors_bit_exact": mtp_count,
        "preserved_other_language_tensors_bit_exact": unchanged_lm_count,
        "total_safetensors_bytes": total_bytes,
        "total_safetensors_gib": round(total_bytes / (1024**3), 3),
        "lora_r": int(adapter_cfg["r"]),
        "lora_alpha": float(adapter_cfg["lora_alpha"]),
        "lora_scaling": scaling,
        "mean_relative_weight_delta_l2": round(mean_rel_delta, 6),
        "max_relative_weight_delta_l2": round(max_rel_delta, 6),
        "shards": sorted(set(new_weight_map.values())),
        "companion_files": copied_companions,
    }
    (output_dir / "merge_manifest.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return summary


def finalize_bf16_release_metadata(
    *,
    merged_dir: Path,
    training_metrics_path: Path,
    eval_comparison_path: Path,
    card_template_path: Path,
    model_repo_id: str = MERGED_MODEL_REPO_ID,
    nvfp4_repo_id: str = NVFP4_MODEL_REPO_ID,
    mxfp4_repo_id: str = MXFP4_MODEL_REPO_ID,
    base_model_id: str | None = None,
    base_model_revision: str | None = None,
) -> dict[str, Any]:
    """Bundle training-run.json, eval_comparison.json, rendered Model Card README.md, and SHA256SUMS."""
    merge_summary = json.loads((merged_dir / "merge_manifest.json").read_text(encoding="utf-8"))
    train_metrics = json.loads(training_metrics_path.read_text(encoding="utf-8"))
    eval_comp = json.loads(eval_comparison_path.read_text(encoding="utf-8"))

    eff_base_id = base_model_id or merge_summary.get("base_model_id") or BASE_MODEL_ID
    eff_base_rev = base_model_revision or merge_summary.get("base_model_revision") or BASE_MODEL_REVISION
    model_short_name = model_repo_id.split("/")[-1]
    nvfp4_badge_name = nvfp4_repo_id.split("/")[-1].replace("-", "--")
    mxfp4_badge_name = mxfp4_repo_id.split("/")[-1].replace("-", "--")

    training_run = {
        "model_id": model_repo_id,
        "base_model_id": eff_base_id,
        "base_model_revision": eff_base_rev,
        "dataset_repo_id": DATASET_REPO_ID,
        "merge_summary": merge_summary,
        "training_metrics": train_metrics,
        "evaluation_summary": eval_comp["comparison_summary"],
    }
    (merged_dir / "training-run.json").write_text(
        json.dumps(training_run, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    shutil.copy2(eval_comparison_path, merged_dir / "eval_comparison.json")

    base_ev = eval_comp["base_model"]
    after_ev = eval_comp["finetuned_model"]
    comp = eval_comp["comparison_summary"]

    def fmt_delta(val: float, suffix: str = "") -> str:
        sign = "+" if val >= 0 else ""
        return f"{sign}{val:.1f}{suffix}"

    card_vars = {
        "MODEL_NAME": model_short_name,
        "NVFP4_BADGE_NAME": nvfp4_badge_name,
        "MXFP4_BADGE_NAME": mxfp4_badge_name,
        "MERGED_MODEL_REPO_ID": model_repo_id,
        "NVFP4_MODEL_REPO_ID": nvfp4_repo_id,
        "MXFP4_MODEL_REPO_ID": mxfp4_repo_id,
        "DATASET_REPO_ID": DATASET_REPO_ID,
        "BASE_MODEL_ID": eff_base_id,
        "BASE_MODEL_REVISION": eff_base_rev,
        "GITHUB_REPO_URL": GITHUB_REPO_URL,
        "TOTAL_GIB": f"{merge_summary['total_safetensors_gib']:.2f}",
        "TOTAL_TENSORS": str(merge_summary["total_tensors"]),
        "MERGED_LINEAR_TENSORS": str(merge_summary["merged_language_linear_tensors"]),
        "VISUAL_TENSORS": str(merge_summary["preserved_visual_tensors_bit_exact"]),
        "MTP_TENSORS": str(merge_summary["preserved_mtp_tensors_bit_exact"]),
        "LORA_R": str(merge_summary["lora_r"]),
        "LORA_ALPHA": str(int(merge_summary["lora_alpha"])),
        "MEAN_REL_DELTA": f"{merge_summary['mean_relative_weight_delta_l2']:.5f}",
        "GPU_NAME": str(train_metrics["hardware"]["gpu_name"]),
        "PEAK_VRAM_GIB": str(train_metrics["hardware"]["peak_vram_gib"]),
        "SFT_EXAMPLES": str(train_metrics["stage1_sft"]["num_examples"]),
        "SFT_STEPS": str(train_metrics["stage1_sft"]["optimizer_steps"]),
        "SFT_LOSS_START": str(train_metrics["stage1_sft"]["initial_loss"]),
        "SFT_LOSS_END": str(train_metrics["stage1_sft"]["final_loss"]),
        "ORPO_PAIRS": str(train_metrics["stage2_orpo"]["num_pairs"]),
        "ORPO_STEPS": str(train_metrics["stage2_orpo"]["optimizer_steps"]),
        "ORPO_PREF_ACC": str(train_metrics["stage2_orpo"]["final_preference_accuracy_pct"]),
        "ORPO_MARGIN": str(train_metrics["stage2_orpo"]["final_log_odds_margin"]),
        "BASE_OVERALL_ACC": f"{base_ev['overall_accuracy_pct']:.1f}",
        "AFTER_OVERALL_ACC": f"{after_ev['overall_accuracy_pct']:.1f}",
        "DELTA_OVERALL_ACC": fmt_delta(comp["overall_accuracy_delta_pp"], " pp"),
        "BASE_TOOL_ACC": f"{base_ev['category_accuracy_pct']['tool_use']:.1f}",
        "AFTER_TOOL_ACC": f"{after_ev['category_accuracy_pct']['tool_use']:.1f}",
        "DELTA_TOOL_ACC": fmt_delta(comp["tool_use_accuracy_delta_pp"], " pp"),
        "BASE_CODE_ACC": f"{base_ev['category_accuracy_pct']['python_swe']:.1f}",
        "AFTER_CODE_ACC": f"{after_ev['category_accuracy_pct']['python_swe']:.1f}",
        "DELTA_CODE_ACC": fmt_delta(comp["python_swe_accuracy_delta_pp"], " pp"),
        "BASE_MATH_ACC": f"{base_ev['category_accuracy_pct']['algo_reasoning']:.1f}",
        "AFTER_MATH_ACC": f"{after_ev['category_accuracy_pct']['algo_reasoning']:.1f}",
        "DELTA_MATH_ACC": fmt_delta(comp["algo_reasoning_accuracy_delta_pp"], " pp"),
        "BASE_MEAN_THINK_TOK": f"{base_ev['mean_think_tokens']:.1f}",
        "AFTER_MEAN_THINK_TOK": f"{after_ev['mean_think_tokens']:.1f}",
        "THINK_TOK_REDUCTION_PCT": f"{comp['think_token_reduction_pct']:.1f}",
        "BASE_FAST_THINK_TOK": f"{base_ev['tier_mean_think_tokens']['fast']:.1f}",
        "AFTER_FAST_THINK_TOK": f"{after_ev['tier_mean_think_tokens']['fast']:.1f}",
        "FAST_THINK_REDUCTION_PCT": f"{comp['fast_tier_think_token_reduction_pct']:.1f}",
        "BASE_DEEP_THINK_TOK": f"{base_ev['tier_mean_think_tokens']['deep']:.1f}",
        "AFTER_DEEP_THINK_TOK": f"{after_ev['tier_mean_think_tokens']['deep']:.1f}",
        "BASE_LATENCY_SEC": f"{base_ev['mean_latency_sec']:.2f}",
        "AFTER_LATENCY_SEC": f"{after_ev['mean_latency_sec']:.2f}",
        "LATENCY_SPEEDUP_X": f"{comp['mean_latency_speedup_x']:.2f}",
    }
    rendered_card = render_template(card_template_path.read_text(encoding="utf-8"), card_vars)
    (merged_dir / "README.md").write_text(rendered_card, encoding="utf-8")
    write_sha256sums(merged_dir)
    return training_run


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge LoRA adapter preserving VLM & MTP weights bit-for-bit.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_merge = sub.add_parser("merge", help="Merge LoRA adapter onto base safetensors shards.")
    p_merge.add_argument("--base-model-dir", type=Path, required=True)
    p_merge.add_argument("--adapter-dir", type=Path, required=True)
    p_merge.add_argument("--output-dir", type=Path, required=True)
    p_merge.add_argument("--device", type=str, default="auto")
    p_merge.add_argument("--base-model-id", type=str, default=BASE_MODEL_ID)
    p_merge.add_argument("--base-model-revision", type=str, default=BASE_MODEL_REVISION)

    p_fin = sub.add_parser("finalize", help="Render BF16 Model Card, bundle metrics/eval JSONs, and write SHA256SUMS.")
    p_fin.add_argument("--merged-dir", type=Path, required=True)
    p_fin.add_argument("--training-metrics", type=Path, required=True)
    p_fin.add_argument("--eval-comparison", type=Path, required=True)
    p_fin.add_argument("--model-repo-id", type=str, default=MERGED_MODEL_REPO_ID)
    p_fin.add_argument("--nvfp4-repo-id", type=str, default=NVFP4_MODEL_REPO_ID)
    p_fin.add_argument("--mxfp4-repo-id", type=str, default=MXFP4_MODEL_REPO_ID)
    p_fin.add_argument("--base-model-id", type=str, default=None)
    p_fin.add_argument("--base-model-revision", type=str, default=None)
    p_fin.add_argument(
        "--card-template",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "templates" / "MODEL_CARD_BF16.md",
    )

    args = parser.parse_args()
    if args.cmd == "merge":
        summary = merge_checkpoint_shards(
            base_model_dir=args.base_model_dir,
            adapter_dir=args.adapter_dir,
            output_dir=args.output_dir,
            device=args.device,
            base_model_id=args.base_model_id,
            base_model_revision=args.base_model_revision,
        )
        print(
            f"[merge] Merged {summary['merged_language_linear_tensors']} linear layers | "
            f"Preserved {summary['preserved_visual_tensors_bit_exact']} visual + "
            f"{summary['preserved_mtp_tensors_bit_exact']} MTP tensors bit-for-bit "
            f"({summary['total_safetensors_gib']} GiB)"
        )
    elif args.cmd == "finalize":
        finalize_bf16_release_metadata(
            merged_dir=args.merged_dir,
            training_metrics_path=args.training_metrics,
            eval_comparison_path=args.eval_comparison,
            card_template_path=args.card_template,
            model_repo_id=args.model_repo_id,
            nvfp4_repo_id=args.nvfp4_repo_id,
            mxfp4_repo_id=args.mxfp4_repo_id,
            base_model_id=args.base_model_id,
            base_model_revision=args.base_model_revision,
        )
        print(f"[finalize] Wrote training-run.json, eval_comparison.json, README.md, and SHA256SUMS in {args.merged_dir}")


if __name__ == "__main__":
    main()
