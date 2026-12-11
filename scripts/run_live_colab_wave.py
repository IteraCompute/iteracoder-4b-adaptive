"""Multi-wave live-Colab runner designed to execute inside an ALREADY-CONNECTED Colab runtime
without disconnecting, reloading the browser page, or triggering GPU re-allocation / reCAPTCHA.

Waves supported:
  - `quant`      : Blue-ocean NVFP4 + MXFP4 quantization of `PaddlePaddle/PaddleOCR-VL-1.8`
                   and `openeurollm/prelude-base` (4 new zero-competition public HF repos, ~8 min)
  - `train-0.8b` : Full SFT + ORPO fine-tune of `Qwen/Qwen3.5-0.8B` -> `IteraCoder-0.8B-Adaptive`
                   + `-NVFP4` + `-MXFP4` (3 new public HF repos, ~12-15 min)
  - `train-2b`   : Full SFT + ORPO fine-tune of `Qwen/Qwen3.5-2B` -> `IteraCoder-2B-Adaptive`
                   + `-NVFP4` + `-MXFP4` (3 new public HF repos, ~22-28 min)
  - `all`        : Runs `quant` -> `train-0.8b` -> `train-2b` sequentially (+10 public HF repos)
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

QUANT_COLLECTION_SLUG = "IteraCompute/nvfp4-and-mxfp4-open-weight-quantizations-6b17b7402d966c3919ccd775"
ITERACODER_COLLECTION_SLUG = "IteraCompute/iteracoder-adaptive-release-family-08b-2b-4b-6b18fca94c0b2c3f98c28deb"
DATASET_REPO = "IteraCompute/IteraCoder-Adaptive-Agent-SFT-ORPO"

BLUE_OCEAN_QUANT_TARGETS: list[dict[str, str]] = [
    {
        "source_id": "PaddlePaddle/PaddleOCR-VL-1.8",
        "revision": "104b2c073daf3dd0fa96d2f1eca46c5002f0e6f5",
        "nvfp4_repo": "IteraCompute/PaddleOCR-VL-1.8-NVFP4",
        "mxfp4_repo": "IteraCompute/PaddleOCR-VL-1.8-MXFP4",
        "nvfp4_tmpl": "templates/MODEL_CARD_PADDLEOCR_VL_1_8_NVFP4.md",
        "mxfp4_tmpl": "templates/MODEL_CARD_PADDLEOCR_VL_1_8_MXFP4.md",
    },
    {
        "source_id": "openeurollm/prelude-base",
        "revision": "cca9d8d3011da93ac28043d3afe35379b96f4858",
        "nvfp4_repo": "IteraCompute/prelude-base-NVFP4",
        "mxfp4_repo": "IteraCompute/prelude-base-MXFP4",
        "nvfp4_tmpl": "templates/MODEL_CARD_PRELUDE_BASE_NVFP4.md",
        "mxfp4_tmpl": "templates/MODEL_CARD_PRELUDE_BASE_MXFP4.md",
    },
]

WAVE3_QUANT_TARGETS: list[dict[str, str]] = [
    {
        "source_id": "Nanbeige/Nanbeige4.3-3B",
        "revision": "e46ac262e4e8baad8ac4c34ea96e49ab4d3a81de",
        "nvfp4_repo": "IteraCompute/Nanbeige4.3-3B-NVFP4",
        "mxfp4_repo": "IteraCompute/Nanbeige4.3-3B-MXFP4",
        "nvfp4_tmpl": "templates/MODEL_CARD_NANBEIGE4_3_3B_NVFP4.md",
        "mxfp4_tmpl": "templates/MODEL_CARD_NANBEIGE4_3_3B_MXFP4.md",
    },
    {
        "source_id": "black-forest-labs/flung-8b",
        "revision": "38e2406e4850e04e78f2032a7ad4c07e57ce81fe",
        "nvfp4_repo": "IteraCompute/flung-8b-NVFP4",
        "mxfp4_repo": "IteraCompute/flung-8b-MXFP4",
        "nvfp4_tmpl": "templates/MODEL_CARD_FLUNG_8B_NVFP4.md",
        "mxfp4_tmpl": "templates/MODEL_CARD_FLUNG_8B_MXFP4.md",
    },
    {
        "source_id": "allenai/Molmo3-8B",
        "revision": "b00d957bc9516a4483c7ee83d63718c25a53c108",
        "nvfp4_repo": "IteraCompute/Molmo3-8B-NVFP4",
        "mxfp4_repo": "IteraCompute/Molmo3-8B-MXFP4",
        "nvfp4_tmpl": "templates/MODEL_CARD_MOLMO3_8B_NVFP4.md",
        "mxfp4_tmpl": "templates/MODEL_CARD_MOLMO3_8B_MXFP4.md",
    },
]

TRAIN_PROFILES: dict[str, dict[str, Any]] = {
    "train-0.8b": {
        "base_model_id": "Qwen/Qwen3.5-0.8B",
        "base_model_revision": "2fc06364715b967f1860aea9cf38778875588b17",
        "bf16_repo": "IteraCompute/IteraCoder-0.8B-Adaptive",
        "nvfp4_repo": "IteraCompute/IteraCoder-0.8B-Adaptive-NVFP4",
        "mxfp4_repo": "IteraCompute/IteraCoder-0.8B-Adaptive-MXFP4",
        "max_train_minutes": "15",
        "lora_r": "32",
        "lora_alpha": "64",
        "load_in_4bit": "never",
        "min_vram_gb": "8",
    },
    "train-2b": {
        "base_model_id": "Qwen/Qwen3.5-2B",
        "base_model_revision": "15852e8c16360a2fea060d615a32b45270f8a8fc",
        "bf16_repo": "IteraCompute/IteraCoder-2B-Adaptive",
        "nvfp4_repo": "IteraCompute/IteraCoder-2B-Adaptive-NVFP4",
        "mxfp4_repo": "IteraCompute/IteraCoder-2B-Adaptive-MXFP4",
        "max_train_minutes": "24",
        "lora_r": "32",
        "lora_alpha": "64",
        "load_in_4bit": "never",
        "min_vram_gb": "8",
    },
    "train-2b-v2": {
        "base_model_id": "Qwen/Qwen3.5-2B",
        "base_model_revision": "15852e8c16360a2fea060d615a32b45270f8a8fc",
        "bf16_repo": "IteraCompute/IteraCoder-2B-Adaptive",
        "nvfp4_repo": "IteraCompute/IteraCoder-2B-Adaptive-NVFP4",
        "mxfp4_repo": "IteraCompute/IteraCoder-2B-Adaptive-MXFP4",
        "max_train_minutes": "28",
        "lora_r": "16",
        "lora_alpha": "32",
        "sft_lr": "1.0e-4",
        "orpo_lr": "3.0e-5",
        "orpo_beta": "0.15",
        "load_in_4bit": "never",
        "min_vram_gb": "8",
    },
    "train-9b": {
        "base_model_id": "Qwen/Qwen3.5-9B",
        "base_model_revision": "c202236235762e1c871ad0ccb60c8ee5ba337b9a",
        "bf16_repo": "IteraCompute/IteraCoder-9B-Adaptive",
        "nvfp4_repo": "IteraCompute/IteraCoder-9B-Adaptive-NVFP4",
        "mxfp4_repo": "IteraCompute/IteraCoder-9B-Adaptive-MXFP4",
        "max_train_minutes": "45",
        "lora_r": "32",
        "lora_alpha": "64",
        "sft_lr": "1.2e-4",
        "orpo_lr": "4.0e-5",
        "orpo_beta": "0.20",
        "load_in_4bit": "auto",
        "min_vram_gb": "12",
    },
}


def ensure_hf_token() -> str:
    token = os.environ.get("HF_TOKEN")
    if not token:
        try:
            from google.colab import userdata

            token = userdata.get("HF_TOKEN")
        except Exception:
            token = None
    if not token:
        raise RuntimeError("HF_TOKEN is not set in environment or Google Colab Secrets.")
    os.environ["HF_TOKEN"] = token.strip()
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    return os.environ["HF_TOKEN"]


def run_blue_ocean_quant_wave(
    quant_repo_dir: Path,
    work_root: Path,
    token: str,
    targets: list[dict[str, str]] | None = None,
) -> list[dict[str, str]]:
    from huggingface_hub import HfApi, add_collection_item, snapshot_download

    api = HfApi(token=token)
    published: list[dict[str, str]] = []
    target_list = targets if targets is not None else BLUE_OCEAN_QUANT_TARGETS

    for item in target_list:
        src_id = item["source_id"]
        rev = item["revision"]
        slug = src_id.replace("/", "_")
        src_dir = work_root / f"src_{slug}"
        if src_dir.exists():
            shutil.rmtree(src_dir)

        print(f"\n=== [QUANT WAVE] Downloading {src_id} @ {rev[:12]} ===")
        snapshot_download(repo_id=src_id, revision=rev, local_dir=str(src_dir), token=token)

        for fmt, target_repo, tmpl_rel in [
            ("nvfp4", item["nvfp4_repo"], item["nvfp4_tmpl"]),
            ("mxfp4", item["mxfp4_repo"], item["mxfp4_tmpl"]),
        ]:
            out_dir = work_root / f"out_{slug}_{fmt}"
            if out_dir.exists():
                shutil.rmtree(out_dir)

            subprocess.run(
                [
                    sys.executable,
                    str(quant_repo_dir / "scripts" / "quantize_universal_ct.py"),
                    "--model-id", src_id,
                    "--revision", rev,
                    "--format", fmt,
                    "--source-dir", str(src_dir),
                    "--output-dir", str(out_dir),
                    "--model-card-template", str(quant_repo_dir / tmpl_rel),
                ],
                check=True,
            )

            readme_txt = (out_dir / "README.md").read_text(encoding="utf-8")
            if "{{" in readme_txt:
                raise RuntimeError(f"Unresolved placeholder in {target_repo} README.md")

            subprocess.run(
                [
                    sys.executable,
                    str(quant_repo_dir / "scripts" / "validate_artifact.py"),
                    str(out_dir),
                    "--profile", "generic",
                ],
                check=True,
            )

            api.create_repo(repo_id=target_repo, repo_type="model", private=False, exist_ok=True)
            api.upload_folder(
                repo_id=target_repo,
                repo_type="model",
                folder_path=str(out_dir),
                ignore_patterns=[".cache/*", ".*"],
                commit_message=f"Release {target_repo} ({fmt.upper()} compressed-tensors, validated SHA256SUMS)",
            )
            add_collection_item(
                collection_slug=QUANT_COLLECTION_SLUG,
                item_id=target_repo,
                item_type="model",
                exists_ok=True,
                token=token,
            )
            sha = api.model_info(target_repo).sha
            published.append({"repo_id": target_repo, "sha": sha})
            print(f"=== [QUANT WAVE] Published {target_repo} @ {sha[:12]} ===")
            shutil.rmtree(out_dir, ignore_errors=True)

        shutil.rmtree(src_dir, ignore_errors=True)

    return published


def run_iteracoder_train_wave(
    profile_key: str,
    train_repo_dir: Path,
    quant_repo_dir: Path,
    work_root: Path,
    token: str,
    *,
    resume: bool = False,
) -> list[dict[str, str]]:
    from huggingface_hub import HfApi, add_collection_item, snapshot_download

    cfg = TRAIN_PROFILES[profile_key]
    api = HfApi(token=token)
    published: list[dict[str, str]] = []

    dataset_dir = work_root / "dataset"
    if not (dataset_dir / "data" / "sft-00000-of-00001.parquet").is_file():
        ds_info = api.dataset_info(DATASET_REPO)
        snapshot_download(
            repo_id=DATASET_REPO,
            repo_type="dataset",
            revision=ds_info.sha,
            local_dir=str(dataset_dir),
            token=token,
        )

    run_dir = work_root / profile_key.replace("-", "_")
    if run_dir.exists() and not resume:
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    base_dir = run_dir / "base_model"
    train_out = run_dir / "train_out"
    merged_dir = run_dir / "merged_bf16"
    eval_base_json = run_dir / "eval_base.json"
    eval_after_json = run_dir / "eval_after.json"
    eval_cmp_json = run_dir / "eval_comparison.json"

    has_merged = (merged_dir / "merge_manifest.json").is_file()
    has_base = (base_dir / "config.json").is_file() and any(base_dir.glob("*.safetensors"))
    if resume and (has_base or has_merged):
        print(f"\n=== [{profile_key}] [resume] Reusing existing local checkpoint files in {run_dir} ===")
    else:
        print(f"\n=== [{profile_key}] Downloading {cfg['base_model_id']} @ {cfg['base_model_revision'][:12]} ===")
        snapshot_download(
            repo_id=cfg["base_model_id"],
            revision=cfg["base_model_revision"],
            local_dir=str(base_dir),
            token=token,
        )

    eval_4bit_flag = str(cfg.get("load_in_4bit", "auto"))

    if resume and eval_base_json.is_file():
        print(f"=== [{profile_key}] [resume] Reusing existing {eval_base_json} ===")
    else:
        subprocess.run(
            [
                sys.executable,
                str(train_repo_dir / "scripts" / "eval_benchmark.py"),
                "run",
                "--model", str(base_dir),
                "--output", str(eval_base_json),
                "--max-new-tokens", "768",
                "--label", f"{cfg['base_model_id'].split('/')[-1]}-Base",
                "--load-in-4bit", eval_4bit_flag,
            ],
            check=True,
        )

    adapter_ready = (
        (train_out / "lora_adapter" / "adapter_model.safetensors").is_file()
        and (train_out / "training_metrics.json").is_file()
    )
    if resume and (adapter_ready or has_merged):
        print(f"=== [{profile_key}] [resume] Reusing existing LoRA adapter in {train_out} ===")
    else:
        train_cmd = [
            sys.executable,
            str(train_repo_dir / "scripts" / "train_sft_orpo.py"),
            "--base-model", str(base_dir),
            "--base-model-id", cfg["base_model_id"],
            "--base-model-revision", cfg["base_model_revision"],
            "--model-repo-id", cfg["bf16_repo"],
            "--dataset-dir", str(dataset_dir),
            "--output-dir", str(train_out),
            "--lora-r", str(cfg["lora_r"]),
            "--lora-alpha", str(cfg["lora_alpha"]),
            "--max-train-minutes", str(cfg["max_train_minutes"]),
            "--load-in-4bit", eval_4bit_flag,
        ]
        if "sft_lr" in cfg:
            train_cmd.extend(["--sft-lr", str(cfg["sft_lr"])])
        if "orpo_lr" in cfg:
            train_cmd.extend(["--orpo-lr", str(cfg["orpo_lr"])])
        if "orpo_beta" in cfg:
            train_cmd.extend(["--orpo-beta", str(cfg["orpo_beta"])])

        subprocess.run(train_cmd, check=True)

    if resume and has_merged:
        print(f"=== [{profile_key}] [resume] Reusing existing merged BF16 checkpoint in {merged_dir} ===")
    else:
        subprocess.run(
            [
                sys.executable,
                str(train_repo_dir / "scripts" / "merge_lora_preserve_vlm_mtp.py"),
                "merge",
                "--base-model-dir", str(base_dir),
                "--adapter-dir", str(train_out / "lora_adapter"),
                "--output-dir", str(merged_dir),
                "--base-model-id", cfg["base_model_id"],
                "--base-model-revision", cfg["base_model_revision"],
            ],
            check=True,
        )
        shutil.rmtree(base_dir, ignore_errors=True)

    if resume and eval_after_json.is_file():
        print(f"=== [{profile_key}] [resume] Reusing existing {eval_after_json} ===")
    else:
        subprocess.run(
            [
                sys.executable,
                str(train_repo_dir / "scripts" / "eval_benchmark.py"),
                "run",
                "--model", str(merged_dir),
                "--output", str(eval_after_json),
                "--max-new-tokens", "768",
                "--label", cfg["bf16_repo"].split("/")[-1],
                "--load-in-4bit", eval_4bit_flag,
            ],
            check=True,
        )

    subprocess.run(
        [
            sys.executable,
            str(train_repo_dir / "scripts" / "eval_benchmark.py"),
            "compare",
            "--base-json", str(eval_base_json),
            "--after-json", str(eval_after_json),
            "--output", str(eval_cmp_json),
        ],
        check=True,
    )

    subprocess.run(
        [
            sys.executable,
            str(train_repo_dir / "scripts" / "merge_lora_preserve_vlm_mtp.py"),
            "finalize",
            "--merged-dir", str(merged_dir),
            "--training-metrics", str(train_out / "training_metrics.json"),
            "--eval-comparison", str(eval_cmp_json),
            "--model-repo-id", cfg["bf16_repo"],
            "--nvfp4-repo-id", cfg["nvfp4_repo"],
            "--mxfp4-repo-id", cfg["mxfp4_repo"],
            "--base-model-id", cfg["base_model_id"],
            "--base-model-revision", cfg["base_model_revision"],
        ],
        check=True,
    )

    # Auto-render training effect chart & branded cover from real eval_comparison.json before upload
    visuals_script = quant_repo_dir / "scripts" / "render_hf_visuals.py"
    if visuals_script.is_file() and eval_cmp_json.is_file():
        merged_assets = merged_dir / "assets"
        merged_assets.mkdir(parents=True, exist_ok=True)
        model_short_tmp = cfg["bf16_repo"].split("/")[-1]
        ev_tmp = json.loads(eval_cmp_json.read_text(encoding="utf-8"))
        cmp_tmp = ev_tmp.get("comparison_summary", {})
        after_tmp = ev_tmp.get("finetuned_model", {})
        d_pp = float(cmp_tmp.get("overall_accuracy_delta_pp", 0.0))
        f_red = float(cmp_tmp.get("fast_tier_think_token_reduction_pct", 0.0))
        subprocess.run(
            [
                sys.executable,
                str(visuals_script),
                "eval-chart",
                "--title", model_short_tmp,
                "--eval-json", str(eval_cmp_json),
                "--output", str(merged_assets / "iteracompute-eval-chart.png"),
            ],
            check=False,
        )
        subprocess.run(
            [
                sys.executable,
                str(visuals_script),
                "cover",
                "--title", model_short_tmp,
                "--format-tag", "BF16 · ADAPTIVE FINE-TUNE",
                "--subtitle", f"Adaptive-Thinking SWE & Tool-Use Qwen3.5 ({cfg['base_model_id']})",
                "--kpi", f"PASS@1={after_tmp.get('overall_accuracy_pct', 0.0):.1f}%",
                "--kpi", f"DELTA={'+' if d_pp >= 0 else ''}{d_pp:.1f} pp",
                "--kpi", f"FAST THINK={'-' if f_red >= 0 else '+'}{abs(f_red):.1f}%",
                "--art", str(quant_repo_dir / "assets" / "hf_art" / "iteracoder.jpg"),
                "--output", str(merged_assets / "iteracompute-cover.png"),
            ],
            check=False,
        )
        # Keep SHA256SUMS synchronized with newly added assets
        sha_file = merged_dir / "SHA256SUMS"
        if sha_file.is_file():
            import hashlib as _hl

            existing = {}
            for ln in sha_file.read_text(encoding="utf-8").splitlines():
                if "  " in ln:
                    h, rel = ln.split("  ", 1)
                    existing[rel.strip()] = h.strip()
            for png in sorted(merged_assets.glob("iteracompute-*.png")):
                rel = f"assets/{png.name}"
                existing[rel] = _hl.sha256(png.read_bytes()).hexdigest()
            sha_file.write_text(
                "\n".join(f"{existing[k]}  {k}" for k in sorted(existing)) + "\n",
                encoding="utf-8",
            )

    api.create_repo(repo_id=cfg["bf16_repo"], repo_type="model", private=False, exist_ok=True)
    api.upload_folder(
        repo_id=cfg["bf16_repo"],
        repo_type="model",
        folder_path=str(merged_dir),
        ignore_patterns=[".cache/*", ".*"],
        commit_message=f"Release {cfg['bf16_repo']} (BF16, Vision + MTP preserved bit-exact, SFT + ORPO)",
    )
    bf16_sha = api.model_info(cfg["bf16_repo"]).sha
    add_collection_item(
        collection_slug=ITERACODER_COLLECTION_SLUG,
        item_id=cfg["bf16_repo"],
        item_type="model",
        exists_ok=True,
        token=token,
    )
    published.append({"repo_id": cfg["bf16_repo"], "sha": bf16_sha})
    print(f"=== [{profile_key}] Published {cfg['bf16_repo']} @ {bf16_sha[:12]} ===")

    # Render dynamic NVFP4 & MXFP4 cards with measured benchmark stats
    eval_comp = json.loads(eval_cmp_json.read_text(encoding="utf-8"))
    base_ev = eval_comp["base_model"]
    after_ev = eval_comp["finetuned_model"]
    comp = eval_comp["comparison_summary"]
    delta_sign = "+" if comp["overall_accuracy_delta_pp"] >= 0 else ""

    model_short = cfg["bf16_repo"].split("/")[-1]
    nv_short = cfg["nvfp4_repo"].split("/")[-1]
    mx_short = cfg["mxfp4_repo"].split("/")[-1]

    common_sub = {
        "IteraCoder-4B-Adaptive-NVFP4": nv_short,
        "IteraCoder-4B-Adaptive-MXFP4": mx_short,
        "IteraCoder-4B-Adaptive": model_short,
        "IteraCoder--4B--Adaptive--NVFP4": nv_short.replace("-", "--"),
        "IteraCoder--4B--Adaptive--MXFP4": mx_short.replace("-", "--"),
        "IteraCoder--4B--Adaptive": model_short.replace("-", "--"),
        "Qwen/Qwen3.5-4B": cfg["base_model_id"],
        "{{BASE_OVERALL_ACC}}": f"{base_ev['overall_accuracy_pct']:.1f}",
        "{{AFTER_OVERALL_ACC}}": f"{after_ev['overall_accuracy_pct']:.1f}",
        "{{DELTA_OVERALL_ACC}}": f"{delta_sign}{comp['overall_accuracy_delta_pp']:.1f} pp",
        "{{THINK_TOK_REDUCTION_PCT}}": f"{comp['think_token_reduction_pct']:.1f}",
        "{{FAST_THINK_REDUCTION_PCT}}": f"{comp['fast_tier_think_token_reduction_pct']:.1f}",
        "{{LATENCY_SPEEDUP_X}}": f"{comp['mean_latency_speedup_x']:.2f}",
    }
    min_vram_gb = str(cfg.get("min_vram_gb", "8"))
    if min_vram_gb != "8":
        common_sub["8 GB+ VRAM"] = f"{min_vram_gb} GB+ VRAM"
        common_sub["8 GB+ 显存"] = f"{min_vram_gb} GB+ 显存"
        common_sub["8 GB 显存"] = f"{min_vram_gb} GB 显存"

    for fmt, target_repo, raw_tmpl in [
        ("nvfp4", cfg["nvfp4_repo"], train_repo_dir / "templates" / "MODEL_CARD_NVFP4.md"),
        ("mxfp4", cfg["mxfp4_repo"], train_repo_dir / "templates" / "MODEL_CARD_MXFP4.md"),
    ]:
        staged_tmpl = run_dir / f"staged_card_{fmt}.md"
        txt = raw_tmpl.read_text(encoding="utf-8")
        for k, v in common_sub.items():
            txt = txt.replace(k, v)
        staged_tmpl.write_text(txt, encoding="utf-8")

        q_out = run_dir / f"quant_{fmt}"
        if q_out.exists():
            shutil.rmtree(q_out)

        subprocess.run(
            [
                sys.executable,
                str(quant_repo_dir / "scripts" / "quantize_universal_ct.py"),
                "--model-id", cfg["bf16_repo"],
                "--revision", bf16_sha,
                "--format", fmt,
                "--source-dir", str(merged_dir),
                "--output-dir", str(q_out),
                "--model-card-template", str(staged_tmpl),
            ],
            check=True,
        )

        if "{{" in (q_out / "README.md").read_text(encoding="utf-8"):
            raise RuntimeError(f"Unresolved placeholder in {target_repo} README.md")

        # Carry over the parent model's training eval chart alongside the quantization chart before SHA256SUMS
        parent_eval_chart = merged_dir / "assets" / "iteracompute-eval-chart.png"
        if parent_eval_chart.is_file():
            (q_out / "assets").mkdir(parents=True, exist_ok=True)
            shutil.copy2(parent_eval_chart, q_out / "assets" / "iteracompute-eval-chart.png")

        subprocess.run(
            [
                sys.executable,
                str(quant_repo_dir / "scripts" / "validate_artifact.py"),
                str(q_out),
                "--profile", "generic",
            ],
            check=True,
        )

        api.create_repo(repo_id=target_repo, repo_type="model", private=False, exist_ok=True)
        api.upload_folder(
            repo_id=target_repo,
            repo_type="model",
            folder_path=str(q_out),
            ignore_patterns=[".cache/*", ".*"],
            commit_message=f"Release {target_repo} ({fmt.upper()} compressed-tensors, validated SHA256SUMS)",
        )
        for col_slug in (ITERACODER_COLLECTION_SLUG, QUANT_COLLECTION_SLUG):
            add_collection_item(
                collection_slug=col_slug,
                item_id=target_repo,
                item_type="model",
                exists_ok=True,
                token=token,
            )
        q_sha = api.model_info(target_repo).sha
        published.append({"repo_id": target_repo, "sha": q_sha})
        print(f"=== [{profile_key}] Published {target_repo} @ {q_sha[:12]} ===")
        shutil.rmtree(q_out, ignore_errors=True)

    shutil.rmtree(run_dir, ignore_errors=True)
    return published


def main() -> None:
    parser = argparse.ArgumentParser(description="Run multi-wave quant & compact training inside live Colab.")
    parser.add_argument(
        "--wave",
        choices=("quant", "wave3", "train-0.8b", "train-2b", "train-2b-v2", "train-9b", "train-9b-and-2b-v2", "all"),
        default="all",
    )
    parser.add_argument("--train-repo-dir", type=Path, default=Path("/content/iteracoder-4b-adaptive"))
    parser.add_argument("--quant-repo-dir", type=Path, default=Path("/content/qwen4-35b-a3b-quant"))
    parser.add_argument("--work-root", type=Path, default=Path("/content/work"))
    parser.add_argument("--resume", action="store_true", help="Reuse completed base_model, eval, adapter, or merge artifacts.")
    args = parser.parse_args()

    token = ensure_hf_token()
    args.work_root.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, str]] = []
    if args.wave in ("quant", "all"):
        results.extend(run_blue_ocean_quant_wave(args.quant_repo_dir, args.work_root, token, BLUE_OCEAN_QUANT_TARGETS))
    if args.wave == "wave3":
        results.extend(run_blue_ocean_quant_wave(args.quant_repo_dir, args.work_root, token, WAVE3_QUANT_TARGETS))
    if args.wave in ("train-0.8b", "all"):
        results.extend(run_iteracoder_train_wave("train-0.8b", args.train_repo_dir, args.quant_repo_dir, args.work_root, token, resume=args.resume))
    if args.wave in ("train-2b", "all"):
        results.extend(run_iteracoder_train_wave("train-2b", args.train_repo_dir, args.quant_repo_dir, args.work_root, token, resume=args.resume))
    if args.wave in ("train-2b-v2", "train-9b-and-2b-v2"):
        results.extend(run_iteracoder_train_wave("train-2b-v2", args.train_repo_dir, args.quant_repo_dir, args.work_root, token, resume=args.resume))
    if args.wave in ("train-9b", "train-9b-and-2b-v2"):
        results.extend(run_iteracoder_train_wave("train-9b", args.train_repo_dir, args.quant_repo_dir, args.work_root, token, resume=args.resume))

    print("\n=== ALL REQUESTED WAVES COMPLETED ===")
    print(json.dumps({"wave": args.wave, "published_count": len(results), "published": results}, indent=2))


if __name__ == "__main__":
    main()
