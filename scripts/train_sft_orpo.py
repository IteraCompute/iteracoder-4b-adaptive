"""Two-Stage LoRA SFT + Monolithic ORPO Trainer for `IteraCoder-4B-Adaptive`.

Designed for single-GPU execution on Google Colab (H100 80GB, A100 40/80GB, or L4 24GB):
- Strictly targets the 200 linear projection matrices inside `Qwen/Qwen3.5-4B`'s 32-layer
  hybrid Gated-DeltaNet + Full-Attention language backbone (`LORA_TARGET_REGEX`), leaving
  all 297 `model.visual.*` and 15 `mtp.*` speculative decoding tensors 100% untouched.
- Uses 256-token time-chunked FP32 cross-entropy over Qwen3.5's 248,320 vocabulary, cutting
  peak logit/gradient VRAM by >5.5 GiB without changing a single gradient bit.
- Implements reference-free Odds Ratio Preference Optimization (Hong et al., EMNLP 2024)
  directly in pure PyTorch + PEFT so training is immune to `trl` version drift and needs
  zero second reference model in GPU memory.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import time
from datetime import datetime, timezone
from functools import partial
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as activation_checkpoint

from common import (
    BASE_MODEL_ID,
    BASE_MODEL_REVISION,
    DATASET_REPO_ID,
    LORA_TARGET_REGEX,
    MERGED_MODEL_REPO_ID,
    estimate_model_bf16_gib,
    installed_package_versions,
    should_use_4bit,
)


def _chunk_nll_step(chunk_logits_bf16: torch.Tensor, chunk_labels: torch.Tensor) -> torch.Tensor:
    bsz, width, vocab_size = chunk_logits_bf16.shape
    flat_loss = F.cross_entropy(
        chunk_logits_bf16.float().view(-1, vocab_size),
        chunk_labels.view(-1),
        ignore_index=-100,
        reduction="none",
    ).view(bsz, width)
    return flat_loss.sum(dim=1)


def _chunk_lm_head_nll_step(
    chunk_hidden: torch.Tensor,
    chunk_labels: torch.Tensor,
    lm_head: torch.nn.Module,
) -> torch.Tensor:
    chunk_logits = lm_head(chunk_hidden)
    bsz, width, vocab_size = chunk_logits.shape
    flat_loss = F.cross_entropy(
        chunk_logits.float().view(-1, vocab_size),
        chunk_labels.view(-1),
        ignore_index=-100,
        reduction="none",
    ).view(bsz, width)
    return flat_loss.sum(dim=1)


def compute_chunked_lm_head_nll(
    hidden_states: torch.Tensor,
    lm_head: torch.nn.Module,
    labels: torch.Tensor,
    *,
    time_chunk: int = 256,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Project hidden states through `lm_head` in `time_chunk` slices so full `[B, T, V]` logits never materialize."""
    shift_hidden = hidden_states[:, :-1, :]
    shift_labels = labels[:, 1:]
    bsz, seq_len_m1, _ = shift_hidden.shape

    nll_sum = torch.zeros(bsz, dtype=torch.float32, device=hidden_states.device)
    tok_count = torch.zeros(bsz, dtype=torch.float32, device=hidden_states.device)
    step_fn = partial(_chunk_lm_head_nll_step, lm_head=lm_head)

    for t0 in range(0, seq_len_m1, time_chunk):
        t1 = min(seq_len_m1, t0 + time_chunk)
        sub_hidden = shift_hidden[:, t0:t1, :].contiguous()
        sub_labels = shift_labels[:, t0:t1].contiguous()
        if sub_hidden.requires_grad:
            step_nll = activation_checkpoint(
                step_fn,
                sub_hidden,
                sub_labels,
                use_reentrant=False,
            )
        else:
            step_nll = step_fn(sub_hidden, sub_labels)
        nll_sum = nll_sum + step_nll
        tok_count = tok_count + (sub_labels != -100).float().sum(dim=1)

    mean_nll = nll_sum / tok_count.clamp(min=1.0)
    return mean_nll, nll_sum, tok_count


def forward_chunked_sequence_nll(
    model_or_peft: Any,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    labels: torch.Tensor,
    *,
    time_chunk: int = 256,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run causal forward and compute chunked NLL without materializing full `[B, T, vocab_size]` logits."""
    base_model = model_or_peft.get_base_model() if hasattr(model_or_peft, "get_base_model") else model_or_peft
    backbone = getattr(base_model, "model", None)
    lm_head = getattr(base_model, "lm_head", None)
    if backbone is not None and lm_head is not None:
        out = backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        hidden = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
        return compute_chunked_lm_head_nll(hidden, lm_head, labels, time_chunk=time_chunk)
    out = model_or_peft(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    return compute_chunked_sequence_nll(out.logits, labels, time_chunk=time_chunk)


def compute_chunked_sequence_nll(
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    time_chunk: int = 256,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact per-sequence NLL sum, token count, and mean NLL with minimal peak VRAM.

    Uses activation checkpointing per 256-token slice when `logits.requires_grad` is True so
    FP32 `[B, T, 248320]` vocab tensors are never retained across all slices simultaneously.
    """
    shift_logits = logits[:, :-1, :]
    shift_labels = labels[:, 1:]
    bsz, seq_len_m1, _ = shift_logits.shape

    nll_sum = torch.zeros(bsz, dtype=torch.float32, device=logits.device)
    tok_count = torch.zeros(bsz, dtype=torch.float32, device=logits.device)

    for t0 in range(0, seq_len_m1, time_chunk):
        t1 = min(seq_len_m1, t0 + time_chunk)
        sub_logits = shift_logits[:, t0:t1, :].contiguous()
        sub_labels = shift_labels[:, t0:t1].contiguous()
        if sub_logits.requires_grad:
            step_nll = activation_checkpoint(
                _chunk_nll_step,
                sub_logits,
                sub_labels,
                use_reentrant=False,
            )
        else:
            step_nll = _chunk_nll_step(sub_logits, sub_labels)
        nll_sum = nll_sum + step_nll
        tok_count = tok_count + (sub_labels != -100).float().sum(dim=1)

    mean_nll = nll_sum / tok_count.clamp(min=1.0)
    return mean_nll, nll_sum, tok_count


def compute_orpo_loss_from_nlls(
    chosen_mean_nll: torch.Tensor,
    rejected_mean_nll: torch.Tensor,
    *,
    beta: float = 0.25,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute monolithic ORPO loss `NLL(chosen) - beta * log(sigmoid(log_odds_ratio))`.

    Args:
        chosen_mean_nll: `[B]` positive average NLL per token on chosen responses.
        rejected_mean_nll: `[B]` positive average NLL per token on rejected responses.
        beta: Odds-ratio preference weight (`lambda` in Hong et al., 2024).

    Returns:
        `(total_loss_scalar, log_odds_ratio [B], preference_accuracy_scalar)`
    """
    log_p_chosen = (-chosen_mean_nll).clamp(max=-1e-6)
    log_p_rejected = (-rejected_mean_nll).clamp(max=-1e-6)

    log1m_chosen = torch.log((-torch.expm1(log_p_chosen)).clamp(min=1e-12))
    log1m_rejected = torch.log((-torch.expm1(log_p_rejected)).clamp(min=1e-12))

    log_odds_chosen = log_p_chosen - log1m_chosen
    log_odds_rejected = log_p_rejected - log1m_rejected
    log_odds_ratio = log_odds_chosen - log_odds_rejected

    or_penalty = F.softplus(-log_odds_ratio)
    total_loss = (chosen_mean_nll + beta * or_penalty).mean()
    pref_acc = (log_odds_ratio.detach() > 0).float().mean()
    return total_loss, log_odds_ratio.detach(), pref_acc


def tokenize_sft_record(
    tokenizer: Any,
    prompt_rendered: str,
    target_rendered: str,
    max_seq_len: int,
) -> dict[str, list[int]] | None:
    prompt_ids = tokenizer.encode(prompt_rendered, add_special_tokens=False)
    target_ids = tokenizer.encode(target_rendered, add_special_tokens=False)
    if len(target_ids) < 4:
        return None
    if len(prompt_ids) + len(target_ids) > max_seq_len:
        # Preserve the entire target completion; trim only middle prompt tokens if slightly over budget
        budget_for_prompt = max_seq_len - len(target_ids)
        if budget_for_prompt < 128:
            return None
        head = budget_for_prompt // 2
        tail = budget_for_prompt - head
        prompt_ids = prompt_ids[:head] + prompt_ids[-tail:]

    input_ids = prompt_ids + target_ids
    labels = [-100] * len(prompt_ids) + target_ids
    return {"input_ids": input_ids, "labels": labels}


def collate_causal_batch(
    items: list[dict[str, list[int]]],
    pad_token_id: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    max_len = max(len(x["input_ids"]) for x in items)
    # Pad to multiple of 8 for Tensor Core alignment
    max_len = ((max_len + 7) // 8) * 8
    bsz = len(items)
    input_ids = torch.full((bsz, max_len), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
    labels = torch.full((bsz, max_len), -100, dtype=torch.long)
    for i, item in enumerate(items):
        seq = item["input_ids"]
        lbl = item["labels"]
        n = len(seq)
        input_ids[i, :n] = torch.tensor(seq, dtype=torch.long)
        attention_mask[i, :n] = 1
        labels[i, :n] = torch.tensor(lbl, dtype=torch.long)
    return (
        input_ids.to(device, non_blocking=True),
        attention_mask.to(device, non_blocking=True),
        labels.to(device, non_blocking=True),
    )


def build_length_bucketed_batches(
    examples: list[Any],
    micro_batch_size: int,
    length_fn: Any,
    rng: random.Random,
) -> list[list[Any]]:
    """Sort within coarse pools of `32 * micro_batch_size` to minimize padding while preserving stochasticity."""
    shuffled = list(examples)
    rng.shuffle(shuffled)
    pool_size = max(micro_batch_size * 32, 64)
    batches: list[list[Any]] = []
    for p0 in range(0, len(shuffled), pool_size):
        pool = sorted(shuffled[p0 : p0 + pool_size], key=length_fn, reverse=True)
        for b0 in range(0, len(pool), micro_batch_size):
            batches.append(pool[b0 : b0 + micro_batch_size])
    rng.shuffle(batches)
    return batches


def detect_hardware_profile(
    requested_max_seq_len: int | None = None,
    *,
    model_size_gib: float = 0.0,
) -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for Qwen3.5 training on Colab.")
    props = torch.cuda.get_device_properties(0)
    vram_gib = props.total_memory / (1024**3)
    gpu_name = props.name
    cc_major = props.major
    is_large_model = model_size_gib >= 12.0

    if vram_gib >= 70.0:
        profile = {
            "tier": "h100_or_a100_80gb",
            "sft_micro_batch": 2 if is_large_model else 4,
            "sft_grad_accum": 8 if is_large_model else 4,
            "orpo_micro_batch": 1 if is_large_model else 2,
            "orpo_grad_accum": 8 if is_large_model else 4,
            "max_seq_len": 1600 if is_large_model else 1664,
        }
    elif vram_gib >= 35.0:
        profile = {
            "tier": "a100_40gb",
            "sft_micro_batch": 1 if is_large_model else 2,
            "sft_grad_accum": 16 if is_large_model else 8,
            "orpo_micro_batch": 1,
            "orpo_grad_accum": 8,
            "max_seq_len": 1408 if is_large_model else 1600,
        }
    elif cc_major >= 8:
        profile = {
            "tier": "l4_24gb",
            "sft_micro_batch": 1,
            "sft_grad_accum": 16,
            "orpo_micro_batch": 1,
            "orpo_grad_accum": 8,
            "max_seq_len": 1280 if is_large_model else 1408,
        }
    else:
        profile = {
            "tier": "t4_16gb_sm75",
            "sft_micro_batch": 1,
            "sft_grad_accum": 16,
            "orpo_micro_batch": 1,
            "orpo_grad_accum": 8,
            "max_seq_len": 1024 if is_large_model else 1152,
        }
    if requested_max_seq_len is not None:
        profile["max_seq_len"] = requested_max_seq_len
    profile["gpu_name"] = gpu_name
    profile["compute_capability"] = f"{props.major}.{props.minor}"
    profile["vram_gib"] = round(vram_gib, 2)
    return profile


def load_qwen35_backbone(
    model_source: str,
    cc_major: int = 8,
    *,
    use_4bit: bool = False,
) -> tuple[Any, str, Any, torch.dtype]:
    from transformers import AutoConfig, AutoModelForCausalLM

    try:
        from transformers import AutoModelForImageTextToText
    except ImportError:  # pragma: no cover
        AutoModelForImageTextToText = None

    attn_impl = "sdpa"
    try:
        import flash_attn  # noqa: F401

        attn_impl = "flash_attention_2"
    except Exception:
        attn_impl = "sdpa"

    cfg = AutoConfig.from_pretrained(model_source, trust_remote_code=True)
    loader_cls = AutoModelForImageTextToText if AutoModelForImageTextToText is not None else AutoModelForCausalLM
    chosen_dtype = torch.bfloat16 if cc_major >= 8 else torch.float16

    if use_4bit:
        from transformers import BitsAndBytesConfig

        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=chosen_dtype,
            llm_int8_skip_modules=["visual", "lm_head", "mtp"],
        )
        try:
            model = loader_cls.from_pretrained(
                model_source,
                quantization_config=bnb_cfg,
                device_map={"": 0},
                dtype=chosen_dtype,
                attn_implementation=attn_impl,
                trust_remote_code=True,
            )
        except TypeError:
            model = loader_cls.from_pretrained(
                model_source,
                quantization_config=bnb_cfg,
                device_map={"": 0},
                torch_dtype=chosen_dtype,
                attn_implementation=attn_impl,
                trust_remote_code=True,
            )
    else:
        try:
            model = loader_cls.from_pretrained(
                model_source,
                dtype=chosen_dtype,
                attn_implementation=attn_impl,
                trust_remote_code=True,
            )
        except TypeError:
            model = loader_cls.from_pretrained(
                model_source,
                torch_dtype=chosen_dtype,
                attn_implementation=attn_impl,
                trust_remote_code=True,
            )

    model.config.use_cache = False
    if hasattr(model.config, "text_config") and model.config.text_config is not None:
        model.config.text_config.use_cache = False
    return model, attn_impl, cfg, chosen_dtype


def main() -> None:
    import pyarrow.parquet as pq
    from peft import LoraConfig, get_peft_model
    from transformers import AutoTokenizer, get_cosine_schedule_with_warmup

    parser = argparse.ArgumentParser(description="Two-stage LoRA SFT + ORPO trainer for IteraCoder-4B-Adaptive.")
    parser.add_argument("--base-model", type=str, default=BASE_MODEL_ID)
    parser.add_argument("--base-model-id", type=str, default=BASE_MODEL_ID)
    parser.add_argument("--base-model-revision", type=str, default=BASE_MODEL_REVISION)
    parser.add_argument("--model-repo-id", type=str, default=MERGED_MODEL_REPO_ID)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--sft-lr", type=float, default=2.0e-4)
    parser.add_argument("--orpo-lr", type=float, default=6.0e-5)
    parser.add_argument("--orpo-beta", type=float, default=0.25)
    parser.add_argument("--sft-epochs", type=int, default=1)
    parser.add_argument("--orpo-epochs", type=int, default=1)
    parser.add_argument("--max-seq-len", type=int, default=None)
    parser.add_argument("--max-train-minutes", type=float, default=42.0)
    parser.add_argument("--load-in-4bit", choices=("auto", "always", "never"), default="auto")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    model_size_gib = estimate_model_bf16_gib(args.base_model, args.base_model_id)
    hw = detect_hardware_profile(args.max_seq_len, model_size_gib=model_size_gib)
    use_4bit = should_use_4bit(
        args.load_in_4bit,
        model_size_gib=model_size_gib,
        vram_gib=hw["vram_gib"],
        mode="train",
    )
    hw["load_in_4bit"] = use_4bit
    hw["estimated_bf16_gib"] = model_size_gib
    max_seq_len = hw["max_seq_len"]
    device = torch.device("cuda:0")
    print(f"[train] Hardware profile: {hw}")

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    # Load and tokenize SFT & ORPO Parquet splits
    sft_raw = pq.read_table(args.dataset_dir / "data" / "sft-00000-of-00001.parquet").to_pylist()
    orpo_raw = pq.read_table(args.dataset_dir / "data" / "orpo-00000-of-00001.parquet").to_pylist()

    sft_tokenized: list[dict[str, list[int]]] = []
    for row in sft_raw:
        tok = tokenize_sft_record(tokenizer, row["prompt_rendered"], row["chosen_rendered"], max_seq_len)
        if tok is not None:
            sft_tokenized.append(tok)

    orpo_tokenized: list[dict[str, dict[str, list[int]]]] = []
    for row in orpo_raw:
        if not row.get("rejected_rendered"):
            continue
        c_tok = tokenize_sft_record(tokenizer, row["prompt_rendered"], row["chosen_rendered"], max_seq_len)
        r_tok = tokenize_sft_record(
            tokenizer, row["prompt_rendered"], row["rejected_rendered"], min(max_seq_len + 256, 1920)
        )
        if c_tok is not None and r_tok is not None:
            orpo_tokenized.append({"chosen": c_tok, "rejected": r_tok})

    print(
        f"[train] Tokenized SFT={len(sft_tokenized)}/{len(sft_raw)}, ORPO={len(orpo_tokenized)}/{len(orpo_raw)} (max_seq_len={max_seq_len})"
    )

    t_start = time.time()
    cc_major = torch.cuda.get_device_properties(0).major
    model, attn_impl, _, amp_dtype = load_qwen35_backbone(
        args.base_model,
        cc_major=cc_major,
        use_4bit=use_4bit,
    )
    if not use_4bit:
        model.to(device)

    # On SM75 (T4), verify FP16 forward finiteness once; fallback to BF16 if any logit overflows
    if amp_dtype == torch.float16:
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.float16):
            probe_ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long, device=device)
            probe_out = model(input_ids=probe_ids, use_cache=False)
            if not torch.isfinite(probe_out.logits).all():
                print("[train] FP16 probe non-finite on SM75; falling back to BF16.")
                amp_dtype = torch.bfloat16
                if not use_4bit:
                    model.to(dtype=torch.bfloat16)
            else:
                print("[train] Verified finite FP16 Tensor Core path on SM75 GPU.")
            del probe_out
        torch.cuda.empty_cache()

    use_grad_scaler = amp_dtype == torch.float16
    hw["compute_dtype"] = str(amp_dtype)

    if use_4bit:
        # Lightweight k-bit prep: freeze base weights and avoid peft's `prepare_model_for_kbit_training`,
        # which upcasts frozen 248K-vocab `embed_tokens` + `lm_head` to FP32 (+3.8 GiB VRAM on 9B)
        # and casts every full-sequence logits tensor to FP32.
        for param in model.parameters():
            param.requires_grad = False
            if amp_dtype == torch.float16 and param.ndim == 1 and param.dtype in (torch.float16, torch.bfloat16):
                param.data = param.data.to(torch.float32)

    try:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    except TypeError:
        model.gradient_checkpointing_enable()
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        target_modules=LORA_TARGET_REGEX,
        task_type="CAUSAL_LM",
    )
    peft_model = get_peft_model(model, lora_cfg)

    trainable_params = 0
    total_params = 0
    touched_modules: list[str] = []
    for name, param in peft_model.named_parameters():
        total_params += param.numel()
        if param.requires_grad:
            if ".visual." in name or "mtp." in name:
                raise RuntimeError(f"Forbidden LoRA attachment on protected vision/MTP module: {name}")
            if use_grad_scaler and param.dtype != torch.float32:
                param.data = param.data.float()
            trainable_params += param.numel()
            if "lora_A" in name:
                touched_modules.append(name)

    if trainable_params == 0:
        raise RuntimeError("No trainable LoRA parameters matched LORA_TARGET_REGEX.")
    print(
        f"[train] LoRA attached to {len(touched_modules)} linear projections | "
        f"trainable={trainable_params:,} / {total_params:,} ({100.0 * trainable_params / total_params:.3f}%)"
    )

    rng = random.Random(args.seed)
    history: list[dict[str, Any]] = []

    # ---------------- STAGE 1: LoRA SFT ----------------
    peft_model.train()
    sft_mbs = hw["sft_micro_batch"]
    sft_accum = hw["sft_grad_accum"]
    sft_batches_per_epoch = math.ceil(len(sft_tokenized) / sft_mbs)
    sft_total_opt_steps = max(1, math.ceil((sft_batches_per_epoch * args.sft_epochs) / sft_accum))
    sft_deadline_sec = args.max_train_minutes * 60.0 * 0.62

    sft_optimizer = torch.optim.AdamW(
        [p for p in peft_model.parameters() if p.requires_grad],
        lr=args.sft_lr,
        betas=(0.9, 0.95),
        weight_decay=0.01,
    )
    sft_scheduler = get_cosine_schedule_with_warmup(
        sft_optimizer,
        num_warmup_steps=max(3, int(0.08 * sft_total_opt_steps)),
        num_training_steps=sft_total_opt_steps,
    )

    sft_opt_step = 0
    sft_supervised_tokens = 0
    sft_losses: list[float] = []
    sft_scaler = torch.amp.GradScaler("cuda", enabled=use_grad_scaler)
    sft_optimizer.zero_grad(set_to_none=True)
    t_sft_start = time.time()

    for epoch in range(args.sft_epochs):
        batches = build_length_bucketed_batches(
            sft_tokenized, sft_mbs, lambda x: len(x["input_ids"]), rng
        )
        running_loss = 0.0
        micro_in_step = 0
        for b_idx, batch_items in enumerate(batches):
            input_ids, attention_mask, labels = collate_causal_batch(batch_items, pad_token_id, device)
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                _, nll_sum, tok_cnt = forward_chunked_sequence_nll(
                    peft_model, input_ids, attention_mask, labels
                )
                total_tok = tok_cnt.sum().clamp(min=1.0)
                batch_loss = nll_sum.sum() / total_tok
                scaled_loss = batch_loss / sft_accum

            sft_scaler.scale(scaled_loss).backward()
            running_loss += float(batch_loss.detach().item())
            sft_supervised_tokens += int(tok_cnt.sum().item())
            micro_in_step += 1

            is_step_boundary = (micro_in_step >= sft_accum) or (b_idx == len(batches) - 1)
            if is_step_boundary:
                sft_scaler.unscale_(sft_optimizer)
                grad_norm = float(
                    torch.nn.utils.clip_grad_norm_(
                        [p for p in peft_model.parameters() if p.requires_grad], 1.0
                    ).item()
                )
                sft_scaler.step(sft_optimizer)
                sft_scaler.update()
                sft_scheduler.step()
                sft_optimizer.zero_grad(set_to_none=True)
                sft_opt_step += 1
                step_loss = running_loss / max(1, micro_in_step)
                sft_losses.append(step_loss)
                running_loss = 0.0
                micro_in_step = 0

                if sft_opt_step == 1 or sft_opt_step % 10 == 0 or b_idx == len(batches) - 1:
                    elapsed = time.time() - t_sft_start
                    lr_now = sft_scheduler.get_last_lr()[0]
                    print(
                        f"[SFT] step={sft_opt_step}/{sft_total_opt_steps} loss={step_loss:.4f} "
                        f"grad_norm={grad_norm:.3f} lr={lr_now:.2e} tok={sft_supervised_tokens:,} elapsed={elapsed:.1f}s"
                    )
                    history.append(
                        {
                            "stage": "sft",
                            "step": sft_opt_step,
                            "loss": round(step_loss, 4),
                            "grad_norm": round(grad_norm, 4),
                            "lr": lr_now,
                            "elapsed_sec": round(elapsed, 1),
                        }
                    )

                if (time.time() - t_sft_start) > sft_deadline_sec and sft_opt_step >= 25:
                    print(f"[SFT] Reached Stage-1 time budget ({sft_deadline_sec:.0f}s) at step {sft_opt_step}; transitioning to ORPO.")
                    break

    sft_duration_sec = round(time.time() - t_sft_start, 2)
    del sft_optimizer, sft_scheduler
    gc.collect()
    torch.cuda.empty_cache()

    # ---------------- STAGE 2: Monolithic Reference-Free ORPO ----------------
    orpo_mbs = hw["orpo_micro_batch"]
    orpo_accum = hw["orpo_grad_accum"]
    orpo_batches_per_epoch = math.ceil(len(orpo_tokenized) / orpo_mbs)
    orpo_total_opt_steps = max(1, math.ceil((orpo_batches_per_epoch * args.orpo_epochs) / orpo_accum))
    total_deadline_sec = args.max_train_minutes * 60.0

    orpo_optimizer = torch.optim.AdamW(
        [p for p in peft_model.parameters() if p.requires_grad],
        lr=args.orpo_lr,
        betas=(0.9, 0.95),
        weight_decay=0.01,
    )
    orpo_scheduler = get_cosine_schedule_with_warmup(
        orpo_optimizer,
        num_warmup_steps=max(2, int(0.10 * orpo_total_opt_steps)),
        num_training_steps=orpo_total_opt_steps,
    )

    orpo_opt_step = 0
    orpo_losses: list[float] = []
    orpo_margins: list[float] = []
    orpo_accs: list[float] = []
    orpo_supervised_tokens = 0
    orpo_scaler = torch.amp.GradScaler("cuda", enabled=use_grad_scaler)
    orpo_optimizer.zero_grad(set_to_none=True)
    t_orpo_start = time.time()

    for epoch in range(args.orpo_epochs):
        batches = build_length_bucketed_batches(
            orpo_tokenized,
            orpo_mbs,
            lambda x: len(x["chosen"]["input_ids"]) + len(x["rejected"]["input_ids"]),
            rng,
        )
        run_loss = 0.0
        run_margin = 0.0
        run_acc = 0.0
        micro_in_step = 0

        for b_idx, batch_pairs in enumerate(batches):
            c_ids, c_mask, c_lbl = collate_causal_batch([p["chosen"] for p in batch_pairs], pad_token_id, device)
            r_ids, r_mask, r_lbl = collate_causal_batch([p["rejected"] for p in batch_pairs], pad_token_id, device)

            # Decoupled sequential ORPO backward: never hold chosen + rejected autograd graphs simultaneously.
            rng_cuda_r = torch.cuda.get_rng_state(device)
            rng_cpu_r = torch.get_rng_state()
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype):
                r_mean_nll_det, _, _ = forward_chunked_sequence_nll(peft_model, r_ids, r_mask, r_lbl)
            r_val = r_mean_nll_det.detach()

            with torch.amp.autocast("cuda", dtype=amp_dtype):
                c_mean_nll, _, c_tok = forward_chunked_sequence_nll(peft_model, c_ids, c_mask, c_lbl)

            c_leaf = c_mean_nll.detach().float().requires_grad_(True)
            r_leaf = r_val.float().requires_grad_(True)
            pair_loss, log_or, pref_acc = compute_orpo_loss_from_nlls(
                c_leaf, r_leaf, beta=args.orpo_beta
            )
            dL_dc, dL_dr = torch.autograd.grad(pair_loss / orpo_accum, (c_leaf, r_leaf))

            orpo_scaler.scale((c_mean_nll.float() * dL_dc).sum()).backward()
            del c_mean_nll

            torch.cuda.set_rng_state(rng_cuda_r, device)
            torch.set_rng_state(rng_cpu_r)
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                r_mean_nll, _, r_tok = forward_chunked_sequence_nll(peft_model, r_ids, r_mask, r_lbl)
            orpo_scaler.scale((r_mean_nll.float() * dL_dr).sum()).backward()
            del r_mean_nll

            run_loss += float(pair_loss.detach().item())
            run_margin += float(log_or.mean().item())
            run_acc += float(pref_acc.item())
            orpo_supervised_tokens += int((c_tok.sum() + r_tok.sum()).item())
            micro_in_step += 1

            is_step_boundary = (micro_in_step >= orpo_accum) or (b_idx == len(batches) - 1)
            if is_step_boundary:
                orpo_scaler.unscale_(orpo_optimizer)
                grad_norm = float(
                    torch.nn.utils.clip_grad_norm_(
                        [p for p in peft_model.parameters() if p.requires_grad], 1.0
                    ).item()
                )
                orpo_scaler.step(orpo_optimizer)
                orpo_scaler.update()
                orpo_scheduler.step()
                orpo_optimizer.zero_grad(set_to_none=True)
                orpo_opt_step += 1

                m_loss = run_loss / max(1, micro_in_step)
                m_margin = run_margin / max(1, micro_in_step)
                m_acc = run_acc / max(1, micro_in_step)
                orpo_losses.append(m_loss)
                orpo_margins.append(m_margin)
                orpo_accs.append(m_acc)
                run_loss = 0.0
                run_margin = 0.0
                run_acc = 0.0
                micro_in_step = 0

                if orpo_opt_step == 1 or orpo_opt_step % 10 == 0 or b_idx == len(batches) - 1:
                    elapsed = time.time() - t_orpo_start
                    lr_now = orpo_scheduler.get_last_lr()[0]
                    print(
                        f"[ORPO] step={orpo_opt_step}/{orpo_total_opt_steps} loss={m_loss:.4f} "
                        f"log_odds_margin={m_margin:+.3f} pref_acc={100.0 * m_acc:.1f}% "
                        f"grad_norm={grad_norm:.3f} lr={lr_now:.2e} elapsed={elapsed:.1f}s"
                    )
                    history.append(
                        {
                            "stage": "orpo",
                            "step": orpo_opt_step,
                            "loss": round(m_loss, 4),
                            "log_odds_margin": round(m_margin, 4),
                            "preference_accuracy": round(m_acc, 4),
                            "grad_norm": round(grad_norm, 4),
                            "lr": lr_now,
                            "elapsed_sec": round(elapsed, 1),
                        }
                    )

                if (time.time() - t_start) > total_deadline_sec and orpo_opt_step >= 20:
                    print(f"[ORPO] Reached total training time budget ({total_deadline_sec:.0f}s) at step {orpo_opt_step}.")
                    break

    orpo_duration_sec = round(time.time() - t_orpo_start, 2)
    peak_vram_gib = round(torch.cuda.max_memory_allocated(device) / (1024**3), 2)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    adapter_dir = args.output_dir / "lora_adapter"
    peft_model.save_pretrained(str(adapter_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(adapter_dir))

    metrics = {
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model_repo_id": args.model_repo_id,
        "base_model_id": args.base_model_id,
        "base_model_revision": args.base_model_revision,
        "dataset_repo_id": DATASET_REPO_ID,
        "hardware": {
            **hw,
            "attn_implementation": attn_impl,
            "peak_vram_gib": peak_vram_gib,
        },
        "lora_config": {
            "r": args.lora_r,
            "lora_alpha": args.lora_alpha,
            "lora_dropout": args.lora_dropout,
            "target_regex": LORA_TARGET_REGEX,
            "targeted_linear_layers": len(touched_modules),
            "trainable_parameters": trainable_params,
            "total_loaded_parameters": total_params,
            "trainable_pct": round(100.0 * trainable_params / max(1, total_params), 4),
            "protected_untouched_subsystems": [
                "model.visual.* (all BF16 vision tensors)",
                "mtp.* (15 BF16 speculative decoding tensors)",
                "linear_attn.{in_proj_a,in_proj_b,conv1d,A_log,dt_bias}",
                "model.language_model.embed_tokens & norms",
            ],
        },
        "stage1_sft": {
            "num_examples": len(sft_tokenized),
            "epochs": args.sft_epochs,
            "micro_batch_size": sft_mbs,
            "grad_accum": sft_accum,
            "effective_batch_size": sft_mbs * sft_accum,
            "learning_rate": args.sft_lr,
            "optimizer_steps": sft_opt_step,
            "supervised_tokens": sft_supervised_tokens,
            "initial_loss": round(sft_losses[0], 4) if sft_losses else None,
            "final_loss": round(sum(sft_losses[-5:]) / max(1, len(sft_losses[-5:])), 4) if sft_losses else None,
            "duration_sec": sft_duration_sec,
        },
        "stage2_orpo": {
            "num_pairs": len(orpo_tokenized),
            "epochs": args.orpo_epochs,
            "micro_batch_size": orpo_mbs,
            "grad_accum": orpo_accum,
            "effective_batch_size": orpo_mbs * orpo_accum,
            "learning_rate": args.orpo_lr,
            "beta": args.orpo_beta,
            "optimizer_steps": orpo_opt_step,
            "supervised_tokens": orpo_supervised_tokens,
            "initial_loss": round(orpo_losses[0], 4) if orpo_losses else None,
            "final_loss": round(sum(orpo_losses[-5:]) / max(1, len(orpo_losses[-5:])), 4) if orpo_losses else None,
            "final_log_odds_margin": round(
                sum(orpo_margins[-10:]) / max(1, len(orpo_margins[-10:])), 4
            )
            if orpo_margins
            else None,
            "final_preference_accuracy_pct": round(
                100.0 * sum(orpo_accs[-10:]) / max(1, len(orpo_accs[-10:])), 1
            )
            if orpo_accs
            else None,
            "duration_sec": orpo_duration_sec,
        },
        "total_duration_sec": round(time.time() - t_start, 2),
        "package_versions": installed_package_versions(),
        "history": history,
    }
    metrics_path = args.output_dir / "training_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[train] Saved LoRA adapter to {adapter_dir} and metrics to {metrics_path}")


if __name__ == "__main__":
    main()
