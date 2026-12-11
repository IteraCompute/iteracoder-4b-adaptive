"""Offline unit & integration tests for the IteraCoder-4B-Adaptive pipeline."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from build_dataset import build_curated_fast_anchors, extract_windows_from_record  # noqa: E402
from common import (  # noqa: E402
    LORA_TARGET_REGEX,
    classify_and_adapt_thinking,
    extract_reasoning_and_content,
    normalize_tool_calls,
    parse_or_synthesize_tools,
    render_prompt_and_target,
    render_qwen35_messages,
    render_template,
    scrub_vendor_identity,
    write_sha256sums,
)
from eval_benchmark import (  # noqa: E402
    build_benchmark_suite,
    grade_math_task,
    grade_python_task,
    grade_tool_task,
)
from merge_lora_preserve_vlm_mtp import (  # noqa: E402
    finalize_bf16_release_metadata,
    merge_checkpoint_shards,
)
from train_sft_orpo import (  # noqa: E402
    compute_chunked_sequence_nll,
    compute_orpo_loss_from_nlls,
)


def test_lora_regex_strictly_targets_language_linears_only() -> None:
    pat = re.compile(LORA_TARGET_REGEX)
    must_match = [
        "model.language_model.layers.0.linear_attn.in_proj_qkv",
        "model.language_model.layers.0.linear_attn.in_proj_z",
        "model.language_model.layers.0.linear_attn.out_proj",
        "model.language_model.layers.3.self_attn.q_proj",
        "model.language_model.layers.3.self_attn.k_proj",
        "model.language_model.layers.3.self_attn.v_proj",
        "model.language_model.layers.3.self_attn.o_proj",
        "model.language_model.layers.31.mlp.gate_proj",
        "model.language_model.layers.31.mlp.up_proj",
        "model.language_model.layers.31.mlp.down_proj",
    ]
    must_skip = [
        "model.visual.blocks.0.attn.qkv",
        "model.visual.merger.linear_fc1",
        "mtp.layers.0.self_attn.q_proj",
        "mtp.layers.0.mlp.gate_proj",
        "mtp.fc",
        "model.language_model.embed_tokens",
        "model.language_model.layers.0.linear_attn.in_proj_a",
        "model.language_model.layers.0.linear_attn.in_proj_b",
        "model.language_model.layers.0.linear_attn.conv1d",
    ]
    for name in must_match:
        assert pat.match(name), f"Expected match for {name}"
    for name in must_skip:
        assert not pat.match(name), f"Expected skip for {name}"


def test_vendor_scrub_and_tool_call_normalization() -> None:
    scrubbed = scrub_vendor_identity(
        "You are Codex, based on GPT-5. You are running as a coding agent in the Codex CLI on a user's computer."
    )
    assert "Codex" not in scrubbed
    assert "GPT-5" not in scrubbed

    raw_tc = json.dumps(
        [
            {
                "id": "c1",
                "type": "function",
                "function": {"name": "execute_bash", "arguments": '{"command": "ls -la", "timeout": 10}'},
            }
        ]
    )
    norm_tc = normalize_tool_calls(raw_tc)
    assert norm_tc is not None
    assert norm_tc[0]["function"]["name"] == "execute_bash"
    assert norm_tc[0]["function"]["arguments"] == {"command": "ls -la", "timeout": 10}
    assert normalize_tool_calls('[{"function": {"name": "bad", "arguments": "{broken"}}]') is None

    reasoning, clean = extract_reasoning_and_content(
        {"content": "<thought>\nCheck files first.\n</thought>\nDone."}
    )
    assert reasoning == "Check files first."
    assert clean == "Done."


def test_qwen35_chat_template_prefix_invariance_and_tool_synthesis() -> None:
    raw_messages = [
        {"role": "system", "content": "You are OpenHands agent, a helpful AI assistant."},
        {"role": "user", "content": "Inspect `/workspace`."},
        {
            "role": "assistant",
            "content": "",
            "reasoning_content": "Let me start by understanding the workspace layout. " * 12,
            "tool_calls": '[{"id": "t1", "function": {"name": "execute_bash", "arguments": "{\\"command\\": \\"ls -la /workspace\\"}"}}]',
        },
        {"role": "tool", "content": "README.md\nsrc/"},
        {
            "role": "assistant",
            "content": "The workspace contains `README.md` and `src/`.",
            "reasoning_content": "Okay, I see README.md and src/.",
        },
    ]
    wins = extract_windows_from_record(
        raw_messages=raw_messages,
        raw_tools=None,
        source_dataset="nvidia/Nemotron-SFT-SWE-v3",
        source_revision="3f73de64c1fe928a8f538fe45ccc10c228cc4c6a",
        license_id="apache-2.0",
        domain="swe_agent",
    )
    assert len(wins) == 2
    first_win = wins[0]
    assert first_win["complexity_tier"] == "fast"
    assert first_win["chosen_think_words"] == 0
    assert first_win["rejected_rendered"] != ""
    assert "<tools>" in first_win["prompt_rendered"]
    assert "<tool_call>\n<function=execute_bash>\n<parameter=command>\nls -la /workspace\n</parameter>\n</function>\n</tool_call><|im_end|>\n" in first_win["chosen_rendered"]

    # Verify prompt + target equals full render
    tools = parse_or_synthesize_tools(None, [{"tool_calls": normalize_tool_calls(raw_messages[2]["tool_calls"])}])
    msgs_check = [
        {"role": "user", "content": "List files"},
        {
            "role": "assistant",
            "content": "",
            "reasoning_content": "",
            "tool_calls": normalize_tool_calls(raw_messages[2]["tool_calls"]),
        },
    ]
    p, t = render_prompt_and_target(msgs_check, tools=tools)
    assert p + t == render_qwen35_messages(msgs_check, tools=tools)


def test_chunked_nll_matches_reference_cross_entropy_and_orpo_gradient() -> None:
    torch.manual_seed(7)
    bsz, seq_len, vocab = 2, 70, 128
    logits_a = torch.randn(bsz, seq_len, vocab, requires_grad=True)
    logits_b = logits_a.detach().clone().requires_grad_(True)
    labels = torch.randint(0, vocab, (bsz, seq_len))
    labels[:, :18] = -100
    labels[1, 55:] = -100

    mean_nll, nll_sum, tok_cnt = compute_chunked_sequence_nll(logits_a, labels, time_chunk=16)
    loss_chunked = nll_sum.sum() / tok_cnt.sum()
    loss_chunked.backward()

    ref_loss = F.cross_entropy(
        logits_b[:, :-1, :].contiguous().view(-1, vocab),
        labels[:, 1:].contiguous().view(-1),
        ignore_index=-100,
        reduction="mean",
    )
    ref_loss.backward()

    assert torch.allclose(loss_chunked, ref_loss, atol=1e-5)
    assert torch.allclose(logits_a.grad, logits_b.grad, atol=1e-5)

    # ORPO loss decreases when chosen NLL < rejected NLL
    good_chosen = torch.tensor([0.35, 0.40], requires_grad=True)
    bad_rejected = torch.tensor([1.40, 1.65], requires_grad=True)
    loss_good, log_or, acc = compute_orpo_loss_from_nlls(good_chosen, bad_rejected, beta=0.25)
    loss_flipped, _, acc_flipped = compute_orpo_loss_from_nlls(bad_rejected, good_chosen, beta=0.25)
    assert float(acc.item()) == 1.0
    assert float(acc_flipped.item()) == 0.0
    assert float(log_or.mean().item()) > 0.0
    assert float(loss_good.item()) < float(loss_flipped.item())


def test_surgical_safetensors_lora_merge_preserves_visual_and_mtp_bit_exact(tmp_path: Path) -> None:
    base_dir = tmp_path / "base"
    adapter_dir = tmp_path / "adapter"
    out_dir = tmp_path / "merged"
    base_dir.mkdir()
    adapter_dir.mkdir()

    torch.manual_seed(123)
    w_lm = torch.randn(32, 16, dtype=torch.bfloat16)
    w_vis = torch.randn(24, 16, dtype=torch.bfloat16)
    w_mtp = torch.randn(32, 16, dtype=torch.bfloat16)
    w_gate_a = torch.randn(8, 16, dtype=torch.bfloat16)

    save_file(
        {
            "model.language_model.layers.0.mlp.gate_proj.weight": w_lm,
            "model.language_model.layers.0.linear_attn.in_proj_a.weight": w_gate_a,
        },
        str(base_dir / "model.safetensors-00001-of-00002.safetensors"),
    )
    save_file(
        {
            "model.visual.blocks.0.attn.proj.weight": w_vis,
            "mtp.layers.0.mlp.gate_proj.weight": w_mtp,
        },
        str(base_dir / "model.safetensors-00002-of-00002.safetensors"),
    )
    index = {
        "metadata": {"total_size": 0},
        "weight_map": {
            "model.language_model.layers.0.mlp.gate_proj.weight": "model.safetensors-00001-of-00002.safetensors",
            "model.language_model.layers.0.linear_attn.in_proj_a.weight": "model.safetensors-00001-of-00002.safetensors",
            "model.visual.blocks.0.attn.proj.weight": "model.safetensors-00002-of-00002.safetensors",
            "mtp.layers.0.mlp.gate_proj.weight": "model.safetensors-00002-of-00002.safetensors",
        },
    }
    (base_dir / "model.safetensors.index.json").write_text(json.dumps(index), encoding="utf-8")
    (base_dir / "config.json").write_text('{"model_type": "qwen3_5"}', encoding="utf-8")
    (base_dir / "chat_template.jinja").write_text("{{ messages }}", encoding="utf-8")

    lora_a = torch.randn(4, 16, dtype=torch.bfloat16)
    lora_b = torch.randn(32, 4, dtype=torch.bfloat16)
    save_file(
        {
            "base_model.model.model.language_model.layers.0.mlp.gate_proj.lora_A.weight": lora_a,
            "base_model.model.model.language_model.layers.0.mlp.gate_proj.lora_B.weight": lora_b,
        },
        str(adapter_dir / "adapter_model.safetensors"),
    )
    (adapter_dir / "adapter_config.json").write_text(
        json.dumps({"r": 4, "lora_alpha": 8}),
        encoding="utf-8",
    )

    summary = merge_checkpoint_shards(
        base_model_dir=base_dir,
        adapter_dir=adapter_dir,
        output_dir=out_dir,
        device="cpu",
    )
    assert summary["total_tensors"] == 4
    assert summary["merged_language_linear_tensors"] == 1
    assert summary["preserved_visual_tensors_bit_exact"] == 1
    assert summary["preserved_mtp_tensors_bit_exact"] == 1

    with safe_open(str(out_dir / "model-00001-of-00002.safetensors"), framework="pt", device="cpu") as f1:
        merged_lm = f1.get_tensor("model.language_model.layers.0.mlp.gate_proj.weight")
        expected_lm = (w_lm.float() + (lora_b.float() @ lora_a.float()) * 2.0).to(torch.bfloat16)
        assert torch.equal(merged_lm, expected_lm)
        assert torch.equal(f1.get_tensor("model.language_model.layers.0.linear_attn.in_proj_a.weight"), w_gate_a)

    with safe_open(str(out_dir / "model-00002-of-00002.safetensors"), framework="pt", device="cpu") as f2:
        assert torch.equal(f2.get_tensor("model.visual.blocks.0.attn.proj.weight"), w_vis)
        assert torch.equal(f2.get_tensor("mtp.layers.0.mlp.gate_proj.weight"), w_mtp)

    # Finalize Model Card & SHA256SUMS rendering check
    fake_train = {
        "hardware": {"gpu_name": "NVIDIA A100-SXM4-80GB", "peak_vram_gib": 14.2},
        "stage1_sft": {"num_examples": 2400, "optimizer_steps": 150, "initial_loss": 1.42, "final_loss": 0.68},
        "stage2_orpo": {
            "num_pairs": 800,
            "optimizer_steps": 100,
            "final_preference_accuracy_pct": 92.5,
            "final_log_odds_margin": 1.34,
        },
    }
    fake_eval = {
        "comparison_summary": {
            "overall_accuracy_delta_pp": 8.33,
            "tool_use_accuracy_delta_pp": 8.33,
            "python_swe_accuracy_delta_pp": 8.33,
            "algo_reasoning_accuracy_delta_pp": 8.33,
            "think_token_reduction_pct": 64.2,
            "fast_tier_think_token_reduction_pct": 88.5,
            "deep_tier_think_token_reduction_pct": 42.1,
            "mean_latency_speedup_x": 1.95,
        },
        "base_model": {
            "overall_accuracy_pct": 75.0,
            "category_accuracy_pct": {"tool_use": 75.0, "python_swe": 75.0, "algo_reasoning": 75.0},
            "mean_think_tokens": 310.0,
            "tier_mean_think_tokens": {"fast": 240.0, "deep": 355.0},
            "mean_latency_sec": 5.4,
        },
        "finetuned_model": {
            "overall_accuracy_pct": 83.33,
            "category_accuracy_pct": {"tool_use": 83.33, "python_swe": 83.33, "algo_reasoning": 83.33},
            "mean_think_tokens": 111.0,
            "tier_mean_think_tokens": {"fast": 27.6, "deep": 164.0},
            "mean_latency_sec": 2.77,
        },
    }
    tm_path = tmp_path / "training_metrics.json"
    ev_path = tmp_path / "eval_comparison.json"
    tm_path.write_text(json.dumps(fake_train), encoding="utf-8")
    ev_path.write_text(json.dumps(fake_eval), encoding="utf-8")

    finalize_bf16_release_metadata(
        merged_dir=out_dir,
        training_metrics_path=tm_path,
        eval_comparison_path=ev_path,
        card_template_path=ROOT / "templates" / "MODEL_CARD_BF16.md",
    )
    readme_txt = (out_dir / "README.md").read_text(encoding="utf-8")
    assert "{{" not in readme_txt
    assert "64.2%" in readme_txt
    sha_txt = (out_dir / "SHA256SUMS").read_text(encoding="utf-8")
    assert "model-00001-of-00002.safetensors" in sha_txt
    assert ".cache" not in sha_txt


def test_benchmark_suite_graders_and_zero_anchor_overlap() -> None:
    suite = build_benchmark_suite()
    assert len(suite) == 36
    anchors = build_curated_fast_anchors()
    anchor_prompts = {a["prompt_rendered"] for a in anchors}
    for task in suite:
        assert not any(task.prompt in ap for ap in anchor_prompts), f"Overlap detected on {task.task_id}"

    t0 = suite[0]
    ok_tool, _ = grade_tool_task(
        "<tool_call>\n<function=fetch_weather>\n<parameter=city>\nZurich\n</parameter>\n<parameter=unit>\ncelsius\n</parameter>\n</function>\n</tool_call>",
        t0,
    )
    assert ok_tool

    py_task = next(t for t in suite if t.task_id == "code_fast_01")
    ok_py, _ = grade_python_task(
        "```python\ndef dedupe_preserve_order(items: list) -> list:\n    return list(dict.fromkeys(items))\n```",
        py_task,
    )
    assert ok_py

    math_task = next(t for t in suite if t.task_id == "math_deep_02")
    ok_math, _ = grade_math_task("Expected tokens = 3.3616.\nFINAL_ANSWER: 3.3616", math_task)
    assert ok_math


def test_colab_notebook_json_and_python_syntax_valid() -> None:
    import ast

    nb_file = ROOT / "notebooks" / "01_colab_train_iteracoder_4b_adaptive_family.ipynb"
    assert nb_file.is_file()
    nb = json.loads(nb_file.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert nb["metadata"]["accelerator"] == "GPU"
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) == 7
    for idx, cell in enumerate(code_cells, start=1):
        src = "".join(cell["source"])
        ast.parse(src, filename=f"cell_{idx}.py")


def test_9b_and_2b_v2_profiles_4bit_policy_and_colab_notebook(tmp_path: Path) -> None:
    import ast
    from common import estimate_model_bf16_gib, should_use_4bit
    from run_live_colab_wave import ITERACODER_COLLECTION_SLUG, TRAIN_PROFILES

    assert ITERACODER_COLLECTION_SLUG == "IteraCompute/iteracoder-adaptive-release-family-08b-2b-4b-6b18fca94c0b2c3f98c28deb"

    p9 = TRAIN_PROFILES["train-9b"]
    assert p9["base_model_id"] == "Qwen/Qwen3.5-9B"
    assert p9["base_model_revision"] == "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
    assert p9["bf16_repo"] == "IteraCompute/IteraCoder-9B-Adaptive"
    assert p9["load_in_4bit"] == "auto"
    assert p9["min_vram_gb"] == "12"

    p2 = TRAIN_PROFILES["train-2b-v2"]
    assert p2["base_model_id"] == "Qwen/Qwen3.5-2B"
    assert p2["lora_r"] == "16"
    assert p2["lora_alpha"] == "32"
    assert float(p2["sft_lr"]) < 2.0e-4
    assert float(p2["orpo_lr"]) < 6.0e-5
    assert float(p2["orpo_beta"]) < 0.25

    # Verify model size estimation & 4-bit auto policy across T4 (15 GiB), L4 (22.5 GiB), A100 (40 GiB)
    assert estimate_model_bf16_gib(str(tmp_path / "missing"), "Qwen/Qwen3.5-9B") == 18.0
    assert estimate_model_bf16_gib(str(tmp_path / "missing"), "Qwen/Qwen3.5-4B") == 0.0
    assert should_use_4bit("auto", model_size_gib=18.0, vram_gib=15.0, mode="train") is True
    assert should_use_4bit("auto", model_size_gib=18.0, vram_gib=22.5, mode="train") is True
    assert should_use_4bit("auto", model_size_gib=18.0, vram_gib=39.5, mode="train") is False
    assert should_use_4bit("auto", model_size_gib=18.0, vram_gib=15.0, mode="eval") is True
    assert should_use_4bit("auto", model_size_gib=18.0, vram_gib=22.5, mode="eval") is False
    assert should_use_4bit("never", model_size_gib=18.0, vram_gib=15.0, mode="train") is False
    assert should_use_4bit("always", model_size_gib=4.2, vram_gib=80.0, mode="train") is True

    # Verify 02_colab_train_iteracoder_9b_and_2b_v2.ipynb structure, syntax, and zero-arrow compliance
    nb_file = ROOT / "notebooks" / "02_colab_train_iteracoder_9b_and_2b_v2.ipynb"
    assert nb_file.is_file()
    raw_text = nb_file.read_text(encoding="utf-8")
    for arrow in ("\u2192", "\u2190", "\u2191", "\u2193", "\u21d2"):
        assert arrow not in raw_text
    nb = json.loads(raw_text)
    assert nb["nbformat"] == 4
    assert nb["metadata"]["accelerator"] == "GPU"
    assert "c202236235762e1c871ad0ccb60c8ee5ba337b9a" in raw_text
    assert "15852e8c16360a2fea060d615a32b45270f8a8fc" in raw_text
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) == 4
    for idx, cell in enumerate(code_cells, start=1):
        src = "".join(cell["source"])
        ast.parse(src, filename=f"nb02_cell_{idx}.py")


def test_chunked_lm_head_nll_and_decoupled_orpo_match_reference() -> None:
    from train_sft_orpo import compute_chunked_lm_head_nll, compute_orpo_loss_from_nlls

    torch.manual_seed(7)
    lm_head = torch.nn.Linear(32, 64, bias=False)
    for p in lm_head.parameters():
        p.requires_grad_(False)

    h_ref = torch.randn(2, 17, 32, requires_grad=True)
    h_chk = h_ref.detach().clone().requires_grad_(True)
    labels = torch.randint(0, 64, (2, 17))
    labels[:, :5] = -100

    logits_ref = lm_head(h_ref)
    loss_ref = torch.nn.functional.cross_entropy(
        logits_ref[:, :-1, :].reshape(-1, 64),
        labels[:, 1:].reshape(-1),
        ignore_index=-100,
    )
    loss_ref.backward()

    _, nll_sum, tok_cnt = compute_chunked_lm_head_nll(h_chk, lm_head, labels, time_chunk=5)
    loss_chk = nll_sum.sum() / tok_cnt.sum()
    loss_chk.backward()

    assert torch.allclose(loss_ref, loss_chk, atol=1e-5)
    assert torch.allclose(h_ref.grad, h_chk.grad, atol=1e-5)

    # Verify decoupled sequential ORPO backward matches joint ORPO gradients bit-accurately
    w_joint = torch.nn.Linear(16, 16, bias=False)
    w_dec = torch.nn.Linear(16, 16, bias=False)
    w_dec.load_state_dict(w_joint.state_dict())

    xc = torch.randn(2, 10, 16)
    xr = torch.randn(2, 12, 16)
    head = torch.nn.Linear(16, 32, bias=False)
    for p in head.parameters():
        p.requires_grad_(False)
    lc = torch.randint(0, 32, (2, 10))
    lr = torch.randint(0, 32, (2, 12))

    # Joint ORPO
    c_nll_j, _, _ = compute_chunked_lm_head_nll(w_joint(xc), head, lc, time_chunk=4)
    r_nll_j, _, _ = compute_chunked_lm_head_nll(w_joint(xr), head, lr, time_chunk=4)
    loss_j, _, _ = compute_orpo_loss_from_nlls(c_nll_j, r_nll_j, beta=0.20)
    (loss_j / 4.0).backward()

    # Decoupled sequential ORPO
    with torch.no_grad():
        r_det, _, _ = compute_chunked_lm_head_nll(w_dec(xr), head, lr, time_chunk=4)
    c_nll_d, _, _ = compute_chunked_lm_head_nll(w_dec(xc), head, lc, time_chunk=4)
    c_leaf = c_nll_d.detach().float().requires_grad_(True)
    r_leaf = r_det.detach().float().requires_grad_(True)
    loss_d, _, _ = compute_orpo_loss_from_nlls(c_leaf, r_leaf, beta=0.20)
    dL_dc, dL_dr = torch.autograd.grad(loss_d / 4.0, (c_leaf, r_leaf))
    (c_nll_d.float() * dL_dc).sum().backward()
    r_nll_d, _, _ = compute_chunked_lm_head_nll(w_dec(xr), head, lr, time_chunk=4)
    (r_nll_d.float() * dL_dr).sum().backward()

    assert torch.allclose(loss_j, loss_d, atol=1e-6)
    assert torch.allclose(w_joint.weight.grad, w_dec.weight.grad, atol=1e-5)



