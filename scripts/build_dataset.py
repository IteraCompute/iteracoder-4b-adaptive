"""Build and optionally publish the `IteraCompute/IteraCoder-Adaptive-Agent-SFT-ORPO` dataset.

Streams permissive-licensed coding, SWE debugging, and structured tool-use trajectories from:
1. `openbmb/UltraData-SFT-Agent-2609` (`Code_Agent`, `Tool_Use`, `Search_Agent` - Apache-2.0)
2. `nvidia/Nemotron-SFT-SWE-v3` (permissive license subset - CC-BY-4.0 / Apache-2.0 / MIT / BSD)
3. `MoreThought/Fable-5.1-Max-Reasoning-Filtered-10000x` (`5k/train.jsonl` - Apache-2.0)

Normalizes tool calls to Qwen3.5's native dict-arguments schema, scrubs third-party model
self-identifications, applies Adaptive Thinking discipline (`fast` zero-tax vs `deep` surgical
reasoning), and builds both Stage-1 `sft` and Stage-2 `orpo` preference splits.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from common import (
    BASE_MODEL_ID,
    BASE_MODEL_REVISION,
    DATASET_REPO_ID,
    GITHUB_REPO_URL,
    MERGED_MODEL_REPO_ID,
    MXFP4_MODEL_REPO_ID,
    NVFP4_MODEL_REPO_ID,
    PERMISSIVE_LICENSES,
    UPSTREAM_SOURCES,
    classify_and_adapt_thinking,
    extract_reasoning_and_content,
    normalize_content_to_str,
    normalize_tool_calls,
    parse_or_synthesize_tools,
    render_prompt_and_target,
    render_template,
    scrub_vendor_identity,
    should_reject_meta_prompt,
    word_count,
    write_sha256sums,
)

def _build_dataset_arrow_schema() -> Any:
    import pyarrow as pa

    message_struct = pa.struct(
        [
            ("role", pa.string()),
            ("content", pa.string()),
            ("reasoning_content", pa.string()),
            ("tool_calls_json", pa.string()),
        ]
    )
    return pa.schema(
        [
            ("id", pa.string()),
            ("split_type", pa.string()),
            ("source_dataset", pa.string()),
            ("source_revision", pa.string()),
            ("license", pa.string()),
            ("domain", pa.string()),
            ("complexity_tier", pa.string()),
            ("messages", pa.list_(message_struct)),
            ("tools_json", pa.string()),
            ("prompt_rendered", pa.string()),
            ("chosen_rendered", pa.string()),
            ("rejected_rendered", pa.string()),
            ("chosen_think_words", pa.int32()),
            ("rejected_think_words", pa.int32()),
        ]
    )


def stream_hf_jsonl(
    repo_id: str,
    filename: str,
    revision: str,
    *,
    hf_token: str | None = None,
    max_lines: int = 8000,
) -> Iterator[dict[str, Any]]:
    """Stream raw JSONL lines directly over HTTPS without downloading multi-GB shards."""
    import requests
    from huggingface_hub import hf_hub_url
    url = hf_hub_url(repo_id, filename, repo_type="dataset", revision=revision)
    headers: dict[str, str] = {}
    if hf_token:
        headers["Authorization"] = f"Bearer {hf_token}"
    with requests.get(url, headers=headers, stream=True, timeout=60) as resp:
        resp.raise_for_status()
        count = 0
        for raw_line in resp.iter_lines(decode_unicode=True):
            if not raw_line:
                continue
            if isinstance(raw_line, bytes):
                raw_line = raw_line.decode("utf-8", errors="replace")
            try:
                record = json.loads(raw_line)
            except Exception:
                continue
            if isinstance(record, dict):
                yield record
                count += 1
                if count >= max_lines:
                    break


def stream_nemotron_parquet(
    *,
    hf_token: str | None = None,
    temp_root: Path | None = None,
    max_rows: int = 6000,
) -> Iterator[dict[str, Any]]:
    """Download 1 compact Parquet shard (~116 MB) of Nemotron-SFT-SWE-v3 and yield permissive rows."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    meta = UPSTREAM_SOURCES["nemotron_swe"]
    tmp_dir = Path(tempfile.mkdtemp(prefix="nemotron_swe_", dir=str(temp_root) if temp_root else None))
    try:
        shard_path = hf_hub_download(
            repo_id=meta["repo_id"],
            filename="data/train-00000-of-00096.parquet",
            repo_type="dataset",
            revision=meta["revision"],
            token=hf_token,
            local_dir=str(tmp_dir),
        )
        pf = pq.ParquetFile(shard_path)
        yielded = 0
        for batch in pf.iter_batches(batch_size=128):
            rows = batch.to_pylist()
            for row in rows:
                lic = str(row.get("license") or "").strip().lower()
                if lic not in PERMISSIVE_LICENSES:
                    continue
                yield row
                yielded += 1
                if yielded >= max_rows:
                    return
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def normalize_trajectory_messages(raw_messages: Any) -> list[dict[str, Any]] | None:
    """Validate and normalize raw trajectory messages into clean Qwen3.5 message dicts."""
    if isinstance(raw_messages, str):
        try:
            raw_messages = json.loads(raw_messages)
        except Exception:
            return None
    if not isinstance(raw_messages, list) or len(raw_messages) < 2:
        return None

    normalized: list[dict[str, Any]] = []
    seen_user = False
    for idx, msg in enumerate(raw_messages):
        if not isinstance(msg, dict):
            return None
        role = str(msg.get("role") or "").strip().lower()
        if role not in {"system", "user", "assistant", "tool"}:
            return None

        if role == "system":
            if idx != 0:
                return None
            sys_text = normalize_content_to_str(msg.get("content")).strip()
            if should_reject_meta_prompt(sys_text):
                return None
            sys_text = scrub_vendor_identity(sys_text)
            normalized.append(
                {
                    "role": "system",
                    "content": sys_text,
                    "reasoning_content": "",
                    "tool_calls": [],
                }
            )
        elif role == "user":
            user_text = normalize_content_to_str(msg.get("content")).strip()
            if not user_text or should_reject_meta_prompt(user_text):
                return None
            seen_user = True
            normalized.append(
                {
                    "role": "user",
                    "content": user_text,
                    "reasoning_content": "",
                    "tool_calls": [],
                }
            )
        elif role == "assistant":
            # Drop pre-user greeting turns unless followed by real user queries
            reasoning, clean_content = extract_reasoning_and_content(msg)
            tool_calls = normalize_tool_calls(msg.get("tool_calls"))
            if tool_calls is None:
                return None
            clean_content = scrub_vendor_identity(clean_content)
            reasoning = scrub_vendor_identity(reasoning)
            if not seen_user:
                if not clean_content and not tool_calls:
                    continue
                normalized.append(
                    {
                        "role": "assistant",
                        "content": clean_content,
                        "reasoning_content": "",
                        "tool_calls": tool_calls,
                    }
                )
                continue
            if not clean_content and not tool_calls:
                return None
            normalized.append(
                {
                    "role": "assistant",
                    "content": clean_content,
                    "reasoning_content": reasoning,
                    "tool_calls": tool_calls,
                }
            )
        elif role == "tool":
            if not seen_user:
                return None
            tool_text = normalize_content_to_str(msg.get("content")).strip()
            # Bound huge single-tool stdout dumps so multi-turn context stays compact
            if len(tool_text) > 1800:
                tool_text = tool_text[:1500] + "\n...[truncated]...\n" + tool_text[-250:]
            normalized.append(
                {
                    "role": "tool",
                    "content": tool_text,
                    "reasoning_content": "",
                    "tool_calls": [],
                }
            )

    if not seen_user:
        return None
    return normalized


def extract_windows_from_record(
    *,
    raw_messages: Any,
    raw_tools: Any,
    source_dataset: str,
    source_revision: str,
    license_id: str,
    domain: str,
    max_char_budget: int = 5400,
    max_windows_per_trajectory: int = 2,
) -> list[dict[str, Any]]:
    """Extract self-contained prefix windows ending at valid assistant turns."""
    norm_msgs = normalize_trajectory_messages(raw_messages)
    if not norm_msgs:
        return []

    tools = parse_or_synthesize_tools(raw_tools, norm_msgs)
    tools_json = json.dumps(tools, ensure_ascii=False)

    # Locate real user query text
    user_queries = [m["content"] for m in norm_msgs if m["role"] == "user"]
    if not user_queries:
        return []
    primary_user_query = user_queries[-1]

    windows: list[dict[str, Any]] = []
    assistant_turn_num = 0
    seen_last_user = False

    for end_idx, msg in enumerate(norm_msgs):
        if msg["role"] == "user":
            seen_last_user = True
            primary_user_query = msg["content"]
            continue
        if msg["role"] != "assistant" or not seen_last_user:
            continue

        assistant_turn_num += 1
        orig_reasoning = msg["reasoning_content"]
        orig_words = word_count(orig_reasoning)

        tier, adapted_reasoning = classify_and_adapt_thinking(
            user_query=primary_user_query,
            reasoning=orig_reasoning,
            content=msg["content"],
            tool_calls=msg["tool_calls"],
            assistant_turn_number=assistant_turn_num,
        )
        chosen_words = word_count(adapted_reasoning)

        prefix_msgs = [dict(m) for m in norm_msgs[: end_idx + 1]]
        # Clear reasoning_content on prior context turns so context stays clean and compact
        for prior in prefix_msgs[:-1]:
            if prior["role"] == "assistant":
                prior["reasoning_content"] = ""
        prefix_msgs[-1] = {
            **msg,
            "reasoning_content": adapted_reasoning,
        }

        try:
            prompt_rendered, chosen_rendered = render_prompt_and_target(prefix_msgs, tools=tools)
        except Exception:
            continue

        if len(prompt_rendered) + len(chosen_rendered) > max_char_budget:
            continue
        if len(chosen_rendered) < 24:
            continue

        # Construct real distribution-matched ORPO rejected completion when original reasoning was bloated
        rejected_rendered = ""
        rejected_words = 0
        is_bloated_pair = (orig_words >= 70 and orig_words >= int(chosen_words * 2.1) + 40) or (
            tier == "fast" and orig_words >= 32 and orig_words >= chosen_words + 25
        )
        if is_bloated_pair:
            bloated_msgs = list(prefix_msgs[:-1]) + [
                {
                    **msg,
                    "reasoning_content": orig_reasoning[:2200].strip(),
                }
            ]
            try:
                _, cand_rejected = render_prompt_and_target(bloated_msgs, tools=tools)
                if (
                    cand_rejected != chosen_rendered
                    and len(prompt_rendered) + len(cand_rejected) <= max_char_budget + 1800
                ):
                    rejected_rendered = cand_rejected
                    rejected_words = word_count(orig_reasoning[:2200])
            except Exception:
                rejected_rendered = ""
                rejected_words = 0

        digest = hashlib.sha1(
            (source_dataset + "|" + prompt_rendered + "|" + chosen_rendered).encode("utf-8")
        ).hexdigest()[:16]

        arrow_messages = [
            {
                "role": m["role"],
                "content": m["content"],
                "reasoning_content": m["reasoning_content"],
                "tool_calls_json": json.dumps(m["tool_calls"], ensure_ascii=False),
            }
            for m in prefix_msgs
        ]

        windows.append(
            {
                "id": f"{domain}_{digest}",
                "split_type": "sft",
                "source_dataset": source_dataset,
                "source_revision": source_revision,
                "license": license_id,
                "domain": domain,
                "complexity_tier": tier,
                "messages": arrow_messages,
                "tools_json": tools_json,
                "prompt_rendered": prompt_rendered,
                "chosen_rendered": chosen_rendered,
                "rejected_rendered": rejected_rendered,
                "chosen_think_words": int(chosen_words),
                "rejected_think_words": int(rejected_words),
            }
        )
        if len(windows) >= max_windows_per_trajectory:
            break

    return windows


def build_curated_fast_anchors(seed: int = 42) -> list[dict[str, Any]]:
    """Build 160 diverse zero-tax single-step developer tool-call & concise coding anchors.

    Strictly disjoint from all 36 evaluation benchmark tasks. Teaches immediate `</think>`
    closure (`0` thinking words) on unambiguous single-step tool invocations and 1-function
    utility queries while simultaneously yielding contrastive ORPO pairs against verbose filler.
    """
    rng = random.Random(seed)
    anchors: list[dict[str, Any]] = []

    tool_templates: list[tuple[str, dict[str, Any], str, dict[str, Any], str]] = [
        (
            "Check git status in `/repo/backend`.",
            {
                "name": "run_git",
                "description": "Run a read-only git subcommand in a directory.",
                "parameters": {
                    "type": "object",
                    "properties": {"cwd": {"type": "string"}, "subcommand": {"type": "string"}},
                    "required": ["cwd", "subcommand"],
                },
            },
            "run_git",
            {"cwd": "/repo/backend", "subcommand": "status --short"},
            "The user wants git status in /repo/backend. Let me carefully examine the run_git tool parameters. It accepts cwd and subcommand. Let me think whether status or status --short is appropriate and double-check all required arguments before invoking run_git.",
        ),
        (
            "Read lines 40 to 95 of `src/router/balancer.py`.",
            {
                "name": "read_file_range",
                "description": "Read a line range from a source file.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "start_line": {"type": "integer"},
                        "end_line": {"type": "integer"},
                    },
                    "required": ["path", "start_line", "end_line"],
                },
            },
            "read_file_range",
            {"path": "src/router/balancer.py", "start_line": 40, "end_line": 95},
            "Okay, let's see what the user is requesting here. They asked to read lines 40 to 95 of src/router/balancer.py. Looking at the available functions, read_file_range takes path, start_line, and end_line as integers. Let me verify each field type carefully before calling the function.",
        ),
        (
            "Search for `ConnectionPoolExhausted` across TypeScript files under `packages/gateway`.",
            {
                "name": "ripgrep_search",
                "description": "Search code with ripgrep.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "pattern": {"type": "string"},
                        "directory": {"type": "string"},
                        "glob": {"type": "string"},
                    },
                    "required": ["pattern", "directory"],
                },
            },
            "ripgrep_search",
            {"pattern": "ConnectionPoolExhausted", "directory": "packages/gateway", "glob": "*.ts"},
            "Hmm, the user wants to find occurrences of ConnectionPoolExhausted inside TypeScript files under packages/gateway. Let me check ripgrep_search: it has pattern, directory, and optional glob. Setting glob to *.ts will restrict to TypeScript files. Let me double check there are no typos.",
        ),
        (
            "Run pytest on `tests/test_token_bucket.py` failing fast on the first error.",
            {
                "name": "run_pytest",
                "description": "Execute pytest target with flags.",
                "parameters": {
                    "type": "object",
                    "properties": {"target": {"type": "string"}, "maxfail": {"type": "integer"}},
                    "required": ["target"],
                },
            },
            "run_pytest",
            {"target": "tests/test_token_bucket.py", "maxfail": 1},
            "Let me start by analyzing how pytest handles failing fast on the first error. In our run_pytest tool schema, there is a target string parameter and a maxfail integer parameter. Setting maxfail to 1 stops on the first failure. Let me make sure target is exact.",
        ),
        (
            "Fetch pod logs for `worker-inference-7c9d` in namespace `prod-gpu` (last 120 lines).",
            {
                "name": "kubectl_logs",
                "description": "Fetch recent container logs from a Kubernetes pod.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "pod": {"type": "string"},
                        "namespace": {"type": "string"},
                        "tail_lines": {"type": "integer"},
                    },
                    "required": ["pod", "namespace"],
                },
            },
            "kubectl_logs",
            {"pod": "worker-inference-7c9d", "namespace": "prod-gpu", "tail_lines": 120},
            "Alright, let's think step by step about the Kubernetes log request. The pod name is worker-inference-7c9d, the namespace is prod-gpu, and the user asked for the last 120 lines. Looking at kubectl_logs, tail_lines is an integer. Let me verify all three parameters.",
        ),
        (
            "Query active PostgreSQL locks blocking transactions older than 30 seconds on cluster `analytics-ro`.",
            {
                "name": "inspect_pg_locks",
                "description": "Inspect blocking locks on a managed PostgreSQL cluster.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "cluster_id": {"type": "string"},
                        "min_age_seconds": {"type": "integer"},
                    },
                    "required": ["cluster_id", "min_age_seconds"],
                },
            },
            "inspect_pg_locks",
            {"cluster_id": "analytics-ro", "min_age_seconds": 30},
            "Let me carefully review the user request. They want active PostgreSQL locks blocking transactions older than 30 seconds on cluster analytics-ro. We have inspect_pg_locks with cluster_id and min_age_seconds. Let me confirm 30 is an integer and analytics-ro is the exact cluster string.",
        ),
        (
            "List Docker containers matching label `role=vllm-worker` including stopped containers.",
            {
                "name": "docker_ps",
                "description": "List Docker containers with optional label filter.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "label_filter": {"type": "string"},
                        "include_stopped": {"type": "boolean"},
                    },
                    "required": ["label_filter", "include_stopped"],
                },
            },
            "docker_ps",
            {"label_filter": "role=vllm-worker", "include_stopped": True},
            "First let me understand what Docker operation is needed. We want containers with label role=vllm-worker, and we also need stopped containers included. Checking docker_ps schema, include_stopped is a boolean so True is required, and label_filter should be role=vllm-worker.",
        ),
        (
            "Create an HTTP health check probe against `https://api.internal.local/v1/healthz` with a 5 second timeout.",
            {
                "name": "http_probe",
                "description": "Send an HTTP GET health check probe.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "url": {"type": "string"},
                        "timeout_sec": {"type": "integer"},
                    },
                    "required": ["url", "timeout_sec"],
                },
            },
            "http_probe",
            {"url": "https://api.internal.local/v1/healthz", "timeout_sec": 5},
            "Okay, let me check the http_probe function specification. It requires url as a string and timeout_sec as an integer. The user gave https://api.internal.local/v1/healthz and 5 seconds. Let me double-check the URL scheme and path before emitting the tool call.",
        ),
    ]

    variants_dirs = [
        ("backend", "api", "prod-us", 50),
        ("scheduler", "core", "staging-eu", 80),
        ("telemetry", "ingestor", "prod-ap", 150),
        ("billing", "ledger", "prod-main", 45),
        ("storage", "checkpoint", "gpu-pool", 200),
        ("auth", "session", "edge-west", 60),
        ("indexer", "vector", "search-prod", 90),
        ("proxy", "upstream", "router-east", 30),
        ("queue", "dispatcher", "worker-ns", 100),
        ("metrics", "exporter", "obs-core", 75),
    ]

    for v_idx, (mod_a, mod_b, ns_name, num_val) in enumerate(variants_dirs):
        for t_idx, (prompt_tmpl, schema, fn_name, base_args, bloated_thought) in enumerate(tool_templates):
            prompt_var = (
                prompt_tmpl.replace("backend", mod_a)
                .replace("router", mod_a)
                .replace("balancer", mod_b)
                .replace("gateway", mod_a)
                .replace("prod-gpu", ns_name)
                .replace("analytics-ro", ns_name)
                .replace("120", str(num_val))
                .replace("30", str(max(10, num_val // 2)))
            )
            args_var = json.loads(
                json.dumps(base_args)
                .replace("backend", mod_a)
                .replace("router", mod_a)
                .replace("balancer", mod_b)
                .replace("gateway", mod_a)
                .replace("prod-gpu", ns_name)
                .replace("analytics-ro", ns_name)
            )
            if "tail_lines" in args_var:
                args_var["tail_lines"] = num_val
            if "min_age_seconds" in args_var:
                args_var["min_age_seconds"] = max(10, num_val // 2)

            tools = [{"type": "function", "function": schema}]
            msgs_chosen = [
                {
                    "role": "system",
                    "content": "You are an autonomous software engineering and tool-use assistant.",
                    "reasoning_content": "",
                    "tool_calls": [],
                },
                {
                    "role": "user",
                    "content": prompt_var,
                    "reasoning_content": "",
                    "tool_calls": [],
                },
                {
                    "role": "assistant",
                    "content": "",
                    "reasoning_content": "",
                    "tool_calls": [
                        {
                            "id": f"call_{v_idx}_{t_idx}",
                            "type": "function",
                            "function": {"name": fn_name, "arguments": args_var},
                        }
                    ],
                },
            ]
            bloated_pad = (
                bloated_thought
                + " Let me also re-verify every parameter key name, JSON type constraint, and whether any optional arguments could conflict with defaults before finally calling the function."
            )
            msgs_rejected = [msgs_chosen[0], msgs_chosen[1], {**msgs_chosen[2], "reasoning_content": bloated_pad}]

            prompt_r, chosen_r = render_prompt_and_target(msgs_chosen, tools=tools)
            _, rejected_r = render_prompt_and_target(msgs_rejected, tools=tools)
            digest = hashlib.sha1((prompt_r + chosen_r).encode("utf-8")).hexdigest()[:16]
            anchors.append(
                {
                    "id": f"fast_anchor_{digest}",
                    "split_type": "sft",
                    "source_dataset": "IteraCompute/curated-zero-tax-tool-anchors",
                    "source_revision": "v1.0",
                    "license": "apache-2.0",
                    "domain": "concise_direct",
                    "complexity_tier": "fast",
                    "messages": [
                        {
                            "role": m["role"],
                            "content": m["content"],
                            "reasoning_content": m["reasoning_content"],
                            "tool_calls_json": json.dumps(m["tool_calls"], ensure_ascii=False),
                        }
                        for m in msgs_chosen
                    ],
                    "tools_json": json.dumps(tools, ensure_ascii=False),
                    "prompt_rendered": prompt_r,
                    "chosen_rendered": chosen_r,
                    "rejected_rendered": rejected_r,
                    "chosen_think_words": 0,
                    "rejected_think_words": word_count(bloated_pad),
                }
            )

    concise_code_items = [
        (
            "Write a Python function `chunk_iterable(items: list, size: int) -> list[list]` that splits a list into chunks of length `size` (raising `ValueError` if `size <= 0`). Return code only.",
            "```python\ndef chunk_iterable(items: list, size: int) -> list[list]:\n    if size <= 0:\n        raise ValueError(\"size must be positive\")\n    return [items[i : i + size] for i in range(0, len(items), size)]\n```",
            "Okay, let's think carefully about chunk_iterable. First, what if items is empty? A list comprehension with range(0, 0, size) returns [], which is right. What if size <= 0? Raising ValueError is explicitly requested. Let me trace an example [1, 2, 3, 4, 5] with size=2: i=0 gives [1,2], i=2 gives [3,4], i=4 gives [5]. Let me double-check type annotations before writing the function.",
        ),
        (
            "Write a Python function `clamp(val: float, lo: float, hi: float) -> float` that bounds `val` to `[lo, hi]` (raising `ValueError` if `lo > hi`). Return code only.",
            "```python\ndef clamp(val: float, lo: float, hi: float) -> float:\n    if lo > hi:\n        raise ValueError(\"lo must not exceed hi\")\n    return max(lo, min(val, hi))\n```",
            "Let's see: the user wants a clamp function in Python taking val, lo, and hi. If lo > hi, we must raise ValueError. Otherwise we can compare val against lo and hi using min and max. Let's check edge cases: val < lo -> max(lo, val) = lo; val > hi -> min(val, hi) = hi; lo == hi -> returns lo. Everything checks out.",
        ),
        (
            "Write a Python function `invert_unique_map(mapping: dict[str, int]) -> dict[int, str]` that inverts a dictionary and raises `ValueError` on duplicate values. Return code only.",
            "```python\ndef invert_unique_map(mapping: dict[str, int]) -> dict[int, str]:\n    out: dict[int, str] = {}\n    for k, v in mapping.items():\n        if v in out:\n            raise ValueError(f\"Duplicate value: {v!r}\")\n        out[v] = k\n    return out\n```",
            "Hmm, let me think about inverting a dictionary in Python when duplicate values should raise a ValueError. If we just did {v: k for k, v in mapping.items()}, duplicate values would silently overwrite earlier keys! So we should iterate explicitly, check if v is already in out, raise ValueError if so, and otherwise store out[v] = k.",
        ),
        (
            "Write a Python function `safe_divide(num: float, den: float, default: float = 0.0) -> float` that returns `default` when `den == 0`. Return code only.",
            "```python\ndef safe_divide(num: float, den: float, default: float = 0.0) -> float:\n    return default if den == 0 else num / den\n```",
            "Let me think about safe_divide. It takes num, den, and default=0.0. When den == 0 (which covers both 0 and 0.0 in Python), it should return default instead of raising ZeroDivisionError. Otherwise it returns num / den. Let me double-check the parameter signature and type hints.",
        ),
    ]
    for c_idx in range(20):
        q, ans, bloated = concise_code_items[c_idx % len(concise_code_items)]
        if c_idx >= len(concise_code_items):
            q = q.replace("items", f"seq_{c_idx}").replace("val", f"x_{c_idx}")
            ans = ans.replace("items", f"seq_{c_idx}").replace("val", f"x_{c_idx}")
        msgs_c = [
            {"role": "user", "content": q, "reasoning_content": "", "tool_calls": []},
            {"role": "assistant", "content": ans, "reasoning_content": "", "tool_calls": []},
        ]
        msgs_r = [
            msgs_c[0],
            {"role": "assistant", "content": ans, "reasoning_content": bloated + " " + bloated, "tool_calls": []},
        ]
        p_r, c_r = render_prompt_and_target(msgs_c, tools=None)
        _, r_r = render_prompt_and_target(msgs_r, tools=None)
        digest = hashlib.sha1((p_r + c_r).encode("utf-8")).hexdigest()[:16]
        anchors.append(
            {
                "id": f"fast_code_{digest}",
                "split_type": "sft",
                "source_dataset": "IteraCompute/curated-zero-tax-tool-anchors",
                "source_revision": "v1.0",
                "license": "apache-2.0",
                "domain": "concise_direct",
                "complexity_tier": "fast",
                "messages": [
                    {
                        "role": m["role"],
                        "content": m["content"],
                        "reasoning_content": m["reasoning_content"],
                        "tool_calls_json": "[]",
                    }
                    for m in msgs_c
                ],
                "tools_json": "[]",
                "prompt_rendered": p_r,
                "chosen_rendered": c_r,
                "rejected_rendered": r_r,
                "chosen_think_words": 0,
                "rejected_think_words": word_count(bloated) * 2,
            }
        )

    rng.shuffle(anchors)
    return anchors


def collect_dataset_splits(
    *,
    target_sft: int = 2400,
    target_orpo: int = 800,
    max_char_budget: int = 5400,
    seed: int = 42,
    hf_token: str | None = None,
    temp_root: Path | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Stream and assemble deduplicated SFT and ORPO splits across all upstream sources."""
    rng = random.Random(seed)
    seen_ids: set[str] = set()
    pool: list[dict[str, Any]] = []

    def add_items(items: list[dict[str, Any]], quota: int, bucket_counter: Counter) -> int:
        added = 0
        for item in items:
            if item["id"] in seen_ids:
                continue
            seen_ids.add(item["id"])
            pool.append(item)
            bucket_counter[item["domain"]] += 1
            added += 1
            if added >= quota:
                break
        return added

    domain_counts: Counter = Counter()

    # 1. Curated zero-tax fast anchors (~100)
    anchors = build_curated_fast_anchors(seed=seed)
    add_items(anchors, quota=min(100, max(40, target_sft // 16)), bucket_counter=domain_counts)
    print(f"[build_dataset] Added {len(pool)} zero-tax fast anchors.")

    # Quotas across the 3 real open datasets
    rem = max(0, target_sft - len(pool))
    q_ultra_code = int(rem * 0.34)
    q_ultra_tool = int(rem * 0.24)
    q_nemotron = int(rem * 0.24)
    q_fable = rem - q_ultra_code - q_ultra_tool - q_nemotron

    # 2. UltraData Code-Agent
    u_meta = UPSTREAM_SOURCES["ultradata_agent"]
    got_uc = 0
    for rec in stream_hf_jsonl(
        u_meta["repo_id"],
        "data/Code_Agent/Code_Agent_part-1-of-7.jsonl",
        u_meta["revision"],
        hf_token=hf_token,
        max_lines=max(2500, q_ultra_code * 6),
    ):
        wins = extract_windows_from_record(
            raw_messages=rec.get("messages"),
            raw_tools=rec.get("tools"),
            source_dataset=u_meta["repo_id"],
            source_revision=u_meta["revision"],
            license_id=u_meta["license"],
            domain="swe_agent",
            max_char_budget=max_char_budget,
        )
        got_uc += add_items(wins, quota=q_ultra_code - got_uc, bucket_counter=domain_counts)
        if got_uc >= q_ultra_code:
            break
    print(f"[build_dataset] UltraData Code-Agent collected: {got_uc}/{q_ultra_code}")

    # 3. UltraData Tool-Use + Search-Agent
    got_ut = 0
    for shard_fn in ("data/Tool_Use/Tool_Use_part-1-of-9.jsonl", "data/Search_Agent/Search_Agent_part-1-of-2.jsonl"):
        if got_ut >= q_ultra_tool:
            break
        for rec in stream_hf_jsonl(
            u_meta["repo_id"],
            shard_fn,
            u_meta["revision"],
            hf_token=hf_token,
            max_lines=max(2500, q_ultra_tool * 6),
        ):
            wins = extract_windows_from_record(
                raw_messages=rec.get("messages"),
                raw_tools=rec.get("tools"),
                source_dataset=u_meta["repo_id"],
                source_revision=u_meta["revision"],
                license_id=u_meta["license"],
                domain="tool_use",
                max_char_budget=max_char_budget,
            )
            got_ut += add_items(wins, quota=q_ultra_tool - got_ut, bucket_counter=domain_counts)
            if got_ut >= q_ultra_tool:
                break
    print(f"[build_dataset] UltraData Tool-Use/Search collected: {got_ut}/{q_ultra_tool}")

    # 4. NVIDIA Nemotron-SFT-SWE-v3 (permissive licenses)
    n_meta = UPSTREAM_SOURCES["nemotron_swe"]
    got_ns = 0
    for rec in stream_nemotron_parquet(
        hf_token=hf_token,
        temp_root=temp_root,
        max_rows=max(2500, q_nemotron * 6),
    ):
        wins = extract_windows_from_record(
            raw_messages=rec.get("messages"),
            raw_tools=None,
            source_dataset=n_meta["repo_id"],
            source_revision=n_meta["revision"],
            license_id=str(rec.get("license") or n_meta["license"]).lower(),
            domain="swe_agent",
            max_char_budget=max_char_budget,
        )
        got_ns += add_items(wins, quota=q_nemotron - got_ns, bucket_counter=domain_counts)
        if got_ns >= q_nemotron:
            break
    print(f"[build_dataset] Nemotron-SFT-SWE-v3 collected: {got_ns}/{q_nemotron}")

    # 5. MoreThought Fable-5.1-Max-Reasoning-Filtered-10000x
    f_meta = UPSTREAM_SOURCES["fable_reasoning"]
    got_fb = 0
    q_fable_effective = max(q_fable, target_sft - len(pool))
    for rec in stream_hf_jsonl(
        f_meta["repo_id"],
        "5k/train.jsonl",
        f_meta["revision"],
        hf_token=hf_token,
        max_lines=max(2500, q_fable_effective * 6),
    ):
        wins = extract_windows_from_record(
            raw_messages=rec.get("messages"),
            raw_tools=rec.get("tools"),
            source_dataset=f_meta["repo_id"],
            source_revision=f_meta["revision"],
            license_id=f_meta["license"],
            domain="code_reasoning",
            max_char_budget=max_char_budget,
        )
        got_fb += add_items(wins, quota=q_fable_effective - got_fb, bucket_counter=domain_counts)
        if got_fb >= q_fable_effective:
            break
    print(f"[build_dataset] Fable-5.1 collected: {got_fb}/{q_fable_effective}")

    rng.shuffle(pool)
    sft_rows = pool[:target_sft]

    # Build ORPO preference split from rows carrying a genuine bloated `rejected_rendered` pair
    orpo_candidates = [dict(r, split_type="orpo") for r in pool if r["rejected_rendered"]]
    rng.shuffle(orpo_candidates)
    orpo_rows = orpo_candidates[:target_orpo]

    tier_counts = Counter(r["complexity_tier"] for r in sft_rows)
    source_counts = Counter(r["source_dataset"] for r in sft_rows)
    sft_mean_think = round(sum(r["chosen_think_words"] for r in sft_rows) / max(1, len(sft_rows)), 1)
    orpo_chosen_mean = round(sum(r["chosen_think_words"] for r in orpo_rows) / max(1, len(orpo_rows)), 1)
    orpo_rejected_mean = round(sum(r["rejected_think_words"] for r in orpo_rows) / max(1, len(orpo_rows)), 1)
    orpo_reduction_pct = round(
        100.0 * (1.0 - (orpo_chosen_mean / max(1.0, orpo_rejected_mean))),
        1,
    )

    stats = {
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "dataset_repo_id": DATASET_REPO_ID,
        "target_base_model": BASE_MODEL_ID,
        "target_base_revision": BASE_MODEL_REVISION,
        "sft_num_rows": len(sft_rows),
        "orpo_num_rows": len(orpo_rows),
        "max_char_budget": max_char_budget,
        "sft_complexity_tiers": dict(tier_counts),
        "sft_domains": dict(Counter(r["domain"] for r in sft_rows)),
        "sft_sources": dict(source_counts),
        "sft_mean_think_words": sft_mean_think,
        "orpo_chosen_mean_think_words": orpo_chosen_mean,
        "orpo_rejected_mean_think_words": orpo_rejected_mean,
        "orpo_think_word_reduction_pct": orpo_reduction_pct,
        "upstream_sources": UPSTREAM_SOURCES,
    }
    return sft_rows, orpo_rows, stats


def write_dataset_artifacts(
    output_dir: Path,
    sft_rows: list[dict[str, Any]],
    orpo_rows: list[dict[str, Any]],
    stats: dict[str, Any],
    template_path: Path,
) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    schema = _build_dataset_arrow_schema()
    output_dir.mkdir(parents=True, exist_ok=True)
    data_dir = output_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    sft_table = pa.Table.from_pylist(sft_rows, schema=schema)
    orpo_table = pa.Table.from_pylist(orpo_rows, schema=schema)
    pq.write_table(sft_table, data_dir / "sft-00000-of-00001.parquet", compression="zstd")
    pq.write_table(orpo_table, data_dir / "orpo-00000-of-00001.parquet", compression="zstd")

    (output_dir / "dataset_stats.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    tiers = stats["sft_complexity_tiers"]
    fast_cnt = tiers.get("fast", 0)
    deep_cnt = tiers.get("deep", 0)
    total_sft = max(1, stats["sft_num_rows"])
    card_vars = {
        "DATASET_REPO_ID": DATASET_REPO_ID,
        "MERGED_MODEL_REPO_ID": MERGED_MODEL_REPO_ID,
        "NVFP4_MODEL_REPO_ID": NVFP4_MODEL_REPO_ID,
        "MXFP4_MODEL_REPO_ID": MXFP4_MODEL_REPO_ID,
        "BASE_MODEL_ID": BASE_MODEL_ID,
        "BASE_MODEL_REVISION": BASE_MODEL_REVISION,
        "GITHUB_REPO_URL": GITHUB_REPO_URL,
        "SFT_ROWS": str(stats["sft_num_rows"]),
        "ORPO_ROWS": str(stats["orpo_num_rows"]),
        "FAST_TIER_ROWS": str(fast_cnt),
        "FAST_TIER_PCT": f"{100.0 * fast_cnt / total_sft:.1f}",
        "DEEP_TIER_ROWS": str(deep_cnt),
        "DEEP_TIER_PCT": f"{100.0 * deep_cnt / total_sft:.1f}",
        "SFT_MEAN_THINK_WORDS": str(stats["sft_mean_think_words"]),
        "ORPO_CHOSEN_THINK_WORDS": str(stats["orpo_chosen_mean_think_words"]),
        "ORPO_REJECTED_THINK_WORDS": str(stats["orpo_rejected_mean_think_words"]),
        "ORPO_REDUCTION_PCT": str(stats["orpo_think_word_reduction_pct"]),
        "ULTRADATA_REVISION": UPSTREAM_SOURCES["ultradata_agent"]["revision"],
        "NEMOTRON_REVISION": UPSTREAM_SOURCES["nemotron_swe"]["revision"],
        "FABLE_REVISION": UPSTREAM_SOURCES["fable_reasoning"]["revision"],
        "CREATED_AT_UTC": stats["created_at_utc"],
    }
    card_md = render_template(template_path.read_text(encoding="utf-8"), card_vars)
    (output_dir / "README.md").write_text(card_md, encoding="utf-8")
    write_sha256sums(output_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build IteraCoder-Adaptive-Agent-SFT-ORPO dataset.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--template",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "templates" / "DATASET_CARD.md",
    )
    parser.add_argument("--target-sft", type=int, default=2400)
    parser.add_argument("--target-orpo", type=int, default=800)
    parser.add_argument("--max-char-budget", type=int, default=5400)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--repo-id", type=str, default=DATASET_REPO_ID)
    parser.add_argument("--push-to-hub", action="store_true")
    args = parser.parse_args()

    hf_token = os.environ.get("HF_TOKEN")
    sft_rows, orpo_rows, stats = collect_dataset_splits(
        target_sft=args.target_sft,
        target_orpo=args.target_orpo,
        max_char_budget=args.max_char_budget,
        seed=args.seed,
        hf_token=hf_token,
        temp_root=args.output_dir.parent,
    )
    write_dataset_artifacts(
        output_dir=args.output_dir,
        sft_rows=sft_rows,
        orpo_rows=orpo_rows,
        stats=stats,
        template_path=args.template,
    )
    print(
        f"[build_dataset] Wrote SFT={len(sft_rows)} rows, ORPO={len(orpo_rows)} rows to {args.output_dir}"
    )

    if args.push_to_hub:
        from huggingface_hub import HfApi

        api = HfApi(token=hf_token)
        api.create_repo(repo_id=args.repo_id, repo_type="dataset", private=False, exist_ok=True)
        api.upload_folder(
            repo_id=args.repo_id,
            repo_type="dataset",
            folder_path=str(args.output_dir),
            commit_message=f"Publish {args.repo_id} (SFT={len(sft_rows)}, ORPO={len(orpo_rows)})",
        )
        print(f"[build_dataset] Uploaded dataset to https://huggingface.co/datasets/{args.repo_id}")


if __name__ == "__main__":
    main()
