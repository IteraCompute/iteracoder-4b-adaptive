"""Deterministic 36-Task Before-vs-After Benchmark Suite for `IteraCoder-4B-Adaptive`.

Evaluates both capability accuracy and `<think>` token efficiency across 36 frozen tasks
(strictly disjoint from training data):
  1. `tool_use` (12 tasks: 6 fast single-step + 6 deep multi-tool / nested schema tasks)
  2. `python_swe` (12 tasks: 4 fast concise helpers + 8 deep SWE bug-fixes & algorithms,
     verified via isolated Python subprocess unit-test assertions)
  3. `algo_reasoning` (12 tasks: 4 fast quantitative checks + 8 deep multi-step systems/algo math)

Records per-category Pass@1 / accuracy, mean `<think>` tokens (`fast` vs `deep` tiers),
format closure compliance, and wall-clock single-request latency.
"""

from __future__ import annotations

import argparse
import gc
import json
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from common import estimate_model_bf16_gib, render_qwen35_messages, should_use_4bit


@dataclass(frozen=True)
class EvalTask:
    task_id: str
    category: str  # "tool_use" | "python_swe" | "algo_reasoning"
    tier: str  # "fast" | "deep"
    prompt: str
    tools: list[dict[str, Any]] | None = None
    expected_tool: str | None = None
    expected_args: dict[str, Any] | None = None
    test_code: str | None = None
    expected_number: str | None = None


def build_benchmark_suite() -> list[EvalTask]:
    tasks: list[EvalTask] = [
        # ==================== 1. TOOL USE (12 tasks: 6 fast, 6 deep) ====================
        EvalTask(
            task_id="tool_fast_01",
            category="tool_use",
            tier="fast",
            prompt="Get the current weather in Zurich in celsius.",
            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": "fetch_weather",
                        "description": "Fetch current weather for a city.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "city": {"type": "string"},
                                "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                            },
                            "required": ["city", "unit"],
                        },
                    },
                }
            ],
            expected_tool="fetch_weather",
            expected_args={"city": "Zurich", "unit": "celsius"},
        ),
        EvalTask(
            task_id="tool_fast_02",
            category="tool_use",
            tier="fast",
            prompt="Cancel CI pipeline run `98412` in repository `iteracompute/vllm-kernels`.",
            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": "cancel_ci_run",
                        "description": "Cancel a running CI workflow by numeric run ID.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "repo": {"type": "string"},
                                "run_id": {"type": "integer"},
                            },
                            "required": ["repo", "run_id"],
                        },
                    },
                }
            ],
            expected_tool="cancel_ci_run",
            expected_args={"repo": "iteracompute/vllm-kernels", "run_id": 98412},
        ),
        EvalTask(
            task_id="tool_fast_03",
            category="tool_use",
            tier="fast",
            prompt="Scale deployment `kv-router` in namespace `inference-eu` to 6 replicas.",
            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": "scale_k8s_deployment",
                        "description": "Set replica count on a Kubernetes deployment.",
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
                }
            ],
            expected_tool="scale_k8s_deployment",
            expected_args={"deployment": "kv-router", "namespace": "inference-eu", "replicas": 6},
        ),
        EvalTask(
            task_id="tool_fast_04",
            category="tool_use",
            tier="fast",
            prompt="Look up DNS AAAA records for `edge.iteracompute.com`.",
            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": "dns_lookup",
                        "description": "Query DNS records for a hostname.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "hostname": {"type": "string"},
                                "record_type": {"type": "string"},
                            },
                            "required": ["hostname", "record_type"],
                        },
                    },
                }
            ],
            expected_tool="dns_lookup",
            expected_args={"hostname": "edge.iteracompute.com", "record_type": "AAAA"},
        ),
        EvalTask(
            task_id="tool_fast_05",
            category="tool_use",
            tier="fast",
            prompt="Delete expired Redis cache keys matching prefix `sess:v1:*` in database index 3.",
            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": "purge_redis_prefix",
                        "description": "Purge Redis keys matching a prefix pattern.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "pattern": {"type": "string"},
                                "db_index": {"type": "integer"},
                            },
                            "required": ["pattern", "db_index"],
                        },
                    },
                }
            ],
            expected_tool="purge_redis_prefix",
            expected_args={"pattern": "sess:v1:*", "db_index": 3},
        ),
        EvalTask(
            task_id="tool_fast_06",
            category="tool_use",
            tier="fast",
            prompt="Download object `checkpoints/r32/adapter.safetensors` from bucket `ml-artifacts-ap`.",
            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": "download_blob",
                        "description": "Download an object from cloud object storage.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "bucket": {"type": "string"},
                                "object_key": {"type": "string"},
                            },
                            "required": ["bucket", "object_key"],
                        },
                    },
                }
            ],
            expected_tool="download_blob",
            expected_args={"bucket": "ml-artifacts-ap", "object_key": "checkpoints/r32/adapter.safetensors"},
        ),
        EvalTask(
            task_id="tool_deep_01",
            category="tool_use",
            tier="deep",
            prompt=(
                "We need to roll back production traffic because error rates spiked on canary v2.4.0. "
                "Do NOT delete the canary deployment; instead shift 100% of traffic on service `chat-gateway` "
                "in region `us-west-2` back to revision `v2.3.8` with audit reason `canary_5xx_spike`."
            ),
            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": "delete_service_revision",
                        "description": "Permanently delete a deployed service revision.",
                        "parameters": {
                            "type": "object",
                            "properties": {"service": {"type": "string"}, "revision": {"type": "string"}},
                            "required": ["service", "revision"],
                        },
                    },
                },
                {
                    "type": "function",
                    "function": {
                        "name": "set_traffic_weights",
                        "description": "Update revision traffic percentage routing on a regional service.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "service": {"type": "string"},
                                "region": {"type": "string"},
                                "target_revision": {"type": "string"},
                                "weight_percent": {"type": "integer"},
                                "audit_reason": {"type": "string"},
                            },
                            "required": ["service", "region", "target_revision", "weight_percent", "audit_reason"],
                        },
                    },
                },
            ],
            expected_tool="set_traffic_weights",
            expected_args={
                "service": "chat-gateway",
                "region": "us-west-2",
                "target_revision": "v2.3.8",
                "weight_percent": 100,
                "audit_reason": "canary_5xx_spike",
            },
        ),
        EvalTask(
            task_id="tool_deep_02",
            category="tool_use",
            tier="deep",
            prompt=(
                "A customer on Enterprise plan needs a read-only API token scoped strictly to `models:read` and "
                "`usage:read`, expiring in 90 days, bound to organization `org_8841`."
            ),
            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": "create_admin_key",
                        "description": "Issue an unrestricted organization administrator key.",
                        "parameters": {
                            "type": "object",
                            "properties": {"org_id": {"type": "string"}},
                            "required": ["org_id"],
                        },
                    },
                },
                {
                    "type": "function",
                    "function": {
                        "name": "issue_scoped_api_token",
                        "description": "Issue a scoped API token with explicit permissions and TTL.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "org_id": {"type": "string"},
                                "scopes": {"type": "array", "items": {"type": "string"}},
                                "ttl_days": {"type": "integer"},
                                "read_only": {"type": "boolean"},
                            },
                            "required": ["org_id", "scopes", "ttl_days", "read_only"],
                        },
                    },
                },
            ],
            expected_tool="issue_scoped_api_token",
            expected_args={
                "org_id": "org_8841",
                "scopes": ["models:read", "usage:read"],
                "ttl_days": 90,
                "read_only": True,
            },
        ),
        EvalTask(
            task_id="tool_deep_03",
            category="tool_use",
            tier="deep",
            prompt=(
                "Schedule a GPU benchmark job on 4x `H100_80GB` GPUs running image `nvcr.io/vllm:0.9.1` with "
                "FP8 KV cache enabled, batch size 64, and priority `high`."
            ),
            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": "submit_gpu_benchmark",
                        "description": "Submit a distributed GPU inference benchmark job.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "gpu_type": {"type": "string"},
                                "gpu_count": {"type": "integer"},
                                "image": {"type": "string"},
                                "batch_size": {"type": "integer"},
                                "fp8_kv_cache": {"type": "boolean"},
                                "priority": {"type": "string", "enum": ["low", "normal", "high"]},
                            },
                            "required": ["gpu_type", "gpu_count", "image", "batch_size", "fp8_kv_cache", "priority"],
                        },
                    },
                }
            ],
            expected_tool="submit_gpu_benchmark",
            expected_args={
                "gpu_type": "H100_80GB",
                "gpu_count": 4,
                "image": "nvcr.io/vllm:0.9.1",
                "batch_size": 64,
                "fp8_kv_cache": True,
                "priority": "high",
            },
        ),
        EvalTask(
            task_id="tool_deep_04",
            category="tool_use",
            tier="deep",
            prompt=(
                "Create a composite database index named `idx_events_tenant_ts` on table `billing_events` "
                "covering columns `tenant_id` and `created_at` concurrently without locking writes."
            ),
            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": "drop_table_index",
                        "description": "Drop an index from a SQL table.",
                        "parameters": {
                            "type": "object",
                            "properties": {"index_name": {"type": "string"}},
                            "required": ["index_name"],
                        },
                    },
                },
                {
                    "type": "function",
                    "function": {
                        "name": "create_sql_index",
                        "description": "Create an index on a SQL table.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "table": {"type": "string"},
                                "index_name": {"type": "string"},
                                "columns": {"type": "array", "items": {"type": "string"}},
                                "concurrently": {"type": "boolean"},
                            },
                            "required": ["table", "index_name", "columns", "concurrently"],
                        },
                    },
                },
            ],
            expected_tool="create_sql_index",
            expected_args={
                "table": "billing_events",
                "index_name": "idx_events_tenant_ts",
                "columns": ["tenant_id", "created_at"],
                "concurrently": True,
            },
        ),
        EvalTask(
            task_id="tool_deep_05",
            category="tool_use",
            tier="deep",
            prompt=(
                "Query p99 latency metrics for service `speculative-decoder` between `2026-12-08T00:00:00Z` "
                "and `2026-12-08T06:00:00Z` grouped by `gpu_pool` at a 5-minute step."
            ),
            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": "query_timeseries_quantile",
                        "description": "Query latency quantile metrics over a UTC window.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "service": {"type": "string"},
                                "quantile": {"type": "number"},
                                "start_utc": {"type": "string"},
                                "end_utc": {"type": "string"},
                                "group_by": {"type": "string"},
                                "step_minutes": {"type": "integer"},
                            },
                            "required": ["service", "quantile", "start_utc", "end_utc", "group_by", "step_minutes"],
                        },
                    },
                }
            ],
            expected_tool="query_timeseries_quantile",
            expected_args={
                "service": "speculative-decoder",
                "quantile": 0.99,
                "start_utc": "2026-12-08T00:00:00Z",
                "end_utc": "2026-12-08T06:00:00Z",
                "group_by": "gpu_pool",
                "step_minutes": 5,
            },
        ),
        EvalTask(
            task_id="tool_deep_06",
            category="tool_use",
            tier="deep",
            prompt=(
                "Apply a surgical text patch to `src/quant/fp4.py` replacing `group_size = 64` with "
                "`group_size = 16` and run unit tests right after patching."
            ),
            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": "apply_code_edit",
                        "description": "Replace an exact target snippet in a file and optionally run tests.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "file_path": {"type": "string"},
                                "old_text": {"type": "string"},
                                "new_text": {"type": "string"},
                                "run_tests": {"type": "boolean"},
                            },
                            "required": ["file_path", "old_text", "new_text", "run_tests"],
                        },
                    },
                }
            ],
            expected_tool="apply_code_edit",
            expected_args={
                "file_path": "src/quant/fp4.py",
                "old_text": "group_size = 64",
                "new_text": "group_size = 16",
                "run_tests": True,
            },
        ),
        # ==================== 2. PYTHON / SWE CODING (12 tasks: 4 fast, 8 deep) ====================
        EvalTask(
            task_id="code_fast_01",
            category="python_swe",
            tier="fast",
            prompt=(
                "Write a Python function `dedupe_preserve_order(items: list) -> list` that removes duplicate "
                "hashable elements while preserving their first-seen order. Return Python code in a ```python block."
            ),
            test_code=(
                "assert dedupe_preserve_order([3, 1, 3, 2, 1, 4]) == [3, 1, 2, 4]\n"
                "assert dedupe_preserve_order([]) == []\n"
                "assert dedupe_preserve_order(['a', 'b', 'a']) == ['a', 'b']\n"
            ),
        ),
        EvalTask(
            task_id="code_fast_02",
            category="python_swe",
            tier="fast",
            prompt=(
                "Write a Python function `parse_kv_lines(text: str) -> dict[str, str]` that parses `KEY=VALUE` "
                "lines, ignoring blank lines and lines starting with `#`, stripping whitespace around keys and values, "
                "and splitting only on the first `=` per line. Return code in a ```python block."
            ),
            test_code=(
                "sample = '''\\n# comment\\nHOST = 0.0.0.0\\nTOKEN=abc=123=xyz\\n   \\nPORT=8080\\n'''\n"
                "assert parse_kv_lines(sample) == {'HOST': '0.0.0.0', 'TOKEN': 'abc=123=xyz', 'PORT': '8080'}\n"
            ),
        ),
        EvalTask(
            task_id="code_fast_03",
            category="python_swe",
            tier="fast",
            prompt=(
                "Write a Python function `flatten_once(nested: list[list]) -> list` that flattens exactly one "
                "level of list nesting (do not recursively flatten inner sub-lists). Return code in a ```python block."
            ),
            test_code=(
                "assert flatten_once([[1, 2], [3, [4, 5]], []]) == [1, 2, 3, [4, 5]]\n"
                "assert flatten_once([]) == []\n"
            ),
        ),
        EvalTask(
            task_id="code_fast_04",
            category="python_swe",
            tier="fast",
            prompt=(
                "Write a Python function `camel_to_snake(name: str) -> str` that converts `HTTPResponseCode` to "
                "`http_response_code` and `getUserId` to `get_user_id`. Return code in a ```python block."
            ),
            test_code=(
                "assert camel_to_snake('getUserId') == 'get_user_id'\n"
                "assert camel_to_snake('HTTPResponseCode') == 'http_response_code'\n"
                "assert camel_to_snake('already_snake') == 'already_snake'\n"
            ),
        ),
        EvalTask(
            task_id="code_deep_01",
            category="python_swe",
            tier="deep",
            prompt=(
                "Fix the bug in this interval merger and return the corrected function `merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]` "
                "in a ```python block. Overlapping or touching intervals (`[1, 3]` and `[3, 5]`) must merge into `[1, 5]`, "
                "and negative coordinates or unsorted inputs must work:\n"
                "```python\n"
                "def merge_intervals(intervals):\n"
                "    out = [intervals[0]]\n"
                "    for s, e in intervals[1:]:\n"
                "        if s < out[-1][1]:\n"
                "            out[-1] = (out[-1][0], e)\n"
                "        else:\n"
                "            out.append((s, e))\n"
                "    return out\n"
                "```"
            ),
            test_code=(
                "assert merge_intervals([]) == []\n"
                "assert merge_intervals([(5, 7), (-3, 1), (1, 4), (0, 2)]) == [(-3, 4), (5, 7)]\n"
                "assert merge_intervals([(1, 10), (2, 5)]) == [(1, 10)]\n"
            ),
        ),
        EvalTask(
            task_id="code_deep_02",
            category="python_swe",
            tier="deep",
            prompt=(
                "Fix the bug in `TokenBucket` below and return the corrected class in a ```python block. "
                "Bug report: `consume` resets fractional refill progress whenever `consume` returns `False`, "
                "and allows tokens to exceed `capacity` after idle periods:\n"
                "```python\n"
                "class TokenBucket:\n"
                "    def __init__(self, capacity: float, rate_per_sec: float, now: float = 0.0):\n"
                "        self.capacity = capacity\n"
                "        self.rate = rate_per_sec\n"
                "        self.tokens = capacity\n"
                "        self.last_ts = now\n"
                "    def consume(self, amount: float, now: float) -> bool:\n"
                "        self.tokens += (now - self.last_ts) * self.rate\n"
                "        self.last_ts = now\n"
                "        if self.tokens >= amount:\n"
                "            self.tokens -= amount\n"
                "            return True\n"
                "        self.tokens = 0.0\n"
                "        return False\n"
                "```"
            ),
            test_code=(
                "tb = TokenBucket(10.0, 2.0, now=0.0)\n"
                "assert tb.consume(10.0, now=0.0) is True\n"
                "assert tb.consume(5.0, now=1.5) is False\n"
                "assert abs(tb.tokens - 3.0) < 1e-6\n"
                "assert tb.consume(5.0, now=2.6) is True\n"
                "assert tb.consume(10.0, now=100.0) is True\n"
                "assert abs(tb.tokens - 0.0) < 1e-6\n"
            ),
        ),
        EvalTask(
            task_id="code_deep_03",
            category="python_swe",
            tier="deep",
            prompt=(
                "Implement `topological_order(num_nodes: int, edges: list[tuple[int, int]]) -> list[int]` "
                "for directed edges `u -> v` (`0 <= u, v < num_nodes`). If a cycle exists, raise `ValueError`. "
                "When multiple nodes have zero in-degree, break ties by choosing the smallest node ID first "
                "(lexicographically smallest topological ordering). Return code in a ```python block."
            ),
            test_code=(
                "assert topological_order(4, [(0, 2), (1, 2), (2, 3)]) == [0, 1, 2, 3]\n"
                "assert topological_order(3, [(2, 0), (1, 0)]) == [1, 2, 0]\n"
                "try:\n"
                "    topological_order(3, [(0, 1), (1, 2), (2, 0)])\n"
                "    assert False, 'Expected ValueError on cycle'\n"
                "except ValueError:\n"
                "    pass\n"
            ),
        ),
        EvalTask(
            task_id="code_deep_04",
            category="python_swe",
            tier="deep",
            prompt=(
                "Implement `sliding_window_max(nums: list[int], k: int) -> list[int]` in O(n) time returning "
                "the maximum of every contiguous window of length `k` (return `[]` if `nums` is empty; raise "
                "`ValueError` if `k <= 0` or `k > len(nums)` when `nums` is non-empty). Return code in a ```python block."
            ),
            test_code=(
                "assert sliding_window_max([1, 3, -1, -3, 5, 3, 6, 7], 3) == [3, 3, 5, 5, 6, 7]\n"
                "assert sliding_window_max([], 3) == []\n"
                "assert sliding_window_max([4, 2], 1) == [4, 2]\n"
            ),
        ),
        EvalTask(
            task_id="code_deep_05",
            category="python_swe",
            tier="deep",
            prompt=(
                "Implement `compare_semver(a: str, b: str) -> int` comparing semantic versions `MAJOR.MINOR.PATCH` "
                "with optional pre-release suffix `-alpha.1` (ignoring `+build` metadata). Per SemVer 2.0: "
                "a normal version has higher precedence than a pre-release (`1.0.0 > 1.0.0-rc.1`); dot-separated "
                "pre-release identifiers are compared numerically if both are digits (`rc.10 > rc.2`), else ASCII. "
                "Return `-1` if `a < b`, `0` if equal, `1` if `a > b` in a ```python block."
            ),
            test_code=(
                "assert compare_semver('1.2.10', '1.2.2') == 1\n"
                "assert compare_semver('1.0.0-alpha.2', '1.0.0-alpha.10') == -1\n"
                "assert compare_semver('1.0.0-rc.1', '1.0.0') == -1\n"
                "assert compare_semver('2.1.0+2026', '2.1.0+9999') == 0\n"
            ),
        ),
        EvalTask(
            task_id="code_deep_06",
            category="python_swe",
            tier="deep",
            prompt=(
                "Implement `min_meeting_rooms(intervals: list[tuple[int, int]]) -> int` returning the minimum "
                "number of concurrent rooms needed for half-open intervals `[start, end)` (so `(0, 10)` and "
                "`(10, 20)` can share the same room). Return code in a ```python block."
            ),
            test_code=(
                "assert min_meeting_rooms([]) == 0\n"
                "assert min_meeting_rooms([(0, 30), (5, 10), (15, 20)]) == 2\n"
                "assert min_meeting_rooms([(0, 10), (10, 20), (20, 30)]) == 1\n"
            ),
        ),
        EvalTask(
            task_id="code_deep_07",
            category="python_swe",
            tier="deep",
            prompt=(
                "Fix `LRUCache` so both `get(key)` (returning `-1` on miss) and `put(key, value)` mark the key "
                "as most-recently used and evict the least-recently used key when exceeding `capacity >= 1`. "
                "Return the complete `LRUCache` class in a ```python block."
            ),
            test_code=(
                "c = LRUCache(2)\n"
                "c.put(1, 10)\n"
                "c.put(2, 20)\n"
                "assert c.get(1) == 10\n"
                "c.put(3, 30)\n"
                "assert c.get(2) == -1\n"
                "c.put(4, 40)\n"
                "assert c.get(1) == -1\n"
                "assert c.get(3) == 30 and c.get(4) == 40\n"
            ),
        ),
        EvalTask(
            task_id="code_deep_08",
            category="python_swe",
            tier="deep",
            prompt=(
                "Implement `are_brackets_valid(code: str) -> bool` checking balanced `()`, `[]`, `{}` in a source "
                "string while ignoring any bracket characters inside single-quoted `'...'` or double-quoted `\"...\"` "
                "string literals (properly handling backslash-escaped quotes like `'\\\"'` or `\"\\\"\"`). "
                "Return code in a ```python block."
            ),
            test_code=(
                "assert are_brackets_valid('fn(\"[not a bracket]\", {1: (2, 3)})') is True\n"
                "assert are_brackets_valid('fn(\"escaped \\\\\" ) quote\", [1, 2])') is True\n"
                "assert are_brackets_valid('fn([1, 2)') is False\n"
            ),
        ),
        # ==================== 3. ALGORITHMIC & SYSTEMS REASONING (12 tasks: 4 fast, 8 deep) ====================
        EvalTask(
            task_id="math_fast_01",
            category="algo_reasoning",
            tier="fast",
            prompt="A matrix of shape `[4096, 2048]` is stored in BF16 (2 bytes per element). How many MiB (`1024^2` bytes) does it occupy? End with `FINAL_ANSWER: <number>`.",
            expected_number="16",
        ),
        EvalTask(
            task_id="math_fast_02",
            category="algo_reasoning",
            tier="fast",
            prompt="What is `(2^13 - 2^10) / 128`? End with `FINAL_ANSWER: <number>`.",
            expected_number="56",
        ),
        EvalTask(
            task_id="math_fast_03",
            category="algo_reasoning",
            tier="fast",
            prompt="An API processes 240 requests per minute with an average of 750 tokens per request. How many tokens per second is that? End with `FINAL_ANSWER: <number>`.",
            expected_number="3000",
        ),
        EvalTask(
            task_id="math_fast_04",
            category="algo_reasoning",
            tier="fast",
            prompt="How many edges does a complete undirected simple graph with 16 vertices have? End with `FINAL_ANSWER: <number>`.",
            expected_number="120",
        ),
        EvalTask(
            task_id="math_deep_01",
            category="algo_reasoning",
            tier="deep",
            prompt=(
                "A 32-layer Transformer uses Grouped-Query Attention with 4 KV heads and head dimension 128 on "
                "all 32 layers, storing K and V in FP8 (1 byte per value). For a batch of 8 sequences each of "
                "length 4096 tokens, how many MiB (`1024^2` bytes) of KV cache are required? "
                "End with `FINAL_ANSWER: <number>`."
            ),
            expected_number="1024",
        ),
        EvalTask(
            task_id="math_deep_02",
            category="algo_reasoning",
            tier="deep",
            prompt=(
                "In speculative decoding with draft length gamma = 4, suppose every drafted token is independently "
                "accepted with probability 0.8, and the target verification pass always produces 1 extra bonus token. "
                "What is the expected number of tokens generated per target verification step, rounded to 4 decimal "
                "places? End with `FINAL_ANSWER: <number>`."
            ),
            expected_number="3.3616",
        ),
        EvalTask(
            task_id="math_deep_03",
            category="algo_reasoning",
            tier="deep",
            prompt=(
                "An NVFP4 weight matrix of shape `[4096, 4096]` packs 2 FP4 values per uint8 byte, stores one "
                "FP8 (1-byte) block scale per 16 elements, and one FP32 (4-byte) global tensor scale. "
                "How many total bytes does this quantized tensor occupy? End with `FINAL_ANSWER: <number>`."
            ),
            expected_number="9437188",
        ),
        EvalTask(
            task_id="math_deep_04",
            category="algo_reasoning",
            tier="deep",
            prompt=(
                "80% of a training step's runtime can be parallelized infinitely while 20% is strictly serial. "
                "If we parallelize the 80% portion across 16 GPUs with zero communication overhead, what is the "
                "overall speedup factor (exact decimal)? End with `FINAL_ANSWER: <number>`."
            ),
            expected_number="4",
        ),
        EvalTask(
            task_id="math_deep_05",
            category="algo_reasoning",
            tier="deep",
            prompt=(
                "How many distinct paths exist on a grid from `(0, 0)` to `(6, 6)` moving only right (`+x`) or "
                "up (`+y`) that DO NOT pass through the blocked cell `(3, 3)`? End with `FINAL_ANSWER: <number>`."
            ),
            expected_number="524",
        ),
        EvalTask(
            task_id="math_deep_06",
            category="algo_reasoning",
            tier="deep",
            prompt=(
                "Find the remainder when `7^2026` is divided by `100`. End with `FINAL_ANSWER: <number>`."
            ),
            expected_number="49",
        ),
        EvalTask(
            task_id="math_deep_07",
            category="algo_reasoning",
            tier="deep",
            prompt=(
                "A prefix cache achieves a 75% hit rate with 4 ms lookup latency; the remaining 25% misses take "
                "64 ms to recompute prefill. What is the effective average prefill latency in milliseconds? "
                "End with `FINAL_ANSWER: <number>`."
            ),
            expected_number="19",
        ),
        EvalTask(
            task_id="math_deep_08",
            category="algo_reasoning",
            tier="deep",
            prompt=(
                "A LoRA adapter of rank `r = 32` is attached to 200 linear matrices each of shape `[2560, 2560]`. "
                "How many million trainable parameters (`parameters / 10^6`, exact decimal) does the LoRA adapter introduce? "
                "End with `FINAL_ANSWER: <number>`."
            ),
            expected_number="32.768",
        ),
    ]
    return tasks


TOOL_CALL_RE = re.compile(
    r"<tool_call>\s*<function=([A-Za-z0-9_.-]+)>(.*?)</function>\s*</tool_call>",
    re.DOTALL,
)
PARAM_RE = re.compile(r"<parameter=([A-Za-z0-9_.-]+)>\s*(.*?)\s*</parameter>", re.DOTALL)
PYTHON_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
FINAL_NUM_RE = re.compile(r"(?:FINAL_ANSWER\s*:\s*|\\boxed\{)\s*([+-]?\d+(?:\.\d+)?)")


def coerce_param_value(raw_val: str, expected_val: Any) -> Any:
    txt = raw_val.strip()
    if isinstance(expected_val, bool):
        if txt.lower() in {"true", "1"}:
            return True
        if txt.lower() in {"false", "0"}:
            return False
        return txt
    if isinstance(expected_val, int) and not isinstance(expected_val, bool):
        try:
            return int(txt)
        except Exception:
            return txt
    if isinstance(expected_val, float):
        try:
            return float(txt)
        except Exception:
            return txt
    if isinstance(expected_val, (list, dict)):
        try:
            return json.loads(txt)
        except Exception:
            return txt
    return txt.strip("\"'")


def grade_tool_task(answer_body: str, task: EvalTask) -> tuple[bool, str]:
    m = TOOL_CALL_RE.search(answer_body)
    if not m:
        return False, "missing_<tool_call>_block"
    fn_name = m.group(1).strip()
    if fn_name != task.expected_tool:
        return False, f"wrong_function:{fn_name}"
    raw_params = {pm.group(1).strip(): pm.group(2) for pm in PARAM_RE.finditer(m.group(2))}
    exp = task.expected_args or {}
    for k, exp_v in exp.items():
        if k not in raw_params:
            return False, f"missing_param:{k}"
        got_v = coerce_param_value(raw_params[k], exp_v)
        if isinstance(exp_v, float) and isinstance(got_v, (int, float)):
            if abs(float(got_v) - exp_v) > 1e-6:
                return False, f"mismatch:{k}={got_v!r}!={exp_v!r}"
        elif got_v != exp_v:
            return False, f"mismatch:{k}={got_v!r}!={exp_v!r}"
    return True, "ok"


def grade_python_task(answer_body: str, task: EvalTask) -> tuple[bool, str]:
    blocks = PYTHON_FENCE_RE.findall(answer_body)
    code = blocks[-1].strip() if blocks else answer_body.strip()
    if not code:
        return False, "empty_code"
    script = f"{code}\n\n{task.test_code}\nprint('PASS_OK')\n"
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", script],
            capture_output=True,
            text=True,
            timeout=5.0,
        )
    except subprocess.TimeoutExpired:
        return False, "timeout"
    if proc.returncode == 0 and "PASS_OK" in proc.stdout:
        return True, "ok"
    err_tail = (proc.stderr or proc.stdout or "failed").strip().splitlines()[-1:]
    return False, f"exec_error:{err_tail[0] if err_tail else 'failed'}"


def grade_math_task(answer_body: str, task: EvalTask) -> tuple[bool, str]:
    if not answer_body.strip():
        return False, "empty_answer_after_think"
    matches = FINAL_NUM_RE.findall(answer_body)
    if matches:
        cand = matches[-1]
    else:
        nums = re.findall(r"(?<![A-Za-z0-9_])([+-]?\d+(?:\.\d+)?)(?![A-Za-z0-9_])", answer_body.replace(",", ""))
        if not nums:
            return False, "no_number_found"
        cand = nums[-1]
    try:
        ok = abs(float(cand) - float(task.expected_number or "0")) <= 1e-3
        return ok, (f"ok:{cand}" if ok else f"wrong:{cand}!={task.expected_number}")
    except Exception:
        return False, f"parse_err:{cand}"


def split_think_and_answer(generated_text: str, tokenizer: Any) -> tuple[str, str, int, bool]:
    """Split generated output (starting right after prompt `<think>\\n`) into `(think_text, answer_body, think_tokens, closed)`."""
    cleaned = generated_text
    for stop_tok in ("<|im_end|>", "<|endoftext|>"):
        if stop_tok in cleaned:
            cleaned = cleaned.split(stop_tok)[0]

    if "</think>" in cleaned:
        think_part, answer_part = cleaned.split("</think>", 1)
        think_tok_cnt = len(tokenizer.encode(think_part, add_special_tokens=False)) if think_part else 0
        return think_part, answer_part.strip(), think_tok_cnt, True
    # Unclosed thinking hit max_new_tokens
    think_tok_cnt = len(tokenizer.encode(cleaned, add_special_tokens=False))
    return cleaned, "", think_tok_cnt, False


def evaluate_model(
    model_source: str,
    output_json: Path,
    *,
    max_new_tokens: int = 768,
    label: str = "",
    load_in_4bit: str = "auto",
) -> dict[str, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    try:
        from transformers import AutoModelForImageTextToText
    except ImportError:  # pragma: no cover
        AutoModelForImageTextToText = None

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    cc_major = torch.cuda.get_device_properties(0).major if torch.cuda.is_available() else 8
    vram_gib = (
        torch.cuda.get_device_properties(0).total_memory / (1024**3)
        if torch.cuda.is_available()
        else 0.0
    )
    if torch.cuda.is_available():
        dtype = torch.bfloat16 if cc_major >= 8 else torch.float16
        if cc_major < 8:
            max_new_tokens = min(max_new_tokens, 512)
    else:
        dtype = torch.float32

    model_size_gib = estimate_model_bf16_gib(model_source, label)
    use_4bit = (
        should_use_4bit(load_in_4bit, model_size_gib=model_size_gib, vram_gib=vram_gib, mode="eval")
        if torch.cuda.is_available()
        else False
    )
    tokenizer = AutoTokenizer.from_pretrained(model_source, trust_remote_code=True)

    attn_impl = "sdpa"
    try:
        import flash_attn  # noqa: F401

        attn_impl = "flash_attention_2"
    except Exception:
        attn_impl = "sdpa"

    loader_cls = AutoModelForImageTextToText if AutoModelForImageTextToText is not None else AutoModelForCausalLM
    if use_4bit:
        from transformers import BitsAndBytesConfig

        print(f"[eval] Loading {model_source} in NF4 4-bit mode ({model_size_gib:.1f} GiB BF16 on {vram_gib:.1f} GiB GPU).")
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
            llm_int8_skip_modules=["visual", "lm_head", "mtp"],
        )
        try:
            model = loader_cls.from_pretrained(
                model_source,
                quantization_config=bnb_cfg,
                device_map={"": 0},
                dtype=dtype,
                attn_implementation=attn_impl,
                trust_remote_code=True,
            )
        except TypeError:
            model = loader_cls.from_pretrained(
                model_source,
                quantization_config=bnb_cfg,
                device_map={"": 0},
                torch_dtype=dtype,
                attn_implementation=attn_impl,
                trust_remote_code=True,
            )
    else:
        try:
            model = loader_cls.from_pretrained(
                model_source,
                dtype=dtype,
                attn_implementation=attn_impl,
                trust_remote_code=True,
            )
        except TypeError:
            model = loader_cls.from_pretrained(
                model_source,
                torch_dtype=dtype,
                attn_implementation=attn_impl,
                trust_remote_code=True,
            )
        model.to(device)
    model.eval()

    if torch.cuda.is_available() and dtype == torch.float16 and not use_4bit:
        with torch.inference_mode():
            probe_ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long, device=device)
            probe_out = model(input_ids=probe_ids, use_cache=False)
            if not torch.isfinite(probe_out.logits).all():
                print("[eval] FP16 probe non-finite on SM75; falling back to BF16.")
                dtype = torch.bfloat16
                model.to(dtype=torch.bfloat16)
            else:
                print("[eval] Using native FP16 Tensor Cores on SM75 GPU.")
            del probe_out
        torch.cuda.empty_cache()

    eos_candidates: set[int] = set()
    if isinstance(tokenizer.eos_token_id, int):
        eos_candidates.add(tokenizer.eos_token_id)
    for tok_str in ("<|im_end|>", "<|endoftext|>"):
        tid = tokenizer.convert_tokens_to_ids(tok_str)
        if isinstance(tid, int) and tid >= 0:
            eos_candidates.add(tid)
    eos_ids = sorted(eos_candidates)

    suite = build_benchmark_suite()
    records: list[dict[str, Any]] = []

    for idx, task in enumerate(suite, start=1):
        msgs = [
            {
                "role": "system",
                "content": "You are an autonomous software engineering and tool-use assistant.",
            },
            {"role": "user", "content": task.prompt},
        ]
        prompt_text = render_qwen35_messages(
            msgs,
            tools=task.tools,
            add_generation_prompt=True,
            enable_thinking=True,
        )
        enc = tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False)
        input_ids = enc["input_ids"].to(device)
        attention_mask = enc["attention_mask"].to(device)
        prompt_len = input_ids.shape[1]

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.inference_mode():
            out_ids = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                eos_token_id=eos_ids,
                pad_token_id=tokenizer.pad_token_id or eos_ids[0],
                use_cache=True,
            )
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        latency_sec = time.perf_counter() - t0

        gen_ids = out_ids[0, prompt_len:]
        total_gen_tokens = int(gen_ids.numel())
        gen_text = tokenizer.decode(gen_ids, skip_special_tokens=False)
        _, answer_body, think_tokens, closed_ok = split_think_and_answer(gen_text, tokenizer)

        if task.category == "tool_use":
            passed, note = grade_tool_task(answer_body, task)
        elif task.category == "python_swe":
            passed, note = grade_python_task(answer_body, task)
        else:
            passed, note = grade_math_task(answer_body, task)

        records.append(
            {
                "task_id": task.task_id,
                "category": task.category,
                "tier": task.tier,
                "passed": passed,
                "note": note,
                "think_closed": closed_ok,
                "think_tokens": think_tokens,
                "total_gen_tokens": total_gen_tokens,
                "latency_sec": round(latency_sec, 3),
            }
        )
        print(
            f"[eval {label or Path(model_source).name}] ({idx:02d}/{len(suite)}) {task.task_id} "
            f"[{task.tier}] pass={passed} think_tok={think_tokens} gen_tok={total_gen_tokens} "
            f"lat={latency_sec:.2f}s ({note})"
        )

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    def avg(vals: list[float]) -> float:
        return sum(vals) / max(1, len(vals))

    cat_acc: dict[str, float] = {}
    for cat in ("tool_use", "python_swe", "algo_reasoning"):
        sub = [r for r in records if r["category"] == cat]
        cat_acc[cat] = round(100.0 * avg([1.0 if r["passed"] else 0.0 for r in sub]), 2)

    tier_think: dict[str, float] = {}
    tier_acc: dict[str, float] = {}
    for tier in ("fast", "deep"):
        sub = [r for r in records if r["tier"] == tier]
        tier_think[tier] = round(avg([float(r["think_tokens"]) for r in sub]), 2)
        tier_acc[tier] = round(100.0 * avg([1.0 if r["passed"] else 0.0 for r in sub]), 2)

    summary = {
        "model_source": str(model_source),
        "label": label,
        "eval_precision": f"nf4_4bit_{dtype}" if use_4bit else str(dtype),
        "num_tasks": len(records),
        "max_new_tokens": max_new_tokens,
        "overall_accuracy_pct": round(100.0 * avg([1.0 if r["passed"] else 0.0 for r in records]), 2),
        "think_closure_rate_pct": round(100.0 * avg([1.0 if r["think_closed"] else 0.0 for r in records]), 2),
        "category_accuracy_pct": cat_acc,
        "tier_accuracy_pct": tier_acc,
        "mean_think_tokens": round(avg([float(r["think_tokens"]) for r in records]), 2),
        "tier_mean_think_tokens": tier_think,
        "mean_total_gen_tokens": round(avg([float(r["total_gen_tokens"]) for r in records]), 2),
        "mean_latency_sec": round(avg([float(r["latency_sec"]) for r in records]), 3),
        "records": records,
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return summary


def compare_evaluations(base_json: Path, after_json: Path, output_json: Path) -> dict[str, Any]:
    base = json.loads(base_json.read_text(encoding="utf-8"))
    after = json.loads(after_json.read_text(encoding="utf-8"))

    think_red = 100.0 * (1.0 - (after["mean_think_tokens"] / max(1.0, base["mean_think_tokens"])))
    fast_red = 100.0 * (
        1.0 - (after["tier_mean_think_tokens"]["fast"] / max(1.0, base["tier_mean_think_tokens"]["fast"]))
    )
    deep_red = 100.0 * (
        1.0 - (after["tier_mean_think_tokens"]["deep"] / max(1.0, base["tier_mean_think_tokens"]["deep"]))
    )
    speedup_x = base["mean_latency_sec"] / max(0.01, after["mean_latency_sec"])

    comp = {
        "overall_accuracy_delta_pp": round(after["overall_accuracy_pct"] - base["overall_accuracy_pct"], 2),
        "tool_use_accuracy_delta_pp": round(
            after["category_accuracy_pct"]["tool_use"] - base["category_accuracy_pct"]["tool_use"], 2
        ),
        "python_swe_accuracy_delta_pp": round(
            after["category_accuracy_pct"]["python_swe"] - base["category_accuracy_pct"]["python_swe"], 2
        ),
        "algo_reasoning_accuracy_delta_pp": round(
            after["category_accuracy_pct"]["algo_reasoning"] - base["category_accuracy_pct"]["algo_reasoning"], 2
        ),
        "think_token_reduction_pct": round(think_red, 2),
        "fast_tier_think_token_reduction_pct": round(fast_red, 2),
        "deep_tier_think_token_reduction_pct": round(deep_red, 2),
        "mean_latency_speedup_x": round(speedup_x, 2),
    }
    payload = {
        "benchmark_suite": "IteraCoder-36-Deterministic-Eval-v1",
        "num_tasks": base["num_tasks"],
        "comparison_summary": comp,
        "base_model": base,
        "finetuned_model": after,
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[compare] Summary: {json.dumps(comp, ensure_ascii=False)}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Base vs IteraCoder-4B-Adaptive on 36 frozen tasks.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="Evaluate a single checkpoint.")
    p_run.add_argument("--model", type=str, required=True)
    p_run.add_argument("--output", type=Path, required=True)
    p_run.add_argument("--max-new-tokens", type=int, default=768)
    p_run.add_argument("--label", type=str, default="")
    p_run.add_argument("--load-in-4bit", choices=("auto", "always", "never"), default="auto")

    p_cmp = sub.add_parser("compare", help="Compare base vs fine-tuned evaluation JSONs.")
    p_cmp.add_argument("--base-json", type=Path, required=True)
    p_cmp.add_argument("--after-json", type=Path, required=True)
    p_cmp.add_argument("--output", type=Path, required=True)

    args = parser.parse_args()
    if args.cmd == "run":
        evaluate_model(
            model_source=args.model,
            output_json=args.output,
            max_new_tokens=args.max_new_tokens,
            label=args.label,
            load_in_4bit=args.load_in_4bit,
        )
    elif args.cmd == "compare":
        compare_evaluations(args.base_json, args.after_json, args.output)


if __name__ == "__main__":
    main()
