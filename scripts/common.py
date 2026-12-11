"""Shared constants, Qwen3.5 chat-template rendering, adaptive thinking normalization,
and artifact checksum utilities for the IteraCoder-4B-Adaptive release family.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import re
from pathlib import Path
from typing import Any

BASE_MODEL_ID = "Qwen/Qwen3.5-4B"
BASE_MODEL_REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"

DATASET_REPO_ID = "IteraCompute/IteraCoder-Adaptive-Agent-SFT-ORPO"
MERGED_MODEL_REPO_ID = "IteraCompute/IteraCoder-4B-Adaptive"
NVFP4_MODEL_REPO_ID = "IteraCompute/IteraCoder-4B-Adaptive-NVFP4"
MXFP4_MODEL_REPO_ID = "IteraCompute/IteraCoder-4B-Adaptive-MXFP4"
GITHUB_REPO_URL = "https://github.com/IteraCompute/iteracoder-4b-adaptive"

UPSTREAM_SOURCES: dict[str, dict[str, str]] = {
    "ultradata_agent": {
        "repo_id": "openbmb/UltraData-SFT-Agent-2609",
        "revision": "f684cc1a9f3e19f6f4929102cd9b06cc0b895b8a",
        "license": "apache-2.0",
    },
    "nemotron_swe": {
        "repo_id": "nvidia/Nemotron-SFT-SWE-v3",
        "revision": "3f73de64c1fe928a8f538fe45ccc10c228cc4c6a",
        "license": "cc-by-4.0",
    },
    "fable_reasoning": {
        "repo_id": "MoreThought/Fable-5.1-Max-Reasoning-Filtered-10000x",
        "revision": "4904ca0c09044f447aff16e4f66b6f2f53c9f702",
        "license": "apache-2.0",
    },
}

PERMISSIVE_LICENSES: frozenset[str] = frozenset(
    {
        "apache-2.0",
        "mit",
        "bsd-3-clause",
        "bsd-2-clause",
        "cc-by-4.0",
        "isc",
        "0bsd",
        "unlicense",
        "cc0-1.0",
    }
)

# Strictly target the 200 linear projection matrices in Qwen3.5-4B's 32-layer hybrid
# Gated-DeltaNet + Full-Attention language backbone. Leaves all 297 `model.visual.*`
# tensors, all 15 `mtp.*` speculative decoding tensors, Gated-DeltaNet decay gates
# (`in_proj_a`, `in_proj_b`, `conv1d`, `A_log`, `dt_bias`), norms, and embeddings untouched.
LORA_TARGET_REGEX = (
    r"^model\.language_model\.layers\.\d+\."
    r"(self_attn\.(q|k|v|o)_proj|linear_attn\.(in_proj_qkv|in_proj_z|out_proj)|mlp\.(gate|up|down)_proj)$"
)

QWEN35_TOOLS_INSTRUCTION_SUFFIX = (
    "\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
    "<tool_call>\n"
    "<function=example_function_name>\n"
    "<parameter=example_parameter_1>\n"
    "value_1\n"
    "</parameter>\n"
    "<parameter=example_parameter_2>\n"
    "This is the value for the second parameter\n"
    "that can span\n"
    "multiple lines\n"
    "</parameter>\n"
    "</function>\n"
    "</tool_call>\n\n"
    "<IMPORTANT>\n"
    "Reminder:\n"
    "- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n"
    "- Required parameters MUST be specified\n"
    "- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n"
    "- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n"
    "</IMPORTANT>"
)

META_REJECT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"fable-code training-data pipeline", re.IGNORECASE),
    re.compile(r"Wave-\d+\s+authoring-agent", re.IGNORECASE),
    re.compile(r"authoring seeds for the", re.IGNORECASE),
)

VENDOR_PERSONA_REPLACEMENTS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(
            r"You are Codex,\s*based on GPT-[0-9A-Za-z.-]+\.\s*You are running as a coding agent in the Codex CLI on a user's computer\.",
            re.IGNORECASE,
        ),
        "You are an autonomous software engineering and coding agent running on the user's computer.",
    ),
    (
        re.compile(r"You are Codex,\s*based on GPT-[0-9A-Za-z.-]+\.", re.IGNORECASE),
        "You are an autonomous software engineering and coding agent.",
    ),
    (
        re.compile(r"You are OpenHands agent,\s*a helpful AI assistant", re.IGNORECASE),
        "You are an autonomous software engineering agent, a helpful AI assistant",
    ),
    (
        re.compile(r"\bOpenHands agent\b", re.IGNORECASE),
        "software engineering agent",
    ),
    (
        re.compile(r"You are Claude(?:\s+Code)?(?:,\s*made by Anthropic)?\.?", re.IGNORECASE),
        "You are an autonomous software engineering and tool-use assistant.",
    ),
    (
        re.compile(r"You are ChatGPT,\s*a large language model trained by OpenAI\.?", re.IGNORECASE),
        "You are a helpful reasoning, coding, and tool-use assistant.",
    ),
)

FAST_DIRECT_TOOL_NAMES: frozenset[str] = frozenset(
    {
        "ls",
        "list_dir",
        "list_directory",
        "read_file",
        "view_file",
        "open_file",
        "cat",
        "pwd",
        "get_weather",
        "get_current_weather",
        "get_time",
        "calculate",
        "search",
        "web_search",
        "find_user",
        "get_user_details",
        "get_order_details",
        "get_reservation_details",
    }
)

FILLER_PREFIX_RE = re.compile(
    r"^(?:Okay,?\s*|Alright,?\s*|Hmm,?\s*|Well,?\s*|Let's see\.?\s*|Let me start by understanding[^.]*\.\s*|First,?\s*let me think about what the user is asking[^.]*\.\s*)+",
    re.IGNORECASE,
)

THINK_TAG_RE = re.compile(r"<(?:think|thought)>\s*(.*?)\s*</(?:think|thought)>", re.DOTALL | re.IGNORECASE)


def should_reject_meta_prompt(text: str) -> bool:
    return any(pat.search(text) for pat in META_REJECT_PATTERNS)


def scrub_vendor_identity(text: str) -> str:
    cleaned = text
    for pat, repl in VENDOR_PERSONA_REPLACEMENTS:
        cleaned = pat.sub(repl, cleaned)
    return cleaned


def word_count(text: str) -> int:
    if not text or not text.strip():
        return 0
    return len(re.findall(r"\S+", text))


def normalize_content_to_str(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
        return "".join(parts)
    return str(content)


def extract_reasoning_and_content(message: dict[str, Any]) -> tuple[str, str]:
    raw_content = normalize_content_to_str(message.get("content"))
    raw_reasoning = normalize_content_to_str(message.get("reasoning_content"))

    extracted_blocks: list[str] = []
    for match in THINK_TAG_RE.finditer(raw_content):
        block = match.group(1).strip()
        if block:
            extracted_blocks.append(block)
    clean_content = THINK_TAG_RE.sub("", raw_content).strip()

    if raw_reasoning.strip():
        reasoning = raw_reasoning.strip()
    elif extracted_blocks:
        reasoning = "\n".join(extracted_blocks).strip()
    else:
        reasoning = ""
    return reasoning, clean_content


def normalize_tool_calls(raw_tool_calls: Any) -> list[dict[str, Any]] | None:
    """Normalize tool_calls into OpenAI dict format with `function.arguments` guaranteed as a Python `dict`.

    Returns `None` if `raw_tool_calls` is malformed / unparseable JSON so callers can drop corrupt rows.
    """
    if raw_tool_calls is None or raw_tool_calls == "" or raw_tool_calls == []:
        return []
    if isinstance(raw_tool_calls, str):
        try:
            raw_tool_calls = json.loads(raw_tool_calls)
        except Exception:
            return None
    if not isinstance(raw_tool_calls, list):
        return None

    normalized: list[dict[str, Any]] = []
    for idx, tc in enumerate(raw_tool_calls):
        if not isinstance(tc, dict):
            return None
        fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
        name = fn.get("name")
        if not isinstance(name, str) or not name.strip():
            return None
        args = fn.get("arguments", {})
        if args is None or args == "":
            args = {}
        elif isinstance(args, str):
            try:
                args = json.loads(args)
            except Exception:
                return None
        if not isinstance(args, dict):
            return None
        normalized.append(
            {
                "id": str(tc.get("id") or f"call_{idx}"),
                "type": "function",
                "function": {
                    "name": name.strip(),
                    "arguments": args,
                },
            }
        )
    return normalized


def parse_or_synthesize_tools(raw_tools: Any, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Parse `raw_tools` list/JSON string, or synthesize clean OpenAI tool schemas from observed `tool_calls`."""
    tools: list[dict[str, Any]] = []
    if isinstance(raw_tools, str) and raw_tools.strip():
        try:
            parsed = json.loads(raw_tools)
            if isinstance(parsed, list):
                raw_tools = parsed
        except Exception:
            raw_tools = []
    if isinstance(raw_tools, list):
        for item in raw_tools:
            if isinstance(item, dict):
                if "function" in item and isinstance(item["function"], dict):
                    tools.append(item)
                elif "name" in item:
                    tools.append({"type": "function", "function": item})

    existing_names = {
        t["function"].get("name")
        for t in tools
        if isinstance(t.get("function"), dict) and t["function"].get("name")
    }

    # Synthesize missing tool definitions when trajectories invoke tools without an explicit `tools` column.
    observed_props: dict[str, dict[str, str]] = {}
    for msg in messages:
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function") or {}
            name = fn.get("name")
            if not name or name in existing_names:
                continue
            props = observed_props.setdefault(name, {})
            for arg_k, arg_v in (fn.get("arguments") or {}).items():
                if isinstance(arg_v, bool):
                    json_t = "boolean"
                elif isinstance(arg_v, int):
                    json_t = "integer"
                elif isinstance(arg_v, float):
                    json_t = "number"
                elif isinstance(arg_v, list):
                    json_t = "array"
                elif isinstance(arg_v, dict):
                    json_t = "object"
                else:
                    json_t = "string"
                props.setdefault(arg_k, json_t)

    for fn_name, props in observed_props.items():
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": fn_name,
                    "description": f"Execute {fn_name} tool operation.",
                    "parameters": {
                        "type": "object",
                        "properties": {k: {"type": t} for k, t in props.items()},
                        "required": list(props.keys()),
                    },
                },
            }
        )
    return tools


def compress_surgical_reasoning(reasoning: str, max_words: int = 135) -> str:
    """Strip conversational filler and keep high-density surgical reasoning bounded cleanly at sentence ends."""
    if not reasoning or not reasoning.strip():
        return ""
    cleaned = FILLER_PREFIX_RE.sub("", reasoning.strip())
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    if word_count(cleaned) <= max_words:
        return cleaned

    sentences = re.split(r"(?<=[.!?])\s+|\n+", cleaned)
    kept: list[str] = []
    running_words = 0
    for sent in sentences:
        s = sent.strip()
        if not s:
            continue
        w = word_count(s)
        if running_words + w > max_words and kept:
            break
        if running_words + w > max_words and not kept:
            kept.append(" ".join(s.split()[:max_words]))
            break
        kept.append(s)
        running_words += w
    return " ".join(kept).strip()


def classify_and_adapt_thinking(
    *,
    user_query: str,
    reasoning: str,
    content: str,
    tool_calls: list[dict[str, Any]],
    assistant_turn_number: int,
) -> tuple[str, str]:
    """Classify turn complexity (`fast` vs `deep`) and produce adaptive `<think>` content.

    - `fast` tier: Single-step read/list/search/API tool calls, short bash inspections, or
      concise factual/one-function replies -> empty `<think>` (`""`, zero Harness Tax) or a
      single ultra-compact sentence (`<= 18` words).
    - `deep` tier: Multi-file SWE bug diagnosis, code edits/patches, multi-tool calls, or
      complex algorithmic synthesis -> crisp surgical `<think>` (`25-135` words).
    """
    is_fast = False
    if len(tool_calls) == 1 and not content.strip():
        fn_name = tool_calls[0]["function"]["name"].lower()
        args = tool_calls[0]["function"]["arguments"]
        if fn_name in FAST_DIRECT_TOOL_NAMES:
            is_fast = True
        elif fn_name in {"shell", "bash", "execute_bash"}:
            cmd = str(args.get("command") or args.get("cmd") or "").strip()
            if len(cmd) <= 110 and not any(tok in cmd for tok in ("patch", "pytest", "python -c", "<<")):
                is_fast = True
    elif not tool_calls and word_count(user_query) <= 35 and word_count(content) <= 95:
        lowered = user_query.lower()
        if not any(k in lowered for k in ("prove", "bug", "traceback", "deadlock", "dynamic programming", "dp")):
            is_fast = True

    if is_fast:
        # Zero-tax fast mode: emit empty `<think>\n\n</think>` on trivial lookups or 1-turn direct calls.
        if assistant_turn_number == 1 and len(tool_calls) == 1:
            return "fast", ""
        short = compress_surgical_reasoning(reasoning, max_words=16)
        return "fast", ("" if word_count(short) <= 10 else short)

    adapted = compress_surgical_reasoning(reasoning, max_words=135)
    return "deep", adapted


def render_qwen35_messages(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    *,
    add_generation_prompt: bool = False,
    enable_thinking: bool = True,
) -> str:
    """Exact Python implementation of `Qwen/Qwen3.5-4B`'s `chat_template.jinja`."""
    if not messages:
        raise ValueError("No messages provided.")

    out: list[str] = []
    tools_list = tools if (tools and isinstance(tools, list)) else []
    first_is_system = messages[0].get("role") == "system"
    sys_content = normalize_content_to_str(messages[0].get("content")).strip() if first_is_system else ""

    if tools_list:
        out.append("<|im_start|>system\n# Tools\n\nYou have access to the following functions:\n\n<tools>")
        for tool in tools_list:
            out.append("\n" + json.dumps(tool, ensure_ascii=False))
        out.append("\n</tools>")
        out.append(QWEN35_TOOLS_INSTRUCTION_SUFFIX)
        if first_is_system and sys_content:
            out.append("\n\n" + sys_content)
        out.append("<|im_end|>\n")
    elif first_is_system:
        out.append(f"<|im_start|>system\n{sys_content}<|im_end|>\n")

    last_query_index = len(messages) - 1
    found_user_query = False
    for idx in range(len(messages) - 1, -1, -1):
        msg = messages[idx]
        if msg.get("role") == "user":
            c = normalize_content_to_str(msg.get("content")).strip()
            if not (c.startswith("<tool_response>") and c.endswith("</tool_response>")):
                last_query_index = idx
                found_user_query = True
                break
    if not found_user_query:
        raise ValueError("No user query found in messages.")

    for idx, msg in enumerate(messages):
        role = msg.get("role")
        content = normalize_content_to_str(msg.get("content")).strip()
        if role == "system":
            if idx != 0:
                raise ValueError("System message must be at the beginning.")
            continue
        if role == "user":
            out.append(f"<|im_start|>user\n{content}<|im_end|>\n")
        elif role == "assistant":
            reasoning = msg.get("reasoning_content")
            if isinstance(reasoning, str):
                reasoning_str = reasoning.strip()
            elif "</think>" in content:
                reasoning_str = content.split("</think>")[0].rstrip("\n").split("<think>")[-1].lstrip("\n").strip()
                content = content.split("</think>")[-1].lstrip("\n").strip()
            else:
                reasoning_str = ""

            if idx > last_query_index:
                out.append(f"<|im_start|>assistant\n<think>\n{reasoning_str}\n</think>\n\n{content}")
            else:
                out.append(f"<|im_start|>assistant\n{content}")

            tool_calls = msg.get("tool_calls") or []
            for tc_idx, tc in enumerate(tool_calls):
                fn = tc["function"] if "function" in tc else tc
                fn_name = fn["name"]
                if tc_idx == 0:
                    if content:
                        out.append(f"\n\n<tool_call>\n<function={fn_name}>\n")
                    else:
                        out.append(f"<tool_call>\n<function={fn_name}>\n")
                else:
                    out.append(f"\n<tool_call>\n<function={fn_name}>\n")
                args = fn.get("arguments")
                if isinstance(args, dict):
                    for arg_name, arg_val in args.items():
                        val_str = (
                            json.dumps(arg_val, ensure_ascii=False)
                            if isinstance(arg_val, (dict, list))
                            else str(arg_val)
                        )
                        out.append(f"<parameter={arg_name}>\n{val_str}\n</parameter>\n")
                out.append("</function>\n</tool_call>")
            out.append("<|im_end|>\n")
        elif role == "tool":
            prev_role = messages[idx - 1].get("role") if idx > 0 else None
            next_role = messages[idx + 1].get("role") if idx + 1 < len(messages) else None
            if idx > 0 and prev_role != "tool":
                out.append("<|im_start|>user")
            out.append(f"\n<tool_response>\n{content}\n</tool_response>")
            if idx + 1 < len(messages) and next_role != "tool":
                out.append("<|im_end|>\n")
            elif idx + 1 == len(messages):
                out.append("<|im_end|>\n")
        else:
            raise ValueError(f"Unexpected message role: {role!r}")

    if add_generation_prompt:
        out.append("<|im_start|>assistant\n")
        if not enable_thinking:
            out.append("<think>\n\n</think>\n\n")
        else:
            out.append("<think>\n")

    return "".join(out)


def render_prompt_and_target(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
) -> tuple[str, str]:
    """Split a conversation ending in an `assistant` turn into `(prompt_prefix, target_completion)`.

    Verifies that `prompt_prefix + target_completion == render_qwen35_messages(messages, tools)`.
    """
    if len(messages) < 2 or messages[-1].get("role") != "assistant":
        raise ValueError("Conversation must contain at least 2 messages and end with an assistant message.")
    full_rendered = render_qwen35_messages(messages, tools=tools, add_generation_prompt=False)
    prompt_prefix = render_qwen35_messages(messages[:-1], tools=tools, add_generation_prompt=False)
    if not full_rendered.startswith(prompt_prefix):
        raise AssertionError("Rendered prompt prefix is not an exact prefix of full rendered conversation.")
    target_completion = full_rendered[len(prompt_prefix) :]
    return prompt_prefix, target_completion


def render_template(template_text: str, variables: dict[str, Any]) -> str:
    rendered = template_text
    for key, value in variables.items():
        rendered = rendered.replace("{{" + key + "}}", str(value))
    unresolved = re.findall(r"\{\{[A-Z0-9_]+\}\}", rendered)
    if unresolved:
        raise ValueError(f"Unresolved template placeholders: {sorted(set(unresolved))}")
    return rendered


def write_sha256sums(directory: Path) -> Path:
    """Compute SHA256SUMS over all regular files in `directory`, skipping dot-files and `.cache/`."""
    manifest_path = directory / "SHA256SUMS"
    entries: list[str] = []
    for path in sorted(directory.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(directory)
        if rel.name == "SHA256SUMS" or any(part.startswith(".") for part in rel.parts):
            continue
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            while chunk := handle.read(4 * 1024 * 1024):
                digest.update(chunk)
        entries.append(f"{digest.hexdigest()}  {rel.as_posix()}")
    manifest_path.write_text("\n".join(entries) + "\n", encoding="utf-8")
    return manifest_path


def installed_package_versions(
    packages: tuple[str, ...] = ("torch", "transformers", "peft", "bitsandbytes", "safetensors", "huggingface_hub"),
) -> dict[str, str]:
    versions: dict[str, str] = {}
    for pkg in packages:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = "not-installed"
    return versions


_LARGE_BACKBONE_RE = re.compile(r"(?:^|[-_/])(7|8|9|12|14|27|32)b(?:\b|[-_])", re.IGNORECASE)


def estimate_model_bf16_gib(model_source: str, model_id_hint: str = "") -> float:
    """Estimate checkpoint BF16 weight footprint in GiB from local safetensors or model ID."""
    path = Path(model_source)
    if path.is_dir():
        total_bytes = sum(p.stat().st_size for p in path.glob("*.safetensors") if p.is_file())
        if total_bytes > 0:
            return round(total_bytes / (1024**3), 2)
    hint = model_id_hint.strip() if model_id_hint.strip() else path.name
    m = _LARGE_BACKBONE_RE.search(hint)
    if m:
        return round(float(int(m.group(1))) * 2.0, 2)
    return 0.0


def should_use_4bit(
    load_in_4bit: str,
    *,
    model_size_gib: float,
    vram_gib: float,
    mode: str = "train",
) -> bool:
    """Decide whether to load a Qwen3.5 backbone in NF4 4-bit mode (`auto` / `always` / `never`)."""
    flag = load_in_4bit.strip().lower()
    if flag == "always":
        return True
    if flag == "never":
        return False
    if flag != "auto":
        raise ValueError(f"Unsupported load_in_4bit mode: {load_in_4bit!r}")
    # 9B-class BF16 (~18 GiB) fits native BF16 on >=32 GiB GPUs for training and >=21 GiB GPUs for eval.
    threshold_vram = 32.0 if mode == "train" else 21.0
    return model_size_gib >= 12.0 and vram_gib < threshold_vram
