"""Zero-dependency YAML helper with optional PyYAML acceleration.

Allows control-plane tools, offline extractors, and tune_configs.yaml generators
to run seamlessly on bare Python 3.9+ login nodes without PyYAML installed,
while delegating to PyYAML whenever present.
"""
from __future__ import annotations

import json
import re
from typing import Any, Dict, List


def dump_yaml(data: Any, indent: int = 0) -> str:
    """Serialize nested dicts/lists/scalars into clean, FlagGems-compatible YAML."""
    try:
        import yaml  # type: ignore

        return yaml.safe_dump(data, sort_keys=False, allow_unicode=True)
    except ImportError:
        return _dump_node(data, indent) + "\n"


def _format_scalar(val: Any) -> str:
    if val is None:
        return "null"
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, (int, float)):
        return str(val)
    text = str(val)
    if not text or any(c in text for c in (":", "#", "{", "}", "[", "]", ",", "\n", '"', "'")) or text.strip() != text:
        return json.dumps(text, ensure_ascii=False)
    return text


def _dump_node(node: Any, indent: int) -> str:
    prefix = " " * indent
    if isinstance(node, dict):
        if not node:
            return "{}"
        lines: List[str] = []
        for key, val in node.items():
            if isinstance(val, (dict, list)) and val:
                lines.append(f"{prefix}{key}:")
                lines.append(_dump_node(val, indent + 2))
            else:
                rendered = "[]" if isinstance(val, list) else ("{}" if isinstance(val, dict) else _format_scalar(val))
                lines.append(f"{prefix}{key}: {rendered}")
        return "\n".join(lines)
    if isinstance(node, list):
        if not node:
            return f"{prefix}[]"
        lines = []
        for item in node:
            if isinstance(item, dict) and item:
                first = True
                for k, v in item.items():
                    head = f"{prefix}- " if first else f"{prefix}  "
                    first = False
                    if isinstance(v, (dict, list)) and v:
                        lines.append(f"{head}{k}:")
                        lines.append(_dump_node(v, indent + 4))
                    else:
                        rendered = (
                            "[]" if isinstance(v, list) else ("{}" if isinstance(v, dict) else _format_scalar(v))
                        )
                        lines.append(f"{head}{k}: {rendered}")
            elif isinstance(item, list):
                lines.append(f"{prefix}- {json.dumps(item, ensure_ascii=False)}")
            else:
                lines.append(f"{prefix}- {_format_scalar(item)}")
        return "\n".join(lines)
    return f"{prefix}{_format_scalar(node)}"


def extract_tune_parameters_from_yaml_text(text: str) -> Dict[str, Any]:
    """Extract statistical distributions of Triton autotune parameters from tune_configs.yaml text.

    Works reliably across arbitrary YAML anchor/macro extensions used in FlagGems
    (such as `gen_config` templates, `META`, `BLOCK_M`, `num_warps`, `num_stages`).
    """
    top_level_ops: List[str] = []
    for line in text.splitlines():
        m = re.match(r"^([a-zA-Z0-9_]+)\s*:\s*$", line)
        if m:
            top_level_ops.append(m.group(1))

    def _collect_ints(pattern: str) -> List[int]:
        vals = {int(x) for x in re.findall(pattern, text)}
        return sorted(vals)

    block_sizes: Dict[str, List[int]] = {}
    for key in ("BLOCK_SIZE", "BLOCK_M", "BLOCK_N", "BLOCK_K", "BLOCK_SIZE_M", "BLOCK_SIZE_N", "BLOCK_SIZE_K", "TILE_SIZE"):
        found = _collect_ints(rf"\b{key}\s*[:=]\s*(\d+)")
        list_found = re.findall(rf"\b{key}\s*:\s*\[([^\]]+)\]", text)
        for chunk in list_found:
            for num in re.findall(r"\b\d+\b", chunk):
                found.append(int(num))
        if found:
            block_sizes[key] = sorted(set(found))

    warps = _collect_ints(r"\bnum_warps\s*[:=]\s*(\d+)")
    for chunk in re.findall(r"\bwarps\s*:\s*\[([^\]]+)\]", text) + re.findall(r"\bnum_warps\s*:\s*\[([^\]]+)\]", text):
        for num in re.findall(r"\b\d+\b", chunk):
            warps.append(int(num))

    stages = _collect_ints(r"\bnum_stages\s*[:=]\s*(\d+)")
    for chunk in re.findall(r"\bstages\s*:\s*\[([^\]]+)\]", text) + re.findall(r"\bnum_stages\s*:\s*\[([^\]]+)\]", text):
        for num in re.findall(r"\b\d+\b", chunk):
            stages.append(int(num))

    # Ascend / DSA specific keys (e.g. sub_block, multibuffer, core_num)
    extra_knobs: Dict[str, List[int]] = {}
    for key in ("BLOCK_SIZE_SUB", "SUB_BLOCK_SIZE", "num_ctas"):
        vals = _collect_ints(rf"\b{key}\s*[:=]\s*(\d+)")
        if vals:
            extra_knobs[key] = vals

    return {
        "tuned_operator_count": len(top_level_ops),
        "tuned_operators_sample": top_level_ops[:40],
        "block_sizes": block_sizes,
        "num_warps": sorted(set(warps)),
        "num_stages": sorted(set(stages)),
        "extra_knobs": extra_knobs,
    }


def parse_blacklist_yaml(text: str) -> List[Dict[str, str]]:
    """Parse FlagGems `op_black_list.yaml` without requiring PyYAML."""
    entries: List[Dict[str, str]] = []
    current: Dict[str, str] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        m_name = re.match(r"^-\s*name\s*:\s*(.+)$", line)
        if m_name:
            if current:
                entries.append(current)
            current = {"name": m_name.group(1).strip().strip("\"'")}
            continue
        m_reason = re.match(r"^reason\s*:\s*(.+)$", line)
        if m_reason and current:
            current["reason"] = m_reason.group(1).strip().strip("\"'")
    if current:
        entries.append(current)
    return entries
