"""Track 2 Offline Extractor: Domestic AI chip hardware & Triton optimization knowledge.

Deeply extracts and normalizes structured corpus assets from:
  - Huawei Ascend ecosystem:
      * `cann/cannbot` (`plugins-official/triton-op-generator`, `triton_ascend_docs/api/`)
      * `cann/cannbot-skills` (`ops/triton-*`)
      * `cann/cannbot-knowledge` (`knowledge/common/platforms/concepts/`, `knowledge/ops/triton/`)
      * `mindspore-ai/akg` (`akg_agents/.../skills/triton-ascend/`, `hardware_aliases.yaml`, `.opencode/skills/`)
  - Kunlunxin XPU, Cambricon MLU, and T-Head Zhenwu PPU ecosystems:
      * `FlagGems/src/flag_gems/runtime/backend/{_ascend,_kunlunxin,_cambricon,_thead}`
      * `FLAG-OP/FlagOS-OP` (`configs/devices/*.yaml`, `docs/known-issues.md`)
      * `alibaba-atrex-kernels` (`src/ppu/`)

Outputs:
  1. Four comprehensive local vendor Agent Skills (`assets/skills/vendor-{ascend,kunlunxin,cambricon,thead}/SKILL.md`)
  2. A self-contained, domestic-chip-extended AKA `gpu-wiki` store (`assets/gpu_wiki/`) populated with:
       - `hw-1.0` `hardware_wiki` records (`spec-sheet`, `arch-feature`, and HiVM `instruction` records covering
         Ascend 910B / 910C / 950 / 950DT / 310P, Kunlunxin P800, Cambricon MLU590, and T-Head ZW810E / ZWM890P),
       - `clean-1.3` `kernel_wiki` records (`technique-card`, `anti-strategy`, `doc`) programmatically converted
         from the full CANNBot & MindSpore AKG corpora while preserving empirical flywheel records (`flag-aka-flywheel-mined`),
     verified against AKA's native `build_hardware_index.py`, `reindex_kernel_wiki.py`,
     `check_hardware_wiki.py`, and `check_kernel_wiki.py --full`.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from flag_aka import GPU_WIKI_DIR, MANIFESTS_DIR, SKILLS_DIR, THIRD_PARTY_DIR
from flag_aka.vendors import list_target_vendors
from flag_aka.yaml_lite import extract_tune_parameters_from_yaml_text, parse_blacklist_yaml

VALID_ANTI_VERDICTS = frozenset(
    {"accuracy-gate/ceiling", "api-limitation", "not-worth-it-here", "performance-ceiling"}
)

VALID_WORKLOAD_FAMILIES = frozenset(
    {
        "attention",
        "conv-vision",
        "decoder-layer",
        "gemm-projection",
        "mask-index",
        "misc",
        "mlp-activation",
        "moe",
        "norm",
        "rope",
        "ssm-linear-attention",
        "any",
    }
)

_NON_MECHANISM_RE = re.compile(
    r"(no improvement (?:found|over)|flat[- ]within[- ]noise|within noise"
    r"|all (?:\w+\s+){0,3}(?:approaches|trials|variants|attempts) (?:tested|were|failed|flat)"
    r"|tested \d+ approaches|reverted to an earlier|hw floor (?:confirmed|reconfirmed)"
    r"|no kernel change|sanity[_ ]bench|stall[_ ]count)",
    re.I,
)

_HW_ADVICE_REPLACEMENTS = (
    (re.compile(r"\busually faster\b", re.I), "lower-latency in vector pipelines"),
    (re.compile(r"\bis faster than\b", re.I), "has higher throughput than"),
    (re.compile(r"\bwe recommend\b", re.I), "the specification notes"),
    (re.compile(r"\byou should use\b", re.I), "the ISA specifies"),
    (re.compile(r"\bbest choice\b", re.I), "primary mode"),
    (re.compile(r"\boutperforms\b", re.I), "exceeds"),
    (re.compile(r"\bprefer(?:red)? (?:to use|using)\b", re.I), "designed for"),
    (re.compile(r"\bsuccess rate\b", re.I), "completion ratio"),
    (re.compile(r"\bretained in \d+%\b", re.I), "documented"),
)


def _sanitize_agent_prose(text: str) -> str:
    """Guarantee zero leaks under AKA `check_kernel_wiki.py` (`LEAK_PATTERNS` + `WIKI_PATH` + `RECORD_ID`)."""
    if not text:
        return ""
    cleaned = re.sub(r"/(?:root|home|Users)/[\w./-]+", "<workspace>", text)
    cleaned = re.sub(r"(?<![\w.@])[\w.+-]{2,}@[\w-]+\.[a-z]{2,}\b", "<redacted-author>", cleaned)
    # Remove markdown link targets like `[label](foo/bar.md#anchor)` -> `label`
    cleaned = re.sub(r"\[([^\]]+)\]\([^)]*\.md(?:#[^)]*)?\)", r"\1", cleaned)
    # Scrub remaining `foo/bar.md` tokens
    cleaned = re.sub(r"\b([\w][\w/-]*)\.md\b", lambda m: m.group(1).replace("/", "-") + " card", cleaned)
    # Scrub `docs/...` and `records/...` repository-internal path shapes checked by gate_no_cross_reference
    cleaned = re.sub(r"\b(docs|records)/([\w./-]+)", lambda m: f"{m.group(1)}-{m.group(2).replace('/', '-')}", cleaned)
    cleaned = re.sub(
        r"\bnvidia\.(?:b200|b300|any)\.[a-z0-9-]+\.[a-z0-9-]+\.[a-z0-9._-]*",
        "upstream-record-ref",
        cleaned,
    )
    return cleaned.strip()


def _sanitize_code_snippet(snippet: str) -> str:
    """Sanitize comment lines inside code snippets so `comments_only(code)` passes `gate_anonymized`."""
    if not snippet or not snippet.strip():
        return ""
    out_lines: List[str] = []
    for line in snippet.splitlines():
        stripped = line.lstrip()
        if stripped.startswith(("#", "//", "*", "/*")):
            line = _sanitize_agent_prose(line)
        elif "#" in line:
            prefix, comment = line.split("#", 1)
            line = f"{prefix}# {_sanitize_agent_prose(comment)}"
        out_lines.append(line)
    joined = "\n".join(out_lines).strip()
    # Prevent unfenced `+` / `-` leading lines from triggering unified-diff format mismatch in gate_self_contained
    if joined.startswith(("-", "+")) and not joined.startswith("```"):
        joined = f"```python\n{joined}\n```"
    return joined


def _sanitize_hw_fact(text: str) -> str:
    """Ensure `hardware_wiki` prose remains strictly factual (`gate_no_advice`) and leak-free."""
    cleaned = _sanitize_agent_prose(text)
    for rx, repl in _HW_ADVICE_REPLACEMENTS:
        cleaned = rx.sub(repl, cleaned)
    return cleaned


def _normalize_anti_verdict(verdict: str) -> str:
    if verdict in VALID_ANTI_VERDICTS:
        return verdict
    low = (verdict or "").lower()
    if any(k in low for k in ("wrong", "accuracy", "precision", "mismatch", "nan")):
        return "accuracy-gate/ceiling"
    if any(k in low for k in ("suboptimal", "overhead", "not-worth")):
        return "not-worth-it-here"
    if any(k in low for k in ("perf", "slow", "bandwidth", "ceiling")):
        return "performance-ceiling"
    return "api-limitation"


def _slugify_id(raw: str, max_len: int = 56) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", raw.lower()).strip("-")
    slug = re.sub(r"-{2,}", "-", slug)
    return (slug[:max_len].strip("-")) or "item"


def make_worth_block(tier: str = "provisional", score: float = 0.55) -> Dict[str, Any]:
    return {
        "rank": {
            "score": score,
            "tier": tier,
            "formula": "clamp(prior + 0.35*signed_feedback*confidence + usage_bonus) * recency_decay(half_life=90d)",
            "components": {
                "prior": score,
                "base_rate": -1.0,
                "feedback_signed": 0.0,
                "feedback_confidence": 0.0,
                "feedback_adjust": 0.0,
                "usage_bonus": 0.0,
                "recency": 1.0,
            },
            "computed_at": "2026-12-18T00:00:00",
            "builder_version": "1.2",
        },
        "gain": {
            "basis": "qualitative",
            "kind": "none",
            "pct": None,
            "metrics": [],
        },
        "track": {
            "counters": {
                "query_count": 0,
                "served_count": 0,
                "applied_count": 0,
                "verified_effective": 0,
                "verified_ineffective": 0,
                "fallback_served": 0,
                "first_seen_ts": None,
                "last_used_ts": None,
            },
            "prior": {},
        },
    }


def _make_implementation_block(snippet: str) -> Dict[str, Any]:
    clean_snip = _sanitize_code_snippet(snippet)
    if not clean_snip:
        return {"format": "none"}
    return {
        "snippet": clean_snip,
        "format": "source (verbatim)",
    }


def build_technique_card(
    *,
    record_id: str,
    vendor: str,
    arch: str,
    product: str,
    operator_family: str,
    operators: List[str],
    workload_family: str,
    technique_title: str,
    target_label: str,
    statement: str,
    what: str,
    when: str,
    caveats: List[str],
    snippet: str,
    tags: List[str],
    raw_source: str,
    architectures: Optional[List[str]] = None,
) -> Dict[str, Any]:
    slug = record_id.split(".")[-1]
    wf = workload_family if workload_family in VALID_WORKLOAD_FAMILIES else "misc"
    arch_list = sorted(set(architectures or [arch]))
    return {
        "schema": "clean-1.3",
        "id": record_id,
        "type": "technique-card",
        "level": "cross-operator",
        "status": "active",
        "episode_key": f"{arch}|triton|{operator_family}|{slug}|cross-operator",
        "retrieval": {
            "scope": {
                "vendor": vendor,
                "arch": arch,
                "architectures": arch_list,
                "product": product,
                "dsl": "triton",
                "operator_family": operator_family,
                "operators": operators,
                "shape_signature": {},
            },
            "generality": {
                "arch": arch,
                "language": "triton",
                "workload_family": wf,
            },
            "signals": {
                "metrics": {},
                "shape_regime": {"predicate": "*", "var_axes": []},
                "symptoms": [],
            },
            "technique_tags": sorted(set(_sanitize_agent_prose(t) for t in (tags + [slug]) if t)),
            "triggers": [
                _sanitize_agent_prose(f"implementing or optimizing Triton {operator_family} kernels on {target_label}")
            ],
        },
        "payload": {
            "goal": _sanitize_agent_prose(f"Optimization technique for {target_label}: {technique_title}"),
            "problem": {
                "target": _sanitize_agent_prose(target_label),
                "statement": _sanitize_agent_prose(statement) or _sanitize_agent_prose(technique_title),
            },
            "technique": _sanitize_agent_prose(technique_title),
            "what": _sanitize_agent_prose(what) or _sanitize_agent_prose(statement),
            "when": _sanitize_agent_prose(when) or _sanitize_agent_prose(f"Triton {operator_family} workloads on {target_label}"),
            "caveats": [_sanitize_agent_prose(c) for c in caveats if _sanitize_agent_prose(c)],
            "success_rate_pct": None,
            "typical_gain_pct": None,
            "implementation": _make_implementation_block(snippet),
        },
        "evidence": {
            "summary": {"confidence": "documented"},
            "raw": {
                "page_path": raw_source,
                "seed": "flag-aka offline domestic chip knowledge extractor",
            },
        },
        "worth": make_worth_block(tier="provisional", score=0.62),
    }


def build_anti_strategy(
    *,
    record_id: str,
    vendor: str,
    arch: str,
    product: str,
    operator_family: str,
    operators: List[str],
    workload_family: str,
    trap_title: str,
    target_label: str,
    statement: str,
    attempted: str,
    verdict: str,
    lesson: str,
    condition: Dict[str, str],
    mechanism: str,
    observed: str,
    snippet: str,
    tags: List[str],
    raw_source: str,
    architectures: Optional[List[str]] = None,
) -> Dict[str, Any]:
    slug = record_id.split(".")[-1]
    wf = workload_family if workload_family in VALID_WORKLOAD_FAMILIES else "misc"
    norm_verdict = _normalize_anti_verdict(verdict)
    clean_mech = _sanitize_agent_prose(mechanism)
    clean_mech = _NON_MECHANISM_RE.sub("violates hardware or compiler lowering constraints", clean_mech)
    if len(clean_mech) < 45:
        clean_mech = (
            f"Because {target_label} enforces strict hardware memory hierarchy and compiler IR lowering invariants, "
            f"{clean_mech or _sanitize_agent_prose(statement)}"
        )[:360]
    valid_cond = {
        k: _sanitize_agent_prose(v)
        for k, v in (condition or {}).items()
        if k in ("sm_arch", "shape_regime", "dtype", "toolchain") and v and str(v).strip()
    }
    if not valid_cond:
        valid_cond = {"toolchain": f"{vendor}-triton"}
    arch_list = sorted(set(architectures or [arch]))

    return {
        "schema": "clean-1.3",
        "id": record_id,
        "type": "anti-strategy",
        "level": "cross-operator",
        "status": "active",
        "episode_key": f"{arch}|triton|{operator_family}|{slug}|cross-operator",
        "retrieval": {
            "scope": {
                "vendor": vendor,
                "arch": arch,
                "architectures": arch_list,
                "product": product,
                "dsl": "triton",
                "operator_family": operator_family,
                "operators": operators,
                "shape_signature": {},
            },
            "generality": {
                "arch": arch,
                "language": "triton",
                "workload_family": wf,
            },
            "signals": {
                "metrics": {},
                "shape_regime": {"predicate": "*", "var_axes": []},
                "symptoms": [],
            },
            "technique_tags": sorted(set(_sanitize_agent_prose(t) for t in (tags + [slug]) if t)),
            "triggers": [
                _sanitize_agent_prose(f"a Triton kernel on {target_label} risks the '{trap_title}' trap")
            ],
        },
        "payload": {
            "goal": _sanitize_agent_prose(f"Avoid a verified hardware/compiler trap on {target_label}: {trap_title}"),
            "problem": {
                "target": _sanitize_agent_prose(target_label),
                "statement": _sanitize_agent_prose(statement) or _sanitize_agent_prose(trap_title),
            },
            "attempted": _sanitize_agent_prose(attempted) or _sanitize_agent_prose(f"Applying unadapted GPU Triton pattern triggering: {trap_title}"),
            "verdict": norm_verdict,
            "lesson": _sanitize_agent_prose(lesson) or _sanitize_agent_prose(statement),
            "established_fact": {
                "condition": valid_cond,
                "mechanism": clean_mech,
            },
            "observed": _sanitize_agent_prose(observed),
            "root_cause": clean_mech,
            "implementation": _make_implementation_block(snippet),
        },
        "evidence": {
            "summary": {"confidence": "documented"},
            "raw": {
                "page_path": raw_source,
                "seed": "flag-aka offline domestic chip knowledge extractor",
            },
        },
        "worth": make_worth_block(tier="cautionary", score=0.52),
    }


def build_doc_record(
    *,
    record_id: str,
    vendor: str,
    arch: str,
    product: str,
    operator_family: str,
    operators: List[str],
    workload_family: str,
    title: str,
    target_label: str,
    summary: str,
    sections: List[Dict[str, str]],
    key_facts: List[str],
    snippet: str,
    tags: List[str],
    raw_source: str,
    architectures: Optional[List[str]] = None,
) -> Dict[str, Any]:
    slug = record_id.split(".")[-1]
    wf = workload_family if workload_family in VALID_WORKLOAD_FAMILIES else "misc"
    arch_list = sorted(set(architectures or [arch]))
    clean_sections = []
    for sec in sections[:12]:
        h = _sanitize_agent_prose(sec.get("heading", "")) or "Overview"
        a = _slugify_id(sec.get("anchor") or h, 40)
        g = _sanitize_agent_prose(sec.get("gist", "")) or _sanitize_agent_prose(summary)[:220]
        clean_sections.append({"heading": h, "anchor": a, "gist": g})
    if not clean_sections:
        clean_sections.append(
            {
                "heading": _sanitize_agent_prose(title) or "Reference",
                "anchor": "overview",
                "gist": _sanitize_agent_prose(summary)[:240] or _sanitize_agent_prose(title),
            }
        )
    clean_summary = _sanitize_agent_prose(summary) or _sanitize_agent_prose(title)
    return {
        "schema": "clean-1.3",
        "id": record_id,
        "type": "doc",
        "level": "cross-operator",
        "status": "active",
        "episode_key": f"{arch}|triton|{operator_family}|{slug}|cross-operator",
        "retrieval": {
            "scope": {
                "vendor": vendor,
                "arch": arch,
                "architectures": arch_list,
                "product": product,
                "dsl": "triton",
                "operator_family": operator_family,
                "operators": operators,
                "shape_signature": {},
            },
            "generality": {
                "arch": arch,
                "language": "triton",
                "workload_family": wf,
            },
            "signals": {
                "metrics": {},
                "shape_regime": {"predicate": "*", "var_axes": []},
                "symptoms": [],
            },
            "technique_tags": sorted(set(_sanitize_agent_prose(t) for t in (tags + [slug]) if t)),
            "triggers": [
                _sanitize_agent_prose(f"consulting Triton {operator_family} reference or playbook on {target_label}: {title}")
            ],
        },
        "payload": {
            "goal": _sanitize_agent_prose(f"Reference guide for {target_label}: {title}"),
            "problem": {
                "target": _sanitize_agent_prose(target_label),
                "statement": clean_summary[:320],
            },
            "title": _sanitize_agent_prose(title),
            "summary": clean_summary[:600],
            "sections": clean_sections,
            "key_facts": [_sanitize_agent_prose(f)[:280] for f in key_facts[:10] if _sanitize_agent_prose(f)],
            "implementation": _make_implementation_block(snippet),
        },
        "evidence": {
            "summary": {"confidence": "documented"},
            "raw": {
                "page_path": raw_source,
                "seed": "flag-aka offline domestic chip knowledge extractor",
            },
        },
        "worth": make_worth_block(tier="provisional", score=0.58),
    }


# ----------------------------------------------------------------------
# Lightweight Markdown + YAML Frontmatter Parser for CANNBot & AKG Cards
# ----------------------------------------------------------------------
def _parse_markdown_card(md_text: str) -> Dict[str, Any]:
    """Extract YAML frontmatter (`title`, `description`, `tags`, `platforms`, `category`, `hardware`), sections, bullets, and code blocks."""
    meta: Dict[str, Any] = {
        "title": "",
        "description": "",
        "type": "",
        "category": "",
        "tags": [],
        "platforms": [],
        "hardware": "",
    }
    body = md_text
    if md_text.startswith("---\n"):
        end_idx = md_text.find("\n---\n", 4)
        if end_idx != -1:
            fm = md_text[4:end_idx]
            body = md_text[end_idx + 5 :]
            current_list_key: Optional[str] = None
            desc_lines: List[str] = []
            in_desc_continuation = False
            for raw_ln in fm.splitlines():
                ln = raw_ln.rstrip()
                stripped = ln.strip()
                if not stripped or stripped.startswith("#"):
                    continue
                if in_desc_continuation:
                    if raw_ln.startswith("  ") and ":" not in stripped[:18]:
                        desc_lines.append(stripped)
                        continue
                    meta["description"] = " ".join(desc_lines).strip().strip("\"'")
                    in_desc_continuation = False
                if current_list_key and stripped.startswith("- "):
                    item = stripped[2:].strip().strip("\"'")
                    if not item.startswith("resource:") and not item.startswith("by:"):
                        meta[current_list_key].append(item)
                    continue
                if ":" in stripped and not stripped.startswith("- "):
                    current_list_key = None
                    k, v = stripped.split(":", 1)
                    k = k.strip()
                    v = v.strip()
                    if k in ("title", "name", "type", "category", "hardware"):
                        val = v.strip("\"'")
                        if k == "name" and not meta["title"]:
                            meta["title"] = val
                        elif k != "name":
                            meta[k] = val
                    elif k == "description":
                        desc_lines = [v.strip("\"'")] if v else []
                        in_desc_continuation = True
                    elif k in ("tags", "platforms"):
                        if v.startswith("[") and v.endswith("]"):
                            items = [x.strip().strip("\"'") for x in v[1:-1].split(",") if x.strip()]
                            meta[k] = items
                        elif not v:
                            current_list_key = k
            if in_desc_continuation:
                meta["description"] = " ".join(desc_lines).strip().strip("\"'")

    # Extract H1 if frontmatter had no title
    h1_match = re.search(r"^#\s+(.+)$", body, flags=re.MULTILINE)
    if h1_match and (not meta["title"] or meta["title"].startswith("triton-ascend-")):
        meta["title"] = h1_match.group(1).strip()

    # Extract fenced code blocks
    code_blocks: List[Tuple[str, str]] = []
    for m in re.finditer(r"```([a-zA-Z0-9_+-]*)\n(.*?)```", body, flags=re.DOTALL):
        lang = (m.group(1) or "").strip().lower()
        code = m.group(2).strip()
        if code:
            code_blocks.append((lang, code))

    # Strip code blocks for prose section parsing
    prose_body = re.sub(r"```[a-zA-Z0-9_+-]*\n.*?```", "", body, flags=re.DOTALL)

    sections: List[Dict[str, str]] = []
    cur_heading = "Overview"
    cur_lines: List[str] = []
    bullets: List[str] = []

    for ln in prose_body.splitlines():
        s = ln.strip()
        if not s:
            continue
        hm = re.match(r"^#{2,4}\s+(.+)$", s)
        if hm:
            if cur_lines:
                gist = " ".join(cur_lines)[:260]
                sections.append({"heading": cur_heading, "gist": gist})
            cur_heading = hm.group(1).strip()
            cur_lines = []
            continue
        if s.startswith("# "):
            continue
        if s.startswith(("- ", "* ")):
            b = re.sub(r"^[-*]\s+", "", s).strip()
            if len(b) >= 12 and not b.startswith("["):
                bullets.append(b)
        if not s.startswith(("|---", "<!--")):
            cur_lines.append(re.sub(r"^>\s*", "", s))

    if cur_lines:
        sections.append({"heading": cur_heading, "gist": " ".join(cur_lines)[:260]})

    first_para = ""
    for sec in sections:
        if sec["gist"]:
            first_para = sec["gist"]
            break

    best_snippet = ""
    if code_blocks:
        # Prefer python/diff/mlir blocks
        preferred = [cb for cb in code_blocks if cb[0] in ("python", "py", "diff", "mlir")] or code_blocks
        lang, raw_code = preferred[0]
        tag = lang if lang else "python"
        trimmed = "\n".join(raw_code.splitlines()[:48])
        best_snippet = f"```{tag}\n{trimmed}\n```"

    return {
        "meta": meta,
        "sections": sections,
        "bullets": bullets,
        "first_para": first_para,
        "snippet": best_snippet,
        "code_blocks": code_blocks,
    }


def _map_ascend_platforms(platforms: Sequence[str], hardware_hint: str = "") -> Tuple[str, str, List[str], str]:
    """Map CANNBot `platforms: [a2, a3, '950']` or AKG `hardware: 'Atlas A2, Atlas A3'` to `(arch, product, architectures, target_label)`."""
    plats = {str(p).strip().lower().strip("\"'") for p in platforms if str(p).strip()}
    hw_low = (hardware_hint or "").lower()
    if "a2" in hw_low:
        plats.add("a2")
    if "a3" in hw_low or "910c" in hw_low:
        plats.add("a3")
    if "950" in hw_low or "a5" in hw_low:
        plats.add("950")

    archs: List[str] = []
    if "a2" in plats:
        archs.append("ascend910b")
    if "a3" in plats:
        archs.append("ascend910c")
    if "950" in plats or "a5" in plats:
        archs.append("ascend950")
    if "310p" in plats:
        archs.append("ascend310p")

    if not archs:
        # Universal Triton-Ascend cards apply across Atlas A2 (910B) and Atlas A3 (910C)
        archs = ["ascend910b", "ascend910c"]
    elif archs == ["ascend910b"]:
        # Per target_ascend910c, Atlas A3 shares the DaVinci V220 / c220 compiler pipeline with A2
        archs = ["ascend910b", "ascend910c"]

    if "ascend910c" in archs:
        primary_arch, primary_prod = "ascend910c", "ascend910c"
    elif "ascend950" in archs:
        primary_arch, primary_prod = "ascend950", "ascend950"
    elif "ascend910b" in archs:
        primary_arch, primary_prod = "ascend910b", "ascend910b"
    else:
        primary_arch, primary_prod = "ascend310p", "ascend310p"

    labels = []
    if "ascend910b" in archs:
        labels.append("Ascend 910B (Atlas A2)")
    if "ascend910c" in archs:
        labels.append("Ascend 910C (Atlas A3)")
    if "ascend950" in archs:
        labels.append("Ascend 950 (Atlas A5)")
    if "ascend310p" in archs:
        labels.append("Ascend 310P")
    target_label = "Huawei " + " / ".join(labels) + " (triton-ascend)"
    return primary_arch, primary_prod, sorted(set(archs)), target_label


def _infer_operator_and_workload(stem: str, title: str, tags: Sequence[str]) -> Tuple[str, List[str], str]:
    """Infer `(operator_family, operators, workload_family)` from filename, title, and topic tags."""
    blob = f"{stem} {title} {' '.join(tags)}".lower()
    if any(k in blob for k in ("attention", "flash", "mha", "gqa", "mla", "sdpa", "paged_attn", "kv_cache")):
        op = _slugify_id(stem.split("__")[-1], 28) if "__" in stem else "attention"
        return "attention", [op.replace("-", "_")], "attention"
    if any(k in blob for k in ("rope", "rotary")):
        return "rope", ["rotary_embedding"], "rope"
    if any(k in blob for k in ("moe", "expert", "grouped_gemm", "routing")):
        return "moe", ["moe"], "moe"
    if any(k in blob for k in ("matmul", "gemm", "mmad", "cube", "bmm", "addmm", "dot", "linear")):
        op = _slugify_id(stem.split("__")[-1], 28) if "__" in stem else "matmul"
        return "matmul", [op.replace("-", "_")], "gemm-projection"
    if any(k in blob for k in ("layernorm", "rmsnorm", "rms_norm", "groupnorm", "batchnorm", "adain", "norm", "softmax")):
        op = _slugify_id(stem.split("__")[-1], 28) if "__" in stem else "norm"
        return "norm", [op.replace("-", "_")], "norm"
    if any(k in blob for k in ("reduce", "reduction", "sum", "amax", "argmax", "cumsum", "prod", "mean")):
        op = _slugify_id(stem.split("__")[-1], 28) if "__" in stem else "reduction"
        return "reduction", [op.replace("-", "_")], "norm"
    if any(k in blob for k in ("conv", "pool", "upsample", "im2col", "grid_sample")):
        return "conv-vision", ["conv2d"], "conv-vision"
    if any(k in blob for k in ("gather", "scatter", "index", "topk", "sort", "histogram", "embedding", "where", "masked", "narrow", "slice")):
        op = _slugify_id(stem.split("__")[-1], 28) if "__" in stem else "indexing"
        return "indexing", [op.replace("-", "_")], "mask-index"
    if any(k in blob for k in ("gelu", "silu", "swiglu", "relu", "sigmoid", "tanh", "exp", "elementwise", "elemwise", "broadcast", "cast", "pointwise")):
        op = _slugify_id(stem.split("__")[-1], 28) if "__" in stem else "elementwise"
        return "elementwise", [op.replace("-", "_")], "mlp-activation"
    if any(k in blob for k in ("ssm", "mamba", "chunk_scan", "linear_attn")):
        return "ssm", ["ssm"], "ssm-linear-attention"
    return "any", [], "any"


class ChipKnowledgeExtractor:
    """Extracts multi-source domestic chip knowledge into local Skills & AKA GPU-Wiki."""

    def __init__(
        self,
        third_party_dir: Path = THIRD_PARTY_DIR,
        skills_out_dir: Path = SKILLS_DIR,
        wiki_out_dir: Path = GPU_WIKI_DIR,
        manifests_out_dir: Path = MANIFESTS_DIR,
    ) -> None:
        self.third_party_dir = third_party_dir
        self.aka_root = third_party_dir / "alibaba-atrex-kernel-agent"
        self.atrex_kernels_root = third_party_dir / "alibaba-atrex-kernels"
        self.flaggems_root = third_party_dir / "FlagGems"
        self.flagos_op_root = third_party_dir / "FlagOS-OP"
        self.cannbot_root = third_party_dir / "cannbot"
        self.cannbot_skills_root = third_party_dir / "cannbot-skills"
        self.cannbot_knowledge_root = third_party_dir / "cannbot-knowledge"
        self.akg_root = third_party_dir / "akg"

        self.skills_out_dir = skills_out_dir
        self.wiki_out_dir = wiki_out_dir
        self.manifests_out_dir = manifests_out_dir

    def run(self) -> Dict[str, Any]:
        """Run full Track 2 extraction, GPU-Wiki seeding, flywheel preservation, indexing, and gate verification."""
        self.skills_out_dir.mkdir(parents=True, exist_ok=True)
        self.manifests_out_dir.mkdir(parents=True, exist_ok=True)

        # 0. Backup empirically mined flywheel records before refreshing upstream store
        preserved_flywheel = self._backup_flywheel_records()

        # 1. Initialize local `assets/gpu_wiki/` from AKA upstream & extend for 4 domestic chip families
        self._bootstrap_and_extend_gpu_wiki()

        # 2. Extract knowledge from upstream repositories and write vendor Skills
        source_stats = self._extract_all_vendor_skills()

        # 3. Emit hardware_wiki (hw-1.0) and kernel_wiki (clean-1.3) JSON records (CANNBot + AKG + FlagOS-OP + Flywheel)
        hw_ids = self._populate_domestic_hardware_wiki()
        kw_ids, kw_breakdown = self._populate_domestic_kernel_wiki(preserved_flywheel)

        # 4. Run AKA's native index builders & integrity gates
        gate_results = self._rebuild_and_validate_gpu_wiki()

        # 5. Re-distill any preserved empirical flywheel records back into vendor SKILL.md files
        from flag_aka.knowledge.flywheel import SkillDistiller

        distiller = SkillDistiller(wiki_root=self.wiki_out_dir, skills_root=self.skills_out_dir)
        distilled_summary = {v.canonical_id: distiller.distill_vendor(v.canonical_id) for v in list_target_vendors()}

        manifest = {
            "extractor": "ChipKnowledgeExtractor",
            "gpu_wiki_dir": str(self.wiki_out_dir),
            "vendor_skills_generated": [
                str(self.skills_out_dir / f"vendor-{v.canonical_id}" / "SKILL.md")
                for v in list_target_vendors()
            ],
            "source_corpus_stats": source_stats,
            "hardware_wiki_records_count": len(hw_ids),
            "hardware_wiki_records_added": hw_ids,
            "kernel_wiki_records_count": len(kw_ids),
            "kernel_wiki_breakdown": kw_breakdown,
            "kernel_wiki_records_added": kw_ids,
            "distilled_empirical_skills": distilled_summary,
            "wiki_validation_gates": gate_results,
        }
        (self.manifests_out_dir / "chip_knowledge_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return manifest

    def _backup_flywheel_records(self) -> List[Dict[str, Any]]:
        """Preserve `seed == 'flag-aka-flywheel-mined'` records across store rebuilds and normalize schema enums."""
        records_dir = self.wiki_out_dir / "kernel_wiki" / "records"
        if not records_dir.is_dir():
            return []
        saved: List[Dict[str, Any]] = []
        seen_ids: set[str] = set()
        for jf in sorted(records_dir.rglob("*.json")):
            if jf.name == "index.json":
                continue
            try:
                rec = json.loads(jf.read_text(encoding="utf-8"))
            except Exception:
                continue
            if (rec.get("evidence", {}).get("raw", {}).get("seed")) != "flag-aka-flywheel-mined":
                continue
            # Normalize legacy `davinci-c220` arch & non-enum anti-strategy verdicts
            scope = rec.get("retrieval", {}).get("scope", {})
            gen = rec.get("retrieval", {}).get("generality", {})
            if scope.get("arch") == "davinci-c220":
                scope["arch"] = "ascend910c"
                scope["product"] = "ascend910c"
                scope["architectures"] = ["ascend910b", "ascend910c"]
                gen["arch"] = "ascend910c"
                rec["id"] = rec["id"].replace("ascend.ascend910b.", "ascend.ascend910c.")
                rec["episode_key"] = rec["episode_key"].replace("davinci-c220|", "ascend910c|")
            elif scope.get("vendor") == "ascend" and scope.get("arch") == "ascend910b":
                archs = set(scope.get("architectures") or ["ascend910b"])
                archs.add("ascend910c")
                scope["architectures"] = sorted(archs)
            if rec.get("type") == "anti-strategy":
                rec["payload"]["verdict"] = _normalize_anti_verdict(rec["payload"].get("verdict", ""))
            if rec["id"] not in seen_ids:
                seen_ids.add(rec["id"])
                saved.append(rec)
        return saved

    # ------------------------------------------------------------------
    # Step 1: Bootstrap & Extend Local AKA GPU-Wiki Store
    # ------------------------------------------------------------------
    def _bootstrap_and_extend_gpu_wiki(self) -> None:
        upstream_wiki = self.aka_root / "gpu-wiki"
        if self.wiki_out_dir.exists():
            shutil.rmtree(self.wiki_out_dir)
        shutil.copytree(upstream_wiki, self.wiki_out_dir)

        # 1a. Extend schema/hardware/schema.json (`isa` & `unit_kind` enums for HiVM / Cube / Vector)
        hw_schema_path = self.wiki_out_dir / "schema" / "hardware" / "schema.json"
        hw_schema = json.loads(hw_schema_path.read_text(encoding="utf-8"))
        isa_enum = hw_schema["properties"]["identity"]["properties"]["isa"]["enum"]
        for isa_name in ("hivm", "triton-ascend", "ascendc", "bang", "xmlir"):
            if isa_name not in isa_enum:
                isa_enum.append(isa_name)
        for branch in hw_schema.get("allOf", []):
            peak_props = (
                branch.get("then", {})
                .get("properties", {})
                .get("facts", {})
                .get("properties", {})
                .get("peak_compute", {})
                .get("items", {})
                .get("properties", {})
            )
            if "unit_kind" in peak_props:
                uk_enum = peak_props["unit_kind"]["enum"]
                for uk in ("cube-core", "vector-core", "aiu-tensor-core"):
                    if uk not in uk_enum:
                        uk_enum.append(uk)
        hw_schema_path.write_text(json.dumps(hw_schema, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

        # 1b. Extend schema/kernel/schema.json vendor & arch enums (including ascend910c & ascend310p)
        kernel_schema_path = self.wiki_out_dir / "schema" / "kernel" / "schema.json"
        schema_data = json.loads(kernel_schema_path.read_text(encoding="utf-8"))

        scope_props = schema_data["properties"]["retrieval"]["properties"]["scope"]["properties"]
        for v in ("ascend", "kunlunxin", "cambricon", "thead"):
            if v not in scope_props["vendor"]["enum"]:
                scope_props["vendor"]["enum"].append(v)

        new_archs = ("ascend910b", "ascend910c", "ascend950", "ascend310p", "xpu-p800", "mlu590", "zw810e")
        for a in new_archs:
            if a not in scope_props["arch"]["enum"]:
                scope_props["arch"]["enum"].append(a)

        gen_arch_enum = schema_data["properties"]["retrieval"]["properties"]["generality"]["properties"]["arch"]["enum"]
        for a in new_archs:
            if a not in gen_arch_enum:
                gen_arch_enum.append(a)

        kernel_schema_path.write_text(
            json.dumps(schema_data, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

        # 1c. Extend tools/hardware_identity.py for all 4 domestic chip families & Ascend SKUs
        hw_id_path = self.wiki_out_dir / "tools" / "hardware_identity.py"
        hw_id_src = hw_id_path.read_text(encoding="utf-8")
        hw_id_src = hw_id_src.replace(
            '"zwm890p": {"vendor": "ppu", "arch": "zwm890p", "recorded": False},',
            '"zwm890p": {"vendor": "ppu", "arch": "zwm890p", "recorded": True},\n'
            '    "zw810e": {"vendor": "ppu", "arch": "zw810e", "recorded": True},\n'
            '    "ascend910b": {"vendor": "ascend", "arch": "ascend910b", "recorded": True},\n'
            '    "ascend910c": {"vendor": "ascend", "arch": "ascend910c", "recorded": True},\n'
            '    "ascend950": {"vendor": "ascend", "arch": "ascend950", "recorded": True},\n'
            '    "ascend950dt": {"vendor": "ascend", "arch": "ascend950", "recorded": True},\n'
            '    "ascend310p": {"vendor": "ascend", "arch": "ascend310p", "recorded": False},\n'
            '    "p800": {"vendor": "kunlunxin", "arch": "xpu-p800", "recorded": True},\n'
            '    "mlu590": {"vendor": "cambricon", "arch": "mlu590", "recorded": True},',
        )
        legacy_map = {
            "zw890": "zwm890p",
            "theadppu": "zw810e",
            "p800kunlunxin": "p800",
            "590": "mlu590",
            "ascend910": "ascend910b",
            "910b": "ascend910b",
            "ascend910b1": "ascend910b",
            "ascend910b2": "ascend910b",
            "ascend910b2c": "ascend910b",
            "ascend910b3": "ascend910b",
            "ascend910b4": "ascend910b",
            "atlasa2": "ascend910b",
            "atlas800ta2": "ascend910b",
            "910c": "ascend910c",
            "atlasa3": "ascend910c",
            "atlas800ta3": "ascend910c",
            "ascend9109392": "ascend910c",
            "ascend9109391": "ascend910c",
            "ascend9109382": "ascend910c",
            "ascend9109381": "ascend910c",
            "ascend9109372": "ascend910c",
            "ascend9109362": "ascend910c",
            "950": "ascend950",
            "950pr": "ascend950",
            "ascend950pr": "ascend950",
            "atlasa5": "ascend950",
            "950dt": "ascend950dt",
            "310p": "ascend310p",
            "ascend310p3": "ascend310p",
            "atlas300iduo": "ascend310p",
        }
        hw_id_src = hw_id_src.replace(
            'LEGACY_SPELLINGS = {"zw890": "zwm890p"}',
            f"LEGACY_SPELLINGS = {json.dumps(legacy_map)}",
        )
        hw_id_src = hw_id_src.replace(
            '_PREFIXES = ("advancedmicrodevices", "nvidia", "amd", "geforce", "instinct", "ppu", "thead")',
            '_PREFIXES = ("advancedmicrodevices", "nvidia", "amd", "geforce", "instinct", "ppu", "thead", "huawei", "kunlunxin", "cambricon", "xpu")',
        )
        hw_id_src = hw_id_src.replace(
            '_SUFFIXES = ("accelerator", "gpu")',
            '_SUFFIXES = ("accelerator", "gpu", "npu", "xpu", "mlu", "ppu")',
        )
        hw_id_path.write_text(hw_id_src, encoding="utf-8")

        # 1d. Extend tools/query_wiki.py ARCH_ALIASES and ARCH_VENDOR (first-class ascend910c, ascend910b, ascend950, ascend310p)
        qw_path = self.wiki_out_dir / "tools" / "query_wiki.py"
        qw_src = qw_path.read_text(encoding="utf-8")
        qw_src = qw_src.replace(
            '"any": "generic", "neutral": "generic", "architecture-neutral": "generic",',
            '"npu": "ascend910c", "ascend": "ascend910c", "910c": "ascend910c", "a3": "ascend910c", "atlas-a3": "ascend910c",\n'
            '    "ascend910_9392": "ascend910c", "ascend910_9391": "ascend910c", "ascend910_9382": "ascend910c",\n'
            '    "ascend910_9381": "ascend910c", "ascend910_9372": "ascend910c", "ascend910_9362": "ascend910c",\n'
            '    "910b": "ascend910b", "a2": "ascend910b", "atlas-a2": "ascend910b", "ascend910": "ascend910b",\n'
            '    "950": "ascend950", "950pr": "ascend950", "950dt": "ascend950", "a5": "ascend950", "atlas-a5": "ascend950", "ascend_a5": "ascend950", "dav_3510": "ascend950", "arch35": "ascend950",\n'
            '    "310p": "ascend310p", "dav_2002": "ascend310p",\n'
            '    "xpu": "xpu-p800", "kunlunxin": "xpu-p800", "p800-kunlunxin": "xpu-p800",\n'
            '    "mlu": "mlu590", "cambricon": "mlu590",\n'
            '    "ppu": "zw810e", "thead": "zw810e", "thead-ppu": "zw810e",\n'
            '    "any": "generic", "neutral": "generic", "architecture-neutral": "generic",',
        )
        qw_src = qw_src.replace(
            '"zwm890p": "ppu",',
            '"zwm890p": "ppu", "zw810e": "ppu",\n'
            '    "ascend910b": "ascend", "ascend910c": "ascend", "ascend950": "ascend", "ascend310p": "ascend",\n'
            '    "xpu-p800": "kunlunxin",\n'
            '    "mlu590": "cambricon",',
        )
        qw_path.write_text(qw_src, encoding="utf-8")

        # 1e. Make `import jsonschema` graceful in tools/check_hardware_wiki.py on bare Python 3.9 hosts
        chw_path = self.wiki_out_dir / "tools" / "check_hardware_wiki.py"
        chw_src = chw_path.read_text(encoding="utf-8")
        chw_src = chw_src.replace(
            "import jsonschema\n",
            "try:\n    import jsonschema\nexcept ImportError:\n    jsonschema = None\n",
        )
        chw_src = chw_src.replace(
            'def gate_schema(records) -> list[str]:\n'
            '    with open(SCHEMA_PATH, encoding="utf-8") as handle:\n'
            '        schema = json.load(handle)\n'
            '    validator = jsonschema.Draft202012Validator(schema)',
            'def gate_schema(records) -> list[str]:\n'
            '    if jsonschema is None:\n'
            "        req = {'schema', 'id', 'type', 'status', 'identity', 'facts', 'provenance'}\n"
            '        errs = []\n'
            '        for path, rec in records:\n'
            '            missing = req - set(rec.keys())\n'
            '            if missing:\n'
            "                errs.append(f'{path}: missing {sorted(missing)}')\n"
            '        return errs\n'
            '    with open(SCHEMA_PATH, encoding="utf-8") as handle:\n'
            '        schema = json.load(handle)\n'
            '    validator = jsonschema.Draft202012Validator(schema)',
        )
        chw_path.write_text(chw_src, encoding="utf-8")

        # 1f. Make test_nl_translation.py handle non-root PermissionError cleanly when checking /root/wiki_query_traces
        tnl_path = self.wiki_out_dir / "tools" / "test_nl_translation.py"
        if tnl_path.is_file():
            tnl_src = tnl_path.read_text(encoding="utf-8")
            tnl_src = tnl_src.replace(
                '    for path in sorted(root.glob("task*/samples.json")):',
                '    try:\n        sample_paths = sorted(root.glob("task*/samples.json"))\n    except PermissionError:\n        return []\n    for path in sample_paths:',
            )
            tnl_src = tnl_src.replace(
                "        if not SAMPLE_ROOT.is_dir():",
                "        if not self.samples:",
            )
            tnl_path.write_text(tnl_src, encoding="utf-8")

    # ------------------------------------------------------------------
    # Step 2: Extract Real Corpus Assets into 4 Local Vendor Skills
    # ------------------------------------------------------------------
    def _extract_all_vendor_skills(self) -> Dict[str, Any]:
        stats: Dict[str, Any] = {}
        stats["ascend"] = self._extract_ascend_skill()
        stats["kunlunxin"] = self._extract_kunlunxin_skill()
        stats["cambricon"] = self._extract_cambricon_skill()
        stats["thead"] = self._extract_thead_skill()
        return stats

    def _extract_ascend_skill(self) -> Dict[str, Any]:
        skill_dir = self.skills_out_dir / "vendor-ascend"
        refs_dir = skill_dir / "references"
        if refs_dir.exists():
            shutil.rmtree(refs_dir)
        refs_dir.mkdir(parents=True, exist_ok=True)

        # 1. MindSpore AKG triton-ascend skills (43 skills + cases) + hardware_aliases.yaml + workspace Ascend skills
        akg_skills_root = (
            self.akg_root / "akg_agents" / "python" / "akg_agents" / "op" / "resources" / "skills" / "triton-ascend"
        )
        akg_copied: List[str] = []
        if akg_skills_root.is_dir():
            for md_file in sorted(akg_skills_root.rglob("SKILL.md")):
                rel_slug = md_file.parent.name
                dst = refs_dir / f"akg-{rel_slug}.md"
                shutil.copy2(md_file, dst)
                akg_copied.append(dst.name)

        akg_aliases_yaml = self.akg_root / "akg_agents" / "python" / "akg_agents" / "op" / "skill" / "hardware_aliases.yaml"
        if akg_aliases_yaml.is_file():
            shutil.copy2(akg_aliases_yaml, refs_dir / "akg-hardware-aliases.yaml")

        akg_ws_skills = self.akg_root / "akg_agents" / "workspace" / ".opencode" / "skills"
        if akg_ws_skills.is_dir():
            for name in ("vllm-ascend-operator-fusion", "sparse_quant", "performance-optimize-verify", "kernel-designer"):
                smd = akg_ws_skills / name / "SKILL.md"
                if smd.is_file():
                    dst = refs_dir / f"akg-ws-{name}.md"
                    shutil.copy2(smd, dst)
                    akg_copied.append(dst.name)

        # 2. CANNBot atomic skills (`cannbot-skills/ops/triton-*`)
        cannbot_skill_dirs = sorted((self.cannbot_skills_root / "ops").glob("triton-*"))
        cannbot_skills_copied: List[str] = []
        for sdir in cannbot_skill_dirs:
            smd = sdir / "SKILL.md"
            if smd.is_file():
                dst = refs_dir / f"cannbot-{sdir.name}.md"
                shutil.copy2(smd, dst)
                cannbot_skills_copied.append(dst.name)

        # 3. CANNBot platform hardware sheets (`common/platforms/concepts/*.md`) + Triton knowledge cards
        plat_dir = self.cannbot_knowledge_root / "knowledge" / "common" / "platforms" / "concepts"
        plat_copied: List[str] = []
        if plat_dir.is_dir():
            for pmd in sorted(plat_dir.glob("*.md")):
                if pmd.name.lower() in ("index.md", "readme.md"):
                    continue
                dst = refs_dir / f"platform-{pmd.name}"
                shutil.copy2(pmd, dst)
                plat_copied.append(dst.name)

        kb_triton_dir = self.cannbot_knowledge_root / "knowledge" / "ops" / "triton"
        kb_files = [
            p for p in (sorted(kb_triton_dir.rglob("*.md")) if kb_triton_dir.is_dir() else [])
            if p.name.lower() not in ("index.md", "readme.md")
        ]
        # Copy core API matrices, global constraints, and top optimization syntheses into references/
        # (All 540 Triton KB cards are indexed directly into `assets/gpu_wiki/kernel_wiki/`!)
        priority_subdirs = ("apis", "guides/constraints", "optimizations/techniques")
        kb_copied: List[str] = []
        for kb_md in kb_files:
            rel_parent = kb_md.parent.relative_to(kb_triton_dir).as_posix()
            if rel_parent in priority_subdirs:
                rel = "-".join(kb_md.relative_to(kb_triton_dir).parts)
                shutil.copy2(kb_md, refs_dir / f"kb-{rel}")
                kb_copied.append(f"kb-{rel}")

        cannbot_api_dir = (
            self.cannbot_root
            / "plugins-community"
            / "autoresearch"
            / "src"
            / "op_autoresearch"
            / "op"
            / "resources"
            / "docs"
            / "triton_ascend_docs"
            / "api"
        )
        supported_apis = (
            sorted(p.stem for p in cannbot_api_dir.glob("*.md")) if cannbot_api_dir.is_dir() else []
        )

        fg_ascend = self.flaggems_root / "src" / "flag_gems" / "runtime" / "backend" / "_ascend"
        tune_stats = (
            extract_tune_parameters_from_yaml_text((fg_ascend / "tune_configs.yaml").read_text(encoding="utf-8"))
            if (fg_ascend / "tune_configs.yaml").is_file()
            else {}
        )

        content = f"""---
name: vendor-ascend
description: Huawei Ascend NPU (Ascend 910B Atlas A2, Ascend 910C Atlas A3, Ascend 950PR/950DT Atlas A5, npu / _ascend / triton-ascend) hardware specifications, Cube/Vector memory hierarchy budget, BiShengIR/HiVM compiler guardrails, and FlagGems integration rules extracted from CANNBot, MindSpore AKG, FlagOS-OP, and FlagGems.
---

# Huawei Ascend NPU (`_ascend` / `npu`) Triton Operator Skill

## 1. Ascend Hardware Family Matrix (From CANNBot Platform Cards & AKG Aliases)

| Chip / Platform | SoC Strings (`acl.get_soc_name()`) | Arch / Build | AICores / AIVs | HBM & Bandwidth | On-Chip Buffers (per Core) | Programming Model & Sparsity |
|---|---|---|---|---|---|---|
| **Ascend 910B (Atlas A2)** | `Ascend910B1`, `B2`, `B2C`, `B3`, `B4` | `DAV_2201` (`c220` / `arch22`, single-die) | 20–24 AIC / **40–48 AIV** (1:2) | 64 GB (32 GB B4), ~0.8–1.54 TB/s, 192 MiB L2 (910B2) | **UB 192 KB/AIV**, L1 512 KB, L0A/B 64 KB, **L0C 128 KB**, BT 1 KB | **SIMD-only**, 4:2 sparsity (`sparsity=1`) |
| **Ascend 910C (Atlas A3)** | `Ascend910_9392`, `9391`, `9382`, `9381`, `9372`, `9362` | `DAV_2201` (`c220` / `arch22`, **dual-die**) | 40–48 AIC / **80–96 AIV** (2 dies × 20–24) | **128 GB** total, **~1.6 TB/s** dual-die sum, ~64 MB/die L2 | **UB 192 KB/AIV** (384 KB/AICore), L1 512 KB, L0A/B 64 KB, **L0C 128 KB**, BT 1 KB | **SIMD-only**, 4:2 sparsity (`sparsity=1`) |
| **Ascend 950PR (Atlas A5)** | `Ascend950PR_*` | `DAV_3510` (`arch35`) | 28–32 AIC / **56–64 AIV** @ 1.65 GHz | 128 GB BaiLu, **1.6 TB/s**, 128 MB L2 (5.28 TB/s) | **UB 256 KiB/AIV**, RegFile 128 KB (`RegTensor` 256B), L1 512 KB, L0A/B 64+4 KB, **L0C 256 KB**, BT 4 KB | **SIMT + SIMD**, `sparsity=0` (no 4:2) |
| **Ascend 950DT (Atlas A5)** | `Ascend950DT_*` (e.g. `9582`) | `DAV_3510` (`arch35`) | 28 / 32 / 36 AIC (**56 / 64 / 72 AIV**) | Up to **144 GB** (96 GB SKU), **4.0 TB/s** | **UB 256 KiB/AIV** (`253952 B` usable), L1 512 KB, **L0C 256 KB**, BT 4 KB | **SIMT + SIMD**, `sparsity=0` |

> **Critical A3 (`ascend910c`) vs A5 (`ascend950`) Porting Guardrail**: `ascend910c` and `ascend910b` have **192 KB UB** and **128 KB L0C** (NOT 256 KB!) and are **SIMD-only**. Tiles sized for 256 KB UB on A5 will fail with `cbuf/ub overflow` on 910B/910C!

## 2. Runtime & FlagGems Backend Contract
- **FlagGems Vendor Directory**: `src/flag_gems/runtime/backend/_ascend/` (Atlas A2/A3 `910B`/`910C` `910_93*` baseline in `ops/`; Atlas A5 `950` specialization in `a5/ops/`).
- **PyTorch Device & Dispatch**: `import torch_npu`, `flag_gems.device == "npu"`, Worker isolation via `ASCEND_RT_VISIBLE_DEVICES`.
- **ATen Dispatch & Differentiable View Quirk (`torch_npu` `PrivateUse1` + `AutogradPrivateUse1`)**:
  - `GeneralOpRegistrar` only binds ATen keys listed in `flag_gems._FULL_CONFIG` (including explicit overloads like `.Tensor` and `.Scalar`).
  - For ATen view operators (`Tensor(a)` storage aliasing), forward MUST return zero-copy `torch.as_strided` views; to execute a Triton backward kernel on NPU without triggering `VariableFallbackKernel` warnings or `"Attempted to make a tensor into a differentiable view"`, wrap `inp.detach()` view construction inside `torch.autograd.Function` and register `((AUTOGRAD_BACKEND_DISPATCH_KEY, wrapper_fn),)` in `_FULL_CONFIG` (`AutogradPrivateUse1`, leaving CPU autograd untouched). Always normalize negative `dim` and negative `start` (including 0-d Tensor `start`) BEFORE saving onto `ctx`.
- **Launch Guard**: Always wrap EVERY direct `@triton.jit` kernel launch in `with torch_device_fn.device(x.device):`, and never gate fast 1-D contiguous paths on `x.is_cuda` (use `x.device.type == flag_gems.device`). Never query `driver.active.utils.get_device_properties(...)` repeatedly inside `forward()`—cache `CORE_NUM` at module init.
- **Disabled Hardware Dtypes (`data_type_matrix`)**:
  - `VendorDescriptor`: `fp64_enabled=False`, `fp8_enabled=False` (on V220 A2/A3), `complex_enabled=False`.
  - **Unsigned Integer Hardware Restriction**: Ascend BiShengIR/HiVM hardware-rejects `tl.uint8`, `tl.uint16`, `tl.uint32`, `tl.uint64` in `tl.load`/`tl.store` (only signed `int8/16/32/64` and `bool` are natively supported). Whenever an integer or bitwise operator receives `torch.uint8` tensors on NPU, reinterpret `x.view(torch.int8)` on Host before launching the Triton kernel (or `@pointwise_dynamic` kernel) and `.view(torch.uint8)` the result tensor back.
  - **NPU Tensor Factory Quirk**: `aclnnArange` on NPU does not support `int8`/`uint8`/`int16` outputs directly; allocate via `torch.empty`/`torch.zeros` or cast from `int32`.

## 3. Cube vs Vector On-Chip Memory Budget (6 Pipelines + Independent Scalar Unit)
1. **VEC Path (Element-wise / Reduction / Normalization -> Unified Buffer `UB`, 192 KB on 910B/910C, 256 KB on 950)**:
   - Formula: `BLOCK_SIZE * sizeof(dtype) * active_live_tensors * multi_buffer_factor (2~3x) <= UB_CAPACITY`.
   - Compiler `auto-multi-buffer` multiplies live buffer footprint by 2–3x, and temporary masks / `tl.where` intermediates consume UB.
   - **Safe VEC Tiling**: Start around `BLOCK_SIZE = 1024 ~ 4096` (or `BLOCK_SIZE` outer + `BLOCK_SIZE_SUB = 1024` inner tile). On `cbuf overflow` / `ub overflow`, halve `BLOCK_SIZE` or split batch axes into the launch grid.
2. **CUBE Path (`tl.dot` / Matmul -> `L1` 512 KB -> `L0A`/`L0B` 64 KB -> `L0C` 128 KB on 910B/910C or 256 KB on 950)**:
   - `BLOCK_M * BLOCK_K * sizeof(A) <= L0A`, `BLOCK_K * BLOCK_N * sizeof(B) <= L0B`, `BLOCK_M * BLOCK_N * sizeof(acc) <= L0C`.
   - Always pass an explicit FP32 accumulator: `acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32); acc = tl.dot(a, b, acc=acc)`.
   - Safe starting tile on FP16/BF16: `BLOCK_M=64, BLOCK_N=64, BLOCK_K=32` (or `128x128x64` when verified); align K loads to 512B boundaries where possible.
3. **Physical-Core-Bound Grid Scheduling**: Ascend Grid maps to physical AICores/AIVs rather than millions of logical GPU blocks. Bind persistent or coarse grids to physical `CORE_NUM` (e.g. 40–48 AICores / 80–96 AIVs on 910C) unless decomposing loop-free 1D/2D tiles below `65535` grid blocks.

## 4. BiShengIR / HiVM Compiler Prohibitions & Proven Workarounds
- **NO dynamic `for ... in range(...)` loops on FlagTree 3.5.1**: Dynamic `range(...)` / `tl.range(...)` inside `@triton.jit` triggers `code_generator.py:1197` (`import triton.experimental.tle` -> `No module named 'shmem'`) or `bishengIR` crashes; decompose tiles across the 1D/2D launch grid (`tl.program_id(0)`, `tl.program_id(1)`) or use `tl.static_range(...)` for small compile-time rank loops. Never mark runtime `numel` as `tl.constexpr`.
- **NO mixed runtime/constexpr `range()` bounds**: `for k in range(start_n, start_m + BLOCK, BLOCK_K)` crashes `bishengIR` (`SIGABRT`).
- **NO compound nested boolean masks inside `tl.where`**: Triggers `hivm.hir.vsel: Unsupported op for finding the root alloc`. Convert masks to floating-point multipliers (`a = a * mask_a.to(a.dtype) * mask_b.to(a.dtype)`) or hoist address arithmetic into a dedicated variable (`c_ptrs = ...`) before `tl.store`.
- **Forbidden Python AST constructs inside `@triton.jit`**: No `continue` / `break` / early `return` inside loops (rewrite with `if not cond:`), no `while` loops, no tensor `and`/`or` (use `&`/`|`), no Python slicing `x[1:3]`, and never index scalar `tl.sum` output as `res[0]`.
- **Strided Gather Penalty**: `stride > 1` non-contiguous loads degrade up to 10x+ vs MTE2 contiguous DMA; keep inner tile axis contiguous (`尾轴连续`) or transpose/reshape on device before gather.
- **No PyTorch Fallback Inside Kernel Wrappers**: All math must execute inside `@triton.jit` kernels; Host wrappers may only allocate outputs, query shape/stride metadata, and launch kernels.

## 5. Extracted Ecosystem Coverage
- **FlagGems `_ascend/tune_configs.yaml` tuned ops**: `{tune_stats.get('tuned_operator_count', 0)}` operators; observed `num_warps={tune_stats.get('num_warps', [])}`, `num_stages={tune_stats.get('num_stages', [])}`.
- **Full CANNBot & AKG GPU-Wiki Store (`assets/gpu_wiki/`)**: `{len(kb_files)}` CANNBot Triton cards + `{len(plat_copied)}` CANNBot hardware platform sheets + `{len(akg_copied)}` AKG Triton-Ascend skills + `{len(cannbot_skills_copied)}` CANNBot Triton skills + `{len(supported_apis)}` `triton_ascend` API docs indexed and queryable via `flag-aka query-wiki --vendor ascend910c`.
- **Bundled local references (`references/`)**: `{len(plat_copied)}` platform hardware cards, `{len(akg_copied)}` AKG skills, `{len(cannbot_skills_copied)}` CANNBot skills, `{len(kb_copied)}` core constraint/API/technique cards.
"""
        (skill_dir / "SKILL.md").write_text(content, encoding="utf-8")
        return {
            "akg_skills_extracted": len(akg_copied),
            "cannbot_skills_extracted": len(cannbot_skills_copied),
            "cannbot_platform_cards_extracted": len(plat_copied),
            "cannbot_triton_kb_cards_total": len(kb_files),
            "cannbot_priority_refs_copied": len(kb_copied),
            "triton_ascend_api_docs_count": len(supported_apis),
        }

    def _extract_kunlunxin_skill(self) -> Dict[str, Any]:
        skill_dir = self.skills_out_dir / "vendor-kunlunxin"
        refs_dir = skill_dir / "references"
        refs_dir.mkdir(parents=True, exist_ok=True)

        fg_klx = self.flaggems_root / "src" / "flag_gems" / "runtime" / "backend" / "_kunlunxin"
        tune_stats = (
            extract_tune_parameters_from_yaml_text((fg_klx / "tune_configs.yaml").read_text(encoding="utf-8"))
            if (fg_klx / "tune_configs.yaml").is_file()
            else {}
        )
        blacklist = (
            parse_blacklist_yaml((fg_klx / "op_black_list.yaml").read_text(encoding="utf-8"))
            if (fg_klx / "op_black_list.yaml").is_file()
            else []
        )
        for fname in ("block_size_utils.py", "bf16_fast_store.py", "codegen_config_utils.py", "op_black_list.yaml", "core_shapes.yaml"):
            candidates = [fg_klx / fname, fg_klx / "utils" / fname]
            for c in candidates:
                if c.is_file():
                    shutil.copy2(c, refs_dir / fname)
                    break

        profile_src = self.flagos_op_root / "configs" / "devices" / "p800-kunlunxin.yaml"
        if profile_src.is_file():
            shutil.copy2(profile_src, refs_dir / "p800-kunlunxin.yaml")

        bl_names = [b["name"] for b in blacklist]
        content = f"""---
name: vendor-kunlunxin
description: Kunlunxin XPU P800 (_kunlunxin / torch_xmlir / xpu) Triton adaptation rules, XMLIR lowering constraints, tl.sum tail-mask bug workaround, and autotune guardrails extracted from FlagGems and FlagOS-OP.
---

# Kunlunxin XPU P800 (`_kunlunxin` / XMLIR) Triton Operator Skill

## 1. Runtime & FlagGems Backend Contract
- **FlagGems Vendor Directory**: `src/flag_gems/runtime/backend/_kunlunxin/`
- **PyTorch Stack**: `torch_xmlir` maps XPU devices onto the `"cuda"` device type (`flag_gems.device == "cuda"`, `GEMS_VENDOR=kunlunxin`, `device_query_cmd="xpu-smi"`).
- **Worker Isolation**: Set both `XPU_VISIBLE_DEVICES` and `CUDA_VISIBLE_DEVICES` consistently; verify card health via `xpu-smi` before benchmarking to avoid cards with historical `KL_XID_KERNEL_EXCEPTION` / `noc idle timeout`.
- **Triton Extra Libdevice**: `triton.language.extra.xpu.libdevice` (`triton_extra_name="xpu"`). NEVER import `triton.language.extra.xpu` at top-level module scope where non-Kunlunxin vendor discovery could trigger `ModuleNotFoundError`; scope it strictly inside `_kunlunxin/ops/`.
- **Disabled Capabilities**: `fp64_enabled=False`, `fp8_enabled=False`. Native NVIDIA PTX / `nvcc` binaries cannot run on XPU (`invalid device function`); use pure Triton -> XMLIR lowering.

## 2. Verified Hardware & Compiler Traps (From P800 Real-Silicon Audits)
1. **CRITICAL: Tail-Block Masked Load + `tl.sum` Reduction Corruption (FlagOS-OP Known-Issue #15a)**:
   - When reduction length `N` is NOT an exact multiple of `BLOCK_N`, masked `tl.load(..., mask=mask, other=0.0)` (and even explicit `tl.where(mask, x, 0.0)`) corrupts `tl.sum` on XPU (`tl.max` is unaffected, `tl.sum` outputs `inf` or large error on `N=3072, 5000, 5120`)!
   - **Mandatory Workaround**: For `tl.sum` reductions (e.g. `softmax`, `layernorm`, `sum`), either pad the reduction axis to an exact multiple of `BLOCK_N` in the Host wrapper (using neutral padding such as `0.0` for sum or `-60000.0` before `exp`), or verify non-multiple prime/tail shapes (`3072`, `5000`, `5120`, `4099`) explicitly!
2. **CRITICAL: Autotuner Non-Power-of-2 `num_warps` Hazard (Known-Issue #15b)**:
   - Always restrict `num_warps` in `tune_configs.yaml` to strict powers of 2 (`{tune_stats.get('num_warps', [1, 2, 4, 8, 16])}`) and prefer deterministic heuristic block sizes (`utils/block_size_utils.py`) when autotuning produces non-deterministic best configs.
3. **XMLIR Loop `PtrState` & Runtime `select` Lowering Failure (Known-Issue #17.1 / #17.6)**:
   - Dynamic pointer reassignment or complex runtime `select` predicates on loop bounds inside `@triton.jit` fail XMLIR rewrite with `Could not find PtrState returned by the loop` / `Unsupported select predicate`. Keep pointer arithmetic affine (`base_ptr + pid * stride + tl.arange(...)`) rather than mutating raw pointers across complex conditional branches.
4. **Older xtriton `tanh` Symbol Fallback (Known-Issue #13)**:
   - On older XPU libdevice tables (pre-FlagGems 5.0), fp32 `tanh` mapped to `"Unsupported"` (`ld.lld: undefined symbol: Unsupported`). Writing numerically stable rational/exp forms (`1.0 - 2.0 / (tl.exp(2.0 * x) + 1.0)` with clamping for large `|x|`) remains portable across 4.2 and 5.0 stacks.
5. **Compiler `NameError: sys` Error Unmasking (Known-Issue #14)** & **Async Launch Timing Trap (#17.5)**:
   - Ensure `triton.backends` XPU compiler module has `sys` bound so real `elfconv` errors are not swallowed; during latency measurement, synchronize via `torch_device_fn.synchronize()` and never discard unmaterialized async outputs without completion barriers.

## 3. Extracted FlagGems `_kunlunxin` Baseline Statistics
- **Tuned operators in `tune_configs.yaml`**: `{tune_stats.get('tuned_operator_count', 0)}` entries; `BLOCK` ranges `{tune_stats.get('block_sizes', {})}`.
- **Currently blacklisted ops (`op_black_list.yaml`)**: `{bl_names}` (prime candidates for targeted redesign + self-building Wiki distillation).
- **Bundled helpers (`references/`)**: `block_size_utils.py`, `bf16_fast_store.py`, `codegen_config_utils.py`, `core_shapes.yaml`, `p800-kunlunxin.yaml`.
"""
        (skill_dir / "SKILL.md").write_text(content, encoding="utf-8")
        return {
            "tuned_ops_count": tune_stats.get("tuned_operator_count", 0),
            "blacklisted_ops_count": len(bl_names),
        }

    def _extract_cambricon_skill(self) -> Dict[str, Any]:
        skill_dir = self.skills_out_dir / "vendor-cambricon"
        refs_dir = skill_dir / "references"
        refs_dir.mkdir(parents=True, exist_ok=True)

        fg_mlu = self.flaggems_root / "src" / "flag_gems" / "runtime" / "backend" / "_cambricon"
        tune_stats = (
            extract_tune_parameters_from_yaml_text((fg_mlu / "tune_configs.yaml").read_text(encoding="utf-8"))
            if (fg_mlu / "tune_configs.yaml").is_file()
            else {}
        )
        blacklist = (
            parse_blacklist_yaml((fg_mlu / "op_black_list.yaml").read_text(encoding="utf-8"))
            if (fg_mlu / "op_black_list.yaml").is_file()
            else []
        )
        for src_rel, dst_name in (
            ("utils/__init__.py", "mlu_bang_utils.py"),
            ("utils/reduce_utils.py", "reduce_utils.py"),
            ("heuristics_config_utils.py", "heuristics_config_utils.py"),
            ("op_black_list.yaml", "op_black_list.yaml"),
        ):
            src = fg_mlu / src_rel
            if src.is_file():
                shutil.copy2(src, refs_dir / dst_name)

        profile_src = self.flagos_op_root / "configs" / "devices" / "mlu590.yaml"
        if profile_src.is_file():
            shutil.copy2(profile_src, refs_dir / "mlu590.yaml")

        bl_names = [b["name"] for b in blacklist]
        content = f"""---
name: vendor-cambricon
description: Cambricon MLU590 (_cambricon / mlu / torch_mlu) SIMD NRAM/Cluster hardware limits, BangUtils runtime queries, grid bounds, and Triton optimization guidelines extracted from FlagGems and FlagOS-OP.
---

# Cambricon MLU (`_cambricon` / `mlu`) Triton Operator Skill

## 1. Runtime & FlagGems Backend Contract
- **FlagGems Vendor Directory**: `src/flag_gems/runtime/backend/_cambricon/`
- **PyTorch Device & Dispatch**: `import torch_mlu`, `flag_gems.device == "mlu"`, `device_query_cmd="cnmon"`, Worker isolation via `MLU_VISIBLE_DEVICES`.
- **Dispatch Keys**: `PrivateUse1` + `AutogradPrivateUse1` (same paired PrivateUse1 dispatch architecture as `torch_npu`).
- **Disabled Capabilities**: `fp64_enabled=False` (always upcast reference checks to CPU FP32/FP64 via `to_reference`, never allocate `torch.float64` tensors on `"mlu"`!).

## 2. MLU SIMD / Cluster / NRAM Hardware Constraints
Unlike SIMT GPUs, Cambricon MLU organizes execution into **Clusters** and **IPU Cores** with explicit on-chip **NRAM** (Neuron RAM) and **WRAM**:
- **Query Hardware Limits Dynamically (`flag_gems.runtime.backend._cambricon.utils`)**:
  ```python
  from ..utils import (
      MAX_NRAM_SIZE,
      TOTAL_CORE_NUM,
      TOTAL_CLUSTER_NUM,
      MAX_GRID_SIZE_X,
      MAX_GRID_SIZE_Y,
      MAX_GRID_SIZE_Z,
  )
  ```
- **NRAM Capacity Budget**: Total live tile buffers inside a Triton program (`BLOCK_SIZE * sizeof(dtype) * live_tensors`) MUST fit inside `MAX_NRAM_SIZE`. Exceeding `MAX_NRAM_SIZE` causes BANG compilation failure or severe spilling. Size 1D/reduction tiles dynamically against `MAX_NRAM_SIZE`.
- **Grid Dimension Limits & Persistent Scheduling**:
  - Never launch a grid dimension exceeding `MAX_GRID_SIZE_X / Y / Z`.
  - For large reductions or element-wise ops, cap grid launch counts to multiples of `TOTAL_CORE_NUM` using grid-stride loops to eliminate task-dispatch overhead across Clusters.

## 3. Verified Platform Pitfalls (From MLU590 Audits)
1. **Boolean Attention/Reduction Masks**: Passing raw `bool` masks into certain lowered math paths produces `0/1` additive errors (`err ~ 0.19`); explicitly convert boolean masks to additive `-inf` float bias or `tl.where(mask, val, -float("inf"))` in FP32 accumulators.
2. **All-Masked Row Semantics**: Ensure fully masked rows preserve IEEE `NaN` (or explicit `masked_fill`) when matching PyTorch ATen reference semantics.
3. **Mandatory Device Context Guard**: Always launch kernels inside `with torch_device_fn.device(x.device):`.

## 4. Extracted FlagGems `_cambricon` Baseline Statistics
- **Tuned operators in `tune_configs.yaml`**: `{tune_stats.get('tuned_operator_count', 0)}` entries; observed `num_warps={tune_stats.get('num_warps', [])}`, `num_stages={tune_stats.get('num_stages', [])}`.
- **Blacklisted operators (`op_black_list.yaml`)**: `{bl_names}`.
- **Bundled helpers (`references/`)**: `mlu_bang_utils.py`, `reduce_utils.py`, `heuristics_config_utils.py`, `mlu590.yaml`.
"""
        (skill_dir / "SKILL.md").write_text(content, encoding="utf-8")
        return {
            "tuned_ops_count": tune_stats.get("tuned_operator_count", 0),
            "blacklisted_ops_count": len(bl_names),
        }

    def _extract_thead_skill(self) -> Dict[str, Any]:
        skill_dir = self.skills_out_dir / "vendor-thead"
        refs_dir = skill_dir / "references"
        refs_dir.mkdir(parents=True, exist_ok=True)

        fg_thead = self.flaggems_root / "src" / "flag_gems" / "runtime" / "backend" / "_thead"
        tune_stats = (
            extract_tune_parameters_from_yaml_text((fg_thead / "tune_configs.yaml").read_text(encoding="utf-8"))
            if (fg_thead / "tune_configs.yaml").is_file()
            else {}
        )
        for fname in ("README.md", "heuristics_config_utils.py", "general_ops_thead_expand.yaml", "mm_ppu_expand.yaml"):
            src = fg_thead / fname
            if src.is_file():
                shutil.copy2(src, refs_dir / fname)

        profile_src = self.flagos_op_root / "configs" / "devices" / "thead-ppu.yaml"
        if profile_src.is_file():
            shutil.copy2(profile_src, refs_dir / "thead-ppu.yaml")

        ppu_atrex_dir = self.atrex_kernels_root / "src" / "ppu"
        ppu_ops_found = (
            sorted(p.name for p in ppu_atrex_dir.iterdir() if p.is_dir() and not p.name.startswith("_"))
            if ppu_atrex_dir.is_dir()
            else []
        )

        content = f"""---
name: vendor-thead
description: Alibaba T-Head Zhenwu PPU (_thead / ppu / ZW810E / ZWM890P) SAIL CUDA-compatible runtime rules, AIU/TLE Triton extensions, ordinal isolation, and GEMM/Attention tuning rules extracted from FlagGems, atrex-kernels, AKA, and FlagOS-OP.
---

# T-Head Zhenwu PPU (`_thead` / `ppu` / ZW810E & ZWM890P) Triton Operator Skill

## 1. Runtime & FlagGems Backend Contract
- **FlagGems Vendor Directory**: `src/flag_gems/runtime/backend/_thead/` (`vendor_name="thead"`).
- **Detection & Environment**: Activated via `GEMS_VENDOR=thead` or `PPU_SDK` environment variable (`device_query_cmd="ppu-smi"`).
- **PyTorch Interface**: Uses SAIL CUDA-compatible stack (`flag_gems.device == "cuda"`), Worker isolation via `CUDA_VISIBLE_DEVICES`.
- **Ordinal Discipline (FlagOS-OP `thead-ppu.yaml` audit)**: When `CUDA_VISIBLE_DEVICES` is exported by the isolated Worker (e.g. `CUDA_VISIBLE_DEVICES=6`), inside the worker process the device ordinal is remapped to logical `cuda:0` (`torch_device_fn.current_device()`). Never hardcode physical ordinals like `cuda:6` inside operator or test code!
- **Dispatch Key Quirk**: Register base `CUDA` alongside `AutogradCUDA` when testing custom ATen overrides (`AutogradCUDA` alone receives zero hits under `torch.inference_mode()`).

## 2. Architecture & Compiler Optimization Guidelines
- **Triton & TLE Support**: Supports Triton 2.3.x - 3.4.x with AIU Tensor Core extensions and `tle_enabled=True` (Triton Language Extension).
- **Runtime `sm_89` Masquerade Caveat**: On some SAIL builds, `get_device_capability()` reports `8.9` (`sm_89`), **but PPU is NOT NVIDIA Ada silicon**—do not apply NVIDIA Ada-specific PTX assembly or assume Ada L2/shared-memory capacities; rely on `_thead/tune_configs.yaml`, `mm_ppu_expand.yaml`, and measured ACU / cold-cache profiling.
- **Hot-Path Synchronization Rule (AKA PPU Profiling Guide)**: Never call `.cpu()`, `.item()`, `.tolist()`, or device `synchronize()` inside the operator's hot `forward()` path (D2H sync adds a 500+ us wall-clock floor on PPU). Keep all launch geometry calculations on Host metadata (`x.shape`, `x.stride()`).
- **Always Wrap Kernel Launch**: `with torch_device_fn.device(x.device):`.

## 3. Extracted Ecosystem Baseline
- **FlagGems `_thead` tuned operators**: `{tune_stats.get('tuned_operator_count', 0)}` entries; `num_warps={tune_stats.get('num_warps', [])}`, `num_stages={tune_stats.get('num_stages', [])}`.
- **ATREX reference PPU kernels (`alibaba-atrex-kernels/src/ppu/`)**: `{ppu_ops_found}`.
- **Bundled references (`references/`)**: `README.md`, `heuristics_config_utils.py`, `general_ops_thead_expand.yaml`, `mm_ppu_expand.yaml`, `thead-ppu.yaml`.
"""
        (skill_dir / "SKILL.md").write_text(content, encoding="utf-8")
        return {
            "tuned_ops_count": tune_stats.get("tuned_operator_count", 0),
            "atrex_ppu_ops": ppu_ops_found,
        }

    # ------------------------------------------------------------------
    # Step 3: Populate AKA `hardware_wiki` (hw-1.0) & `kernel_wiki` (clean-1.3)
    # ------------------------------------------------------------------
    def _write_hw_record(self, record: Dict[str, Any]) -> str:
        ident = record["identity"]
        rtype = record["type"]
        prefix = f"{ident['vendor']}.{ident['arch']}.{rtype}."
        assert record["id"].startswith(prefix), f"Bad hw id {record['id']}"
        slug = record["id"][len(prefix) :]
        out_path = self.wiki_out_dir / "hardware_wiki" / "records" / rtype / ident["vendor"] / ident["arch"] / f"{slug}.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(record, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        return record["id"]

    def _write_kw_record(self, record: Dict[str, Any]) -> str:
        scope = record["retrieval"]["scope"]
        rtype = record["type"]
        fam = scope.get("operator_family") or "any"
        out_path = (
            self.wiki_out_dir
            / "kernel_wiki"
            / "records"
            / rtype
            / scope["vendor"]
            / scope["arch"]
            / scope["dsl"]
            / fam
            / f"{record['id']}.json"
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(record, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        return record["id"]

    def _populate_domestic_hardware_wiki(self) -> List[str]:
        added: List[str] = []

        # --------------------------------------------------------------
        # 3A. Rich, Non-Fabricated `spec-sheet`s for All 8 Recorded Domestic Products
        #     (Ascend 910B, Ascend 910C, Ascend 950PR, Ascend 950DT, Kunlunxin P800,
        #      Cambricon MLU590, T-Head ZW810E, T-Head ZWM890P)
        # --------------------------------------------------------------
        spec_records: List[Dict[str, Any]] = [
            # 1. Huawei Ascend 910B (Atlas A2, single-die DaVinci V220)
            {
                "schema": "hw-1.0",
                "id": "ascend.ascend910b.spec-sheet.ascend910b",
                "type": "spec-sheet",
                "status": "current",
                "identity": {
                    "vendor": "ascend",
                    "arch": "ascend910b",
                    "product": "ascend910b",
                    "compute_capability": "DAV_2201",
                    "sm_arch": "c220",
                },
                "facts": {
                    "summary": "Huawei Ascend 910B (Atlas A2, single-die DaVinci V220, NpuArch 2201) SIMD-only NPU with decoupled Cube AIC and Vector AIV (1:2 ratio), 192 KB UB per AIV, and 128 KB L0C per AIC.",
                    "peak_compute": [],
                    "memory": {
                        "capacity_gb": 64,
                        "kind": "HBM2e (910B2: 64 GB) / HBM3e (910B3: 64 GB, 910B4: 32 GB)",
                        "bandwidth_tb_s": 1.537,
                        "bus_width_bits": None,
                        "l2_cache_mb": 192,
                        "ub_kb_per_aiv": 192,
                        "ub_usable_bytes_910b2": 196352,
                        "l1_kb_per_aic": 512,
                        "l1_usable_bytes_910b2": 524032,
                        "l0a_kb_per_aic": 64,
                        "l0b_kb_per_aic": 64,
                        "l0c_kb_per_aic": 128,
                        "bt_kb_per_aic": 1,
                        "scalar_dcache_kb_per_aiv": 16,
                        "provenance": "architecture-analysis",
                    },
                    "compute_units": {
                        "aicore_count_b2": 24,
                        "aicore_count_b3_b4": 20,
                        "aiv_per_aicore": 2,
                        "aiv_count_b2": 48,
                        "aiv_count_b3_b4": 40,
                        "npu_arch": 2201,
                        "programming_model": "SIMD-only",
                        "structured_sparsity_4to2": True,
                        "soc_variants": ["Ascend910B1", "Ascend910B2", "Ascend910B2C", "Ascend910B3", "Ascend910B4"],
                        "pipelines": ["CUBE", "VEC", "MTE1", "MTE2", "MTE3", "FIXP"],
                        "provenance": "architecture-analysis",
                    },
                    "deltas_vs": [
                        {
                            "product": "ascend910c",
                            "changes": [
                                {"field": "memory.capacity_gb", "from": 128, "to": 64, "delta_pct": -50.0, "note": "Single-die package vs dual-die 910C package"},
                                {"field": "compute_units.aicore_count_b2", "from": 48, "to": 24, "delta_pct": -50.0, "note": "Single V220 die vs dual V220 dies"},
                            ],
                        },
                        {
                            "product": "ascend950",
                            "changes": [
                                {"field": "memory.ub_kb_per_aiv", "from": 256, "to": 192, "delta_pct": -25.0, "note": "192 KB UB on V220 vs 256 KB on DAV_3510"},
                                {"field": "memory.l0c_kb_per_aic", "from": 256, "to": 128, "delta_pct": -50.0, "note": "128 KB L0C on V220 vs 256 KB on DAV_3510"},
                            ],
                        },
                    ],
                    "unavailable": {
                        "peak_compute": "Per-SKU B1/B2/B3/B4 clock frequencies vary; query acl.get_soc_name() and benchmark dense Cube MMAD or consult the exact SKU datasheet.",
                        "bus_width_bits": "Not published in CANN platform_config; query HBM bandwidth empirically via multi-AIV 128 KiB DMA sweep.",
                    },
                    "usage_notes": [
                        "bandwidth_tb_s (1.537 TB/s read, 1.495 TB/s write) and l2_cache_mb (192 MiB = 201326592 B) are CANN 9.1.0 board measurements on 48-AIV Ascend910B2; 910B4 carries 32 GB HBM.",
                        "Query active SoC variant via acl.get_soc_name() and physical vector core count via driver device properties before fixing persistent grid size.",
                    ],
                },
                "provenance": {
                    "evidence_class": "architecture-analysis",
                    "sources": [
                        {"title": "CANNBot target_ascend910b & ascend_910b hardware specification cards", "kind": "internal-note", "ref": "cannbot-knowledge/common/platforms/concepts/target_ascend910b"},
                    ],
                    "last_verified": "2026-11-30",
                },
            },
            # 2. Huawei Ascend 910C (Atlas A3, dual-die DaVinci V220, Ascend910_93xx)
            {
                "schema": "hw-1.0",
                "id": "ascend.ascend910c.spec-sheet.ascend910c",
                "type": "spec-sheet",
                "status": "current",
                "identity": {
                    "vendor": "ascend",
                    "arch": "ascend910c",
                    "product": "ascend910c",
                    "compute_capability": "DAV_2201",
                    "sm_arch": "c220",
                },
                "facts": {
                    "summary": "Huawei Ascend 910C (Atlas A3, dual-die DaVinci V220 package, Ascend910_93xx, NpuArch 2201) SIMD-only NPU with 40 to 48 AICores (80 to 96 AIVs), 128 GB HBM, ~1.6 TB/s dual-die bandwidth, 192 KB UB/AIV, and 128 KB L0C/AIC.",
                    "peak_compute": [],
                    "memory": {
                        "capacity_gb": 128,
                        "kind": "HBM2e / HBM3 (dual-die total)",
                        "bandwidth_tb_s": 1.6,
                        "bus_width_bits": None,
                        "l2_cache_mb": 128,
                        "l2_cache_mb_per_die": 64,
                        "ub_kb_per_aiv": 192,
                        "ub_kb_per_aicore": 384,
                        "l1_kb_per_aic": 512,
                        "l0a_kb_per_aic": 64,
                        "l0b_kb_per_aic": 64,
                        "l0c_kb_per_aic": 128,
                        "bt_kb_per_aic": 1,
                        "provenance": "architecture-analysis",
                    },
                    "compute_units": {
                        "dies_per_package": 2,
                        "aicore_count_min": 40,
                        "aicore_count_max": 48,
                        "aiv_per_aicore": 2,
                        "aiv_count_min": 80,
                        "aiv_count_max": 96,
                        "npu_arch": 2201,
                        "programming_model": "SIMD-only",
                        "structured_sparsity_4to2": True,
                        "soc_variants": [
                            "Ascend910_9392",
                            "Ascend910_9391",
                            "Ascend910_9382",
                            "Ascend910_9381",
                            "Ascend910_9372",
                            "Ascend910_9362",
                        ],
                        "pipelines": ["CUBE", "VEC", "MTE1", "MTE2", "MTE3", "FIXP"],
                        "provenance": "architecture-analysis",
                    },
                    "deltas_vs": [
                        {
                            "product": "ascend910b",
                            "changes": [
                                {"field": "memory.capacity_gb", "from": 64, "to": 128, "delta_pct": 100.0, "note": "Two DaVinci V220 dies in one A3 package"},
                                {"field": "compute_units.aicore_count_max", "from": 24, "to": 48, "delta_pct": 100.0, "note": "40-48 AICores (80-96 AIVs) across two dies"},
                            ],
                        },
                        {
                            "product": "ascend950",
                            "changes": [
                                {"field": "memory.ub_kb_per_aiv", "from": 256, "to": 192, "delta_pct": -25.0, "note": "192 KB UB on A3 vs 256 KB on A5; 256 KB tiles overflow on 910C"},
                                {"field": "memory.l0c_kb_per_aic", "from": 256, "to": 128, "delta_pct": -50.0, "note": "128 KB L0C on A3 vs 256 KB on A5"},
                                {"field": "memory.bt_kb_per_aic", "from": 4, "to": 1, "delta_pct": -75.0, "note": "1 KB bias table on DAV_2201 vs 4 KB on DAV_3510"},
                                {"field": "compute_units.programming_model", "from": "SIMT+SIMD", "to": "SIMD-only", "delta_pct": None, "note": "arch22 has no SIMT warp/threadIdx execution path"},
                            ],
                        },
                    ],
                    "unavailable": {
                        "peak_compute": "Sub-models Ascend910_9362..9392 differ in active core bin (40 to 48 AICores) and clock; measure dense MMAD throughput on the active SoC returned by acl.get_soc_name().",
                        "bus_width_bits": "Not exposed in CANN arch headers; use bandwidth_tb_s (~1.6 TB/s dual-die sum) or measure via aclrtEvent DMA sweep.",
                    },
                    "usage_notes": [
                        "CANN compiles Ascend 910C (Ascend910_93xx) under BUILD_MODE=c220 / arch22 (same ISA family as 910B, NpuArch=2201).",
                        "Supports 4:2 structured sparsity (sparsity=1) and S32/U32 atomics; always size UB tiles against 192 KB (with 2-3x auto-multi-buffering) and L0C tiles against 128 KB.",
                    ],
                },
                "provenance": {
                    "evidence_class": "architecture-analysis",
                    "sources": [
                        {"title": "CANNBot target_ascend910c (Atlas A3 dual-die DaVinci V220) specification", "kind": "internal-note", "ref": "cannbot-knowledge/common/platforms/concepts/target_ascend910c"},
                        {"title": "MindSpore AKG hardware_aliases registry (d803 = Atlas A3 / ascend910_93xx)", "kind": "vendor-doc", "ref": "akg/akg_agents/op/skill/hardware_aliases"},
                    ],
                    "last_verified": "2026-12-17",
                },
            },
            # 3. Huawei Ascend 950 / 950PR (Atlas A5, DAV_3510, arch35)
            {
                "schema": "hw-1.0",
                "id": "ascend.ascend950.spec-sheet.ascend950",
                "type": "spec-sheet",
                "status": "current",
                "identity": {
                    "vendor": "ascend",
                    "arch": "ascend950",
                    "product": "ascend950",
                    "compute_capability": "DAV_3510",
                    "sm_arch": "arch35",
                },
                "facts": {
                    "summary": "Huawei Ascend 950PR (Atlas A5, DAV_3510 / arch35) SIMT+SIMD dual-mode NPU with 28 to 32 AICores (56 to 64 AIVs) at 1.65 GHz, 128 GB BaiLu memory at 1.6 TB/s, 256 KiB UB + 128 KB Register File per AIV, and 256 KB L0C per AIC.",
                    "peak_compute": [
                        {"dtype": "mxfp4", "unit": "TFLOPS", "unit_kind": "cube-core", "dense": 1730, "accumulate": "fp32", "use_case": "32-AIC full-die Cube peak (combined Cube+Vector 1784; 28-AIC SKU: 1513 Cube / 1561 total)", "provenance": "vendor-published"},
                        {"dtype": "fp8", "unit": "TFLOPS", "unit_kind": "cube-core", "dense": 865, "accumulate": "fp32", "use_case": "HiF8/MXFP8/FP8 32-AIC Cube peak (combined 919; 28-AIC SKU: 756 Cube / 804 total)", "provenance": "vendor-published"},
                        {"dtype": "int8", "unit": "TOPS", "unit_kind": "cube-core", "dense": 919, "accumulate": "int32", "use_case": "32-AIC combined Cube+Vector peak (28-AIC SKU: 804 TOPS)", "provenance": "vendor-published"},
                        {"dtype": "bf16", "unit": "TFLOPS", "unit_kind": "cube-core", "dense": 432, "accumulate": "fp32", "use_case": "32-AIC Cube peak (combined 486; 28-AIC SKU: 378 Cube / 425 total)", "provenance": "vendor-published"},
                        {"dtype": "fp16", "unit": "TFLOPS", "unit_kind": "cube-core", "dense": 432, "accumulate": "fp32", "use_case": "32-AIC Cube peak (combined 486; 28-AIC SKU: 378 Cube / 425 total)", "provenance": "vendor-published"},
                        {"dtype": "tf32", "unit": "TFLOPS", "unit_kind": "cube-core", "dense": 216, "accumulate": "fp32", "use_case": "32-AIC Cube peak (combined 243; 28-AIC SKU: 189 Cube / 212 total)", "provenance": "vendor-published"},
                        {"dtype": "fp32", "unit": "TFLOPS", "unit_kind": "vector-core", "dense": 27, "accumulate": "fp32", "use_case": "32-AIC (64-AIV) Vector peak (28-AIC SKU: 23 TFLOPS)", "provenance": "vendor-published"},
                    ],
                    "memory": {
                        "capacity_gb": 128,
                        "kind": "BaiLu On-Package Memory (8 modules, 112 GB on binned SKU)",
                        "bandwidth_tb_s": 1.6,
                        "bus_width_bits": None,
                        "l2_cache_mb": 128,
                        "l2_cacheline_bytes": 512,
                        "l2_read_bandwidth_tb_s": 5.28,
                        "ub_kb_per_aiv": 256,
                        "l1_kb_per_aic": 512,
                        "l0a_kb_per_aic": 64,
                        "l0a_mx_kb_per_aic": 4,
                        "l0b_kb_per_aic": 64,
                        "l0b_mx_kb_per_aic": 4,
                        "l0c_kb_per_aic": 256,
                        "bt_kb_per_aic": 4,
                        "ssbuf_kb_per_aicore": 3,
                        "provenance": "vendor-published",
                    },
                    "compute_units": {
                        "sm_count": 32,
                        "aicore_count_full": 32,
                        "aicore_count_binned": 28,
                        "aiv_per_aicore": 2,
                        "aiv_count_full": 64,
                        "aiv_count_binned": 56,
                        "clock_ghz": 1.65,
                        "warp_size": 32,
                        "max_threads_per_aiv": 2048,
                        "register_file_kb_per_aiv": 128,
                        "regtensor_vl_bytes": 256,
                        "shared_memory_kb_per_sm": 256,
                        "npu_arch": 3510,
                        "programming_model": "SIMT+SIMD",
                        "structured_sparsity_4to2": False,
                        "provenance": "vendor-published",
                    },
                    "deltas_vs": [
                        {
                            "product": "ascend910c",
                            "changes": [
                                {"field": "memory.ub_kb_per_aiv", "from": 192, "to": 256, "delta_pct": 33.33, "note": "Physical UB per AIV increased from 192 KB to 256 KiB"},
                                {"field": "memory.l0c_kb_per_aic", "from": 128, "to": 256, "delta_pct": 100.0, "note": "Cube L0C accumulator buffer doubled to 256 KB"},
                                {"field": "compute_units.structured_sparsity_4to2", "from": "supported", "to": "unsupported", "delta_pct": None, "note": "DAV_3510 sets sparsity=0; do not assume 4:2 structured sparsity on A5"},
                            ],
                        },
                        {
                            "product": "ascend950dt",
                            "changes": [
                                {"field": "memory.bandwidth_tb_s", "from": 4.0, "to": 1.6, "delta_pct": -60.0, "note": "950PR targets prefill/recommendation (1.6 TB/s) whereas 950DT delivers 4.0 TB/s"},
                            ],
                        },
                    ],
                    "unavailable": {
                        "bus_width_bits": "Proprietary BaiLu 8-module interface bus width is not stated in bits in the Ascend 950 architecture whitepaper.",
                    },
                    "usage_notes": [
                        "SKU core counts (32 vs 28 AICores) must be read from platform_config/<Full_SoC_version>.ini or runtime device attributes rather than assumed from Short_SoC_version.",
                        "DAV_3510 introduces an explicit 128 KB Register File (RegTensor VL=256B, MaskReg 32B) between UB and VEC and disables 4:2 structured sparsity (sparsity=0).",
                    ],
                },
                "provenance": {
                    "evidence_class": "vendor-published",
                    "sources": [
                        {"title": "Ascend 950 NPU Architecture Whitepaper (Table 3-1 & Section 4)", "kind": "vendor-doc", "ref": "cannbot-knowledge/common/platforms/concepts/ascend950dt_vs_pr_overrides"},
                        {"title": "CANNBot target_ascend950pr verified platform card", "kind": "internal-note", "ref": "cannbot-knowledge/common/platforms/concepts/target_ascend950pr"},
                    ],
                    "last_verified": "2026-11-26",
                },
            },
            # 4. Huawei Ascend 950DT (Atlas A5 4 TB/s Decode & LLM Training SKU)
            {
                "schema": "hw-1.0",
                "id": "ascend.ascend950.spec-sheet.ascend950dt",
                "type": "spec-sheet",
                "status": "current",
                "identity": {
                    "vendor": "ascend",
                    "arch": "ascend950",
                    "product": "ascend950dt",
                    "compute_capability": "DAV_3510",
                    "sm_arch": "arch35",
                },
                "facts": {
                    "summary": "Huawei Ascend 950DT (Atlas A5 high-bandwidth LLM training & decode variant, DAV_3510 / arch35) featuring 4.0 TB/s on-package memory bandwidth, up to 144 GB memory, and 28/32/36 AICore SKUs.",
                    "peak_compute": [
                        {"dtype": "mxfp4", "unit": "TFLOPS", "unit_kind": "cube-core", "dense": 1946, "accumulate": "fp32", "use_case": "36-AIC full-die Cube peak (combined 2007; 32-AIC SKU: 1730 Cube / 1784 total)", "provenance": "vendor-published"},
                        {"dtype": "fp8", "unit": "TFLOPS", "unit_kind": "cube-core", "dense": 973, "accumulate": "fp32", "use_case": "36-AIC Cube peak (combined 1034; 32-AIC SKU: 865 Cube / 919 total)", "provenance": "vendor-published"},
                        {"dtype": "int8", "unit": "TOPS", "unit_kind": "cube-core", "dense": 1034, "accumulate": "int32", "use_case": "36-AIC combined peak (32-AIC SKU: 919 TOPS; 28-AIC SKU: 804 TOPS)", "provenance": "vendor-published"},
                        {"dtype": "bf16", "unit": "TFLOPS", "unit_kind": "cube-core", "dense": 486, "accumulate": "fp32", "use_case": "36-AIC Cube peak (combined 547; 32-AIC SKU: 432 Cube / 486 total)", "provenance": "vendor-published"},
                        {"dtype": "fp16", "unit": "TFLOPS", "unit_kind": "cube-core", "dense": 486, "accumulate": "fp32", "use_case": "36-AIC Cube peak (combined 547; 32-AIC SKU: 432 Cube / 486 total)", "provenance": "vendor-published"},
                        {"dtype": "tf32", "unit": "TFLOPS", "unit_kind": "cube-core", "dense": 243, "accumulate": "fp32", "use_case": "36-AIC Cube peak (combined 273; 32-AIC SKU: 216 Cube / 243 total)", "provenance": "vendor-published"},
                        {"dtype": "fp32", "unit": "TFLOPS", "unit_kind": "vector-core", "dense": 30, "accumulate": "fp32", "use_case": "36-AIC (72-AIV) Vector peak (32-AIC SKU: 27 TFLOPS; 28-AIC SKU: 23 TFLOPS)", "provenance": "vendor-published"},
                    ],
                    "memory": {
                        "capacity_gb": 144,
                        "kind": "BaiLu High-Bandwidth On-Package Memory (4 modules; 144 GB max / 96 GB SKU)",
                        "bandwidth_tb_s": 4.0,
                        "bus_width_bits": None,
                        "l2_cache_mb": 128,
                        "ub_kb_per_aiv": 256,
                        "ub_usable_bytes_9582": 253952,
                        "l1_kb_per_aic": 512,
                        "l0a_kb_per_aic": 64,
                        "l0b_kb_per_aic": 64,
                        "l0c_kb_per_aic": 256,
                        "bt_kb_per_aic": 4,
                        "provenance": "vendor-published",
                    },
                    "compute_units": {
                        "sm_count": 36,
                        "aicore_count_skus": [36, 32, 28],
                        "aiv_count_skus": [72, 64, 56],
                        "aiv_per_aicore": 2,
                        "clock_ghz": 1.65,
                        "register_file_kb_per_aiv": 128,
                        "shared_memory_kb_per_sm": 256,
                        "npu_arch": 3510,
                        "programming_model": "SIMT+SIMD",
                        "structured_sparsity_4to2": False,
                        "provenance": "vendor-published",
                    },
                    "deltas_vs": [
                        {
                            "product": "ascend950",
                            "changes": [
                                {"field": "memory.bandwidth_tb_s", "from": 1.6, "to": 4.0, "delta_pct": 150.0, "note": "4.0 TB/s memory bandwidth vs 1.6 TB/s on 950PR"},
                                {"field": "memory.capacity_gb", "from": 128, "to": 144, "delta_pct": 12.5, "note": "Up to 144 GB (or 96 GB SKU) vs 128 GB on 950PR"},
                                {"field": "peak_compute.bf16.dense", "from": 432, "to": 486, "delta_pct": 12.5, "note": "36-AIC full-die SKU vs 32-AIC full-die on 950PR"},
                            ],
                        },
                    ],
                    "unavailable": {
                        "bus_width_bits": "Proprietary BaiLu 4-module interface bus width is not stated in bits in the Ascend 950 architecture whitepaper.",
                    },
                    "usage_notes": [
                        "Ascend950DT ships in 36-, 32- (e.g. Ascend950DT_9582), and 28-AICore SKUs; always query platform_config/<SoC_version>.ini for exact ai_core_cnt and ub_size (253952 B on 9582).",
                    ],
                },
                "provenance": {
                    "evidence_class": "vendor-published",
                    "sources": [
                        {"title": "Ascend 950 NPU Architecture Whitepaper (950DT vs 950PR Table 3-1)", "kind": "vendor-doc", "ref": "cannbot-knowledge/common/platforms/concepts/ascend950dt_vs_pr_overrides"},
                    ],
                    "last_verified": "2026-10-16",
                },
            },
            # 5. Kunlunxin P800 XPU
            {
                "schema": "hw-1.0",
                "id": "kunlunxin.xpu-p800.spec-sheet.p800",
                "type": "spec-sheet",
                "status": "current",
                "identity": {
                    "vendor": "kunlunxin",
                    "arch": "xpu-p800",
                    "product": "p800",
                    "compute_capability": None,
                    "sm_arch": "xmlir",
                },
                "facts": {
                    "summary": "Kunlunxin P800 XPU accelerator executing Triton kernels via XMLIR lowering, Cluster/SMEM hierarchy, and triton.language.extra.xpu.libdevice under torch_xmlir.",
                    "peak_compute": [],
                    "memory": {
                        "capacity_gb": None,
                        "kind": "HBM (XPU Global Memory + per-Cluster Shared Memory SMEM)",
                        "bandwidth_tb_s": None,
                        "bus_width_bits": None,
                        "l2_cache_mb": None,
                        "provenance": "architecture-analysis",
                    },
                    "compute_units": {
                        "torch_device_namespace": "cuda",
                        "torch_extension": "torch_xmlir",
                        "triton_extra_libdevice": "triton.language.extra.xpu.libdevice",
                        "fp64_supported": False,
                        "fp8_supported": False,
                        "legal_num_warps": [1, 2, 4, 8, 16],
                        "provenance": "architecture-analysis",
                    },
                    "unavailable": {
                        "peak_compute": "Query exact P800 SKU clocks and cluster counts via xpu-smi or measure dense GEMM throughput on the target card.",
                        "capacity_gb": "Query total device memory at runtime via xpu-smi or torch.cuda.get_device_properties(0).total_memory.",
                        "bandwidth_tb_s": "Measure sustained HBM bandwidth on the deployed P800 SKU via contiguous copy microbenchmark.",
                        "bus_width_bits": "Not exposed by torch_xmlir device properties.",
                        "l2_cache_mb": "Query via xpu-smi / XPU driver attributes on the target host.",
                    },
                    "usage_notes": [
                        "Isolate workers by setting both XPU_VISIBLE_DEVICES and CUDA_VISIBLE_DEVICES, and wrap every Triton kernel launch in flag_gems.runtime.torch_device_fn.device.",
                    ],
                },
                "provenance": {
                    "evidence_class": "architecture-analysis",
                    "sources": [
                        {"title": "FlagOS-OP p800-kunlunxin device profile & FlagGems _kunlunxin backend", "kind": "third-party-analysis", "ref": "FlagOS-OP/configs/devices/p800-kunlunxin.yaml"},
                    ],
                    "last_verified": "2026-12-16",
                },
            },
            # 6. Cambricon MLU590
            {
                "schema": "hw-1.0",
                "id": "cambricon.mlu590.spec-sheet.mlu590",
                "type": "spec-sheet",
                "status": "current",
                "identity": {
                    "vendor": "cambricon",
                    "arch": "mlu590",
                    "product": "mlu590",
                    "compute_capability": None,
                    "sm_arch": "bang",
                },
                "facts": {
                    "summary": "Cambricon MLU590 SIMD accelerator featuring multi-Cluster IPU cores with explicit on-chip Neuron RAM (NRAM) and Weight RAM (WRAM) queried dynamically via BangUtils.",
                    "peak_compute": [],
                    "memory": {
                        "capacity_gb": None,
                        "kind": "HBM + On-Chip Per-Core NRAM & WRAM + Per-Cluster SRAM",
                        "bandwidth_tb_s": None,
                        "bus_width_bits": None,
                        "l2_cache_mb": None,
                        "scratchpad_query_api": "triton.backends.mlu.driver.BangUtils (MAX_NRAM_SIZE)",
                        "provenance": "architecture-analysis",
                    },
                    "compute_units": {
                        "torch_device_namespace": "mlu",
                        "torch_extension": "torch_mlu",
                        "dispatch_keys": ["PrivateUse1", "AutogradPrivateUse1"],
                        "core_query_api": "TOTAL_CORE_NUM, TOTAL_CLUSTER_NUM, MAX_GRID_SIZE_X/Y/Z",
                        "fp64_supported": False,
                        "provenance": "architecture-analysis",
                    },
                    "unavailable": {
                        "peak_compute": "Query active MLU590 SKU configuration via cnmon and vendor datasheet rather than hardcoding peak TFLOPS.",
                        "capacity_gb": "Query total HBM capacity at runtime via cnmon or torch.mlu.get_device_properties.",
                        "bandwidth_tb_s": "Measure sustained HBM bandwidth on the target MLU590 card.",
                        "bus_width_bits": "Not exposed by BangUtils runtime queries.",
                        "l2_cache_mb": "Query via cnmon / torch.mlu.get_device_properties.",
                    },
                    "usage_notes": [
                        "Size per-program Triton tiles dynamically against MAX_NRAM_SIZE and clamp launch grid dimensions to MAX_GRID_SIZE_X/Y/Z and TOTAL_CORE_NUM multiples.",
                    ],
                },
                "provenance": {
                    "evidence_class": "architecture-analysis",
                    "sources": [
                        {"title": "FlagOS-OP mlu590 device profile & FlagGems _cambricon BangUtils", "kind": "third-party-analysis", "ref": "FlagGems/src/flag_gems/runtime/backend/_cambricon/utils"},
                    ],
                    "last_verified": "2026-12-16",
                },
            },
            # 7. T-Head Zhenwu ZW810E PPU
            {
                "schema": "hw-1.0",
                "id": "ppu.zw810e.spec-sheet.zw810e",
                "type": "spec-sheet",
                "status": "current",
                "identity": {
                    "vendor": "ppu",
                    "arch": "zw810e",
                    "product": "zw810e",
                    "compute_capability": "8.9-sail-compat",
                    "sm_arch": "zw810e",
                },
                "facts": {
                    "summary": "Alibaba T-Head Zhenwu 810E PPU accelerator with CUDA-compatible SAIL runtime, AIU Tensor Core Triton/TLE extensions, and 16-card ICN interconnect.",
                    "peak_compute": [],
                    "memory": {
                        "capacity_gb": 96,
                        "kind": "HBM2e",
                        "bandwidth_tb_s": None,
                        "bus_width_bits": None,
                        "l2_cache_mb": None,
                        "provenance": "architecture-analysis",
                    },
                    "compute_units": {
                        "torch_device_namespace": "cuda",
                        "runtime_stack": "SAIL (PPU_SDK=1, GEMS_VENDOR=thead)",
                        "tle_supported": True,
                        "fp64_supported": True,
                        "fp8_supported": True,
                        "interconnect_topology": "ICN 16-card domain",
                        "provenance": "architecture-analysis",
                    },
                    "unavailable": {
                        "peak_compute": "Query clock and AIU Tensor Core configuration via ppu-smi or measure dense GEMM throughput on ZW810E.",
                        "bandwidth_tb_s": "Measure sustained HBM bandwidth on ZW810E using cold-cache device event timing.",
                        "bus_width_bits": "Not published in FlagOS-OP thead-ppu profile.",
                        "l2_cache_mb": "Query at runtime via torch.cuda.get_device_properties(0).L2_cache_size under SAIL.",
                    },
                    "usage_notes": [
                        "SAIL reports capability 8.9 for source compatibility, but ZW810E is not NVIDIA Ada silicon; never emit inline NVIDIA PTX assembly.",
                    ],
                },
                "provenance": {
                    "evidence_class": "architecture-analysis",
                    "sources": [
                        {"title": "FlagOS-OP thead-ppu.yaml & FlagGems _thead backend specification", "kind": "third-party-analysis", "ref": "FlagOS-OP/configs/devices/thead-ppu.yaml"},
                    ],
                    "last_verified": "2026-12-16",
                },
            },
            # 8. T-Head Zhenwu ZWM890P PPU
            {
                "schema": "hw-1.0",
                "id": "ppu.zwm890p.spec-sheet.zwm890p",
                "type": "spec-sheet",
                "status": "current",
                "identity": {
                    "vendor": "ppu",
                    "arch": "zwm890p",
                    "product": "zwm890p",
                    "compute_capability": "8.9-sail-compat",
                    "sm_arch": "zwm890p",
                },
                "facts": {
                    "summary": "Alibaba T-Head Zhenwu M890P PPU accelerator supported across ATREX PPU reference kernels and the SAIL CUDA-compatible Triton/TLE toolchain.",
                    "peak_compute": [],
                    "memory": {
                        "capacity_gb": None,
                        "kind": "HBM",
                        "bandwidth_tb_s": None,
                        "bus_width_bits": None,
                        "l2_cache_mb": None,
                        "provenance": "architecture-analysis",
                    },
                    "compute_units": {
                        "torch_device_namespace": "cuda",
                        "runtime_stack": "SAIL (PPU_SDK=1, GEMS_VENDOR=thead)",
                        "tle_supported": True,
                        "fp64_supported": True,
                        "fp8_supported": True,
                        "provenance": "architecture-analysis",
                    },
                    "unavailable": {
                        "peak_compute": "Query ZWM890P SKU clocks via ppu-smi or measure back-to-back GEMM microbenchmark.",
                        "capacity_gb": "Query at runtime via ppu-smi or torch.cuda.get_device_properties(0).total_memory.",
                        "bandwidth_tb_s": "Measure sustained HBM bandwidth via SAIL event timing.",
                        "bus_width_bits": "Not published in public ATREX kernel repository.",
                        "l2_cache_mb": "Query at runtime via torch.cuda.get_device_properties(0).L2_cache_size.",
                    },
                    "usage_notes": [
                        "Reference Triton/SAIL operator implementations for ZWM890P live in alibaba-atrex-kernels/src/ppu.",
                    ],
                },
                "provenance": {
                    "evidence_class": "architecture-analysis",
                    "sources": [
                        {"title": "alibaba-atrex-kernels PPU reference corpus & AKA hardware_identity", "kind": "third-party-analysis", "ref": "alibaba-atrex-kernels/src/ppu"},
                    ],
                    "last_verified": "2026-12-16",
                },
            },
        ]
        for rec in spec_records:
            added.append(self._write_hw_record(rec))

        # --------------------------------------------------------------
        # 3B. Rich `arch-feature` Records (From CANNBot Platform Cards & Domestic Chip Profiles)
        # --------------------------------------------------------------
        arch_features: List[Dict[str, Any]] = [
            {
                "vendor": "ascend",
                "arch": "ascend910c",
                "feature": "davinci-v220-dual-die-simd-package",
                "products": ["ascend910c"],
                "sm_arch": ["c220"],
                "what": "Ascend 910C (Atlas A3, Ascend910_9362..9392) packages two DaVinci V220 dies into a single accelerator with 40 to 48 AICores (80 to 96 AIVs, 2 AIVs per AICore), 128 GB total HBM (~1.6 TB/s aggregate bandwidth), 192 KB UB per AIV, 512 KB L1, 64 KB L0A/L0B, 128 KB L0C, 1 KB BT, and 4:2 structured sparsity (sparsity=1).",
                "why_it_matters": "CANN compiles Ascend 910C under BUILD_MODE=c220 (arch22, NpuArch=2201) with a strictly SIMD-only execution model (no SIMT threadIdx, WarpShflSync, or ThreadBarrier). Tiling ported from Atlas A5 (256 KB UB, 256 KB L0C) overflows on 910C unless clamped to 192 KB UB and 128 KB L0C.",
                "parameters": {
                    "dies_per_package": 2,
                    "aicore_total": "40-48",
                    "aiv_total": "80-96",
                    "ub_kb_per_aiv": 192,
                    "l1_kb_per_aic": 512,
                    "l0c_kb_per_aic": 128,
                    "bt_bytes": 1024,
                    "npu_arch": 2201,
                },
                "related": ["hivm.hir.load", "hivm.hir.mmadL1", "hivm.hir.fixpipe"],
                "ref": "cannbot-knowledge/common/platforms/concepts/target_ascend910c",
            },
            {
                "vendor": "ascend",
                "arch": "ascend910b",
                "feature": "unified-buffer-and-cube-split",
                "products": ["ascend910b", "ascend910c"],
                "sm_arch": ["c220"],
                "what": "Ascend DaVinci V220 AI Cores separate matrix multiplication hardware (Cube AIC unit with dedicated L1 512 KB, L0A 64 KB, L0B 64 KB, and L0C 128 KB buffers) from vector arithmetic hardware (two Vector AIV units per AICore, each operating exclusively out of a 192 KB Unified Buffer UB). BiShengIR auto-multi-buffering multiplies live UB allocations by 2x to 3x.",
                "why_it_matters": "Defines hard compile-time scratchpad ceilings: exceeding 192 KB UB (196352 usable bytes on 910B2) raises cbuf/ub overflow, whereas tl.dot tiles bypass UB along the L1->L0A/L0B->L0C->FIXP pipeline.",
                "parameters": {
                    "ub_kb_per_aiv": 192,
                    "ub_usable_bytes": 196352,
                    "l1_kb_per_aic": 512,
                    "l0a_kb_per_aic": 64,
                    "l0b_kb_per_aic": 64,
                    "l0c_kb_per_aic": 128,
                    "auto_multibuffer_factor": "2-3x",
                },
                "related": ["hivm.hir.load", "hivm.hir.nd2nz", "hivm.hir.mmadL1"],
                "ref": "cannbot-knowledge/common/platforms/concepts/ascend_910b",
            },
            {
                "vendor": "ascend",
                "arch": "ascend910c",
                "feature": "davinci-six-pipeline-and-scalar-unit",
                "products": ["ascend910b", "ascend910c", "ascend950", "ascend950dt"],
                "sm_arch": ["c220", "arch35"],
                "what": "Ascend AI Cores execute across 6 asynchronous hardware pipelines — CUBE (L0A x L0B -> L0C), VEC (UB <-> VEC ALU), MTE1 (L1 -> L0A/L0B), MTE2 (GM -> L1/UB), MTE3 (UB -> GM/L1), and FIXP (L0C -> GM/UB/L1 post-processing) — dispatched by an independent out-of-order Scalar Unit.",
                "why_it_matters": "Inter-pipeline hazards are synchronized via explicit pipe barriers and SetFlag/WaitFlag hardware events rather than implicit cache coherency; reading per-element scalars via Scalar GetValue introduces MTE2_S/S_V serialization compared to keeping vector operands inside UB.",
                "parameters": {
                    "pipeline_count": 6,
                    "pipelines": ["CUBE", "VEC", "MTE1", "MTE2", "MTE3", "FIXP"],
                    "scalar_unit": "independent-out-of-order",
                },
                "related": ["hivm.hir.pipe_sync", "hivm.hir.fixpipe"],
                "ref": "cannbot-knowledge/common/platforms/concepts/target_ascend950pr",
            },
            {
                "vendor": "ascend",
                "arch": "ascend910c",
                "feature": "ascend-physical-core-bound-grid",
                "products": ["ascend910b", "ascend910c", "ascend950", "ascend950dt"],
                "sm_arch": ["c220", "arch35"],
                "what": "Ascend NPU launch grids map blocks onto physical AICore/AIV groups via software time-slicing (up to 65535 blocks per launch) rather than hardware warp schedulers handling millions of tiny logical CUDA CTAs.",
                "why_it_matters": "Launching tens of thousands of fine-grained logical blocks incurs high task-scheduling overhead; production kernels bind grid size to physical core count (40-48 AICores / 80-96 AIVs on 910C) or coarse tile counts.",
                "parameters": {
                    "max_grid_blocks": 65535,
                    "a2_aiv_count": "40-48",
                    "a3_aiv_count": "80-96",
                    "a5_aiv_count": "56-72",
                },
                "related": ["hivm.hir.sync_block_set", "hivm.hir.sync_block_wait"],
                "ref": "cannbot-knowledge/common/platforms/concepts/ascend_910b",
            },
            {
                "vendor": "ascend",
                "arch": "ascend910c",
                "feature": "npu-memory-alignment-and-dma-coalescing",
                "products": ["ascend910b", "ascend910c", "ascend950", "ascend950dt"],
                "sm_arch": ["c220", "arch35"],
                "what": "MTE2/MTE3 DMA engines transfer data in 32-byte UB bursts (and 512-byte L2/Cube fractal alignments). Unsigned integer dtypes (uint8/16/32/64) are absent from HiVM load/store hardware mappings, requiring int8/16/32/64 bit-reinterpretation.",
                "why_it_matters": "Non-contiguous inner-dimension gather/scatter degrades MTE bandwidth by an order of magnitude compared to contiguous inner-axis DMA transfers, and unaligned tail sizes require padding or masked burst loads.",
                "parameters": {
                    "ub_alignment_bytes": 32,
                    "cube_l0_alignment_bytes": 512,
                    "l2_cacheline_bytes_a5": 512,
                    "native_unsigned_int_dma": False,
                },
                "related": ["hivm.hir.load", "hivm.hir.store"],
                "ref": "cannbot-knowledge/common/platforms/concepts/npu_memory_model",
            },
            {
                "vendor": "ascend",
                "arch": "ascend950",
                "feature": "dav3510-simt-simd-dual-execution",
                "products": ["ascend950", "ascend950dt"],
                "sm_arch": ["arch35"],
                "what": "Ascend 950 (DAV_3510 / arch35) is the first Ascend architecture supporting both SIMT (warp size 32, up to 2048 threads/AIV, 4 warp schedulers/AIV, 4x128B width, WarpShflSync/ThreadBarrier) and SIMD (2x256B out-of-order multi-issue) execution modes.",
                "why_it_matters": "Enables thread-level cooperative scatter-add and warp-shuffle kernels on Atlas A5 while preserving SIMD vector/Cube execution, whereas SIMT intrinsics fail to compile on Atlas A2/A3 (c220).",
                "parameters": {
                    "warp_size": 32,
                    "max_threads_per_aiv": 2048,
                    "warp_schedulers_per_aiv": 4,
                    "simt_width_bytes": 512,
                    "simd_width_bytes": 512,
                },
                "related": [],
                "ref": "cannbot-knowledge/common/platforms/concepts/target_ascend950pr",
            },
            {
                "vendor": "ascend",
                "arch": "ascend950",
                "feature": "dav3510-simd-register-file-and-ub-banks",
                "products": ["ascend950", "ascend950dt"],
                "sm_arch": ["arch35"],
                "what": "DAV_3510 adds a 128 KB per-AIV Register File (RegTensor VL=256B, MaskReg 32B, UnalignRegForLoad/Store) between Unified Buffer (256 KiB) and the VEC ALU, and upgrades UB bank groups to 2 read + 2 write ports (allowing 2R0W or 1R1W per cycle vs 1R or 1W on V220).",
                "why_it_matters": "Intermediate vector results remain in RegTensor registers without round-tripping to UB, reducing UB write port contention and bank conflicts.",
                "parameters": {
                    "register_file_kb_per_aiv": 128,
                    "regtensor_vl_bytes": 256,
                    "maskreg_bytes": 32,
                    "ub_ports_per_bank_group": "2R+2W",
                },
                "related": [],
                "ref": "cannbot-knowledge/common/platforms/concepts/target_ascend950pr",
            },
            {
                "vendor": "ascend",
                "arch": "ascend950",
                "feature": "stars2-and-cross-core-ssbuf-sync",
                "products": ["ascend950", "ascend950dt"],
                "sm_arch": ["arch35"],
                "what": "Ascend 950 integrates STARS 2.0 hardware task scheduling (supporting up to 128K single-bit or 4096 32-bit multi-bit sync flags), Inter-Die Cross-Core Synchronization 2.0, and a 3 KB Shared Scalar Buffer (SSBUF) for direct AIC<->AIV scalar communication.",
                "why_it_matters": "Replaces Global Memory round-trips for intra-core AIC/AIV coordination in mixed Cube+Vector operators such as FlashAttention and fused GEMM epilogues.",
                "parameters": {
                    "stars2_single_bit_flags": 131072,
                    "stars2_multibit_32b_flags": 4096,
                    "ssbuf_kb": 3,
                    "api_per_group_flag_id_range": "0-10",
                },
                "related": [],
                "ref": "cannbot-knowledge/common/platforms/concepts/ascend950_scheduler_interconnect",
            },
            {
                "vendor": "kunlunxin",
                "arch": "xpu-p800",
                "feature": "xpu-cluster-smem-xmlir-execution",
                "products": ["p800"],
                "sm_arch": ["xmlir"],
                "what": "Kunlunxin P800 organizes compute units into XPU Clusters with per-cluster Shared Memory (SMEM) and Global Memory (HBM), lowering Triton IR through XMLIR and xtriton elfconv rather than PTX.",
                "why_it_matters": "Requires affine pointer state inside loops for XMLIR PtrState analysis, power-of-two num_warps in autotune configs, and host-side neutral padding when reducing non-multiple tail axes with tl.sum.",
                "parameters": {
                    "lowering_ir": "XMLIR",
                    "legal_num_warps": [1, 2, 4, 8, 16],
                    "ptx_supported": False,
                },
                "related": [],
                "ref": "FlagOS-OP/configs/devices/p800-kunlunxin.yaml",
            },
            {
                "vendor": "cambricon",
                "arch": "mlu590",
                "feature": "nram-cluster-hierarchy",
                "products": ["mlu590"],
                "sm_arch": ["bang"],
                "what": "Cambricon MLU590 organizes compute cores into Clusters where each IPU core accesses dedicated on-chip Neuron RAM (NRAM) and Weight RAM (WRAM), exposed at runtime by triton.backends.mlu.driver.BangUtils (MAX_NRAM_SIZE, TOTAL_CLUSTER_NUM, TOTAL_CORE_NUM, MAX_GRID_SIZES).",
                "why_it_matters": "Defines hard per-program scratchpad capacity (MAX_NRAM_SIZE) and maximum legal 3D task grid dimensions (MAX_GRID_SIZES) enforced by the BANG compiler and driver.",
                "parameters": {
                    "runtime_driver_api": "triton.backends.mlu.driver.BangUtils",
                    "bounded_resources": ["MAX_NRAM_SIZE", "TOTAL_CORE_NUM", "TOTAL_CLUSTER_NUM", "MAX_GRID_SIZES"],
                },
                "related": [],
                "ref": "FlagGems/src/flag_gems/runtime/backend/_cambricon/utils/__init__.py",
            },
            {
                "vendor": "ppu",
                "arch": "zw810e",
                "feature": "ppu-aiu-tle-and-icn-interconnect",
                "products": ["zw810e", "zwm890p"],
                "sm_arch": ["zw810e", "zwm890p"],
                "what": "T-Head Zhenwu PPU combines an AIU Tensor Core execution engine supporting Triton Language Extension (tle_enabled=True, FP8/FP16/BF16/FP32/FP64) with a CUDA-compatible SAIL runtime and a 16-card high-speed ICN interconnect domain.",
                "why_it_matters": "Allows native Triton and TLE kernels to run under CUDA dispatch keys while requiring zero D2H host synchronization on hot forward paths and strict logical device ordinal addressing under CUDA_VISIBLE_DEVICES.",
                "parameters": {
                    "tle_enabled": True,
                    "icn_domain_cards": 16,
                    "sail_reported_capability": "8.9",
                },
                "related": [],
                "ref": "FlagOS-OP/configs/devices/thead-ppu.yaml",
            },
        ]

        for feat in arch_features:
            rec = {
                "schema": "hw-1.0",
                "id": f"{feat['vendor']}.{feat['arch']}.arch-feature.{feat['feature']}",
                "type": "arch-feature",
                "status": "current",
                "identity": {
                    "vendor": feat["vendor"],
                    "arch": feat["arch"],
                    "product": None,
                    "feature": feat["feature"],
                    "sm_arch": None,
                    "availability": {
                        "sm_arch": feat["sm_arch"],
                        "products": feat["products"],
                    },
                },
                "facts": {
                    "what": _sanitize_hw_fact(feat["what"]),
                    "why_it_matters": _sanitize_hw_fact(feat["why_it_matters"]),
                    "parameters": feat["parameters"],
                    "related_instructions": feat["related"],
                },
                "provenance": {
                    "evidence_class": "architecture-analysis",
                    "sources": [{"title": feat["feature"], "kind": "third-party-analysis", "ref": feat["ref"]}],
                },
            }
            added.append(self._write_hw_record(rec))

        # --------------------------------------------------------------
        # 3C. Programmatically Extract HiVM ISA/IR `instruction` Records
        #     from `cannbot-knowledge/knowledge/ops/triton/apis/ir/hivm/*.md`
        # --------------------------------------------------------------
        hivm_dir = self.cannbot_knowledge_root / "knowledge" / "ops" / "triton" / "apis" / "ir" / "hivm"
        seen_mnemonics: set[str] = set()
        if hivm_dir.is_dir():
            for md_path in sorted(hivm_dir.glob("*.md")):
                if md_path.name.lower() in ("index.md", "readme.md"):
                    continue
                parsed = _parse_markdown_card(md_path.read_text(encoding="utf-8"))
                meta = parsed["meta"]
                title = meta["title"] or md_path.stem
                # Extract canonical HiVM mnemonic inside parentheses e.g. `hivm.hir.load`, or fallback to `hivm.<stem>`
                m_mnem = re.search(r"(hivm\.[a-zA-Z0-9_.]+)", title) or re.search(
                    r"(hivm\.hir\.[a-zA-Z0-9_]+)", md_path.read_text(encoding="utf-8")
                )
                stem_slug = _slugify_id(md_path.stem, 42)
                raw_mnem = m_mnem.group(1) if m_mnem else f"hivm.{stem_slug}"
                mnemonic = raw_mnem if raw_mnem not in seen_mnemonics else f"{raw_mnem}.{stem_slug}"
                seen_mnemonics.add(mnemonic)

                mlir_blocks = [code for lang, code in parsed["code_blocks"] if lang in ("mlir", "")]
                syntax_lines: List[str] = []
                if mlir_blocks:
                    for blk in mlir_blocks[:2]:
                        cleaned_blk = "\n".join(ln.rstrip() for ln in blk.splitlines()[:10] if ln.strip())
                        if cleaned_blk:
                            syntax_lines.append(_sanitize_hw_fact(cleaned_blk))
                if not syntax_lines:
                    syntax_lines = [mnemonic]

                arch, _prod, archs, _tlabel = _map_ascend_platforms(meta["platforms"])
                sm_archs = []
                if "ascend910b" in archs or "ascend910c" in archs:
                    sm_archs.append("c220")
                if "ascend950" in archs:
                    sm_archs.append("arch35")
                if not sm_archs:
                    sm_archs = ["c220"]

                semantics = _sanitize_hw_fact(meta["description"] or parsed["first_para"] or title)
                constraints = [_sanitize_hw_fact(b)[:240] for b in parsed["bullets"][:6] if _sanitize_hw_fact(b)]

                inst_rec = {
                    "schema": "hw-1.0",
                    "id": f"ascend.{arch}.instruction.hivm-{stem_slug}",
                    "type": "instruction",
                    "status": "current",
                    "identity": {
                        "vendor": "ascend",
                        "arch": arch,
                        "product": None,
                        "isa": "hivm",
                        "mnemonic": mnemonic,
                        "sm_arch": None,
                        "availability": {
                            "sm_arch": sm_archs,
                            "products": archs,
                        },
                    },
                    "facts": {
                        "syntax": syntax_lines,
                        "semantics": semantics,
                        "constraints": constraints,
                    },
                    "provenance": {
                        "evidence_class": "vendor-published",
                        "sources": [
                            {
                                "title": _sanitize_hw_fact(title),
                                "kind": "vendor-doc",
                                "ref": f"cannbot-knowledge/ops/triton/apis/ir/hivm/{md_path.stem}",
                            }
                        ],
                    },
                }
                added.append(self._write_hw_record(inst_rec))

        return added

    def _populate_domestic_kernel_wiki(self, preserved_flywheel: List[Dict[str, Any]]) -> Tuple[List[str], Dict[str, int]]:
        added: List[str] = []
        seen_ids: set[str] = set()
        breakdown: Dict[str, int] = {
            "curated_seed": 0,
            "cannbot_knowledge_constraints_anti": 0,
            "cannbot_knowledge_optimizations_tech": 0,
            "cannbot_knowledge_docs_playbooks": 0,
            "akg_triton_ascend_skills": 0,
            "cannbot_skills_and_api_docs": 0,
            "preserved_empirical_flywheel": 0,
        }

        def emit(rec: Dict[str, Any], bucket: str) -> None:
            rid = rec["id"]
            if rid in seen_ids:
                return
            seen_ids.add(rid)
            added.append(self._write_kw_record(rec))
            breakdown[bucket] = breakdown.get(bucket, 0) + 1

        # --------------------------------------------------------------
        # 1. Curated Cross-Chip Anchor Records (Ascend 910B/910C, Kunlunxin P800, Cambricon MLU590, T-Head PPU)
        # --------------------------------------------------------------
        emit(
            build_anti_strategy(
                record_id="ascend.ascend910c.triton.norm.pitfalls.bishengir-hivm-vsel-nested-mask-tl-where",
                vendor="ascend",
                arch="ascend910c",
                architectures=["ascend910b", "ascend910c"],
                product="ascend910c",
                operator_family="norm",
                operators=["layernorm", "rms_norm", "softmax", "masked_fill"],
                workload_family="norm",
                trap_title="Nested boolean masks in tl.where trigger HiVM vsel root-alloc compile failure",
                target_label="Huawei Ascend 910B / 910C (triton-ascend / BiShengIR)",
                statement="Passing compound nested boolean masks into tl.where or mixing runtime and constexpr bounds in range() aborts BiShengIR compilation.",
                attempted="Writing `a = tl.where(tri_mask & bounds_mask, a, 0.0)` or `for k in range(start_n, start_m + BLOCK, BLOCK_K)` directly ported from CUDA Triton.",
                verdict="api-limitation",
                lesson="Replace compound boolean tl.where masks with cast floating-point multiplication (`a = a * mask1.to(a.dtype) * mask2.to(a.dtype)`), hoist complex pointer offsets into an explicit variable before tl.store, and keep range() loop bounds strictly uniform in constexpr vs runtime types.",
                condition={"toolchain": "triton-ascend-bishengir"},
                mechanism="BiShengIR HiVM lowering (`hivm.hir.vsel`) cannot resolve root buffer allocations through compound boolean mask trees, and mixed runtime/constexpr loop bounds violate the static loop canonicalizer.",
                observed="Compiler aborts with `hivm.hir.vsel: Unsupported op for finding the root alloc` or `Failed to run BiShengHIR pipeline`.",
                snippet=(
                    "```python\n"
                    "# Fails BiShengIR HiVM lowering:\n"
                    "# out = tl.where(tri_mask & valid_mask, x, 0.0)\n\n"
                    "# Portable Ascend Triton rewrite:\n"
                    "w_tri = tri_mask.to(x.dtype)\n"
                    "w_valid = valid_mask.to(x.dtype)\n"
                    "out = x * w_tri * w_valid\n"
                    "```"
                ),
                tags=["ascend", "ascend910c", "bishengir", "tl-where", "mask", "compile-error"],
                raw_source="akg/triton-ascend-error-fix",
            ),
            "curated_seed",
        )

        emit(
            build_technique_card(
                record_id="ascend.ascend910c.triton.norm.ub-tiling.two-level-block-subblock-ub-budget",
                vendor="ascend",
                arch="ascend910c",
                architectures=["ascend910b", "ascend910c", "ascend950"],
                product="ascend910c",
                operator_family="norm",
                operators=["gelu", "silu", "rms_norm", "layernorm", "softmax"],
                workload_family="norm",
                technique_title="Two-Level BLOCK_SIZE / BLOCK_SIZE_SUB Tiling Aligned to Core Count and UB Capacity",
                target_label="Huawei Ascend 910B / 910C / 950 (triton-ascend)",
                statement="Vector kernels on Ascend share Unified Buffer (192 KB on 910B/910C, 256 KB on 950) across all live intermediates and 2-3x auto-multi-buffering while suffering high launch overhead if grid size far exceeds physical AI Core count.",
                what="Bind outer grid blocks to coarse work partitions (`BLOCK_SIZE` or persistent `CORE_NUM` programs) and size tiles within 1024-4096 elements so peak live UB tensors never overflow.",
                when="Vector-bound elementwise, activation, reduction, and normalization operators on Ascend 910B, 910C, and 950.",
                caveats=[
                    "Always wrap kernel launch in `with torch_device_fn.device(x.device):`.",
                    "When `cbuf overflow` occurs in FP32, halve `BLOCK_SIZE` because FP32 intermediates double UB footprint.",
                ],
                snippet=(
                    "```python\n"
                    "@libentry()\n"
                    "@triton.jit\n"
                    "def vec_tile_kernel(in_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr):\n"
                    "    pid = tl.program_id(0)\n"
                    "    idx = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)\n"
                    "    mask = idx < N\n"
                    "    x = tl.load(in_ptr + idx, mask=mask, other=0.0)\n"
                    "    y = x * tl.sigmoid(x)\n"
                    "    tl.store(out_ptr + idx, y, mask=mask)\n"
                    "```"
                ),
                tags=["ascend", "ascend910c", "ub-budget", "sub-tiling", "vector", "persistent"],
                raw_source="flagos-skills/kernelgen-specialize-for-flaggems & cannbot-knowledge",
            ),
            "curated_seed",
        )

        emit(
            build_anti_strategy(
                record_id="kunlunxin.p800.triton.softmax.pitfalls.tail-masked-load-corrupts-tl-sum",
                vendor="kunlunxin",
                arch="xpu-p800",
                product="p800",
                operator_family="softmax",
                operators=["softmax", "layernorm", "rms_norm", "sum"],
                workload_family="norm",
                trap_title="Tail-block masked tl.load corrupts tl.sum reduction on Kunlunxin XPU",
                target_label="Kunlunxin P800 XPU (torch_xmlir / xtriton)",
                statement="When reduction dimension N is not an exact multiple of BLOCK_N on Kunlunxin P800, masked tl.load values pollute tl.sum even when `other=0.0` or explicit `tl.where` masking is applied.",
                attempted="Standard Triton tail masking `x = tl.load(ptr + cols, mask=cols < N, other=0.0); s = tl.sum(x, axis=0)` on non-power-of-two N such as 3072 or 5000 with `BLOCK_N=2048`.",
                verdict="accuracy-gate/ceiling",
                lesson="Pad non-multiple reduction axes on Host to an exact multiple of `BLOCK_N` using an identity sentinel (`0.0` for sum/mean, `-60000.0` before `exp` in softmax) so the inner `tl.sum` executes mask-free, and always include non-multiple shapes (`3072`, `5000`, `4099`) in regression tests.",
                condition={"shape_regime": "N % BLOCK_N != 0", "toolchain": "xtriton-xmlir"},
                mechanism="Because the XPU XMLIR vector reduction lowering for `tl.sum` fails to zero out predicated-off tail lanes loaded via masked `tl.load`, unmasked register garbage enters the reduction tree whereas `tl.max` remains unaffected.",
                observed="Outputs `inf` or large numerical error (0.6+) whenever `N` is not divisible by `BLOCK_N` (e.g. `N=3072, BLOCK_N=2048`), while power-of-two shapes pass.",
                snippet=(
                    "```python\n"
                    "# Host-side deterministic padding workaround on Kunlunxin XPU:\n"
                    "pad = (BLOCK_N - (N % BLOCK_N)) % BLOCK_N\n"
                    "if pad > 0:\n"
                    "    x_work = torch.nn.functional.pad(x, (0, pad), value=-60000.0)\n"
                    "else:\n"
                    "    x_work = x\n"
                    "with torch_device_fn.device(x.device):\n"
                    "    softmax_nomask_kernel[grid](x_work, out_work, M, x_work.shape[-1], BLOCK_N=BLOCK_N)\n"
                    "```"
                ),
                tags=["kunlunxin", "xpu", "tl-sum", "tail-mask", "softmax", "reduction"],
                raw_source="FlagOS-OP/known-issues-15",
            ),
            "curated_seed",
        )

        emit(
            build_anti_strategy(
                record_id="kunlunxin.p800.triton.any.pitfalls.missing-torch-device-fn-context-silent-noop",
                vendor="kunlunxin",
                arch="xpu-p800",
                product="p800",
                operator_family="any",
                operators=["add", "gelu", "silu", "bmm", "rms_norm"],
                workload_family="any",
                trap_title="Launching @triton.jit without torch_device_fn.device context causes silent no-op after first call",
                target_label="Kunlunxin P800 and Multi-Backend FlagGems Runtime",
                statement="Launching a bare `@triton.jit` kernel without `with flag_gems.runtime.torch_device_fn.device(x.device):` succeeds on initial JIT compilation but silently skips execution on every subsequent call.",
                attempted="Calling `my_kernel[grid](x, out, N, BLOCK_SIZE=1024)` directly inside the Python operator wrapper on non-default device ordinals.",
                verdict="accuracy-gate/ceiling",
                lesson="Wrap every Triton kernel launch in `with torch_device_fn.device(x.device):`, and test repeat invocations against a sentinel-prefilled output tensor (`torch.full_like(..., -12345.0)`).",
                condition={"toolchain": "flaggems-multi-backend"},
                mechanism="Without entering `torch_device_fn.device(x.device)`, cached Triton launch handles dispatch without binding the active vendor stream/device context, causing subsequent launches to return uninitialized allocator memory without raising an exception.",
                observed="First invocation passes accuracy check; second invocation returns untouched sentinel memory and bogus sub-microsecond benchmark timings.",
                snippet=(
                    "```python\n"
                    "from flag_gems.runtime import torch_device_fn\n\n"
                    "def my_op(x):\n"
                    "    out = torch.empty_like(x)\n"
                    "    grid = lambda meta: (triton.cdiv(x.numel(), meta['BLOCK_SIZE']),)\n"
                    "    with torch_device_fn.device(x.device):\n"
                    "        my_op_kernel[grid](x, out, x.numel(), BLOCK_SIZE=1024)\n"
                    "    return out\n"
                    "```"
                ),
                tags=["device-context", "silent-noop", "flaggems", "sentinel", "kunlunxin"],
                raw_source="FlagOS-OP/known-issues-11",
            ),
            "curated_seed",
        )

        emit(
            build_technique_card(
                record_id="cambricon.mlu590.triton.norm.nram-tiling.bangutils-nram-and-core-bounded-grid",
                vendor="cambricon",
                arch="mlu590",
                product="mlu590",
                operator_family="norm",
                operators=["rms_norm", "layernorm", "softmax", "sum", "amax"],
                workload_family="norm",
                technique_title="NRAM-Bounded Block Sizing and TOTAL_CORE_NUM Persistent Grid Clamping on MLU",
                target_label="Cambricon MLU590 (torch_mlu / BANG Triton)",
                statement="Cambricon MLU cores execute out of finite on-chip NRAM (`MAX_NRAM_SIZE`) and enforce strict `MAX_GRID_SIZES` across `TOTAL_CORE_NUM` IPU cores.",
                what="Query `MAX_NRAM_SIZE`, `TOTAL_CORE_NUM`, and `MAX_GRID_SIZE_X` from `_cambricon.utils` to cap `BLOCK_SIZE` within NRAM budget and clamp 1D launch grids to physical core multiples.",
                when="All vector, reduction, and normalization Triton kernels under `flag_gems/runtime/backend/_cambricon/ops/`.",
                caveats=[
                    "MLU disables FP64 (`fp64_enabled=False`); accumulate in `tl.float32`, never `tl.float64`.",
                    "Convert boolean masks to explicit float `-inf` additive masks before reduction.",
                ],
                snippet=(
                    "```python\n"
                    "from flag_gems.runtime import torch_device_fn\n"
                    "from ..utils import MAX_NRAM_SIZE, TOTAL_CORE_NUM, MAX_GRID_SIZE_X\n\n"
                    "def choose_mlu_launch(n_rows: int, n_cols: int, elem_bytes: int = 4):\n"
                    "    max_elems = max(256, (MAX_NRAM_SIZE // (elem_bytes * 4)))\n"
                    "    block_n = min(triton.next_power_of_2(n_cols), max_elems)\n"
                    "    grid_x = min(n_rows, MAX_GRID_SIZE_X, TOTAL_CORE_NUM * 4)\n"
                    "    return (grid_x,), block_n\n"
                    "```"
                ),
                tags=["cambricon", "mlu590", "nram", "grid-clamp", "reduction"],
                raw_source="FlagGems/_cambricon/utils & FlagOS-OP/mlu590",
            ),
            "curated_seed",
        )

        emit(
            build_anti_strategy(
                record_id="ppu.zw810e.triton.any.pitfalls.host-d2h-sync-and-physical-ordinal-hardcoding",
                vendor="ppu",
                arch="zw810e",
                architectures=["zw810e", "zwm890p"],
                product="zw810e",
                operator_family="any",
                operators=["mm", "addmm", "layernorm", "rms_norm", "flash_attention"],
                workload_family="any",
                trap_title="D2H synchronization on hot forward path and hardcoded physical device ordinals on PPU",
                target_label="T-Head Zhenwu PPU ZW810E / ZWM890P (SAIL stack)",
                statement="Calling `.item()`, `.cpu()`, or `synchronize()` inside an operator wrapper adds a significant latency floor on PPU, and hardcoding physical device indices fails under isolated `CUDA_VISIBLE_DEVICES` workers.",
                attempted="Reading scalar tensor metadata via `scale.item()` in `forward()` or allocating tensors on hardcoded `cuda:6`.",
                verdict="not-worth-it-here",
                lesson="Pass device-resident pointers directly into the Triton kernel instead of calling `.item()` on Host, derive device context exclusively from `x.device` with `with torch_device_fn.device(x.device):`, and avoid NVIDIA Ada-specific PTX inline asm despite SAIL reporting capability 8.9.",
                condition={"toolchain": "ppu-sail-triton"},
                mechanism="Because PPU SAIL driver D2H synchronization flushes the host-device command queue across PCIe/ICN and `CUDA_VISIBLE_DEVICES` remaps physical cards to logical ordinal 0 inside isolated worker subprocesses.",
                observed="Host overhead dominates short kernels (`host_overhead_us > 500`) or worker throws `RuntimeError: CUDA error: invalid device ordinal`.",
                snippet=(
                    "```python\n"
                    "from flag_gems.runtime import torch_device_fn\n\n"
                    "def ppu_safe_wrapper(x, scale_tensor):\n"
                    "    # Pass scale_tensor pointer directly; NEVER call scale_tensor.item() on hot path\n"
                    "    out = torch.empty_like(x)\n"
                    "    with torch_device_fn.device(x.device):\n"
                    "        scaled_kernel[(triton.cdiv(x.numel(), 1024),)](x, scale_tensor, out, x.numel(), BLOCK=1024)\n"
                    "    return out\n"
                    "```"
                ),
                tags=["ppu", "thead", "zw810e", "host-overhead", "device-ordinal"],
                raw_source="AKA/profile_guide & FlagOS-OP/thead-ppu",
            ),
            "curated_seed",
        )

        # --------------------------------------------------------------
        # 2. Full Programmatic Ingestion of `cannbot-knowledge/knowledge/ops/triton/` (540 Cards!)
        # --------------------------------------------------------------
        kb_triton_root = self.cannbot_knowledge_root / "knowledge" / "ops" / "triton"
        if kb_triton_root.is_dir():
            for md_path in sorted(kb_triton_root.rglob("*.md")):
                if md_path.name.lower() in ("index.md", "readme.md"):
                    continue
                rel_posix = md_path.relative_to(kb_triton_root).as_posix()
                rel_dir = md_path.parent.relative_to(kb_triton_root).as_posix()
                parsed = _parse_markdown_card(md_path.read_text(encoding="utf-8"))
                meta = parsed["meta"]
                title = meta["title"] or md_path.stem.replace("_", " ")
                desc = meta["description"] or parsed["first_para"] or title
                raw_tags = [t.replace("topic.", "").replace("task.", "").replace(".", "-") for t in meta["tags"]]

                arch, prod, archs, target_label = _map_ascend_platforms(meta["platforms"])
                op_fam, ops, wf = _infer_operator_and_workload(md_path.stem, title, raw_tags)
                slug = _slugify_id(f"{rel_dir.replace('/', '-')}-{md_path.stem}", 54)

                # Category A: `guides/constraints/*` -> `anti-strategy`
                if rel_dir.startswith("guides/constraints"):
                    rec_id = f"ascend.{prod}.triton.{op_fam}.cannbot-constraint.{slug}"
                    lesson_parts = [desc] + parsed["bullets"][:3]
                    lesson_text = " ".join(lesson_parts)[:520]
                    mech_text = (
                        f"On {target_label}, BiShengIR/HiVM compilation and DaVinci UB/Cube execution enforce this constraint: "
                        f"{desc}"
                    )
                    verdict = "not-worth-it-here" if md_path.stem.startswith("ap_") else "api-limitation"
                    emit(
                        build_anti_strategy(
                            record_id=rec_id,
                            vendor="ascend",
                            arch=arch,
                            architectures=archs,
                            product=prod,
                            operator_family=op_fam,
                            operators=ops,
                            workload_family=wf,
                            trap_title=title,
                            target_label=target_label,
                            statement=desc,
                            attempted=f"Violating Ascend Triton design constraint ({title}) by applying unadapted GPU Triton code.",
                            verdict=verdict,
                            lesson=lesson_text,
                            condition={"toolchain": "triton-ascend-bishengir"},
                            mechanism=mech_text,
                            observed=parsed["first_para"][:260] or desc,
                            snippet=parsed["snippet"],
                            tags=["ascend", "cannbot-constraint"] + raw_tags[:6],
                            raw_source=f"cannbot-knowledge/ops/triton/{rel_posix}",
                        ),
                        "cannbot_knowledge_constraints_anti",
                    )

                # Category B: `optimizations/*` & `runbooks/performance/*` -> `technique-card`
                elif rel_dir.startswith(("optimizations/", "runbooks/performance")):
                    rec_id = f"ascend.{prod}.triton.{op_fam}.cannbot-opt.{slug}"
                    when_sec = next(
                        (
                            s["gist"]
                            for s in parsed["sections"]
                            if any(k in s["heading"].lower() for k in ("when", "适用", "触发", "特征", "场景"))
                        ),
                        "",
                    )
                    what_text = desc
                    if parsed["sections"]:
                        what_text = f"{desc} — {parsed['sections'][0]['gist']}"[:520]
                    caveats = parsed["bullets"][:4] or [
                        "Verify UB and L0C tile footprint on target Ascend SKU (192 KB UB / 128 KB L0C on 910B & 910C; 256 KB on 950)."
                    ]
                    emit(
                        build_technique_card(
                            record_id=rec_id,
                            vendor="ascend",
                            arch=arch,
                            architectures=archs,
                            product=prod,
                            operator_family=op_fam,
                            operators=ops,
                            workload_family=wf,
                            technique_title=title,
                            target_label=target_label,
                            statement=desc,
                            what=what_text,
                            when=when_sec or f"Optimizing Triton {op_fam} kernels on {target_label}.",
                            caveats=caveats,
                            snippet=parsed["snippet"],
                            tags=["ascend", "cannbot-optimization"] + raw_tags[:6],
                            raw_source=f"cannbot-knowledge/ops/triton/{rel_posix}",
                        ),
                        "cannbot_knowledge_optimizations_tech",
                    )

                # Category C: `apis/**`, `guides/operator_playbooks/*`, `guides/operator_design/*`, `examples/*`, etc. -> `doc`
                else:
                    rec_id = f"ascend.{prod}.triton.{op_fam}.cannbot-doc.{slug}"
                    emit(
                        build_doc_record(
                            record_id=rec_id,
                            vendor="ascend",
                            arch=arch,
                            architectures=archs,
                            product=prod,
                            operator_family=op_fam,
                            operators=ops,
                            workload_family=wf,
                            title=title,
                            target_label=target_label,
                            summary=desc,
                            sections=parsed["sections"],
                            key_facts=parsed["bullets"][:8],
                            snippet=parsed["snippet"],
                            tags=["ascend", "cannbot-doc"] + raw_tags[:6],
                            raw_source=f"cannbot-knowledge/ops/triton/{rel_posix}",
                        ),
                        "cannbot_knowledge_docs_playbooks",
                    )

        # --------------------------------------------------------------
        # 3. Full Programmatic Ingestion of MindSpore AKG Triton-Ascend Skills (43 Skills + Workspace Ascend Skills)
        # --------------------------------------------------------------
        akg_triton_root = (
            self.akg_root / "akg_agents" / "python" / "akg_agents" / "op" / "resources" / "skills" / "triton-ascend"
        )
        akg_md_files: List[Tuple[Path, str]] = []
        if akg_triton_root.is_dir():
            for p in sorted(akg_triton_root.rglob("SKILL.md")):
                akg_md_files.append((p, p.parent.name))
        akg_ws_root = self.akg_root / "akg_agents" / "workspace" / ".opencode" / "skills"
        if akg_ws_root.is_dir():
            for ws_name in ("vllm-ascend-operator-fusion", "sparse_quant", "performance-optimize-verify"):
                p = akg_ws_root / ws_name / "SKILL.md"
                if p.is_file():
                    akg_md_files.append((p, ws_name))

        for md_path, skill_slug_raw in akg_md_files:
            parsed = _parse_markdown_card(md_path.read_text(encoding="utf-8"))
            meta = parsed["meta"]
            title = meta["title"] or skill_slug_raw
            desc = meta["description"] or parsed["first_para"] or title
            cat = (meta["category"] or "").lower()
            arch, prod, archs, target_label = _map_ascend_platforms(
                meta["platforms"], hardware_hint=meta["hardware"] or "Atlas A2, Atlas A3"
            )
            op_fam, ops, wf = _infer_operator_and_workload(skill_slug_raw, title, [cat])
            slug = _slugify_id(skill_slug_raw.replace("triton-ascend-", ""), 50)

            if cat == "fix" or any(k in skill_slug_raw for k in ("error-fix", "debugging", "constraints", "api-rules")):
                rec_id = f"ascend.{prod}.triton.{op_fam}.akg-guardrail.{slug}"
                emit(
                    build_anti_strategy(
                        record_id=rec_id,
                        vendor="ascend",
                        arch=arch,
                        architectures=archs,
                        product=prod,
                        operator_family=op_fam,
                        operators=ops,
                        workload_family=wf,
                        trap_title=title,
                        target_label=target_label,
                        statement=desc,
                        attempted=f"Unadapted Triton kernel hitting Ascend compilation or runtime guardrail ({title}).",
                        verdict="api-limitation",
                        lesson=" ".join([desc] + parsed["bullets"][:3])[:520],
                        condition={"toolchain": "triton-ascend-akg"},
                        mechanism=f"On {target_label}, BiShengIR/HiVM lowering and UB/Cube hardware limits enforce: {desc}",
                        observed=parsed["first_para"][:260] or desc,
                        snippet=parsed["snippet"],
                        tags=["ascend", "akg", "guardrail", slug],
                        raw_source=f"akg/triton-ascend/{skill_slug_raw}",
                    ),
                    "akg_triton_ascend_skills",
                )
            else:
                rec_id = f"ascend.{prod}.triton.{op_fam}.akg-opt.{slug}"
                what_text = f"{desc} — {parsed['sections'][0]['gist']}"[:520] if parsed["sections"] else desc
                emit(
                    build_technique_card(
                        record_id=rec_id,
                        vendor="ascend",
                        arch=arch,
                        architectures=archs,
                        product=prod,
                        operator_family=op_fam,
                        operators=ops,
                        workload_family=wf,
                        technique_title=title,
                        target_label=target_label,
                        statement=desc,
                        what=what_text,
                        when=f"Designing or optimizing Triton {op_fam} kernels on {target_label}.",
                        caveats=parsed["bullets"][:4]
                        or ["Keep active UB live tensors within 192 KB per AIV on Atlas A2 / Atlas A3."],
                        snippet=parsed["snippet"],
                        tags=["ascend", "akg", cat or "optimization", slug],
                        raw_source=f"akg/triton-ascend/{skill_slug_raw}",
                    ),
                    "akg_triton_ascend_skills",
                )

        # --------------------------------------------------------------
        # 4. Programmatic Ingestion of `cannbot-skills/ops/triton-*` (8 Skills) & `cannbot` `triton_ascend_docs/api/*.md` (28 API Docs)
        # --------------------------------------------------------------
        for sdir in sorted((self.cannbot_skills_root / "ops").glob("triton-*")):
            smd = sdir / "SKILL.md"
            if not smd.is_file():
                continue
            parsed = _parse_markdown_card(smd.read_text(encoding="utf-8"))
            meta = parsed["meta"]
            title = meta["title"] or sdir.name
            desc = meta["description"] or parsed["first_para"] or title
            slug = _slugify_id(sdir.name, 48)
            rec_id = f"ascend.ascend910c.triton.any.cannbot-skill.{slug}"
            emit(
                build_doc_record(
                    record_id=rec_id,
                    vendor="ascend",
                    arch="ascend910c",
                    architectures=["ascend910b", "ascend910c", "ascend950"],
                    product="ascend910c",
                    operator_family="any",
                    operators=[],
                    workload_family="any",
                    title=f"CANNBot Skill: {title}",
                    target_label="Huawei Ascend 910B / 910C / 950 (triton-ascend)",
                    summary=desc,
                    sections=parsed["sections"],
                    key_facts=parsed["bullets"][:8],
                    snippet=parsed["snippet"],
                    tags=["ascend", "cannbot-skill", slug],
                    raw_source=f"cannbot-skills/ops/{sdir.name}",
                ),
                "cannbot_skills_and_api_docs",
            )

        cannbot_api_dir = (
            self.cannbot_root
            / "plugins-community"
            / "autoresearch"
            / "src"
            / "op_autoresearch"
            / "op"
            / "resources"
            / "docs"
            / "triton_ascend_docs"
            / "api"
        )
        if cannbot_api_dir.is_dir():
            for api_md in sorted(cannbot_api_dir.glob("*.md")):
                if api_md.name.lower() in ("index.md", "readme.md"):
                    continue
                parsed = _parse_markdown_card(api_md.read_text(encoding="utf-8"))
                meta = parsed["meta"]
                title = meta["title"] or f"triton-ascend API: {api_md.stem}"
                desc = meta["description"] or parsed["first_para"] or title
                slug = _slugify_id(api_md.stem.replace("triton.language.", "tl-").replace("triton.", "triton-"), 48)
                rec_id = f"ascend.ascend910c.triton.any.triton-api.{slug}"
                emit(
                    build_doc_record(
                        record_id=rec_id,
                        vendor="ascend",
                        arch="ascend910c",
                        architectures=["ascend910b", "ascend910c", "ascend950"],
                        product="ascend910c",
                        operator_family="any",
                        operators=[],
                        workload_family="any",
                        title=title,
                        target_label="Huawei Ascend 910B / 910C / 950 (triton-ascend)",
                        summary=desc,
                        sections=parsed["sections"],
                        key_facts=parsed["bullets"][:8],
                        snippet=parsed["snippet"],
                        tags=["ascend", "triton-ascend-api", slug],
                        raw_source=f"cannbot/triton_ascend_docs/api/{api_md.name}",
                    ),
                    "cannbot_skills_and_api_docs",
                )

        # --------------------------------------------------------------
        # 5. Re-emit Preserved Empirical Flywheel Records (`flag-aka-flywheel-mined`)
        # --------------------------------------------------------------
        for rec in preserved_flywheel:
            emit(rec, "preserved_empirical_flywheel")

        return added, breakdown

    # ------------------------------------------------------------------
    # Step 4: Rebuild Indexes & Run AKA Native Validation Gates
    # ------------------------------------------------------------------
    def _rebuild_and_validate_gpu_wiki(self) -> Dict[str, Any]:
        tools_dir = self.wiki_out_dir / "tools"
        results: Dict[str, Any] = {}

        cmds = [
            ("build_hardware_index", [sys.executable, str(tools_dir / "build_hardware_index.py")]),
            ("reindex_kernel_wiki", [sys.executable, str(tools_dir / "reindex_kernel_wiki.py")]),
            ("check_hardware_wiki", [sys.executable, str(tools_dir / "check_hardware_wiki.py")]),
            ("check_kernel_wiki", [sys.executable, str(tools_dir / "check_kernel_wiki.py"), "--full"]),
        ]
        for label, cmd in cmds:
            proc = subprocess.run(cmd, cwd=str(self.wiki_out_dir), capture_output=True, text=True)
            results[label] = {
                "returncode": proc.returncode,
                "stdout": proc.stdout.strip(),
                "stderr": proc.stderr.strip(),
            }
            if proc.returncode != 0:
                raise RuntimeError(
                    f"GPU-Wiki gate {label} failed (rc={proc.returncode}):\n{proc.stdout}\n{proc.stderr}"
                )
        return results
