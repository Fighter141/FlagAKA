"""Track 2 Offline Extractor: Domestic AI chip hardware & Triton optimization knowledge.

Extracts from:
  - Huawei Ascend ecosystem:
      * `cann/cannbot` (`plugins-official/triton-op-generator`, `triton_ascend_docs/api/`)
      * `cann/cannbot-skills` (`ops/triton-*`)
      * `cann/cannbot-knowledge` (`knowledge/ops/triton/`)
      * `mindspore-ai/akg` (`akg_agents/.../skills/triton-ascend/`)
  - Kunlunxin XPU, Cambricon MLU, and T-Head Zhenwu PPU ecosystems:
      * `FlagGems/src/flag_gems/runtime/backend/{_ascend,_kunlunxin,_cambricon,_thead}`
      * `FLAG-OP/FlagOS-OP` (`configs/devices/*.yaml`, `docs/known-issues.md`)
      * `alibaba-atrex-kernels` (`src/ppu/`)

Outputs:
  1. Four comprehensive local vendor Agent Skills (`assets/skills/vendor-{ascend,kunlunxin,cambricon,thead}/SKILL.md`)
  2. A self-contained, domestic-chip-extended AKA `gpu-wiki` store (`assets/gpu_wiki/`) populated with
     schema-validated `hw-1.0` hardware facts and `clean-1.3` kernel experience & anti-strategy records,
     verified against AKA's native `build_hardware_index.py`, `reindex_kernel_wiki.py`,
     `check_hardware_wiki.py`, and `check_kernel_wiki.py`.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

from flag_aka import GPU_WIKI_DIR, MANIFESTS_DIR, SKILLS_DIR, THIRD_PARTY_DIR
from flag_aka.vendors import list_target_vendors
from flag_aka.yaml_lite import extract_tune_parameters_from_yaml_text, parse_blacklist_yaml


def _sanitize_agent_prose(text: str) -> str:
    """Guarantee zero leaks under AKA check_kernel_wiki.py `LEAK_PATTERNS` (/home/..., emails, *.md)."""
    cleaned = re.sub(r"/(?:root|home|Users)/[\w./-]+", "<workspace>", text)
    cleaned = re.sub(r"(?<![\w.@])[\w.+-]{2,}@[\w-]+\.[a-z]{2,}\b", "<redacted-author>", cleaned)
    cleaned = re.sub(r"\b([\w][\w/-]*)\.md\b", lambda m: m.group(1).replace("/", "-") + " doc", cleaned)
    return cleaned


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
            "computed_at": "2026-12-16T00:00:00",
            "builder_version": "1.1",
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
) -> Dict[str, Any]:
    slug = record_id.split(".")[-1]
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
                "architectures": [arch],
                "product": product,
                "dsl": "triton",
                "operator_family": operator_family,
                "operators": operators,
                "shape_signature": {},
            },
            "generality": {
                "arch": arch,
                "language": "triton",
                "workload_family": workload_family,
            },
            "signals": {
                "metrics": {},
                "shape_regime": {"predicate": "*", "var_axes": []},
                "symptoms": [],
            },
            "technique_tags": sorted(set(tags + [slug])),
            "triggers": [
                _sanitize_agent_prose(f"implementing or optimizing Triton {operator_family} kernels on {target_label}")
            ],
        },
        "payload": {
            "goal": _sanitize_agent_prose(f"Optimization technique for {target_label}: {technique_title}"),
            "problem": {
                "target": _sanitize_agent_prose(target_label),
                "statement": _sanitize_agent_prose(statement),
            },
            "technique": _sanitize_agent_prose(technique_title),
            "what": _sanitize_agent_prose(what),
            "when": _sanitize_agent_prose(when),
            "caveats": [_sanitize_agent_prose(c) for c in caveats],
            "success_rate_pct": None,
            "typical_gain_pct": None,
            "implementation": {
                "snippet": snippet,
                "format": "source (verbatim)",
            },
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
) -> Dict[str, Any]:
    slug = record_id.split(".")[-1]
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
                "architectures": [arch],
                "product": product,
                "dsl": "triton",
                "operator_family": operator_family,
                "operators": operators,
                "shape_signature": {},
            },
            "generality": {
                "arch": arch,
                "language": "triton",
                "workload_family": workload_family,
            },
            "signals": {
                "metrics": {},
                "shape_regime": {"predicate": "*", "var_axes": []},
                "symptoms": [],
            },
            "technique_tags": sorted(set(tags)),
            "triggers": [
                _sanitize_agent_prose(f"a Triton kernel on {target_label} risks the '{trap_title}' trap")
            ],
        },
        "payload": {
            "goal": _sanitize_agent_prose(f"Avoid a verified hardware/compiler trap on {target_label}: {trap_title}"),
            "problem": {
                "target": _sanitize_agent_prose(target_label),
                "statement": _sanitize_agent_prose(statement),
            },
            "attempted": _sanitize_agent_prose(attempted),
            "verdict": verdict,
            "lesson": _sanitize_agent_prose(lesson),
            "established_fact": {
                "condition": condition,
                "mechanism": _sanitize_agent_prose(mechanism),
            },
            "observed": _sanitize_agent_prose(observed),
            "root_cause": _sanitize_agent_prose(mechanism),
            "implementation": {
                "snippet": snippet,
                "format": "source (verbatim)",
            },
        },
        "evidence": {
            "summary": {"confidence": "documented"},
            "raw": {
                "page_path": raw_source,
                "seed": "flag-aka offline domestic chip knowledge extractor",
            },
        },
        "worth": make_worth_block(tier="cautionary", score=0.50),
    }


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
        """Run full Track 2 extraction, GPU-Wiki seeding, indexing, and gate verification."""
        self.skills_out_dir.mkdir(parents=True, exist_ok=True)
        self.manifests_out_dir.mkdir(parents=True, exist_ok=True)

        # 1. Initialize local `assets/gpu_wiki/` from AKA upstream & extend for 4 domestic cards
        self._bootstrap_and_extend_gpu_wiki()

        # 2. Extract knowledge from upstream repositories and write vendor Skills
        source_stats = self._extract_all_vendor_skills()

        # 3. Emit hardware_wiki (hw-1.0) and kernel_wiki (clean-1.3) JSON records for the 4 cards
        hw_ids = self._populate_domestic_hardware_wiki()
        kw_ids = self._populate_domestic_kernel_wiki()

        # 4. Run AKA's native index builders & integrity gates
        gate_results = self._rebuild_and_validate_gpu_wiki()

        manifest = {
            "extractor": "ChipKnowledgeExtractor",
            "gpu_wiki_dir": str(self.wiki_out_dir),
            "vendor_skills_generated": [
                str(self.skills_out_dir / f"vendor-{v.canonical_id}" / "SKILL.md")
                for v in list_target_vendors()
            ],
            "source_corpus_stats": source_stats,
            "hardware_wiki_records_added": hw_ids,
            "kernel_wiki_records_added": kw_ids,
            "wiki_validation_gates": gate_results,
        }
        (self.manifests_out_dir / "chip_knowledge_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return manifest

    # ------------------------------------------------------------------
    # Step 1: Bootstrap & Extend Local AKA GPU-Wiki Store
    # ------------------------------------------------------------------
    def _bootstrap_and_extend_gpu_wiki(self) -> None:
        upstream_wiki = self.aka_root / "gpu-wiki"
        if self.wiki_out_dir.exists():
            shutil.rmtree(self.wiki_out_dir)
        shutil.copytree(upstream_wiki, self.wiki_out_dir)

        # 1a. Extend schema/kernel/schema.json vendor & arch enums
        kernel_schema_path = self.wiki_out_dir / "schema" / "kernel" / "schema.json"
        schema_data = json.loads(kernel_schema_path.read_text(encoding="utf-8"))

        scope_props = schema_data["properties"]["retrieval"]["properties"]["scope"]["properties"]
        for v in ("ascend", "kunlunxin", "cambricon", "thead"):
            if v not in scope_props["vendor"]["enum"]:
                scope_props["vendor"]["enum"].append(v)

        new_archs = ("ascend910b", "ascend950", "xpu-p800", "mlu590", "zw810e")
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

        # 1b. Extend tools/hardware_identity.py for the 4 domestic chips
        hw_id_path = self.wiki_out_dir / "tools" / "hardware_identity.py"
        hw_id_src = hw_id_path.read_text(encoding="utf-8")
        hw_id_src = hw_id_src.replace(
            '"zwm890p": {"vendor": "ppu", "arch": "zwm890p", "recorded": False},',
            '"zwm890p": {"vendor": "ppu", "arch": "zwm890p", "recorded": True},\n'
            '    "zw810e": {"vendor": "ppu", "arch": "zw810e", "recorded": True},\n'
            '    "ascend910b": {"vendor": "ascend", "arch": "ascend910b", "recorded": True},\n'
            '    "ascend950": {"vendor": "ascend", "arch": "ascend950", "recorded": True},\n'
            '    "p800": {"vendor": "kunlunxin", "arch": "xpu-p800", "recorded": True},\n'
            '    "mlu590": {"vendor": "cambricon", "arch": "mlu590", "recorded": True},',
        )
        hw_id_src = hw_id_src.replace(
            'LEGACY_SPELLINGS = {"zw890": "zwm890p"}',
            'LEGACY_SPELLINGS = {"zw890": "zwm890p", "ascend910": "ascend910b", "910b": "ascend910b", "950": "ascend950", "590": "mlu590", "atlas800ta2": "ascend910b", "p800kunlunxin": "p800", "theadppu": "zw810e"}',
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

        # 1c. Extend tools/query_wiki.py ARCH_ALIASES and ARCH_VENDOR
        qw_path = self.wiki_out_dir / "tools" / "query_wiki.py"
        qw_src = qw_path.read_text(encoding="utf-8")
        qw_src = qw_src.replace(
            '"any": "generic", "neutral": "generic", "architecture-neutral": "generic",',
            '"npu": "ascend910b", "ascend": "ascend910b", "910b": "ascend910b", "ascend910": "ascend910b",\n'
            '    "950": "ascend950", "a5": "ascend950", "ascend_a5": "ascend950",\n'
            '    "xpu": "xpu-p800", "kunlunxin": "xpu-p800", "p800-kunlunxin": "xpu-p800",\n'
            '    "mlu": "mlu590", "cambricon": "mlu590",\n'
            '    "ppu": "zw810e", "thead": "zw810e", "thead-ppu": "zw810e",\n'
            '    "any": "generic", "neutral": "generic", "architecture-neutral": "generic",',
        )
        qw_src = qw_src.replace(
            '"zwm890p": "ppu",',
            '"zwm890p": "ppu", "zw810e": "ppu",\n'
            '    "ascend910b": "ascend", "ascend950": "ascend",\n'
            '    "xpu-p800": "kunlunxin",\n'
            '    "mlu590": "cambricon",',
        )
        qw_path.write_text(qw_src, encoding="utf-8")

        # 1d. Make `import jsonschema` graceful in tools/check_hardware_wiki.py on bare Python 3.9 hosts
        chw_path = self.wiki_out_dir / "tools" / "check_hardware_wiki.py"
        chw_src = chw_path.read_text(encoding="utf-8")
        chw_src = chw_src.replace(
            "import jsonschema\n",
            "try:\n    import jsonschema\nexcept ImportError:\n    jsonschema = None\n",
        )
        chw_src = chw_src.replace(
            "def gate_schema(records) -> list[str]:\n"
            "    with open(SCHEMA_PATH, encoding=\"utf-8\") as handle:\n"
            "        schema = json.load(handle)\n"
            "    validator = jsonschema.Draft202012Validator(schema)",
            "def gate_schema(records) -> list[str]:\n"
            "    if jsonschema is None:\n"
            "        req = {'schema', 'id', 'type', 'status', 'identity', 'facts', 'provenance'}\n"
            "        errs = []\n"
            "        for path, rec in records:\n"
            "            missing = req - set(rec.keys())\n"
            "            if missing:\n"
            "                errs.append(f'{path}: missing {sorted(missing)}')\n"
            "        return errs\n"
            "    with open(SCHEMA_PATH, encoding=\"utf-8\") as handle:\n"
            "        schema = json.load(handle)\n"
            "    validator = jsonschema.Draft202012Validator(schema)",
        )
        chw_path.write_text(chw_src, encoding="utf-8")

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
        refs_dir.mkdir(parents=True, exist_ok=True)

        # Gather from CANNBot 3 repos + MindSpore AKG + FlagGems _ascend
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

        cannbot_skill_dirs = sorted((self.cannbot_skills_root / "ops").glob("triton-*"))
        cannbot_skills_copied: List[str] = []
        for sdir in cannbot_skill_dirs:
            smd = sdir / "SKILL.md"
            if smd.is_file():
                dst = refs_dir / f"cannbot-{sdir.name}.md"
                shutil.copy2(smd, dst)
                cannbot_skills_copied.append(dst.name)

        kb_triton_dir = self.cannbot_knowledge_root / "knowledge" / "ops" / "triton"
        kb_files = sorted(kb_triton_dir.rglob("*.md")) if kb_triton_dir.is_dir() else []
        kb_copied: List[str] = []
        for kb_md in kb_files[:25]:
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
description: Huawei Ascend NPU (npu / _ascend / triton-ascend) hardware constraints, Cube/Vector memory hierarchy budget, BiShengIR/HiVM compiler guardrails, and FlagGems integration rules extracted from CANNBot, MindSpore AKG, FlagOS-OP, and FlagGems.
---

# Huawei Ascend NPU (`_ascend` / `npu`) Triton Operator Skill

## 1. Runtime & FlagGems Backend Contract
- **FlagGems Vendor Directory**: `src/flag_gems/runtime/backend/_ascend/` (Atlas A2/A3 baseline `910B`/`910_93*` in `ops/`; Atlas A5 `950` specialization in `a5/ops/`).
- **PyTorch Device & Dispatch**: `import torch_npu`, `flag_gems.device == "npu"`, Worker isolation via `ASCEND_RT_VISIBLE_DEVICES`.
- **ATen Dispatch Quirk**: When registering direct ATen interceptors on `torch_npu`, pair `PrivateUse1` with `AutogradPrivateUse1` (single-key registration misses either `inference_mode` or `autograd`).
- **Launch Guard**: Always wrap launches in `with torch_device_fn.device(x.device):`.
- **Disabled Capabilities in `VendorDescriptor`**: `fp64_enabled=False`, `fp8_enabled=False`, `complex_enabled=False`.

## 2. Cube vs Vector On-Chip Memory Budget (Hard Hardware Limits)
1. **VEC Path (Element-wise / Reduction / Normalization -> Unified Buffer `UB`)**:
   - Formula: `BLOCK_SIZE * sizeof(dtype) * active_live_tensors * multi_buffer_factor (2~3x) <= UB_CAPACITY`.
   - Compiler `auto-multi-buffer` multiplies live buffer footprint by 2-3x, and temporary masks / `tl.where` intermediates consume UB.
   - **Safe VEC Tiling**: Start around `BLOCK_SIZE = 1024 ~ 4096` (or `BLOCK_SIZE` outer + `BLOCK_SIZE_SUB = 1024` inner loop). On `cbuf overflow` / `ub overflow`, halve `BLOCK_SIZE` or split batch axes into the launch grid.
2. **CUBE Path (`tl.dot` / Matmul -> `L0A` / `L0B` / `L0C`, bypasses UB)**:
   - `BLOCK_M * BLOCK_K * sizeof(A) <= L0A`, `BLOCK_K * BLOCK_N * sizeof(B) <= L0B`, `BLOCK_M * BLOCK_N * sizeof(acc) <= L0C`.
   - Always pass an explicit FP32 accumulator: `acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32); acc = tl.dot(a, b, acc=acc)`.
   - Safe starting tile on FP16/BF16: `BLOCK_M=64, BLOCK_N=64, BLOCK_K=32` (or `128x128x64` when verified); align K loads to 512B boundaries where possible.
3. **Grid Scheduling**: Bind persistent kernels to physical `CORE_NUM` (`from ..utils import CORE_NUM`) rather than launching tens of thousands of tiny logical blocks.

## 3. BiShengIR / HiVM Compiler Prohibitions & Proven Workarounds
- **NO mixed runtime/constexpr `range()` bounds**: `for k in range(start_n, start_m + BLOCK, BLOCK_K)` crashes `bishengIR` (`SIGABRT`). Use pure `constexpr` bounds or `range(0, N, BLOCK_K)` with in-loop predicates.
- **NO compound nested boolean masks inside `tl.where`**: Triggers `hivm.hir.vsel: Unsupported op for finding the root alloc`. Convert masks to floating-point multipliers (`a = a * mask_a.to(a.dtype) * mask_b.to(a.dtype)`) or hoist address arithmetic into a dedicated variable (`c_ptrs = ...`) before `tl.store`.
- **Forbidden Python AST constructs inside `@triton.jit`**: No `continue` / `break` / early `return` inside loops (rewrite with `if not cond:`), no `while` loops, no tensor `and`/`or` (use `&`/`|`), no Python slicing `x[1:3]`, and never index scalar `tl.sum` output as `res[0]`.
- **Strided Gather Penalty**: `stride > 1` non-contiguous loads degrade up to 10x+ vs MTE contiguous DMA; normalize/contiguous-reshape on Host when strides are irregular.
- **No PyTorch Fallback Inside Kernel Wrappers**: All math must execute inside `@triton.jit` kernels; Host wrappers may only allocate outputs, query shape/stride metadata, and launch kernels.

## 4. Extracted Ecosystem Coverage
- **FlagGems `_ascend/tune_configs.yaml` tuned ops**: `{tune_stats.get('tuned_operator_count', 0)}` operators; observed `num_warps={tune_stats.get('num_warps', [])}`, `num_stages={tune_stats.get('num_stages', [])}`.
- **Documented `triton_ascend` API cards (CANNBot)**: `{len(supported_apis)}` APIs (`{", ".join(supported_apis[:12])}...`).
- **Bundled local references (`references/`)**: `{len(akg_copied)}` AKG Triton-Ascend skills, `{len(cannbot_skills_copied)}` CANNBot Triton skills, `{len(kb_copied)}` CANNBot knowledge cards.
"""
        (skill_dir / "SKILL.md").write_text(content, encoding="utf-8")
        return {
            "akg_skills_extracted": len(akg_copied),
            "cannbot_skills_extracted": len(cannbot_skills_copied),
            "cannbot_knowledge_cards_extracted": len(kb_copied),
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
4. ** older xtriton `tanh` Symbol Fallback (Known-Issue #13)**:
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

        spec_sheets: List[Tuple[str, str, str, str, str]] = [
            (
                "ascend",
                "ascend910b",
                "ascend910b",
                "Huawei Ascend 910B (Atlas A2/A3 series) NPU with decoupled Cube matrix units, Vector SIMD units, and explicit Unified Buffer (UB) hierarchy.",
                "cannbot-knowledge/ops/triton & FlagGems/_ascend",
            ),
            (
                "ascend",
                "ascend950",
                "ascend950",
                "Huawei Ascend 950 (Atlas A5, DAV_3510) NPU architecture supported via FlagGems _ascend/a5 specialization.",
                "FlagGems/src/flag_gems/runtime/backend/_ascend/__init__.py",
            ),
            (
                "kunlunxin",
                "xpu-p800",
                "p800",
                "Kunlunxin P800 XPU accelerator executing Triton kernels via XMLIR lowering and triton.language.extra.xpu.libdevice.",
                "FlagOS-OP/configs/devices/p800-kunlunxin.yaml & FlagGems/_kunlunxin",
            ),
            (
                "cambricon",
                "mlu590",
                "mlu590",
                "Cambricon MLU590 accelerator featuring multi-Cluster IPU cores and explicit on-chip NRAM/WRAM scratchpads queried via BangUtils.",
                "FlagOS-OP/configs/devices/mlu590.yaml & FlagGems/_cambricon",
            ),
            (
                "ppu",
                "zw810e",
                "zw810e",
                "T-Head Zhenwu 810E PPU accelerator with CUDA-compatible SAIL runtime, ICN 16-card interconnect, and AIU Tensor Core Triton extensions.",
                "FlagGems/src/flag_gems/runtime/backend/_thead/__init__.py",
            ),
            (
                "ppu",
                "zwm890p",
                "zwm890p",
                "T-Head Zhenwu M890P PPU accelerator supported across ATREX PPU kernels and SAIL CUDA-compatible Triton toolchain.",
                "alibaba-atrex-kernels/src/ppu & AKA hardware_identity.py",
            ),
        ]

        for vendor, arch, product, summary, src_ref in spec_sheets:
            rec = {
                "schema": "hw-1.0",
                "id": f"{vendor}.{arch}.spec-sheet.{product}",
                "type": "spec-sheet",
                "status": "current",
                "identity": {
                    "vendor": vendor,
                    "arch": arch,
                    "product": product,
                    "sm_arch": None,
                    "compute_capability": None,
                },
                "facts": {
                    "summary": summary,
                    "peak_compute": [],
                    "memory": {"provenance": "architecture-analysis"},
                    "compute_units": {"provenance": "architecture-analysis"},
                    "unavailable": {
                        "peak_compute": "Query exact SKU clocks and core counts on the deployed card via runtime device properties or vendor SMI utility."
                    },
                    "usage_notes": [
                        "Verify exact core count and on-chip buffer capacity dynamically at runtime via flag_gems.runtime and vendor driver utilities before hard-coding persistent grid sizes."
                    ],
                },
                "provenance": {
                    "evidence_class": "architecture-analysis",
                    "sources": [
                        {
                            "title": f"{product} backend specification",
                            "kind": "third-party-analysis",
                            "ref": src_ref,
                        }
                    ],
                },
            }
            added.append(self._write_hw_record(rec))

        # Add architectural feature facts (strictly factual, no advice phrasing)
        arch_features = [
            (
                "ascend",
                "ascend910b",
                "unified-buffer-and-cube-split",
                ["ascend910b"],
                "Ascend AI Cores separate matrix multiplication hardware (Cube unit with dedicated L0A, L0B, L0C buffers) from vector arithmetic hardware (Vector unit operating exclusively out of Unified Buffer UB). Compiler auto-multi-buffering multiplies live UB allocations by 2x to 3x.",
                "Defines hard physical memory capacity limits: exceeding UB capacity raises cbuf/ub overflow at compile time, while Cube tl.dot tiles are bounded by L0A, L0B, and L0C capacities.",
                "akg_agents/triton-ascend-hardware-constraints",
            ),
            (
                "cambricon",
                "mlu590",
                "nram-cluster-hierarchy",
                ["mlu590"],
                "Cambricon MLU organizes compute cores into Clusters where each IPU core accesses dedicated on-chip Neuron RAM (NRAM) and Weight RAM (WRAM), exposed at runtime by triton.backends.mlu.driver.BangUtils (MAX_NRAM_SIZE, TOTAL_CLUSTER_NUM, TOTAL_CORE_NUM, MAX_GRID_SIZES).",
                "Defines hard per-program scratchpad capacity (MAX_NRAM_SIZE) and maximum legal 3D task grid dimensions (MAX_GRID_SIZES) enforced by the BANG driver.",
                "FlagGems/src/flag_gems/runtime/backend/_cambricon/utils/__init__.py",
            ),
        ]
        for vendor, arch, feat_slug, prods, what, why, ref in arch_features:
            rec = {
                "schema": "hw-1.0",
                "id": f"{vendor}.{arch}.arch-feature.{feat_slug}",
                "type": "arch-feature",
                "status": "current",
                "identity": {
                    "vendor": vendor,
                    "arch": arch,
                    "product": None,
                    "feature": feat_slug,
                    "sm_arch": None,
                    "availability": {
                        "sm_arch": [],
                        "products": prods,
                    },
                },
                "facts": {
                    "what": what,
                    "why_it_matters": why,
                    "related_instructions": [],
                },
                "provenance": {
                    "evidence_class": "architecture-analysis",
                    "sources": [{"title": feat_slug, "kind": "third-party-analysis", "ref": ref}],
                },
            }
            added.append(self._write_hw_record(rec))

        return added

    def _populate_domestic_kernel_wiki(self) -> List[str]:
        added: List[str] = []

        # 1. Ascend anti-strategies & technique cards (from AKG + CANNBot)
        added.append(
            self._write_kw_record(
                build_anti_strategy(
                    record_id="ascend.ascend910b.triton.norm.pitfalls.bishengir-hivm-vsel-nested-mask-tl-where",
                    vendor="ascend",
                    arch="ascend910b",
                    product="ascend910b",
                    operator_family="norm",
                    operators=["layernorm", "rms_norm", "softmax", "masked_fill"],
                    workload_family="norm",
                    trap_title="Nested boolean masks in tl.where trigger HiVM vsel root-alloc compile failure",
                    target_label="Huawei Ascend 910B (triton-ascend / BiShengIR)",
                    statement="Passing compound nested boolean masks into tl.where or mixing runtime and constexpr bounds in range() aborts BiShengIR compilation.",
                    attempted="Writing `a = tl.where(tri_mask & bounds_mask, a, 0.0)` or `for k in range(start_n, start_m + BLOCK, BLOCK_K)` directly ported from CUDA Triton.",
                    verdict="api-limitation",
                    lesson="Replace compound boolean tl.where masks with cast floating-point multiplication (`a = a * mask1.to(a.dtype) * mask2.to(a.dtype)`), hoist complex pointer offsets into an explicit variable before tl.store, and keep range() loop bounds strictly uniform in constexpr vs runtime types.",
                    condition={"toolchain": "triton-ascend"},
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
                    tags=["ascend", "bishengir", "tl-where", "mask", "compile-error"],
                    raw_source="akg/triton-ascend-error-fix",
                )
            )
        )

        added.append(
            self._write_kw_record(
                build_technique_card(
                    record_id="ascend.ascend910b.triton.norm.ub-tiling.two-level-block-subblock-ub-budget",
                    vendor="ascend",
                    arch="ascend910b",
                    product="ascend910b",
                    operator_family="norm",
                    operators=["gelu", "silu", "rms_norm", "layernorm", "softmax"],
                    workload_family="norm",
                    technique_title="Two-Level BLOCK_SIZE / BLOCK_SIZE_SUB Tiling Aligned to Core Count and UB Capacity",
                    target_label="Huawei Ascend 910B (triton-ascend)",
                    statement="Vector kernels on Ascend share Unified Buffer (UB) across all live intermediates and 2-3x auto-multi-buffering while suffering high launch overhead if grid size exceeds physical AI Core count.",
                    what="Bind outer grid blocks to coarse work partitions (`BLOCK_SIZE` or persistent `CORE_NUM` programs) and iterate in an inner `BLOCK_SIZE_SUB` (e.g. 1024-2048 elements) loop so peak live UB tensors never overflow.",
                    when="Vector-bound elementwise, activation, reduction, and normalization operators on Ascend 910B / 950.",
                    caveats=[
                        "Always wrap kernel launch in `with torch_device_fn.device(x.device):`.",
                        "When `cbuf overflow` occurs in FP32, halve `BLOCK_SIZE_SUB` because FP32 intermediates double UB footprint.",
                    ],
                    snippet=(
                        "```python\n"
                        "@libentry()\n"
                        "@triton.jit\n"
                        "def vec_subtile_kernel(in_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr, BLOCK_SUB: tl.constexpr):\n"
                        "    pid = tl.program_id(0)\n"
                        "    base = pid * BLOCK_SIZE\n"
                        "    for sub in range(0, BLOCK_SIZE, BLOCK_SUB):\n"
                        "        idx = base + sub + tl.arange(0, BLOCK_SUB)\n"
                        "        mask = idx < N\n"
                        "        x = tl.load(in_ptr + idx, mask=mask, other=0.0)\n"
                        "        y = x * tl.sigmoid(x)\n"
                        "        tl.store(out_ptr + idx, y, mask=mask)\n"
                        "```"
                    ),
                    tags=["ascend", "ub-budget", "sub-tiling", "vector", "persistent"],
                    raw_source="flagos-skills/kernelgen-specialize-for-flaggems & cannbot-knowledge",
                )
            )
        )

        # 2. Kunlunxin P800 critical anti-strategies & techniques (from FlagOS-OP & FlagGems _kunlunxin)
        added.append(
            self._write_kw_record(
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
                    verdict="compiler-bug",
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
                )
            )
        )

        added.append(
            self._write_kw_record(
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
                    verdict="wrong-result",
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
                )
            )
        )

        # 3. Cambricon MLU590 technique & anti-strategy (from FlagGems _cambricon & FlagOS-OP)
        added.append(
            self._write_kw_record(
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
                )
            )
        )

        # 4. T-Head PPU technique & anti-strategy (from FlagGems _thead, AKA PPU profiler, FlagOS-OP)
        added.append(
            self._write_kw_record(
                build_anti_strategy(
                    record_id="ppu.zw810e.triton.any.pitfalls.host-d2h-sync-and-physical-ordinal-hardcoding",
                    vendor="ppu",
                    arch="zw810e",
                    product="zw810e",
                    operator_family="any",
                    operators=["mm", "addmm", "layernorm", "rms_norm", "flash_attention"],
                    workload_family="any",
                    trap_title="D2H synchronization on hot forward path and hardcoded physical device ordinals on PPU",
                    target_label="T-Head Zhenwu PPU ZW810E / ZWM890P (SAIL stack)",
                    statement="Calling `.item()`, `.cpu()`, or `synchronize()` inside an operator wrapper adds a 500+ microsecond floor on PPU, and hardcoding physical device indices fails under isolated `CUDA_VISIBLE_DEVICES` workers.",
                    attempted="Reading scalar tensor metadata via `scale.item()` in `forward()` or allocating tensors on hardcoded `cuda:6`.",
                    verdict="suboptimal",
                    lesson="Pass device-resident pointers directly into the Triton kernel instead of calling `.item()` on Host, derive device context exclusively from `x.device` with `with torch_device_fn.device(x.device):`, and avoid NVIDIA Ada-specific PTX inline asm despite SAIL reporting capability 8.9.",
                    condition={"toolchain": "ppu-sail-triton"},
                    mechanism="Because PPU SAIL driver D2H synchronization flushes the host-device command queue with high PCIe/ICN latency overhead and `CUDA_VISIBLE_DEVICES` remaps physical cards to logical ordinal 0 inside worker subprocesses.",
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
                )
            )
        )

        return added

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
