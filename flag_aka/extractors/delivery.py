"""Track 1 Offline Extractor: FlagGems / flagos-ai-skills / FlagOS-OP delivery standards.

Responsibilities:
  1. Strip cloud `kernelgen-mcp` and GitHub token dependencies from `flagos-ai/skills`,
     extracting pure-local FlagGems operator generation, specialization, registration,
     and 31-rule structural PR review redlines.
  2. Extract FlagOS-OP 3x3 routing & sentinel verification contracts (including the
     critical `with torch_device_fn.device(x.device):` launch context rule and pre-filled
     sentinel output buffer validation).
  3. Scan `FlagGems/src/flag_gems/runtime/backend/` across the 4 target domestic cards
     (`_ascend`, `_kunlunxin`, `_cambricon`, `_thead`) to build a complete backend
     inventory, autotune parameter statistics, AST diffs against generic ops, and
     local Few-Shot golden sample files.
"""
from __future__ import annotations

import ast
import json
import re
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from flag_aka import ASSETS_DIR, MANIFESTS_DIR, REFERENCE_SAMPLES_DIR, SKILLS_DIR, THIRD_PARTY_DIR
from flag_aka.vendors import DomesticVendorSpec, list_target_vendors
from flag_aka.yaml_lite import extract_tune_parameters_from_yaml_text, parse_blacklist_yaml

CLOUD_DEPENDENCY_PATTERNS = (
    re.compile(r"mcp__kernelgen[-_]mcp__\w+", re.IGNORECASE),
    re.compile(r"kernelgen-mcp-setup\.md", re.IGNORECASE),
    re.compile(r"KERNELGEN_MCP_TOKEN|GH_TOKEN", re.IGNORECASE),
    re.compile(r"gh\s+auth\s+(?:status|login)", re.IGNORECASE),
    re.compile(r"post_review\.py", re.IGNORECASE),
)

PREFERRED_SAMPLE_OPS = (
    "rms_norm",
    "layernorm",
    "softmax",
    "silu",
    "gelu",
    "add",
    "mm",
    "addmm",
    "bmm",
    "cross_entropy_loss",
    "rotary_embedding",
)


def strip_cloud_sections(markdown_text: str) -> Tuple[str, int]:
    """Remove cloud MCP / remote GitHub API sections from external skill markdown.

    Returns (cleaned_markdown, stripped_reference_count).
    """
    stripped_hits = 0
    for rx in CLOUD_DEPENDENCY_PATTERNS:
        stripped_hits += len(rx.findall(markdown_text))

    lines = markdown_text.splitlines()
    kept: List[str] = []
    skip_until_heading_level: Optional[int] = None

    for line in lines:
        heading_match = re.match(r"^(#{1,6})\s+(.+)$", line)
        if heading_match:
            level = len(heading_match.group(1))
            title = heading_match.group(2)
            if skip_until_heading_level is not None and level <= skip_until_heading_level:
                skip_until_heading_level = None
            if any(
                kw in title.lower()
                for kw in (
                    "call mcp tool",
                    "mcp setup",
                    "kernelgen-mcp",
                    "验证 gh_token",
                    "发布 review",
                    "post review",
                )
            ):
                skip_until_heading_level = level
                continue

        if skip_until_heading_level is not None:
            continue

        if any(rx.search(line) for rx in CLOUD_DEPENDENCY_PATTERNS):
            continue

        kept.append(line)

    cleaned = "\n".join(kept)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip() + "\n"
    return cleaned, stripped_hits


def parse_review_rules_table(skill_md_text: str) -> List[Dict[str, str]]:
    """Extract the 31 structural FlagGems PR review rules from flaggems-pr-review-flagos/SKILL.md."""
    rules: List[Dict[str, str]] = []
    for line in skill_md_text.splitlines():
        line = line.strip()
        if not line.startswith("|"):
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if len(cells) != 3:
            continue
        category, rule_id, desc = cells
        if re.match(r"^[A-Z][A-Z0-9_]+$", rule_id):
            rules.append({"category": category, "rule_id": rule_id, "description": desc})
    return rules


def analyze_python_operator_ast(py_path: Path) -> Dict[str, Any]:
    """Inspect a FlagGems operator Python file for decorators, runtime guards, and Triton APIs."""
    source = py_path.read_text(encoding="utf-8", errors="replace")
    result: Dict[str, Any] = {
        "file": py_path.name,
        "lines": len(source.splitlines()),
        "decorators": [],
        "uses_torch_device_fn_guard": "torch_device_fn.device" in source,
        "uses_hardcoded_torch_cuda": bool(re.search(r"\btorch\.cuda\b", source)),
        "triton_extra_imports": sorted(set(re.findall(r"triton\.language\.extra\.[\w.]+", source))),
        "functions": [],
        "triton_kernels": [],
    }
    try:
        tree = ast.parse(source)
    except SyntaxError:
        result["parse_error"] = True
        return result

    decorators_found: Set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            dec_names = [_decorator_name(d) for d in node.decorator_list]
            for d in dec_names:
                if d:
                    decorators_found.add(d)
            if any("triton.jit" in d or d == "jit" for d in dec_names):
                result["triton_kernels"].append(node.name)
            else:
                result["functions"].append(node.name)

    result["decorators"] = sorted(decorators_found)
    return result


def _decorator_name(node: ast.AST) -> str:
    if isinstance(node, ast.Call):
        return _decorator_name(node.func)
    if isinstance(node, ast.Attribute):
        prefix = _decorator_name(node.value)
        return f"{prefix}.{node.attr}" if prefix else node.attr
    if isinstance(node, ast.Name):
        return node.id
    return ""


class DeliveryStandardsExtractor:
    """Extracts offline FlagGems & FlagOS-OP delivery contracts, redlines, and backend samples."""

    def __init__(
        self,
        third_party_dir: Path = THIRD_PARTY_DIR,
        skills_out_dir: Path = SKILLS_DIR,
        samples_out_dir: Path = REFERENCE_SAMPLES_DIR,
        manifests_out_dir: Path = MANIFESTS_DIR,
    ) -> None:
        self.third_party_dir = third_party_dir
        self.flaggems_root = third_party_dir / "FlagGems"
        self.flagos_skills_root = third_party_dir / "flagos-skills"
        self.flagos_op_root = third_party_dir / "FlagOS-OP"
        self.atrex_kernels_root = third_party_dir / "alibaba-atrex-kernels"

        self.skills_out_dir = skills_out_dir
        self.samples_out_dir = samples_out_dir
        self.manifests_out_dir = manifests_out_dir

    def run(self) -> Dict[str, Any]:
        """Execute the full Track 1 delivery-standard extraction pipeline."""
        self.skills_out_dir.mkdir(parents=True, exist_ok=True)
        self.samples_out_dir.mkdir(parents=True, exist_ok=True)
        self.manifests_out_dir.mkdir(parents=True, exist_ok=True)

        skill_dir = self.skills_out_dir / "flaggems-delivery-standard"
        refs_dir = skill_dir / "references"
        refs_dir.mkdir(parents=True, exist_ok=True)

        total_stripped_cloud_refs = 0

        # 1. Extract & strip cloud dependencies from flagos-ai/skills
        review_rules = self._extract_flagos_review_and_submit(refs_dir)
        stripped_count = self._extract_flagos_kernelgen_workflows(refs_dir)
        total_stripped_cloud_refs += stripped_count

        # 2. Extract FlagOS-OP 3x3 routing, device profiles, and sentinel verification rules
        flagos_op_summary = self._extract_flagos_op_contracts(refs_dir)

        # 3. Scan FlagGems 4 target domestic vendor backends & copy Few-Shot golden samples
        backends_inventory = self._scan_flaggems_domestic_backends()

        # 4. Synthesize the primary FlagGems Delivery Standard SKILL.md for AKA Agents
        self._write_master_delivery_skill(
            skill_dir / "SKILL.md",
            review_rules=review_rules,
            backends_inventory=backends_inventory,
            flagos_op_summary=flagos_op_summary,
        )

        manifest = {
            "extractor": "DeliveryStandardsExtractor",
            "stripped_cloud_references_count": total_stripped_cloud_refs,
            "structural_review_rules_count": len(review_rules),
            "target_vendors_scanned": list(backends_inventory.keys()),
            "backends_inventory": backends_inventory,
            "flagos_op_profiles": flagos_op_summary["device_profiles"],
            "skill_path": str(skill_dir / "SKILL.md"),
        }
        manifest_path = self.manifests_out_dir / "flaggems_backends_inventory.json"
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return manifest

    def _extract_flagos_review_and_submit(self, refs_dir: Path) -> List[Dict[str, str]]:
        review_skill_dir = self.flagos_skills_root / "skills" / "flaggems-pr-review-flagos"
        submit_skill_dir = self.flagos_skills_root / "skills" / "flaggems-pr-submit-flagos"

        rules: List[Dict[str, str]] = []
        if (review_skill_dir / "SKILL.md").is_file():
            raw = (review_skill_dir / "SKILL.md").read_text(encoding="utf-8")
            rules = parse_review_rules_table(raw)

        (refs_dir / "structural_redlines.json").write_text(
            json.dumps({"rules": rules, "count": len(rules)}, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

        # Copy & sanitize pure-local reference markdowns
        reference_files = [
            (review_skill_dir / "references" / "review-rules-structural.md", "review-rules-structural.md"),
            (review_skill_dir / "references" / "registration-patterns.md", "registration-patterns.md"),
            (review_skill_dir / "references" / "test-patterns.md", "test-patterns.md"),
            (review_skill_dir / "references" / "benchmark-patterns.md", "benchmark-patterns.md"),
            (review_skill_dir / "references" / "naming-conventions.md", "naming-conventions.md"),
            (submit_skill_dir / "references" / "pr-checklist.md", "pr-checklist.md"),
            (submit_skill_dir / "references" / "common-issues.md", "common-issues.md"),
        ]
        for src, dst_name in reference_files:
            if src.is_file():
                cleaned, _ = strip_cloud_sections(src.read_text(encoding="utf-8"))
                (refs_dir / dst_name).write_text(cleaned, encoding="utf-8")

        return rules

    def _extract_flagos_kernelgen_workflows(self, refs_dir: Path) -> int:
        kg_dir = self.flagos_skills_root / "skills" / "kernelgen-flagos"
        tle_dir = self.flagos_skills_root / "skills" / "tle-developer-flagos"
        stripped_total = 0

        # Count & explicitly drop kernelgen-mcp-setup.md
        mcp_setup = kg_dir / "kernelgen-mcp-setup.md"
        if mcp_setup.is_file():
            _, hits = strip_cloud_sections(mcp_setup.read_text(encoding="utf-8"))
            stripped_total += max(hits, 1)

        for filename in (
            "kernelgen-optimize-for-flaggems.md",
            "kernelgen-specialize-for-flaggems.md",
            "kernelgen-generate-for-flaggems.md",
        ):
            src = kg_dir / filename
            if src.is_file():
                cleaned, hits = strip_cloud_sections(src.read_text(encoding="utf-8"))
                stripped_total += hits
                (refs_dir / f"local-{filename}").write_text(cleaned, encoding="utf-8")

        if (tle_dir / "SKILL.md").is_file():
            cleaned, hits = strip_cloud_sections((tle_dir / "SKILL.md").read_text(encoding="utf-8"))
            stripped_total += hits
            (refs_dir / "tle-extension-guide.md").write_text(cleaned, encoding="utf-8")

        return stripped_total

    def _extract_flagos_op_contracts(self, refs_dir: Path) -> Dict[str, Any]:
        profiles_copied: List[str] = []
        devices_dir = self.flagos_op_root / "configs" / "devices"
        target_profiles = ("ascend910.yaml", "p800-kunlunxin.yaml", "mlu590.yaml", "thead-ppu.yaml")
        profiles_out = refs_dir / "device_profiles"
        profiles_out.mkdir(parents=True, exist_ok=True)
        for fname in target_profiles:
            src = devices_dir / fname
            if src.is_file():
                shutil.copy2(src, profiles_out / fname)
                profiles_copied.append(fname)

        for doc_name in ("integration.md", "acceptance.md", "ai-intake.md"):
            src = self.flagos_op_root / "docs" / doc_name
            if src.is_file():
                (refs_dir / f"flagos-op-{doc_name}").write_text(
                    src.read_text(encoding="utf-8"), encoding="utf-8"
                )

        intake_schema = self.flagos_op_root / "intake" / "manifest.schema.json"
        if intake_schema.is_file():
            shutil.copy2(intake_schema, refs_dir / "flagos-op-intake.schema.json")

        return {"device_profiles": profiles_copied}

    def _scan_flaggems_domestic_backends(self) -> Dict[str, Any]:
        backends_root = self.flaggems_root / "src" / "flag_gems" / "runtime" / "backend"
        generic_ops_root = self.flaggems_root / "src" / "flag_gems" / "ops"
        generic_op_names = (
            {p.stem for p in generic_ops_root.glob("*.py") if p.name != "__init__.py"}
            if generic_ops_root.is_dir()
            else set()
        )

        inventory: Dict[str, Any] = {}
        for spec in list_target_vendors():
            vdir = backends_root / spec.flaggems_backend_dirname
            if not vdir.is_dir():
                continue
            inventory[spec.canonical_id] = self._inspect_single_backend(
                spec=spec, vdir=vdir, generic_op_names=generic_op_names, generic_ops_root=generic_ops_root
            )
        return inventory

    def _inspect_single_backend(
        self,
        spec: DomesticVendorSpec,
        vdir: Path,
        generic_op_names: Set[str],
        generic_ops_root: Path,
    ) -> Dict[str, Any]:
        ops_dir = vdir / "ops"
        op_files = sorted(
            [p for p in ops_dir.glob("*.py") if p.name != "__init__.py"]
        ) if ops_dir.is_dir() else []

        decorator_counts: Dict[str, int] = {}
        device_guard_count = 0
        extra_imports: Set[str] = set()
        overrides_generic: List[str] = []
        vendor_only_ops: List[str] = []

        for op_file in op_files:
            ast_info = analyze_python_operator_ast(op_file)
            if ast_info.get("uses_torch_device_fn_guard"):
                device_guard_count += 1
            for dec in ast_info.get("decorators", []):
                decorator_counts[dec] = decorator_counts.get(dec, 0) + 1
            for ext in ast_info.get("triton_extra_imports", []):
                extra_imports.add(ext)
            if op_file.stem in generic_op_names:
                overrides_generic.append(op_file.stem)
            else:
                vendor_only_ops.append(op_file.stem)

        tune_stats: Dict[str, Any] = {}
        tune_yaml = vdir / "tune_configs.yaml"
        if tune_yaml.is_file():
            tune_stats = extract_tune_parameters_from_yaml_text(tune_yaml.read_text(encoding="utf-8"))

        blacklist: List[Dict[str, str]] = []
        bl_yaml = vdir / "op_black_list.yaml"
        if bl_yaml.is_file():
            blacklist = parse_blacklist_yaml(bl_yaml.read_text(encoding="utf-8"))

        # Copy up to 4 representative golden operator samples + tune_configs snippet
        vendor_sample_dir = self.samples_out_dir / spec.canonical_id
        vendor_sample_dir.mkdir(parents=True, exist_ok=True)
        selected_samples: List[str] = []
        by_stem = {p.stem: p for p in op_files}
        for preferred in PREFERRED_SAMPLE_OPS:
            if preferred in by_stem and len(selected_samples) < 4:
                shutil.copy2(by_stem[preferred], vendor_sample_dir / by_stem[preferred].name)
                selected_samples.append(by_stem[preferred].name)
        for fallback in op_files:
            if len(selected_samples) >= 4:
                break
            if fallback.name not in selected_samples:
                shutil.copy2(fallback, vendor_sample_dir / fallback.name)
                selected_samples.append(fallback.name)

        # Compute structural adaptation patterns on overlapping ops (generic vs vendor)
        adaptation_diffs: List[Dict[str, Any]] = []
        for stem in overrides_generic[:12]:
            gen_file = generic_ops_root / f"{stem}.py"
            ven_file = by_stem[stem]
            if gen_file.is_file():
                gen_ast = analyze_python_operator_ast(gen_file)
                ven_ast = analyze_python_operator_ast(ven_file)
                if gen_ast["decorators"] != ven_ast["decorators"] or ven_ast["triton_extra_imports"]:
                    adaptation_diffs.append(
                        {
                            "operator": stem,
                            "generic_decorators": gen_ast["decorators"],
                            "vendor_decorators": ven_ast["decorators"],
                            "vendor_triton_extra": ven_ast["triton_extra_imports"],
                            "vendor_uses_device_guard": ven_ast["uses_torch_device_fn_guard"],
                        }
                    )

        return {
            "vendor_name": spec.flaggems_vendor,
            "backend_dir": f"src/flag_gems/runtime/backend/{spec.flaggems_backend_dirname}",
            "device_name": spec.device_name,
            "custom_ops_count": len(op_files),
            "overrides_generic_count": len(overrides_generic),
            "vendor_specific_count": len(vendor_only_ops),
            "torch_device_fn_guard_files": device_guard_count,
            "decorator_usage": decorator_counts,
            "triton_extra_imports": sorted(extra_imports),
            "tune_config_stats": tune_stats,
            "blacklisted_ops": blacklist,
            "golden_samples_copied": selected_samples,
            "adaptation_diffs_sample": adaptation_diffs[:6],
        }

    def _write_master_delivery_skill(
        self,
        out_path: Path,
        review_rules: List[Dict[str, str]],
        backends_inventory: Dict[str, Any],
        flagos_op_summary: Dict[str, Any],
    ) -> None:
        vendor_rows: List[str] = []
        for vid, info in backends_inventory.items():
            tune = info.get("tune_config_stats", {})
            warps = tune.get("num_warps") or []
            stages = tune.get("num_stages") or []
            samples = ", ".join(f"`{s}`" for s in info.get("golden_samples_copied", []))
            vendor_rows.append(
                f"| `{vid}` (`_{info['vendor_name']}`) | `{info['device_name']}` | "
                f"{info['custom_ops_count']} | {tune.get('tuned_operator_count', 0)} | "
                f"`{warps}` / `{stages}` | {samples} |"
            )

        redline_rows = [
            f"| `{r['category']}` | `{r['rule_id']}` | {r['description']} |"
            for r in review_rules
        ]

        content = f"""---
name: flaggems-delivery-standard
description: Pure-local FlagGems & FlagOS-OP operator delivery standard, multi-backend file layout, cross-chip device context contract, and {len(review_rules)}-rule structural PR redlines (cloud MCP free).
---

# FlagGems & FlagOS-OP Multi-Chip Operator Delivery Standard

This skill defines the **mandatory local delivery contract and acceptance redlines** for generating or optimizing FlagGems Triton operators across the 4 target domestic accelerators (`ascend`, `kunlunxin`, `cambricon`, `thead`). All cloud MCP dependencies have been stripped.

## 1. Cross-Chip Runtime & Zero-`torch.cuda` Redlines (CRITICAL)

1. **NEVER hardcode `torch.cuda` or `device="cuda"` or `x.is_cuda`**:
   - Independent device backends (`ascend` -> `torch.npu`, `cambricon` -> `torch.mlu`) will crash immediately, and cross-chip guards (`x.device.type != flag_gems.device`) will reject tensors.
   - Always obtain the active device abstraction from `flag_gems.runtime`:
     ```python
     import flag_gems
     from flag_gems.runtime import torch_device_fn
     ```
2. **MANDATORY `with torch_device_fn.device(x.device):` around EVERY Triton kernel launch**:
   - Real-hardware verified trap (FlagOS-OP Known-Issue #11): launching a `@triton.jit` kernel without `with torch_device_fn.device(x.device):` compiles on the first call and **silently becomes a no-op returning uninitialized memory on all subsequent calls**!
   - Correct launch pattern:
     ```python
     with torch_device_fn.device(x.device):
         my_kernel[grid](x, out, N, BLOCK_SIZE=BLOCK_SIZE)
     ```
3. **Pre-filled Sentinel Verification**:
   - Every kernel-level test MUST allocate output buffers pre-filled with a sentinel value (e.g. `torch.full_like(..., float("nan"))` or `-12345.0`) on a second launch to deterministically catch silent no-op / unwritten `out=` bugs.

## 2. Target File Placement & Registration Contract

Organize deliverables strictly according to FlagGems multi-backend conventions (never deliver a standalone loose script):

### Mode A: Domestic Vendor Backend Specialization (Default for chip adaptation)
Place vendor-customized code and tuning configurations under `src/flag_gems/runtime/backend/_<vendor>/`:
```text
src/flag_gems/runtime/backend/_<vendor>/
├── __init__.py                  # VendorDescriptor & CUSTOMIZED_UNUSED_OPS
├── tune_configs.yaml            # Vendor-specific @libtuner / autotune search space
├── heuristics_config_utils.py   # Vendor-specific HEURISTICS_CONFIGS callables
└── ops/
    ├── __init__.py              # Export public operator function in __all__
    └── <op_name>.py             # Operator wrapper + @libentry() @triton.jit kernel
```
- **Prefer config-only specialization first**: If the generic kernel in `src/flag_gems/ops/<op_name>.py` compiles and passes `gems_assert_close` on the target chip, tune `runtime/backend/_<vendor>/tune_configs.yaml` or `heuristics_config_utils.py` before forking `<op_name>.py`.
- **When forking `ops/<op_name>.py`**: Keep the Python function signature 100% identical to the generic FlagGems / PyTorch ATen operator, and export `<op_name>` in `runtime/backend/_<vendor>/ops/__init__.py` (`__all__`). `SpecOpRegistrar` automatically binds declared exports onto `flag_gems`.

### Mode B: Generic Multi-Backend Operator Contribution (`src/flag_gems/ops/`)
1. Implement `src/flag_gems/ops/<op_name>.py`:
   - Element-wise / broadcast ops: prefer `@pointwise_dynamic(...)` over manual 1D pointer arithmetic so arbitrary ranks, strides, and type promotions work out of the box.
   - Reduction / Normalization / GEMM / Fused ops: decorate kernels with `@libentry()` and `@libtuner(configs=runtime.ops_get_configs("<key>"), key=[...])` or `@triton.heuristics(runtime.get_heuristic_config("<key>"))`.
2. Register in 3 places consistently:
   - `src/flag_gems/ops/__init__.py` (alphabetical order in imports and `__all__`)
   - `src/flag_gems/__init__.py` (`_FULL_CONFIG`)
   - Operator YAML manifest (`operators.yaml`)
3. Add accuracy test (`tests/test_<op>_ops.py` using `to_reference()` + `gems_assert_close` / `gems_assert_equal` inside `with flag_gems.use_gems():`) and benchmark.

## 3. Extracted Domestic Backend Inventory (From Local `FlagGems` Checkout)

| Target Backend | `device_name` | Existing Custom Ops | Tuned Config Entries | Observed `num_warps` / `num_stages` | Local Golden Samples (`assets/reference_samples/<vendor>/`) |
| :--- | :--- | :---: | :---: | :--- | :--- |
{chr(10).join(vendor_rows)}

## 4. Structural Acceptance Redlines ({len(review_rules)} Automated Checks)

Every candidate commit submitted to `Supervisor` is audited against these FlagGems structural rules:

| Category | Rule ID | Requirement |
| :--- | :--- | :--- |
{chr(10).join(redline_rows)}

## 5. Bundled Offline Reference Files
- `references/structural_redlines.json` — Machine-readable redline definitions
- `references/review-rules-structural.md` — Positive/negative examples for all structural rules
- `references/registration-patterns.md` — Exact 3-point & vendor-backend registration examples
- `references/test-patterns.md` & `references/benchmark-patterns.md` — `to_reference` / `gems_assert_close` & cold-cache isolated benchmark standards
- `references/local-kernelgen-specialize-for-flaggems.md` & `references/local-kernelgen-optimize-for-flaggems.md` — Cloud-free specialization & optimization workflows
- `references/device_profiles/` — Extracted FlagOS-OP profiles: `{", ".join(flagos_op_summary["device_profiles"])}`
"""
        out_path.write_text(content, encoding="utf-8")
