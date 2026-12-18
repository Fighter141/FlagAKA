"""Multi-branch FlagGems vendor-backend campaign manager and exact-commit Supervisor.

Preserves AKA v0.4.1's core multi-branch & governance design while shifting the target
deliverable from a standalone `kernel.py` to a compliant FlagGems vendor backend tree:

  - Campaign structure (`campaigns/<campaign_id>/`):
      * `campaign.json` — immutable target vendor, operator, public shapes, private
        Supervisor unseen shapes, and canonical V0 commit SHA.
      * `context_bundle/` — injected offline Skills (`flaggems-delivery-standard` +
        `vendor-<vendor>`), live `gpu-wiki` query results (`hardware_wiki` + `kernel_wiki`),
        and Few-Shot reference samples.
      * `bootstrap/v0/` — clean initial FlagGems vendor backend Git baseline.
      * `lineages/t0000/`, `lineages/t0001/`, ... — isolated Agent-owned Git repositories
        for multi-branch exploration, each pre-mounted with `.agents/skills/`.
      * `measurements/` & `submissions/` — private Supervisor audit receipts.
      * `publications/` — cross-lineage shared evidence & winning patch exports.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from flag_aka import CAMPAIGNS_DIR, GPU_WIKI_DIR, REFERENCE_SAMPLES_DIR, SKILLS_DIR, THIRD_PARTY_DIR
from flag_aka.redlines.checker import RedlineChecker
from flag_aka.runtime_bridge.flaggems_executor import EvaluationRequest, FlagGemsExecutor, ShapeCase
from flag_aka.vendors import DomesticVendorSpec, resolve_vendor, resolve_vendor_arch
from flag_aka.yaml_lite import dump_yaml


DEFAULT_PUBLIC_SHAPES: Dict[str, List[ShapeCase]] = {
    "norm": [
        ShapeCase("s_align_128x1024", (128, 1024), "float16"),
        ShapeCase("s_tail_64x3072", (64, 3072), "float16"),
        ShapeCase("s_llm_256x4096", (256, 4096), "float16"),
    ],
    "pointwise": [
        ShapeCase("s_1d_65536", (65536,), "float16"),
        ShapeCase("s_tail_4099", (127, 4099), "float16"),
    ],
    "binary": [
        ShapeCase("s_2d_512x1024", (512, 1024), "float16"),
        ShapeCase("s_tail_63x2050", (63, 2050), "float16"),
    ],
    "matmul": [
        ShapeCase("s_mm_256x1024", (256, 1024), "float16", {"N": 1024}),
        ShapeCase("s_mm_512x2048", (512, 2048), "float16", {"N": 2048}),
    ],
}

# Private unseen generalization shapes held exclusively by Supervisor (anti-overfitting gate)
DEFAULT_HIDDEN_SHAPES: Dict[str, List[ShapeCase]] = {
    "norm": [
        ShapeCase("h_prime_33x5000", (33, 5000), "float16"),
        ShapeCase("h_qwen_192x3584", (192, 3584), "float16"),
    ],
    "pointwise": [
        ShapeCase("h_prime_31x8191", (31, 8191), "float16"),
    ],
    "binary": [
        ShapeCase("h_prime_97x4099", (97, 4099), "float16"),
    ],
    "matmul": [
        ShapeCase("h_mm_384x1536", (384, 1536), "float16", {"N": 1536}),
    ],
}


@dataclass
class CampaignManifest:
    campaign_id: str
    op_name: str
    op_category: str
    vendor: str
    flaggems_vendor: str
    arch: str
    num_lineages: int
    v0_commit: str
    public_shapes: List[Dict[str, Any]]
    hidden_shapes: List[Dict[str, Any]]
    created_at: str
    promoted_commit: Optional[str] = None
    promoted_lineage: Optional[str] = None


@dataclass
class SubmissionVerdict:
    submission_id: str
    lineage_id: str
    commit_sha: str
    accepted: bool
    redline_report: Dict[str, Any]
    public_eval: Dict[str, Any]
    hidden_generalization_eval: Dict[str, Any]
    promoted: bool
    reason: str
    exported_patch_dir: Optional[str] = None
    extra: Dict[str, Any] = field(default_factory=dict)


def _git(cwd: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout.strip()


class FlagGemsCampaignManager:
    """Creates and manages multi-branch FlagGems vendor backend optimization campaigns."""

    def __init__(
        self,
        campaigns_root: Path = CAMPAIGNS_DIR,
        flaggems_root: Path = THIRD_PARTY_DIR / "FlagGems",
        skills_root: Path = SKILLS_DIR,
        wiki_root: Path = GPU_WIKI_DIR,
        samples_root: Path = REFERENCE_SAMPLES_DIR,
    ) -> None:
        self.campaigns_root = campaigns_root
        self.flaggems_root = flaggems_root
        self.skills_root = skills_root
        self.wiki_root = wiki_root
        self.samples_root = samples_root

    def init_campaign(
        self,
        *,
        op_name: str,
        vendor: str,
        arch: Optional[str] = None,
        op_category: str = "norm",
        num_lineages: int = 2,
        campaign_id: Optional[str] = None,
    ) -> Path:
        """Create a complete multi-lineage FlagGems backend campaign with Skills & Wiki context."""
        spec, target_arch, target_product = resolve_vendor_arch(vendor, arch)
        cid = campaign_id or f"{spec.canonical_id}_{op_name}_{int(time.time())}"
        cdir = self.campaigns_root / cid
        if cdir.exists():
            shutil.rmtree(cdir)

        for sub in ("bootstrap", "context_bundle", "lineages", "measurements", "submissions", "publications"):
            (cdir / sub).mkdir(parents=True, exist_ok=True)

        # 1. Query local GPU-Wiki (`hardware_wiki` + `kernel_wiki`) for this chip & operator
        wiki_context = self._query_local_wiki(
            spec,
            op_name,
            op_category,
            target_arch=target_arch,
            target_product=target_product,
        )
        (cdir / "context_bundle" / "wiki_context.json").write_text(
            json.dumps(wiki_context, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

        # 2. Build V0 baseline Git repository structured as a FlagGems vendor backend tree
        v0_repo = cdir / "bootstrap" / "v0"
        v0_commit = self._create_v0_backend_repo(v0_repo, spec, op_name, op_category)

        # 3. Clone independent multi-branch exploration lineages (`lineages/t0000`, `t0001`, ...)
        lineage_strategies = (
            "t0000: Conservative configuration & sub-tile memory-budget adaptation",
            "t0001: Vectorized fused loop / host-padded mask-free kernel specialization",
            "t0002: Persistent core-bounded grid-stride scheduling exploration",
            "t0003: Alternative two-pass vs online accumulator precision exploration",
        )
        for idx in range(max(1, num_lineages)):
            lid = f"t{idx:04d}"
            ldir = cdir / "lineages" / lid
            subprocess.run(["git", "clone", "--quiet", str(v0_repo), str(ldir)], check=True)
            _git(ldir, "config", "user.name", f"flag-aka-{lid}")
            _git(ldir, "config", "user.email", f"{lid}@flag-aka.local")
            self._mount_skills_and_prompt(
                lineage_dir=ldir,
                spec=spec,
                op_name=op_name,
                op_category=op_category,
                branch_brief=lineage_strategies[idx % len(lineage_strategies)],
                wiki_context=wiki_context,
            )
            state = {
                "lineage_id": lid,
                "base_commit": v0_commit,
                "head_commit": v0_commit,
                "strategy_brief": lineage_strategies[idx % len(lineage_strategies)],
                "status": "ready",
            }
            (cdir / "lineages" / f"{lid}_state.json").write_text(
                json.dumps(state, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )

        pub_shapes = [asdict(s) for s in DEFAULT_PUBLIC_SHAPES.get(op_category, DEFAULT_PUBLIC_SHAPES["norm"])]
        hid_shapes = [asdict(s) for s in DEFAULT_HIDDEN_SHAPES.get(op_category, DEFAULT_HIDDEN_SHAPES["norm"])]
        manifest = CampaignManifest(
            campaign_id=cid,
            op_name=op_name,
            op_category=op_category,
            vendor=spec.canonical_id,
            flaggems_vendor=spec.flaggems_vendor,
            arch=target_arch,
            num_lineages=max(1, num_lineages),
            v0_commit=v0_commit,
            public_shapes=pub_shapes,
            hidden_shapes=hid_shapes,
            created_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        )
        (cdir / "campaign.json").write_text(
            json.dumps(asdict(manifest), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        (cdir / "coordinator.json").write_text(
            json.dumps({"campaign_id": cid, "publications": [], "best_commit": None}, indent=2) + "\n",
            encoding="utf-8",
        )
        return cdir

    def _query_local_wiki(
        self,
        spec: DomesticVendorSpec,
        op_name: str,
        op_category: str,
        *,
        target_arch: Optional[str] = None,
        target_product: Optional[str] = None,
    ) -> Dict[str, Any]:
        tools_dir = self.wiki_root / "tools"
        result: Dict[str, Any] = {"hardware": None, "kernel_experience": None}
        if not tools_dir.is_dir():
            return result

        hw_product = target_product or spec.products[0]
        kw_arch = target_arch or spec.default_arch
        hw_proc = subprocess.run(
            [sys.executable, str(tools_dir / "query_hardware.py"), "--product", hw_product],
            cwd=str(self.wiki_root),
            capture_output=True,
            text=True,
        )
        if hw_proc.returncode == 0 and hw_proc.stdout.strip():
            try:
                result["hardware"] = json.loads(hw_proc.stdout.strip())
            except json.JSONDecodeError:
                result["hardware_raw"] = hw_proc.stdout.strip()

        kw_proc = subprocess.run(
            [
                sys.executable,
                str(tools_dir / "query_wiki.py"),
                f"{op_name} {op_category}",
                "--arch",
                kw_arch,
                "--dsl",
                "triton",
                "--emit-json",
                "--limit",
                "6",
            ],
            cwd=str(self.wiki_root),
            capture_output=True,
            text=True,
        )
        if kw_proc.returncode == 0 and kw_proc.stdout.strip():
            try:
                result["kernel_experience"] = json.loads(kw_proc.stdout.strip())
            except json.JSONDecodeError:
                result["kernel_experience_raw"] = kw_proc.stdout.strip()

        return result

    def _create_v0_backend_repo(
        self, repo_dir: Path, spec: DomesticVendorSpec, op_name: str, op_category: str
    ) -> str:
        repo_dir.mkdir(parents=True, exist_ok=True)
        _git(repo_dir, "init", "--quiet")
        _git(repo_dir, "config", "user.name", "flag-aka-bootstrap")
        _git(repo_dir, "config", "user.email", "bootstrap@flag-aka.local")

        backend_rel = Path("src") / "flag_gems" / "runtime" / "backend" / spec.flaggems_backend_dirname
        ops_dir = repo_dir / backend_rel / "ops"
        ops_dir.mkdir(parents=True, exist_ok=True)
        tests_dir = repo_dir / "tests"
        tests_dir.mkdir(parents=True, exist_ok=True)

        # Copy vendor `__init__.py` from FlagGems if present, otherwise generate VendorDescriptor
        fg_backend_dir = self.flaggems_root / backend_rel
        if (fg_backend_dir / "__init__.py").is_file():
            shutil.copy2(fg_backend_dir / "__init__.py", repo_dir / backend_rel / "__init__.py")
        else:
            (repo_dir / backend_rel / "__init__.py").write_text(
                f'from flag_gems.runtime.backend.backend_utils import VendorDescriptor\n\n'
                f'vendor_info = VendorDescriptor(\n'
                f'    vendor_name="{spec.flaggems_vendor}",\n'
                f'    device_name="{spec.device_name}",\n'
                f'    device_query_cmd="{spec.device_query_cmd}",\n'
                f')\n__all__ = ["*"]\n',
                encoding="utf-8",
            )

        # Seed V0 operator from FlagGems generic `src/flag_gems/ops/<op_name>.py` or clean template
        generic_op = self.flaggems_root / "src" / "flag_gems" / "ops" / f"{op_name}.py"
        if generic_op.is_file():
            shutil.copy2(generic_op, ops_dir / f"{op_name}.py")
        else:
            (ops_dir / f"{op_name}.py").write_text(
                self._render_baseline_op_template(op_name, op_category),
                encoding="utf-8",
            )

        (ops_dir / "__init__.py").write_text(
            f"from .{op_name} import {op_name}\n\n__all__ = [{op_name!r}]\n",
            encoding="utf-8",
        )

        tune_cfg = {
            op_name: [
                {"BLOCK_SIZE": 1024, "num_warps": 4, "num_stages": 2},
                {"BLOCK_SIZE": 2048, "num_warps": 8, "num_stages": 2},
            ]
        }
        (repo_dir / backend_rel / "tune_configs.yaml").write_text(dump_yaml(tune_cfg), encoding="utf-8")
        (repo_dir / backend_rel / "heuristics_config_utils.py").write_text(
            "HEURISTICS_CONFIGS = {}\n", encoding="utf-8"
        )
        (tests_dir / f"test_{op_name}.py").write_text(
            self._render_cross_chip_test_template(op_name),
            encoding="utf-8",
        )
        (repo_dir / ".gitignore").write_text("__pycache__/\n*.pyc\n.agents/\nTASK_BRIEF.md\n", encoding="utf-8")

        _git(repo_dir, "add", ".")
        _git(repo_dir, "commit", "--quiet", "-m", f"bootstrap(v0): initial {op_name} baseline for _{spec.flaggems_vendor}")
        return _git(repo_dir, "rev-parse", "HEAD")

    def _mount_skills_and_prompt(
        self,
        *,
        lineage_dir: Path,
        spec: DomesticVendorSpec,
        op_name: str,
        op_category: str,
        branch_brief: str,
        wiki_context: Dict[str, Any],
    ) -> None:
        agents_skills = lineage_dir / ".agents" / "skills"
        agents_skills.mkdir(parents=True, exist_ok=True)

        for skill_name in ("flaggems-delivery-standard", f"vendor-{spec.canonical_id}"):
            src_skill = self.skills_root / skill_name
            if src_skill.is_dir():
                dst_skill = agents_skills / skill_name
                if dst_skill.exists():
                    shutil.rmtree(dst_skill)
                shutil.copytree(src_skill, dst_skill)

        # Copy vendor golden samples into `.agents/reference_samples/`
        sample_src = self.samples_root / spec.canonical_id
        if sample_src.is_dir():
            sample_dst = lineage_dir / ".agents" / "reference_samples"
            if sample_dst.exists():
                shutil.rmtree(sample_dst)
            shutil.copytree(sample_src, sample_dst)

        records = ((wiki_context.get("kernel_experience") or {}).get("records")) or {}
        wiki_bullets = [
            f"- `{rid}` ({rec.get('type')}): {(rec.get('payload') or {}).get('goal', '')}"
            for rid, rec in records.items()
        ] or ["- No prior vendor-specific records yet; newly verified fixes will seed GPU-Wiki via Wiki Gate."]

        brief_md = f"""# FlagAKA Lineage Task Brief: `{op_name}` on `{spec.display_name}`

## Branch Exploration Direction
- **Assigned Lineage Strategy**: {branch_brief}
- **Target FlagGems Backend**: `src/flag_gems/runtime/backend/{spec.flaggems_backend_dirname}/`
- **Target Runtime Device**: `flag_gems.device == "{spec.device_name}"` (isolated via `{", ".join(spec.visible_device_envs)}`)

## Mandatory Skills & Guardrails
1. Read `.agents/skills/flaggems-delivery-standard/SKILL.md` (zero `torch.cuda`, mandatory `with torch_device_fn.device(x.device):`, `@libentry()`, `__all__` export).
2. Read `.agents/skills/vendor-{spec.canonical_id}/SKILL.md` and `.agents/reference_samples/`.

## Recalled GPU-Wiki Experience (`assets/gpu_wiki`)
{chr(10).join(wiki_bullets)}
"""
        (lineage_dir / "TASK_BRIEF.md").write_text(brief_md, encoding="utf-8")

    @staticmethod
    def _render_baseline_op_template(op_name: str, op_category: str) -> str:
        return f'''# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import torch
import triton
import triton.language as tl

from flag_gems.runtime import torch_device_fn
from flag_gems.utils import libentry


@libentry()
@triton.jit
def {op_name}_kernel(
    x_ptr,
    out_ptr,
    n_elements,
    BLOCK_SIZE: tl.constexpr,
):
    pid = tl.program_id(0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    x = tl.load(x_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    y = x
    tl.store(out_ptr + offsets, y.to(x.dtype), mask=mask)


def {op_name}(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    n_elements = x.numel()
    grid = lambda meta: (triton.cdiv(n_elements, meta["BLOCK_SIZE"]),)
    with torch_device_fn.device(x.device):
        {op_name}_kernel[grid](x, out, n_elements, BLOCK_SIZE=1024)
    return out
'''

    @staticmethod
    def _render_cross_chip_test_template(op_name: str) -> str:
        return f'''from __future__ import annotations

import pytest
import torch
import flag_gems
from flag_gems.testing import assert_close


@pytest.mark.parametrize("shape", [(128, 1024), (64, 3072), (33, 4099)])
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_{op_name}_accuracy(shape, dtype):
    x_cpu = torch.randn(shape, dtype=torch.float32)
    x_dev = x_cpu.to(dtype=dtype, device=flag_gems.device)
    ref_fn = getattr(torch.nn.functional, {op_name!r}, None) or getattr(torch, {op_name!r})
    ref_out = ref_fn(x_cpu)
    with flag_gems.use_gems(include=[{op_name!r}]):
        out1 = ref_fn(x_dev)
        out2 = ref_fn(x_dev)
    assert_close(out1.cpu(), ref_out, dtype)
    assert_close(out2.cpu(), ref_out, dtype)
'''


class FlagGemsSupervisor:
    """Deterministic exact-commit audit, promotion, rollback, and FlagGems PR patch exporter."""

    def __init__(self, campaign_dir: Path, *, simulate_cpu: bool = False, slots: Sequence[int] = (0,)) -> None:
        self.campaign_dir = campaign_dir
        self.manifest_path = campaign_dir / "campaign.json"
        self.manifest_data = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        self.spec = resolve_vendor(self.manifest_data["vendor"])
        self.op_name = self.manifest_data["op_name"]
        self.op_category = self.manifest_data["op_category"]
        self.v0_commit = self.manifest_data["v0_commit"]
        self.simulate_cpu = simulate_cpu
        self.executor = FlagGemsExecutor(self.spec.canonical_id, slots=slots)
        self.redline_checker = RedlineChecker(self.spec.canonical_id)

    def submit_commit(self, lineage_id: str, commit_sha: Optional[str] = None) -> SubmissionVerdict:
        """Audit an exact Git commit from `lineages/<lineage_id>` against all gates."""
        lineage_repo = self.campaign_dir / "lineages" / lineage_id
        if not lineage_repo.is_dir():
            raise FileNotFoundError(f"Lineage repository not found: {lineage_repo}")

        resolved_sha = _git(lineage_repo, "rev-parse", commit_sha or "HEAD")
        existing_subs = sorted((self.campaign_dir / "submissions").glob("sub_*.json"))
        sub_id = f"sub_{len(existing_subs) + 1:04d}"

        # Export exact committed trees (candidate & V0 baseline) to isolated read-only staging dirs
        with tempfile.TemporaryDirectory(prefix="flag-aka-sup-") as tmpdir:
            tmp = Path(tmpdir)
            cand_stage = tmp / "candidate"
            base_stage = tmp / "baseline_v0"
            self._export_git_tree(lineage_repo, resolved_sha, cand_stage)
            self._export_git_tree(lineage_repo, self.v0_commit, base_stage)

            # Gate 1: FlagGems Structural & Zero-`torch.cuda` Redlines
            redline_rep = self.redline_checker.check_workspace(cand_stage, self.op_name)

            # Gate 2: Public shapes ABBA accuracy + sentinel + timing
            pub_shapes = [
                ShapeCase(s["shape_id"], tuple(s["shape"]), s["dtype"], s.get("op_kwargs") or {})
                for s in self.manifest_data["public_shapes"]
            ]
            pub_eval = self.executor.evaluate(
                EvaluationRequest(
                    op_name=self.op_name,
                    op_category=self.op_category,
                    vendor=self.spec.canonical_id,
                    candidate_root=cand_stage,
                    baseline_root=base_stage,
                    shapes=pub_shapes,
                    mode="abba",
                    kernel_commit_id=resolved_sha,
                    baseline_commit_id=self.v0_commit,
                    simulate_cpu=self.simulate_cpu,
                )
            )

            # Gate 3: Private Supervisor unseen generalization shapes (anti-overfitting gate)
            hid_shapes = [
                ShapeCase(s["shape_id"], tuple(s["shape"]), s["dtype"], s.get("op_kwargs") or {})
                for s in self.manifest_data["hidden_shapes"]
            ]
            hid_eval = self.executor.evaluate(
                EvaluationRequest(
                    op_name=self.op_name,
                    op_category=self.op_category,
                    vendor=self.spec.canonical_id,
                    candidate_root=cand_stage,
                    shapes=hid_shapes,
                    mode="correctness_only",
                    kernel_commit_id=resolved_sha,
                    simulate_cpu=self.simulate_cpu,
                )
            )

        # Archive durable measurement record
        meas_record = {
            "commit_sha": resolved_sha,
            "lineage_id": lineage_id,
            "redlines": redline_rep.to_dict(),
            "public_abba": pub_eval.to_aka_record(),
            "hidden_generalization": hid_eval.to_aka_record(),
        }
        (self.campaign_dir / "measurements" / f"{resolved_sha}.json").write_text(
            json.dumps(meas_record, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

        reasons: List[str] = []
        if not redline_rep.passed:
            reasons.append(f"Failed {len(redline_rep.errors)} FlagGems/cross-chip redline(s): {redline_rep.errors[0].rule_id}")
        if not pub_eval.correctness_passed or not pub_eval.sentinel_second_launch_passed:
            reasons.append(f"Failed public accuracy/sentinel gate: {pub_eval.error_message}")
        if not hid_eval.correctness_passed or not hid_eval.sentinel_second_launch_passed:
            reasons.append(f"Failed hidden shape generalization gate: {hid_eval.error_message}")

        accepted = len(reasons) == 0
        promoted = False
        export_dir_str: Optional[str] = None

        if accepted:
            promoted = True
            self.manifest_data["promoted_commit"] = resolved_sha
            self.manifest_data["promoted_lineage"] = lineage_id
            self.manifest_path.write_text(
                json.dumps(self.manifest_data, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            export_dir = self.export_flaggems_patch(lineage_id=lineage_id, commit_sha=resolved_sha)
            export_dir_str = str(export_dir)
            reason_msg = "Passed all FlagGems structural redlines, 2-pass sentinel checks, and unseen shape generalization."
        else:
            reason_msg = "; ".join(reasons)

        verdict = SubmissionVerdict(
            submission_id=sub_id,
            lineage_id=lineage_id,
            commit_sha=resolved_sha,
            accepted=accepted,
            redline_report=redline_rep.to_dict(),
            public_eval=pub_eval.to_aka_record(),
            hidden_generalization_eval=hid_eval.to_aka_record(),
            promoted=promoted,
            reason=reason_msg,
            exported_patch_dir=export_dir_str,
        )
        (self.campaign_dir / "submissions" / f"{sub_id}.json").write_text(
            json.dumps(asdict(verdict), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return verdict

    def export_flaggems_patch(self, *, lineage_id: str, commit_sha: str, output_dir: Optional[Path] = None) -> Path:
        """Export an audited commit as a PR-ready FlagGems vendor backend bundle + unified diff."""
        lineage_repo = self.campaign_dir / "lineages" / lineage_id
        out_root = output_dir or (self.campaign_dir / "publications" / f"pr_ready_{lineage_id}_{commit_sha[:8]}")
        if out_root.exists():
            shutil.rmtree(out_root)
        self._export_git_tree(lineage_repo, commit_sha, out_root / "flaggems_overlay")

        diff_patch = _git(lineage_repo, "diff", f"{self.v0_commit}..{commit_sha}")
        (out_root / "vendor_backend.patch").write_text(diff_patch + "\n", encoding="utf-8")

        meas_file = self.campaign_dir / "measurements" / f"{commit_sha}.json"
        speedup = "N/A"
        if meas_file.is_file():
            mdata = json.loads(meas_file.read_text(encoding="utf-8"))
            comp = ((mdata.get("public_abba") or {}).get("result") or {}).get("comparison") or {}
            if comp.get("geomean_speedup"):
                speedup = f"{comp['geomean_speedup']}x (ABBA cold-cache geomean)"

        report_md = f"""# `{self.op_name}` FlagGems Integration Report (`_{self.spec.flaggems_vendor}`)

- **Target Hardware**: {self.spec.display_name} (`GEMS_VENDOR={self.spec.flaggems_vendor}`, `flag_gems.device="{self.spec.device_name}"`)
- **Audited Lineage & Commit**: `{lineage_id}` @ `{commit_sha}`
- **Baseline V0 Commit**: `{self.v0_commit}`
- **Measured Speedup vs V0**: `{speedup}`
- **Target FlagGems Placement**: `src/flag_gems/runtime/backend/{self.spec.flaggems_backend_dirname}/`
- **Verification**: Passed FlagGems structural redlines, zero-`torch.cuda` audit, 2-pass sentinel launch check, and hidden-shape generalization gate.
"""
        (out_root / "FLAGGEMS_INTEGRATION_REPORT.md").write_text(report_md, encoding="utf-8")
        return out_root

    @staticmethod
    def _export_git_tree(repo: Path, rev: str, dest: Path) -> None:
        dest.mkdir(parents=True, exist_ok=True)
        archive_proc = subprocess.Popen(
            ["git", "archive", "--format=tar", rev],
            cwd=str(repo),
            stdout=subprocess.PIPE,
        )
        extract_proc = subprocess.Popen(
            ["tar", "-xf", "-"],
            cwd=str(dest),
            stdin=archive_proc.stdout,
        )
        if archive_proc.stdout:
            archive_proc.stdout.close()
        rc_ext = extract_proc.wait()
        rc_arc = archive_proc.wait()
        if rc_ext != 0 or rc_arc != 0:
            raise RuntimeError(f"Failed to export git archive for {rev} from {repo}")
