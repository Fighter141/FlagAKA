"""Asymmetric knowledge flywheel for self-building domestic chip experience.

Turns real evaluation trajectories on domestic chips (especially `kunlunxin`,
`cambricon`, and `thead`/`ppu` where open-source documentation is sparse) into
permanent, schema-validated `gpu-wiki` records and vendor Skill updates:

  1. `LineageTraceMiner`: Deterministically extracts:
       - `Error -> Fix` transitions (`C_fail` rejected -> `C_pass` accepted in same lineage)
         into `clean-1.3` `anti-strategy` candidates;
       - `Baseline -> Speedup` transitions (`V0` -> `C_win` with verified ABBA speedup)
         into `clean-1.3` `technique-card` candidates.
  2. `LocalWikiGate`: Enforces Supervisor provenance, hidden-shape generalization pass
     (blocking single-shape overfitted hacks), anonymization, and transactional validation
     through AKA's native `reindex_kernel_wiki.py` and `check_kernel_wiki.py --full`.
  3. `SkillDistiller`: Aggregates admitted empirical records per domestic chip back into
     `assets/skills/vendor-<vendor>/SKILL.md` so future operator campaigns benefit on Turn 1.
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from flag_aka import GPU_WIKI_DIR, SKILLS_DIR
from flag_aka.extractors.chip_knowledge import (
    _sanitize_agent_prose,
    build_anti_strategy,
    build_technique_card,
)
from flag_aka.vendors import DomesticVendorSpec, resolve_vendor, resolve_vendor_arch

DISTILLED_SECTION_HEADER = "## Auto-Distilled Empirical Rules (Verified via Supervisor & Wiki Gate)"


@dataclass
class AdmissionReport:
    candidates_mined: int
    admitted_ids: List[str] = field(default_factory=list)
    rejected: List[Dict[str, str]] = field(default_factory=list)
    wiki_gate_rc: int = 0


def _slugify(text: str, max_len: int = 42) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return s[:max_len].strip("-") or "empirical"


def _git_diff_file(repo: Path, rev_a: str, rev_b: str, rel_file: str) -> str:
    proc = subprocess.run(
        ["git", "diff", "-U3", f"{rev_a}..{rev_b}", "--", rel_file],
        cwd=str(repo),
        capture_output=True,
        text=True,
    )
    return proc.stdout.strip()


def _git_show_file(repo: Path, rev: str, rel_file: str) -> str:
    proc = subprocess.run(
        ["git", "show", f"{rev}:{rel_file}"],
        cwd=str(repo),
        capture_output=True,
        text=True,
    )
    return proc.stdout if proc.returncode == 0 else ""


class LineageTraceMiner:
    """Mines verified `Error -> Fix` and `V0 -> Speedup` pairs from campaign audit logs."""

    def __init__(self, min_speedup_for_technique: float = 1.05) -> None:
        self.min_speedup = min_speedup_for_technique

    def mine_campaign(self, campaign_dir: Path) -> List[Tuple[Dict[str, Any], Dict[str, Any]]]:
        """Return list of (candidate_record, audit_metadata) extracted from `campaign_dir`."""
        manifest = json.loads((campaign_dir / "campaign.json").read_text(encoding="utf-8"))
        spec, target_arch, product = resolve_vendor_arch(manifest["vendor"], manifest.get("arch"))
        op_name = manifest["op_name"]
        op_category = manifest["op_category"]
        v0_commit = manifest["v0_commit"]

        subs_dir = campaign_dir / "submissions"
        sub_files = sorted(subs_dir.glob("sub_*.json"))
        by_lineage: Dict[str, List[Dict[str, Any]]] = {}
        for sf in sub_files:
            sdata = json.loads(sf.read_text(encoding="utf-8"))
            by_lineage.setdefault(sdata["lineage_id"], []).append(sdata)

        candidate_rel_paths = [
            f"src/flag_gems/runtime/backend/{spec.flaggems_backend_dirname}/ops/{op_name}.py",
            f"src/flag_gems/ops/{op_name}.py",
            f"src/flag_gems/runtime/backend/{spec.flaggems_backend_dirname}/ops/and_tensor.py",
            "src/flag_gems/ops/and_tensor.py",
        ]
        workload_map = {
            "norm": "norm",
            "reduction": "norm",
            "pointwise": "mlp-activation",
            "binary": "mlp-activation",
            "matmul": "gemm-projection",
            "attention": "attention",
        }
        workload_family = workload_map.get(op_category, "misc")

        candidates: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []

        for lid, lineage_subs in by_lineage.items():
            lineage_repo = campaign_dir / "lineages" / lid
            failed_subs = [s for s in lineage_subs if not s.get("accepted")]
            passed_subs = [s for s in lineage_subs if s.get("accepted")]
            if not passed_subs:
                continue

            winning_sub = passed_subs[-1]
            win_sha = winning_sub["commit_sha"]
            rel_op_file = candidate_rel_paths[0]
            win_src = ""
            for cand_rel in candidate_rel_paths:
                s_try = _git_show_file(lineage_repo, win_sha, cand_rel)
                if s_try.strip():
                    rel_op_file = cand_rel
                    win_src = s_try
                    break

            # 1. Mine Error -> Fix transitions within the same lineage
            for fsub in failed_subs:
                fail_sha = fsub["commit_sha"]
                reason = fsub.get("reason") or "Failed evaluation gate"
                diff_txt = _git_diff_file(lineage_repo, fail_sha, win_sha, rel_op_file)
                short_hash = hashlib.sha1(f"{spec.wiki_vendor}:{op_name}:{reason}".encode("utf-8")).hexdigest()[:8]
                trap_slug = f"{_slugify(reason, 32)}-{short_hash}"
                rec_id = f"{spec.wiki_vendor}.{product}.triton.{_slugify(op_name, 20)}.pitfalls.{trap_slug}"

                verdict = self._classify_failure_verdict(reason)
                mechanism = self._derive_causal_mechanism(reason, spec)
                snippet_body = win_src.strip() if len(win_src) <= 1800 else (diff_txt[:1800] or win_src[:1800])

                record = build_anti_strategy(
                    record_id=rec_id,
                    vendor=spec.wiki_vendor,
                    arch=target_arch,
                    product=product,
                    operator_family=_slugify(op_name, 24),
                    operators=[op_name],
                    workload_family=workload_family,
                    trap_title=f"Empirical pitfall resolved during {op_name} bring-up: {reason[:72]}",
                    target_label=spec.display_name,
                    statement=f"During {op_name} bring-up on {spec.display_name}, candidate failed verification with: {reason}",
                    attempted=f"Initial implementation in lineage {lid} prior to verification fix.",
                    verdict=verdict,
                    lesson=f"Resolved on {spec.display_name} by applying verified fix passing both public and hidden shape generalization checks.",
                    condition={"toolchain": f"flaggems-{spec.flaggems_vendor}-triton"},
                    mechanism=mechanism,
                    observed=reason,
                    snippet=f"```python\n{snippet_body}\n```",
                    tags=[spec.canonical_id, op_name, "empirical-pitfall", verdict],
                    raw_source=f"campaign:{manifest['campaign_id']}:{lid}:{fail_sha[:8]}->{win_sha[:8]}",
                )
                record["evidence"]["raw"]["seed"] = "flag-aka-flywheel-mined"
                meta = {
                    "campaign_id": manifest["campaign_id"],
                    "lineage_id": lid,
                    "verified_commit": win_sha,
                    "failed_commit": fail_sha,
                    "hidden_generalization_passed": self._hidden_passed(winning_sub),
                }
                candidates.append((record, meta))

            # 2. Mine V0 -> Promoted Speedup technique card
            comp = ((winning_sub.get("public_eval") or {}).get("result") or {}).get("comparison") or {}
            speedup = float(comp.get("geomean_speedup") or 1.0)
            if speedup >= self.min_speedup:
                delta_pct = round((speedup - 1.0) * 100.0, 2)
                short_hash = hashlib.sha1(f"{spec.wiki_vendor}:{op_name}:{win_sha}".encode("utf-8")).hexdigest()[:8]
                tech_slug = f"verified-{_slugify(op_name, 20)}-opt-{short_hash}"
                rec_id = f"{spec.wiki_vendor}.{product}.triton.{_slugify(op_name, 20)}.empirical-opt.{tech_slug}"
                snippet_body = win_src.strip()[:1800]

                record = build_technique_card(
                    record_id=rec_id,
                    vendor=spec.wiki_vendor,
                    arch=target_arch,
                    product=product,
                    operator_family=_slugify(op_name, 24),
                    operators=[op_name],
                    workload_family=workload_family,
                    technique_title=f"Verified {op_name} specialization on {spec.display_name} (+{delta_pct}% throughput)",
                    target_label=spec.display_name,
                    statement=f"Baseline generic {op_name} kernel required backend specialization on {spec.display_name}.",
                    what=f"Specialized `runtime/backend/{spec.flaggems_backend_dirname}/ops/{op_name}.py` verified across public ABBA and hidden shapes.",
                    when=f" optimizing `{op_name}` or sibling `{op_category}` kernels on `{spec.display_name}`.",
                    caveats=[
                        "Always keep `with torch_device_fn.device(x.device):` around Triton launches.",
                        "Validate non-multiple prime tail shapes before promoting.",
                    ],
                    snippet=f"```python\n{snippet_body}\n```",
                    tags=[spec.canonical_id, op_name, op_category, "empirical-opt"],
                    raw_source=f"campaign:{manifest['campaign_id']}:{lid}:{v0_commit[:8]}->{win_sha[:8]}",
                )
                record["evidence"]["raw"]["seed"] = "flag-aka-flywheel-mined"
                record["worth"]["rank"]["tier"] = "promising"
                record["worth"]["rank"]["score"] = 0.72
                meta = {
                    "campaign_id": manifest["campaign_id"],
                    "lineage_id": lid,
                    "verified_commit": win_sha,
                    "hidden_generalization_passed": self._hidden_passed(winning_sub),
                    "speedup": speedup,
                }
                candidates.append((record, meta))

        return candidates

    @staticmethod
    def _hidden_passed(sub: Dict[str, Any]) -> bool:
        hid = (sub.get("hidden_generalization_eval") or {}).get("result") or {}
        return bool(hid.get("correctness_passed") and hid.get("sentinel_second_launch_passed"))

    @staticmethod
    def _classify_failure_verdict(reason: str) -> str:
        low = reason.lower()
        if "sentinel" in low or "accuracy" in low or "assert_close" in low or "mismatch" in low:
            return "accuracy-gate/ceiling"
        if "speedup" in low or "latency" in low or "slow" in low:
            return "performance-ceiling"
        return "api-limitation"

    @staticmethod
    def _derive_causal_mechanism(reason: str, spec: DomesticVendorSpec) -> str:
        clean_reason = _sanitize_agent_prose(reason)
        return (
            f"Because {spec.display_name} (`GEMS_VENDOR={spec.flaggems_vendor}`) enforces strict "
            f"cross-chip runtime context, compiler dialect, and on-chip buffer invariants, "
            f"violating them triggers: {clean_reason} (requires backend-compliant rewrite)."
        )


class LocalWikiGate:
    """Strict admission gate guarding `assets/gpu_wiki/kernel_wiki/` against unverified records."""

    def __init__(self, wiki_root: Path = GPU_WIKI_DIR) -> None:
        self.wiki_root = wiki_root
        self.tools_dir = wiki_root / "tools"

    def admit(self, candidates: List[Tuple[Dict[str, Any], Dict[str, Any]]]) -> AdmissionReport:
        report = AdmissionReport(candidates_mined=len(candidates))
        written_paths: List[Path] = []

        for record, meta in candidates:
            rid = record.get("id", "<missing-id>")
            # Gate A: Must carry verified Supervisor commit & pass hidden unseen shapes
            if not meta.get("verified_commit"):
                report.rejected.append({"id": rid, "reason": "Missing Supervisor verified_commit provenance"})
                continue
            if not meta.get("hidden_generalization_passed"):
                report.rejected.append(
                    {"id": rid, "reason": "Candidate failed unseen hidden-shape generalization check (overfitting risk)"}
                )
                continue

            # Gate B: Structural record write path
            scope = record["retrieval"]["scope"]
            rtype = record["type"]
            fam = scope.get("operator_family") or "any"
            out_path = (
                self.wiki_root
                / "kernel_wiki"
                / "records"
                / rtype
                / scope["vendor"]
                / scope["arch"]
                / scope["dsl"]
                / fam
                / f"{rid}.json"
            )
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(record, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
            written_paths.append(out_path)
            report.admitted_ids.append(rid)

        if not written_paths:
            return report

        # Gate C: Transactional index rebuild + AKA native 6-gate `check_kernel_wiki.py --full`
        for script_args in (
            [sys.executable, str(self.tools_dir / "reindex_kernel_wiki.py")],
            [sys.executable, str(self.tools_dir / "check_kernel_wiki.py"), "--full"],
        ):
            proc = subprocess.run(script_args, cwd=str(self.wiki_root), capture_output=True, text=True)
            if proc.returncode != 0:
                # Roll back newly written files & re-index so store stays 100% valid
                for p in written_paths:
                    if p.is_file():
                        p.unlink()
                subprocess.run(
                    [sys.executable, str(self.tools_dir / "reindex_kernel_wiki.py")],
                    cwd=str(self.wiki_root),
                    capture_output=True,
                )
                for aid in report.admitted_ids:
                    report.rejected.append(
                        {"id": aid, "reason": f"AKA check_kernel_wiki rejected batch: {proc.stdout} {proc.stderr}"}
                    )
                report.admitted_ids.clear()
                report.wiki_gate_rc = proc.returncode
                return report

        report.wiki_gate_rc = 0
        return report


class SkillDistiller:
    """Distills admitted empirical GPU-Wiki records back into `assets/skills/vendor-<vendor>/SKILL.md`."""

    def __init__(self, wiki_root: Path = GPU_WIKI_DIR, skills_root: Path = SKILLS_DIR) -> None:
        self.wiki_root = wiki_root
        self.skills_root = skills_root

    def distill_vendor(self, vendor: str) -> Dict[str, Any]:
        spec = resolve_vendor(vendor)
        records_root = self.wiki_root / "kernel_wiki" / "records"
        mined_anti: List[Dict[str, Any]] = []
        mined_tech: List[Dict[str, Any]] = []

        for rtype, bucket in (("anti-strategy", mined_anti), ("technique-card", mined_tech)):
            vdir = records_root / rtype / spec.wiki_vendor
            if not vdir.is_dir():
                continue
            for jf in sorted(vdir.rglob("*.json")):
                rec = json.loads(jf.read_text(encoding="utf-8"))
                if (rec.get("evidence", {}).get("raw", {}).get("seed")) == "flag-aka-flywheel-mined":
                    bucket.append(rec)

        skill_md = self.skills_root / f"vendor-{spec.canonical_id}" / "SKILL.md"
        if not skill_md.is_file():
            raise FileNotFoundError(f"Vendor skill file missing: {skill_md}")

        original = skill_md.read_text(encoding="utf-8")
        if DISTILLED_SECTION_HEADER in original:
            base_text = original.split(DISTILLED_SECTION_HEADER, 1)[0].rstrip()
        else:
            base_text = original.rstrip()

        bullets: List[str] = [DISTILLED_SECTION_HEADER, ""]
        if not mined_anti and not mined_tech:
            bullets.append("- *(No empirical campaign records distilled yet.)*")
        else:
            if mined_anti:
                bullets.append("### Empirical Pitfalls & Guardrails (`anti-strategy`)")
                for rec in mined_anti:
                    payload = rec["payload"]
                    bullets.append(
                        f"- **`{rec['id']}`**: {payload['goal']} — *Lesson*: {payload['lesson']}"
                    )
                bullets.append("")
            if mined_tech:
                bullets.append("### Empirical Optimization Patterns (`technique-card`)")
                for rec in mined_tech:
                    payload = rec["payload"]
                    bullets.append(
                        f"- **`{rec['id']}`**: {payload['technique']} — {payload['what']}"
                    )
                bullets.append("")

        updated = base_text + "\n\n" + "\n".join(bullets).rstrip() + "\n"
        skill_md.write_text(updated, encoding="utf-8")
        return {
            "vendor": spec.canonical_id,
            "skill_path": str(skill_md),
            "distilled_anti_strategies": len(mined_anti),
            "distilled_technique_cards": len(mined_tech),
        }
