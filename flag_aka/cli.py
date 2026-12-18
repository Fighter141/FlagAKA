#!/usr/bin/env python3
"""Unified CLI for FlagAKA: Multi-domestic-chip FlagGems Triton operator generation & knowledge engine."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import List, Optional

from flag_aka import CAMPAIGNS_DIR, GPU_WIKI_DIR
from flag_aka.extractors import ChipKnowledgeExtractor, DeliveryStandardsExtractor
from flag_aka.knowledge import LineageTraceMiner, LocalWikiGate, SkillDistiller
from flag_aka.redlines import RedlineChecker
from flag_aka.runtime_bridge import build_isolated_worker_env
from flag_aka.vendors import list_target_vendors, resolve_vendor, resolve_vendor_arch
from flag_aka.workspace import FlagGemsCampaignManager, FlagGemsSupervisor


def cmd_vendors(_args: argparse.Namespace) -> int:
    rows = []
    for spec in list_target_vendors():
        env_sample = build_isolated_worker_env(spec, slot_ids=0, base_env={})
        rows.append(
            {
                "vendor": spec.canonical_id,
                "display_name": spec.display_name,
                "flaggems_backend": f"src/flag_gems/runtime/backend/{spec.flaggems_backend_dirname}",
                "pytorch_device": spec.device_name,
                "torch_extension": spec.torch_import,
                "isolation_env_vars": {k: env_sample[k] for k in spec.visible_device_envs},
                "default_arch": spec.default_arch,
                "supported_archs": list(spec.supported_archs),
                "products": list(spec.products),
                "wiki_address": f"{spec.wiki_vendor}/{spec.default_arch}",
                "flagos_op_profile": spec.flagos_op_profile,
            }
        )
    print(json.dumps({"target_domestic_vendors": rows}, ensure_ascii=False, indent=2))
    return 0


def cmd_extract(args: argparse.Namespace) -> int:
    m1 = DeliveryStandardsExtractor().run()
    m2 = ChipKnowledgeExtractor().run()
    summary = {
        "delivery_standards": {
            "rules_extracted": m1["structural_review_rules_count"],
            "cloud_refs_stripped": m1["stripped_cloud_references_count"],
            "skill_path": m1["skill_path"],
        },
        "chip_knowledge": {
            "gpu_wiki_dir": m2["gpu_wiki_dir"],
            "hardware_records_added": len(m2["hardware_wiki_records_added"]),
            "kernel_records_added": len(m2["kernel_wiki_records_added"]),
            "vendor_skills": m2["vendor_skills_generated"],
        },
    }
    if args.json:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    else:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


def cmd_query_wiki(args: argparse.Namespace) -> int:
    _spec, target_arch, target_product = resolve_vendor_arch(args.vendor, args.arch)
    tools_dir = GPU_WIKI_DIR / "tools"
    if args.hardware:
        proc = subprocess.run(
            [sys.executable, str(tools_dir / "query_hardware.py"), "--product", args.product or target_product],
            cwd=str(GPU_WIKI_DIR),
        )
        return proc.returncode
    cmd = [
        sys.executable,
        str(tools_dir / "query_wiki.py"),
        args.query,
        "--arch",
        target_arch,
        "--dsl",
        "triton",
        "--emit-json",
        "--limit",
        str(args.limit),
    ]
    if args.brief:
        cmd.append("--brief")
    proc = subprocess.run(cmd, cwd=str(GPU_WIKI_DIR))
    return proc.returncode


def cmd_check_redlines(args: argparse.Namespace) -> int:
    checker = RedlineChecker(args.vendor)
    rep = checker.check_workspace(Path(args.workspace).resolve(), op_name=args.op)
    print(json.dumps(rep.to_dict(), ensure_ascii=False, indent=2))
    return 0 if rep.passed else 1


def cmd_init_campaign(args: argparse.Namespace) -> int:
    mgr = FlagGemsCampaignManager(campaigns_root=Path(args.campaigns_root).resolve())
    cdir = mgr.init_campaign(
        op_name=args.op,
        vendor=args.vendor,
        arch=args.arch,
        op_category=args.category,
        num_lineages=args.lineages,
        campaign_id=args.campaign_id,
    )
    print(json.dumps({"campaign_dir": str(cdir), "status": "initialized"}, ensure_ascii=False, indent=2))
    return 0


def cmd_audit(args: argparse.Namespace) -> int:
    sup = FlagGemsSupervisor(
        Path(args.campaign_dir).resolve(),
        simulate_cpu=args.simulate_cpu,
        slots=tuple(int(x) for x in args.slots.split(",") if x.strip()),
    )
    verdict = sup.submit_commit(args.lineage, commit_sha=args.commit)
    print(
        json.dumps(
            {
                "submission_id": verdict.submission_id,
                "lineage_id": verdict.lineage_id,
                "commit_sha": verdict.commit_sha,
                "accepted": verdict.accepted,
                "promoted": verdict.promoted,
                "reason": verdict.reason,
                "exported_patch_dir": verdict.exported_patch_dir,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0 if verdict.accepted else 2


def cmd_distill(args: argparse.Namespace) -> int:
    cdir = Path(args.campaign_dir).resolve()
    manifest = json.loads((cdir / "campaign.json").read_text(encoding="utf-8"))
    candidates = LineageTraceMiner().mine_campaign(cdir)
    admission = LocalWikiGate().admit(candidates)
    distilled = SkillDistiller().distill_vendor(manifest["vendor"])
    print(
        json.dumps(
            {
                "candidates_mined": admission.candidates_mined,
                "admitted_ids": admission.admitted_ids,
                "rejected": admission.rejected,
                "distilled_skill": distilled,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0 if admission.wiki_gate_rc == 0 else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="flag-aka",
        description="Multi-domestic-chip FlagGems Triton operator generation & knowledge flywheel engine (AKA x FlagOS).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_vendors = sub.add_parser("vendors", help="Show the 4 target domestic chips and runtime isolation bindings")
    p_vendors.set_defaults(func=cmd_vendors)

    p_extract = sub.add_parser("extract", help="Run offline Track 1 & Track 2 knowledge extractors")
    p_extract.add_argument("--json", action="store_true")
    p_extract.set_defaults(func=cmd_extract)

    p_qw = sub.add_parser("query-wiki", help="Query local domestic-chip GPU-Wiki (hardware or kernel store)")
    p_qw.add_argument("--vendor", required=True, help="ascend | ascend910c | ascend910b | ascend950 | kunlunxin | cambricon | thead")
    p_qw.add_argument("--arch", default=None, help="Optional target architecture override (e.g. ascend910c, ascend910b, ascend950, zwm890p)")
    p_qw.add_argument("--product", default=None, help="Optional product override for --hardware (e.g. ascend910c, ascend950dt)")
    p_qw.add_argument("--query", default="rms_norm", help="Search query for kernel_wiki")
    p_qw.add_argument("--hardware", action="store_true", help="Query exact hardware_wiki spec-sheet instead")
    p_qw.add_argument("--limit", type=int, default=4)
    p_qw.add_argument("--brief", action="store_true")
    p_qw.set_defaults(func=cmd_query_wiki)

    p_rl = sub.add_parser("check-redlines", help="Audit a FlagGems backend workspace against structural & cross-chip redlines")
    p_rl.add_argument("--vendor", required=True)
    p_rl.add_argument("--op", required=True)
    p_rl.add_argument("--workspace", required=True)
    p_rl.set_defaults(func=cmd_check_redlines)

    p_init = sub.add_parser("init-campaign", help="Initialize a multi-lineage FlagGems vendor backend campaign")
    p_init.add_argument("--vendor", required=True, help="ascend | ascend910c | kunlunxin | cambricon | thead")
    p_init.add_argument("--arch", default=None, help="Optional architecture override (e.g. ascend910c, ascend910b, ascend950)")
    p_init.add_argument("--op", required=True, help="Operator name (e.g. rms_norm, softmax, silu)")
    p_init.add_argument("--category", default="norm", choices=["pointwise", "binary", "norm", "matmul"])
    p_init.add_argument("--lineages", type=int, default=2)
    p_init.add_argument("--campaign-id", default=None)
    p_init.add_argument("--campaigns-root", default=str(CAMPAIGNS_DIR))
    p_init.set_defaults(func=cmd_init_campaign)

    p_audit = sub.add_parser("audit", help="Run Supervisor exact-commit audit, ABBA evaluation, and PR patch export")
    p_audit.add_argument("--campaign-dir", required=True)
    p_audit.add_argument("--lineage", default="t0000")
    p_audit.add_argument("--commit", default="HEAD")
    p_audit.add_argument("--slots", default="0")
    p_audit.add_argument("--simulate-cpu", action="store_true", help="Run syntax, redline & sentinel simulation on CPU host")
    p_audit.set_defaults(func=cmd_audit)

    p_distill = sub.add_parser("distill", help="Mine campaign trajectories through Wiki Gate into GPU-Wiki and vendor Skills")
    p_distill.add_argument("--campaign-dir", required=True)
    p_distill.set_defaults(func=cmd_distill)

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
