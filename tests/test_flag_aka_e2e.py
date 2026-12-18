"""End-to-end verification suite for FlagAKA (AKA x FlagOS 4-domestic-chip engine)."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

AKA_SRC = REPO_ROOT / "third_party" / "alibaba-atrex-kernel-agent" / "src"
if str(AKA_SRC) not in sys.path:
    sys.path.insert(0, str(AKA_SRC))

from flag_aka import GPU_WIKI_DIR, MANIFESTS_DIR, REFERENCE_SAMPLES_DIR, SKILLS_DIR
from flag_aka.knowledge import LineageTraceMiner, LocalWikiGate, SkillDistiller
from flag_aka.redlines import RedlineChecker
from flag_aka.runtime_bridge import HardwareSlotScheduler, build_isolated_worker_env
from flag_aka.runtime_bridge.aka_plugin import (
    FLAG_AKA_PROFILES_DIR,
    FLAGGEMS_EXECUTOR,
    FLAGGEMS_WIKI_STORE,
)
from flag_aka.vendors import (
    FOUR_DOMESTIC_VENDORS,
    list_target_vendors,
    resolve_ascend_arch,
    resolve_vendor,
    resolve_vendor_arch,
)
from flag_aka.workspace import FlagGemsCampaignManager, FlagGemsSupervisor


class TestFourDomesticVendorsAndIsolation(unittest.TestCase):
    def test_exact_four_target_vendors(self) -> None:
        ids = [v.canonical_id for v in list_target_vendors()]
        self.assertEqual(ids, ["ascend", "kunlunxin", "cambricon", "thead"])
        self.assertNotIn("mthreads", FOUR_DOMESTIC_VENDORS)

        self.assertEqual(resolve_vendor("npu").flaggems_vendor, "ascend")
        self.assertEqual(resolve_vendor("ascend910c").flaggems_vendor, "ascend")
        self.assertEqual(resolve_vendor("910c").flaggems_vendor, "ascend")
        self.assertEqual(resolve_vendor("atlas-a3").flaggems_vendor, "ascend")
        self.assertEqual(resolve_vendor("Ascend910_9391").flaggems_vendor, "ascend")
        self.assertEqual(resolve_vendor("ascend950dt").flaggems_vendor, "ascend")
        self.assertEqual(resolve_vendor("ascend310p").flaggems_vendor, "ascend")
        self.assertIn("ascend910c", FOUR_DOMESTIC_VENDORS["ascend"].supported_archs)
        self.assertIn("ascend910b", FOUR_DOMESTIC_VENDORS["ascend"].supported_archs)
        self.assertIn("ascend950", FOUR_DOMESTIC_VENDORS["ascend"].supported_archs)
        self.assertEqual(resolve_ascend_arch("Ascend910_9391"), ("ascend910c", "ascend910c"))
        self.assertEqual(resolve_ascend_arch("Ascend910B3"), ("ascend910b", "ascend910b"))
        self.assertEqual(resolve_ascend_arch("Ascend950DT_9582"), ("ascend950", "ascend950dt"))
        self.assertEqual(resolve_vendor_arch("ascend", "ascend910c")[1:], ("ascend910c", "ascend910c"))
        self.assertEqual(resolve_vendor("xpu").flaggems_vendor, "kunlunxin")
        self.assertEqual(resolve_vendor("p800").flaggems_vendor, "kunlunxin")
        self.assertEqual(resolve_vendor("mlu").flaggems_vendor, "cambricon")
        self.assertEqual(resolve_vendor("ppu").flaggems_vendor, "thead")
        self.assertEqual(resolve_vendor("zwm890p").flaggems_vendor, "thead")

    def test_isolated_worker_env_purges_ambient_cuda_and_routes_per_chip(self) -> None:
        dirty_parent = {
            "PATH": "/usr/bin:/bin",
            "CUDA_VISIBLE_DEVICES": "99",
            "ASCEND_RT_VISIBLE_DEVICES": "88",
            "MLU_VISIBLE_DEVICES": "77",
            "XPU_VISIBLE_DEVICES": "66",
            "GEMS_VENDOR": "nvidia",
        }

        asc_env = build_isolated_worker_env("ascend", slot_ids=2, base_env=dirty_parent)
        self.assertEqual(asc_env["ASCEND_RT_VISIBLE_DEVICES"], "2")
        self.assertEqual(asc_env["GEMS_VENDOR"], "ascend")
        self.assertNotIn("CUDA_VISIBLE_DEVICES", asc_env)
        self.assertNotIn("MLU_VISIBLE_DEVICES", asc_env)

        klx_env = build_isolated_worker_env("kunlunxin", slot_ids="1,2", base_env=dirty_parent)
        self.assertEqual(klx_env["XPU_VISIBLE_DEVICES"], "1,2")
        self.assertEqual(klx_env["CUDA_VISIBLE_DEVICES"], "1,2")
        self.assertEqual(klx_env["GEMS_VENDOR"], "kunlunxin")
        self.assertNotIn("ASCEND_RT_VISIBLE_DEVICES", klx_env)

        mlu_env = build_isolated_worker_env("cambricon", slot_ids=3, base_env=dirty_parent)
        self.assertEqual(mlu_env["MLU_VISIBLE_DEVICES"], "3")
        self.assertEqual(mlu_env["GEMS_VENDOR"], "cambricon")
        self.assertNotIn("CUDA_VISIBLE_DEVICES", mlu_env)

        ppu_env = build_isolated_worker_env("thead", slot_ids=6, base_env=dirty_parent)
        self.assertEqual(ppu_env["CUDA_VISIBLE_DEVICES"], "6")
        self.assertEqual(ppu_env["GEMS_VENDOR"], "thead")
        self.assertEqual(ppu_env["PPU_SDK"], "1")

    def test_slot_scheduler_isolated_subprocess(self) -> None:
        sched = HardwareSlotScheduler("ascend", slots=(4,))
        proc = sched.run_isolated(
            [
                sys.executable,
                "-c",
                "import os, json; print(json.dumps({'ascend': os.environ.get('ASCEND_RT_VISIBLE_DEVICES'), "
                "'cuda': os.environ.get('CUDA_VISIBLE_DEVICES'), 'vendor': os.environ.get('GEMS_VENDOR')}))",
            ],
            cwd=REPO_ROOT,
        )
        self.assertEqual(proc.returncode, 0)
        payload = json.loads(proc.stdout.strip())
        self.assertEqual(payload, {"ascend": "4", "cuda": None, "vendor": "ascend"})


class TestAKACorePluginBoot(unittest.TestCase):
    def test_boot_flaggems_plugin_through_aka_core(self) -> None:
        from aka.core import boot as aka_boot  # type: ignore

        for vendor_id in ("ascend", "kunlunxin", "cambricon", "thead"):
            comp = aka_boot.compose(vendor_id, profiles_dir=FLAG_AKA_PROFILES_DIR)
            aka_boot.validate(comp)
            report = aka_boot.boot(
                comp,
                tokens=(FLAGGEMS_EXECUTOR, FLAGGEMS_WIKI_STORE),
                required_services=("flaggems_executor", "flaggems_wiki_store"),
            )
            try:
                executor = report.root.realm.resolve("flaggems_executor").value
                wiki_store = report.root.realm.resolve("flaggems_wiki_store").value
                self.assertEqual(executor.spec.canonical_id, vendor_id)
                self.assertEqual(wiki_store, GPU_WIKI_DIR.resolve())
                health = executor.probe_health(simulate_cpu=True)
                self.assertTrue(health["healthy"])
            finally:
                report.dispose()


class TestExtractedAssetsAndGPUWikiGates(unittest.TestCase):
    def test_delivery_standard_stripped_cloud_mcp(self) -> None:
        delivery_md = SKILLS_DIR / "flaggems-delivery-standard" / "SKILL.md"
        self.assertTrue(delivery_md.is_file())
        text = delivery_md.read_text(encoding="utf-8")
        self.assertNotIn("mcp__kernelgen-mcp__", text)
        self.assertNotIn("GH_TOKEN", text)
        self.assertIn("torch_device_fn.device", text)

        inv = json.loads((MANIFESTS_DIR / "flaggems_backends_inventory.json").read_text(encoding="utf-8"))
        self.assertGreaterEqual(inv["structural_review_rules_count"], 30)
        self.assertEqual(set(inv["target_vendors_scanned"]), {"ascend", "kunlunxin", "cambricon", "thead"})
        for vid in ("ascend", "kunlunxin", "cambricon", "thead"):
            self.assertTrue((SKILLS_DIR / f"vendor-{vid}" / "SKILL.md").is_file())
            self.assertGreaterEqual(len(list((REFERENCE_SAMPLES_DIR / vid).glob("*.py"))), 3)

    def test_aka_gpu_wiki_queries_for_all_four_domestic_chips(self) -> None:
        tools_dir = GPU_WIKI_DIR / "tools"
        chip_manifest = json.loads((MANIFESTS_DIR / "chip_knowledge_manifest.json").read_text(encoding="utf-8"))
        self.assertGreaterEqual(chip_manifest["hardware_wiki_records_count"], 60)
        self.assertGreaterEqual(chip_manifest["kernel_wiki_records_count"], 600)

        for prod in ("ascend910b", "ascend910c", "ascend950", "ascend950dt", "p800", "mlu590", "zw810e", "zwm890p"):
            proc = subprocess.run(
                [sys.executable, str(tools_dir / "query_hardware.py"), "--product", prod],
                cwd=str(GPU_WIKI_DIR),
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, msg=f"Hardware lookup failed for {prod}: {proc.stderr}")
            doc = json.loads(proc.stdout.strip())
            self.assertEqual(doc["schema"], "hw-1.0")

        # Verify Ascend 910C rich spec-sheet fields, cross-part deltas_vs, unverified 310P procedure, and HiVM instruction lookup
        p_910c = subprocess.run(
            [sys.executable, str(tools_dir / "query_hardware.py"), "--product", "Ascend910_9391"],
            cwd=str(GPU_WIKI_DIR),
            capture_output=True,
            text=True,
        )
        self.assertEqual(p_910c.returncode, 0, msg=p_910c.stderr)
        doc_910c = json.loads(p_910c.stdout.strip())
        self.assertEqual(doc_910c["identity"]["product"], "ascend910c")
        self.assertEqual(doc_910c["facts"]["memory"]["capacity_gb"], 128)
        self.assertEqual(doc_910c["facts"]["memory"]["ub_kb_per_aiv"], 192)
        self.assertEqual(doc_910c["facts"]["memory"]["l0c_kb_per_aic"], 128)

        p_vs = subprocess.run(
            [sys.executable, str(tools_dir / "query_hardware.py"), "--product", "ascend910c", "--vs", "ascend950"],
            cwd=str(GPU_WIKI_DIR),
            capture_output=True,
            text=True,
        )
        self.assertEqual(p_vs.returncode, 0, msg=p_vs.stderr)
        self.assertGreaterEqual(len(json.loads(p_vs.stdout.strip())["changes"]), 3)

        p_310p = subprocess.run(
            [sys.executable, str(tools_dir / "query_hardware.py"), "--product", "ascend310p"],
            cwd=str(GPU_WIKI_DIR),
            capture_output=True,
            text=True,
        )
        self.assertEqual(p_310p.returncode, 4)
        self.assertEqual(json.loads(p_310p.stdout.strip())["status"], "not-recorded")

        p_hivm = subprocess.run(
            [sys.executable, str(tools_dir / "query_hardware.py"), "--instruction", "hivm.hir.load"],
            cwd=str(GPU_WIKI_DIR),
            capture_output=True,
            text=True,
        )
        self.assertEqual(p_hivm.returncode, 0, msg=p_hivm.stderr)
        self.assertEqual(json.loads(p_hivm.stdout.strip())["identity"]["isa"], "hivm")

        for arch_alias, expected_vendor in (
            ("npu", "ascend"),
            ("ascend910c", "ascend"),
            ("Ascend910_9391", "ascend"),
            ("ascend910b", "ascend"),
            ("ascend950", "ascend"),
            ("kunlunxin", "kunlunxin"),
            ("mlu590", "cambricon"),
            ("zw810e", "ppu"),
        ):
            proc = subprocess.run(
                [
                    sys.executable,
                    str(tools_dir / "query_wiki.py"),
                    "norm",
                    "--arch",
                    arch_alias,
                    "--dsl",
                    "triton",
                    "--emit-json",
                    "--brief",
                    "--limit",
                    "3",
                ],
                cwd=str(GPU_WIKI_DIR),
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, msg=f"Kernel wiki query failed for {arch_alias}: {proc.stderr}")
            res = json.loads(proc.stdout.strip())
            self.assertEqual(res["query"]["vendor_gate"], expected_vendor)
            self.assertGreaterEqual(res["result"]["served"], 1)


class TestRedlinesCampaignAndSelfBuildingFlywheel(unittest.TestCase):
    def test_redline_checker_catches_cuda_print_warps_and_ascend_loops(self) -> None:
        with tempfile.TemporaryDirectory(prefix="redline-test-") as tmpdir:
            root = Path(tmpdir)
            ops_dir = root / "src" / "flag_gems" / "runtime" / "backend" / "_ascend" / "ops"
            ops_dir.mkdir(parents=True)
            (ops_dir / "bad_op.py").write_text(
                "import torch\nimport triton\nimport triton.language as tl\n\n"
                "@triton.jit\n"
                "def bad_kernel(x_ptr, n, BLOCK: tl.constexpr):\n"
                "    for i in range(4):\n"
                "        if i == 2:\n"
                "            continue\n\n"
                "def bad_op(x):\n"
                "    print('debug')\n"
                "    torch.cuda.synchronize()\n"
                "    bad_kernel[(1,)](x, x.numel(), BLOCK=64)\n"
                "    return x\n",
                encoding="utf-8",
            )
            (ops_dir.parent / "tune_configs.yaml").write_text(
                "bad_op:\n  - BLOCK: 128\n    num_warps: 5\n", encoding="utf-8"
            )
            rep = RedlineChecker("ascend").check_workspace(root, "bad_op")
            self.assertFalse(rep.passed)
            rule_ids = {f.rule_id for f in rep.findings}
            self.assertIn("NO_TORCH_CUDA", rule_ids)
            self.assertIn("KERNEL_NO_PRINT", rule_ids)
            self.assertIn("MANDATORY_DEVICE_CTX_GUARD", rule_ids)
            self.assertIn("ASCEND_JIT_FORBIDDEN_CONTROL_FLOW", rule_ids)
            self.assertIn("REG_VENDOR_OPS_INIT", rule_ids)
            self.assertIn("TUNE_WARPS_POWER_OF_TWO", rule_ids)

    def test_e2e_multi_lineage_campaign_supervisor_and_knowledge_distillation(self) -> None:
        with tempfile.TemporaryDirectory(prefix="flag-aka-e2e-") as tmpdir:
            tmp = Path(tmpdir)
            campaigns_root = tmp / "campaigns"
            isolated_wiki = tmp / "gpu_wiki"
            isolated_skills = tmp / "skills"
            shutil.copytree(GPU_WIKI_DIR, isolated_wiki)
            shutil.copytree(SKILLS_DIR, isolated_skills)

            mgr = FlagGemsCampaignManager(
                campaigns_root=campaigns_root,
                skills_root=isolated_skills,
                wiki_root=isolated_wiki,
            )
            cdir = mgr.init_campaign(
                op_name="demo_silu",
                vendor="kunlunxin",
                op_category="pointwise",
                num_lineages=2,
                campaign_id="klx_demo_silu",
            )
            self.assertTrue((cdir / "lineages" / "t0000" / ".agents" / "skills" / "vendor-kunlunxin" / "SKILL.md").is_file())
            self.assertTrue((cdir / "lineages" / "t0001" / "TASK_BRIEF.md").is_file())

            t0 = cdir / "lineages" / "t0000"
            op_rel = Path("src/flag_gems/runtime/backend/_kunlunxin/ops/demo_silu.py")

            # Step A: Commit a broken implementation lacking torch_device_fn.device guard -> Supervisor rejects!
            (t0 / op_rel).write_text(
                "from __future__ import annotations\n"
                "import torch\nimport triton\nimport triton.language as tl\n"
                "from flag_gems.utils import libentry\n\n"
                "@libentry()\n@triton.jit\n"
                "def demo_silu_kernel(x_ptr, out_ptr, n, BLOCK_SIZE: tl.constexpr):\n"
                "    pid = tl.program_id(0)\n"
                "    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)\n"
                "    m = offs < n\n"
                "    x = tl.load(x_ptr + offs, mask=m, other=0.0).to(tl.float32)\n"
                "    tl.store(out_ptr + offs, (x * tl.sigmoid(x)).to(x.dtype), mask=m)\n\n"
                "def demo_silu(x: torch.Tensor) -> torch.Tensor:\n"
                "    out = torch.empty_like(x)\n"
                "    demo_silu_kernel[(triton.cdiv(x.numel(), 1024),)](x, out, x.numel(), BLOCK_SIZE=1024)\n"
                "    return out\n",
                encoding="utf-8",
            )
            subprocess.run(["git", "add", "."], cwd=str(t0), check=True)
            subprocess.run(["git", "commit", "--quiet", "-m", "attempt 1: bare kernel launch"], cwd=str(t0), check=True)

            sup = FlagGemsSupervisor(cdir, simulate_cpu=True)
            v_fail = sup.submit_commit("t0000")
            self.assertFalse(v_fail.accepted)
            self.assertFalse(v_fail.promoted)

            # Step B: Fix the trap with `with torch_device_fn.device(x.device):` and sub-tiling -> Supervisor promotes!
            (t0 / op_rel).write_text(
                "from __future__ import annotations\n"
                "import torch\nimport triton\nimport triton.language as tl\n"
                "from flag_gems.runtime import torch_device_fn\n"
                "from flag_gems.utils import libentry\n\n"
                "@libentry()\n@triton.jit\n"
                "def demo_silu_kernel(x_ptr, out_ptr, n, BLOCK_SIZE: tl.constexpr, BLOCK_SIZE_SUB: tl.constexpr):\n"
                "    pid = tl.program_id(0)\n"
                "    base = pid * BLOCK_SIZE\n"
                "    for sub in range(0, BLOCK_SIZE, BLOCK_SIZE_SUB):\n"
                "        offs = base + sub + tl.arange(0, BLOCK_SIZE_SUB)\n"
                "        m = offs < n\n"
                "        x = tl.load(x_ptr + offs, mask=m, other=0.0).to(tl.float32)\n"
                "        tl.store(out_ptr + offs, (x * tl.sigmoid(x)).to(x.dtype), mask=m)\n\n"
                "def demo_silu(x: torch.Tensor) -> torch.Tensor:\n"
                "    out = torch.empty_like(x)\n"
                "    n = x.numel()\n"
                "    with torch_device_fn.device(x.device):\n"
                "        demo_silu_kernel[(triton.cdiv(n, 4096),)](x, out, n, BLOCK_SIZE=4096, BLOCK_SIZE_SUB=1024)\n"
                "    return out\n",
                encoding="utf-8",
            )
            subprocess.run(["git", "add", "."], cwd=str(t0), check=True)
            subprocess.run(["git", "commit", "--quiet", "-m", "attempt 2: add device ctx guard and sub-tiling"], cwd=str(t0), check=True)

            v_pass = sup.submit_commit("t0000")
            self.assertTrue(v_pass.accepted, msg=v_pass.reason)
            self.assertTrue(v_pass.promoted)
            self.assertIsNotNone(v_pass.exported_patch_dir)
            patch_dir = Path(v_pass.exported_patch_dir)
            self.assertTrue((patch_dir / "vendor_backend.patch").is_file())
            self.assertTrue((patch_dir / "FLAGGEMS_INTEGRATION_REPORT.md").is_file())
            self.assertTrue((patch_dir / "flaggems_overlay" / op_rel).is_file())

            # Step C: Mine Error->Fix & V0->Speedup trajectories, validate via AKA Wiki Gate, and distill into Skill!
            miner = LineageTraceMiner(min_speedup_for_technique=1.05)
            candidates = miner.mine_campaign(cdir)
            self.assertEqual(len(candidates), 2)

            # Verify Wiki Gate blocks any candidate that failed hidden-shape generalization
            bad_rec, bad_meta = candidates[0][0], dict(candidates[0][1], hidden_generalization_passed=False)
            reject_rep = LocalWikiGate(wiki_root=isolated_wiki).admit([(bad_rec, bad_meta)])
            self.assertEqual(len(reject_rep.admitted_ids), 0)
            self.assertEqual(len(reject_rep.rejected), 1)

            # Admit real verified candidates and verify AKA `check_kernel_wiki.py --full` passes (`wiki_gate_rc == 0`)
            admit_rep = LocalWikiGate(wiki_root=isolated_wiki).admit(candidates)
            self.assertEqual(admit_rep.wiki_gate_rc, 0, msg=str(admit_rep.rejected))
            self.assertEqual(len(admit_rep.admitted_ids), 2)

            distill_res = SkillDistiller(wiki_root=isolated_wiki, skills_root=isolated_skills).distill_vendor("kunlunxin")
            self.assertEqual(distill_res["distilled_anti_strategies"], 1)
            self.assertEqual(distill_res["distilled_technique_cards"], 1)
            updated_skill = (isolated_skills / "vendor-kunlunxin" / "SKILL.md").read_text(encoding="utf-8")
            self.assertIn("Auto-Distilled Empirical Rules", updated_skill)
            self.assertIn("demo_silu", updated_skill)


if __name__ == "__main__":
    unittest.main()
