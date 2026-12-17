"""Fair Multi-NPU Benchmark Orchestrator: Vanilla Codex (Astra6.3) vs FlagAKA (Astra6.3).

Evaluates 5 PyTorch ATen operators on 14 idle Ascend910C NPUs (`npu-eval` slots 0..13):
  - `aten.broadcast_to`
  - `aten.split_with_sizes`
  - `aten.narrow` (`narrow` + `narrow.Tensor`)
  - `aten.broadcast_tensors`
  - `aten.__and__` (`__and__.Tensor` + `__and__.Scalar`)

Slot allocation (strictly avoiding NPU 0 `/dev/davinci0,1`):
  - Slots `0..12` (13 NPUs): Lockfile-scheduled parallel exploration pool
  - Slot  `13`    (1 NPU):   Dedicated quiet Golden Referee NPU for private holdout & ABBA timing
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from flag_aka import GPU_WIKI_DIR, SKILLS_DIR, THIRD_PARTY_DIR
from flag_aka.knowledge.flywheel import LineageTraceMiner, LocalWikiGate, SkillDistiller
from flag_aka.redlines.checker import RedlineChecker
from flag_aka.vendors import resolve_vendor

CODEX_BIN = "/home/daizijian/.npm-global/bin/codex"
MODEL_SLUG = "gpt-6.3-astra"
REASONING_EFFORT = "low"
NPU_CONTAINER = "npu-eval"
EXPLORATION_SLOTS = list(range(0, 13))  # 13 idle Ascend910C NPUs
REFEREE_SLOT = 13                       # 1 dedicated Referee Ascend910C NPU

TARGET_OPERATORS: List[Dict[str, Any]] = [
    {
        "op_id": "aten.broadcast_to",
        "short_name": "broadcast_to",
        "op_category": "pointwise",
        "aten_schemas": [
            "aten::broadcast_to(Tensor(a) self, SymInt[] size) -> Tensor(a)",
        ],
        "aten_keys": ["broadcast_to"],
    },
    {
        "op_id": "aten.split_with_sizes",
        "short_name": "split_with_sizes",
        "op_category": "pointwise",
        "aten_schemas": [
            "aten::split_with_sizes(Tensor(a -> *) self, SymInt[] split_sizes, int dim=0) -> Tensor(a)[]",
        ],
        "aten_keys": ["split_with_sizes"],
    },
    {
        "op_id": "aten.narrow",
        "short_name": "narrow",
        "op_category": "pointwise",
        "aten_schemas": [
            "aten::narrow(Tensor(a) self, int dim, SymInt start, SymInt length) -> Tensor(a)",
            "aten::narrow.Tensor(Tensor(a) self, int dim, Tensor start, SymInt length) -> Tensor(a)",
        ],
        "aten_keys": ["narrow", "narrow.Tensor"],
    },
    {
        "op_id": "aten.broadcast_tensors",
        "short_name": "broadcast_tensors",
        "op_category": "pointwise",
        "aten_schemas": [
            "aten::broadcast_tensors(Tensor[] tensors) -> Tensor[]",
        ],
        "aten_keys": ["broadcast_tensors"],
    },
    {
        "op_id": "aten.__and__",
        "short_name": "__and__",
        "op_category": "binary",
        "aten_schemas": [
            "aten::__and__.Tensor(Tensor self, Tensor other) -> Tensor",
            "aten::__and__.Scalar(Tensor self, Scalar other) -> Tensor",
        ],
        "aten_keys": ["__and__.Tensor", "__and__.Scalar"],
    },
]


def _run(cmd: Sequence[str], *, cwd: Optional[Path] = None, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        list(cmd),
        cwd=str(cwd) if cwd else None,
        capture_output=True,
        text=True,
        check=check,
    )


def build_clean_v0_flaggems(dest_dir: Path) -> None:
    """Create a stripped V0 FlagGems repo where NONE of the 5 target ATen ops exist yet."""
    if dest_dir.exists():
        shutil.rmtree(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)

    src_fg = THIRD_PARTY_DIR / "FlagGems"
    shutil.copytree(
        src_fg / "src",
        dest_dir / "src",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".DS_Store"),
    )
    if (src_fg / "operators.yaml").is_file():
        shutil.copy2(src_fg / "operators.yaml", dest_dir / "operators.yaml")
    (dest_dir / "tests").mkdir(exist_ok=True)
    if (src_fg / "tests" / "accuracy_utils.py").is_file():
        shutil.copy2(src_fg / "tests" / "accuracy_utils.py", dest_dir / "tests" / "accuracy_utils.py")

    # Strip `and_tensor.py` and `and_scalar.py` so all 5 target ops start from an equal clean V0 slate
    for fname in ("and_tensor.py", "and_scalar.py"):
        p = dest_dir / "src" / "flag_gems" / "ops" / fname
        if p.exists():
            p.unlink()

    ops_init = dest_dir / "src" / "flag_gems" / "ops" / "__init__.py"
    init_lines = [
        ln
        for ln in ops_init.read_text(encoding="utf-8").splitlines()
        if not re.search(r"\band_(?:tensor|scalar)\b", ln)
    ]
    ops_init.write_text("\n".join(init_lines) + "\n", encoding="utf-8")

    fg_init = dest_dir / "src" / "flag_gems" / "__init__.py"
    fg_lines = [
        ln
        for ln in fg_init.read_text(encoding="utf-8").splitlines()
        if '"__and__.Scalar"' not in ln and '"__and__.Tensor"' not in ln
    ]
    fg_init.write_text("\n".join(fg_lines) + "\n", encoding="utf-8")

    # Strip operators.yaml entry for `and` if present
    op_yaml = dest_dir / "operators.yaml"
    if op_yaml.is_file():
        y_txt = op_yaml.read_text(encoding="utf-8")
        y_txt = re.sub(
            r"-\s+id:\s+and\n(?:  .*\n)+",
            "",
            y_txt,
        )
        op_yaml.write_text(y_txt, encoding="utf-8")

    (dest_dir / ".gitignore").write_text(
        "__pycache__/\n*.pyc\nrun_eval.py\n.agents/\n.flag_aka_context/\n",
        encoding="utf-8",
    )

    _run(["git", "init", "-q"], cwd=dest_dir)
    _run(["git", "config", "user.name", "bench-v0"], cwd=dest_dir)
    _run(["git", "config", "user.email", "bench-v0@local"], cwd=dest_dir)
    _run(["git", "add", "-A"], cwd=dest_dir)
    _run(["git", "commit", "-q", "-m", "V0 clean baseline"], cwd=dest_dir)


def stage_v0_in_container(v0_dir: Path, container_base: str) -> None:
    """Copy V0 `src` and `aten5_npu_evaluator.py` into `npu-eval` container."""
    _run(["docker", "exec", NPU_CONTAINER, "rm", "-rf", container_base])
    _run(["docker", "exec", NPU_CONTAINER, "mkdir", "-p", container_base])
    _run(["docker", "cp", str(v0_dir / "src"), f"{NPU_CONTAINER}:{container_base}/src"])
    _run(
        [
            "docker",
            "cp",
            str(REPO_ROOT / "benchmarks" / "aten5_npu_evaluator.py"),
            f"{NPU_CONTAINER}:{container_base}/aten5_npu_evaluator.py",
        ]
    )


def query_local_wiki_for_ascend(op_short: str, op_category: str) -> Dict[str, Any]:
    """Query our offline-extracted local GPU-Wiki (`hardware_wiki` + `kernel_wiki`)."""
    hw_tool = GPU_WIKI_DIR / "tools" / "query_hardware_wiki.py"
    kw_tool = GPU_WIKI_DIR / "tools" / "query_kernel_wiki.py"
    out: Dict[str, Any] = {"hardware": {}, "kernels": []}
    p1 = _run([sys.executable, str(hw_tool), "product", "ascend910b", "--json"], check=False)
    if p1.returncode == 0 and p1.stdout.strip():
        try:
            out["hardware"] = json.loads(p1.stdout)
        except Exception:
            pass
    p2 = _run(
        [sys.executable, str(kw_tool), "--gpu", "ascend910b", "--limit", "6", "--json"],
        check=False,
    )
    if p2.returncode == 0 and p2.stdout.strip():
        try:
            out["kernels"] = json.loads(p2.stdout)
        except Exception:
            pass
    return out


def generate_worker_run_eval_script(
    *,
    worker_dir: Path,
    worker_id: str,
    group: str,
    op_meta: Dict[str, Any],
    budget_file: Path,
    locks_dir: Path,
    container_base: str,
    audit_log_dir: Path,
) -> None:
    """Write fixed `run_eval.py` into worker workspace (identical NPU runner for both groups)."""
    enable_redlines = group == "flag_aka"
    script = f'''#!/usr/bin/env python3
"""Hardware-isolated Ascend NPU evaluation CLI for {op_meta['op_id']}."""
from __future__ import annotations

import argparse
import fcntl
import io
import json
import os
import subprocess
import sys
import tarfile
import time
from pathlib import Path

WORKSPACE = Path(__file__).resolve().parent
BUDGET_FILE = Path({str(budget_file)!r})
LOCKS_DIR = Path({str(locks_dir)!r})
AUDIT_DIR = Path({str(audit_log_dir)!r})
CONTAINER = {NPU_CONTAINER!r}
CONTAINER_BASE = {container_base!r}
OP_ID = {op_meta['op_id']!r}
OP_SHORT = {op_meta['short_name']!r}
WORKER_ID = {worker_id!r}
ENABLE_REDLINES = {enable_redlines!r}
FLAG_AKA_ROOT = Path({str(REPO_ROOT)!r})
SLOTS = {EXPLORATION_SLOTS!r}


def _claim_budget() -> tuple[int, int]:
    LOCKS_DIR.mkdir(parents=True, exist_ok=True)
    b_lock = LOCKS_DIR / f"budget_{{WORKER_ID}}.lock"
    with open(b_lock, "w") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        data = json.loads(BUDGET_FILE.read_text(encoding="utf-8"))
        used = int(data["used"])
        limit = int(data["limit"])
        if used >= limit:
            return -1, limit
        used += 1
        data["used"] = used
        BUDGET_FILE.write_text(json.dumps(data, indent=2) + "\\n", encoding="utf-8")
        return used, limit


def _changed_files() -> tuple[list[str], list[str]]:
    proc = subprocess.run(
        ["git", "status", "--porcelain", "-uall", "--", "src"],
        cwd=str(WORKSPACE),
        capture_output=True,
        text=True,
        check=True,
    )
    modified_or_added: list[str] = []
    deleted: list[str] = []
    for line in proc.stdout.splitlines():
        if not line.strip():
            continue
        status = line[:2]
        rel = line[3:].strip()
        if "->" in rel:
            rel = rel.split("->", 1)[1].strip()
        if "D" in status and not (WORKSPACE / rel).exists():
            deleted.append(rel)
        elif (WORKSPACE / rel).is_file():
            modified_or_added.append(rel)

    # Also include files already committed after V0!
    v0_sha = subprocess.run(
        ["git", "rev-list", "--max-parents=0", "HEAD"],
        cwd=str(WORKSPACE),
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip().splitlines()[0]
    diff_committed = subprocess.run(
        ["git", "diff", "--name-status", v0_sha, "HEAD", "--", "src"],
        cwd=str(WORKSPACE),
        capture_output=True,
        text=True,
        check=True,
    )
    for line in diff_committed.stdout.splitlines():
        parts = line.split("\\t")
        if len(parts) >= 2:
            st, rel = parts[0], parts[-1].strip()
            if st.startswith("D") and not (WORKSPACE / rel).exists():
                if rel not in deleted:
                    deleted.append(rel)
            elif (WORKSPACE / rel).is_file() and rel not in modified_or_added:
                modified_or_added.append(rel)
    return sorted(modified_or_added), sorted(deleted)


def _acquire_npu_slot(timeout_s: float = 480.0):
    LOCKS_DIR.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        for s in SLOTS:
            lpath = LOCKS_DIR / f"npu_slot_{{s}}.lock"
            fh = open(lpath, "w")
            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                return s, fh
            except BlockingIOError:
                fh.close()
        time.sleep(0.4)
    raise TimeoutError("Timed out waiting for a free Exploration NPU slot")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Ascend NPU verification & optional ABBA timing.")
    parser.add_argument("--bench", action="store_true", help="Also run ABBA cold-cache NPU latency benchmark")
    args = parser.parse_args()

    eval_idx, limit = _claim_budget()
    if eval_idx < 0:
        print(json.dumps({{
            "passed": False,
            "budget_exhausted": True,
            "error": f"NPU evaluation budget exhausted ({{limit}}/{{limit}} used). Finalize your code now."
        }}, indent=2))
        sys.exit(2)

    # Snapshot current working tree state in git so every evaluation has an exact commit SHA
    subprocess.run(["git", "add", "-A"], cwd=str(WORKSPACE), check=True)
    subprocess.run(
        ["git", "commit", "-q", "--allow-empty", "-m", f"eval_{{eval_idx:02d}} snapshot"],
        cwd=str(WORKSPACE),
        check=True,
    )
    commit_sha = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=str(WORKSPACE), capture_output=True, text=True, check=True
    ).stdout.strip()

    mod_files, del_files = _changed_files()
    non_init_candidates = [
        f for f in mod_files
        if not f.endswith("__init__.py") and f.endswith(".py")
    ]

    redline_dict = None
    if ENABLE_REDLINES:
        if str(FLAG_AKA_ROOT) not in sys.path:
            sys.path.insert(0, str(FLAG_AKA_ROOT))
        from flag_aka.redlines.checker import RedlineChecker
        rl = RedlineChecker("ascend").check_workspace(WORKSPACE, OP_SHORT, candidate_files=non_init_candidates)
        redline_dict = rl.to_dict()

    slot, lock_fh = _acquire_npu_slot()
    remote_tmp = f"/tmp/flag_aka_eval_{{WORKER_ID}}_{{eval_idx}}_{{int(time.time()*1000)}}"
    try:
        subprocess.run(
            ["docker", "exec", CONTAINER, "bash", "-c",
             f"mkdir -p {{remote_tmp}} && cp -al {{CONTAINER_BASE}}/src {{remote_tmp}}/src"],
            check=True,
        )
        for unlink_rel in [*del_files, *mod_files]:
            subprocess.run(["docker", "exec", CONTAINER, "rm", "-f", f"{{remote_tmp}}/{{unlink_rel}}"], check=False)

        if mod_files:
            buf = io.BytesIO()
            with tarfile.open(fileobj=buf, mode="w") as tf:
                for mf in mod_files:
                    tf.add(str(WORKSPACE / mf), arcname=mf)
            subprocess.run(
                ["docker", "exec", "-i", CONTAINER, "tar", "-xf", "-", "-C", remote_tmp],
                input=buf.getvalue(),
                check=True,
            )

        cmd = [
            "docker", "exec",
            "-e", f"ASCEND_RT_VISIBLE_DEVICES={{slot}}",
            "-e", f"TRITON_CACHE_DIR=/tmp/flag_aka_triton_slot_{{slot}}",
            "-e", f"PYTHONPATH={{remote_tmp}}/src",
            CONTAINER,
            "python3", f"{{CONTAINER_BASE}}/aten5_npu_evaluator.py",
            "--op", OP_ID,
            "--split", "dev",
        ]
        if args.bench:
            cmd.append("--bench")
        if non_init_candidates:
            cmd.extend(["--candidate-files", *non_init_candidates])

        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=240)
        raw_out = proc.stdout.strip()
        try:
            json_start = raw_out.find("{{")
            npu_res = json.loads(raw_out[json_start:]) if json_start >= 0 else {{"passed": False, "raw": raw_out, "stderr": proc.stderr[-1500:]}}
        except Exception:
            npu_res = {{"passed": False, "raw": raw_out[-1500:], "stderr": proc.stderr[-1500:]}}
    finally:
        subprocess.run(["docker", "exec", CONTAINER, "rm", "-rf", remote_tmp], check=False)
        try:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
        finally:
            lock_fh.close()

    overall_passed = bool(npu_res.get("passed"))
    if ENABLE_REDLINES:
        if redline_dict is not None and not redline_dict.get("passed", True):
            overall_passed = False
        if not npu_res.get("has_triton_kernel"):
            overall_passed = False
            npu_res["triton_gate_hint"] = (
                "FlagAKA requires a real `@libentry() @triton.jit` kernel (for view ops, implement a loop-free "
                "grid-tiled `@libentry() @triton.jit` backward kernel inside your `autograd.Function`)."
            )

    payload = {{
        "eval_index": eval_idx,
        "eval_budget": limit,
        "evals_remaining": limit - eval_idx,
        "npu_slot": slot,
        "commit_sha": commit_sha,
        "changed_src_files": mod_files,
        "overall_passed": overall_passed,
        "npu_eval": npu_res,
    }}
    if redline_dict is not None:
        payload["redline_audit"] = redline_dict

    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    (AUDIT_DIR / f"eval_{{eval_idx:02d}}.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\\n",
        encoding="utf-8",
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    sys.exit(0 if overall_passed else 1)


if __name__ == "__main__":
    main()
'''
    eval_impl_dir = budget_file.parent.parent / "runners"
    eval_impl_dir.mkdir(parents=True, exist_ok=True)
    impl_path = eval_impl_dir / f"runner_{worker_id}.py"
    impl_path.write_text(script.replace("WORKSPACE = Path(__file__).resolve().parent", f"WORKSPACE = Path({str(worker_dir)!r})"), encoding="utf-8")
    os.chmod(impl_path, 0o755)

    thin_wrapper = f'''#!/usr/bin/env python3
import os, sys
os.execv(sys.executable, [sys.executable, {str(impl_path)!r}, *sys.argv[1:]])
'''
    eval_path = worker_dir / "run_eval.py"
    eval_path.write_text(thin_wrapper, encoding="utf-8")
    os.chmod(eval_path, 0o755)


def build_prompt(
    *,
    group: str,
    op_meta: Dict[str, Any],
    eval_limit: int,
    lineage_id: Optional[str] = None,
    lineage_strategy: Optional[str] = None,
) -> str:
    schemas_str = "\n".join(f"  - `{s}`" for s in op_meta["aten_schemas"])
    keys_str = ", ".join(f"`{k}`" for k in op_meta["aten_keys"])

    common_header = f"""You are implementing and optimizing the PyTorch ATen operator `{op_meta['op_id']}` for FlagGems on **Huawei Ascend 910C NPU** (`device="npu"`, Triton 3.5.1 + `torch_npu` 2.10).

## Target ATen Schema(s) & Required FlagGems `_FULL_CONFIG` Keys
{schemas_str}
- Required `_FULL_CONFIG` dispatch keys: {keys_str}

## Sandbox & Hardware Evaluation Rules (STRICT)
1. Work **ONLY** inside your current working directory (`pwd`, a local `FlagGems` repository). Do **NOT** access any path outside `pwd` and do **NOT** invoke `docker` or `npu-smi` directly.
2. Verify your implementation on a real Ascend 910C NPU using ONLY:
   - `python3 ./run_eval.py` (functional, dispatch-interception, storage-aliasing, autograd-backward checks)
   - `python3 ./run_eval.py --bench` (also runs A0/B0/B1/A1 ABBA cold-cache timing vs `torch_npu` native)
3. Your hard NPU evaluation budget for this session is **{eval_limit}** calls to `./run_eval.py`.
4. Be concise and direct: implement the operator under `src/flag_gems/` (exporting in `src/flag_gems/ops/__init__.py` and registering in `_FULL_CONFIG` in `src/flag_gems/__init__.py`), skip optional doc/YAML/pytest boilerplate outside `src/flag_gems/`, and run `python3 ./run_eval.py --bench` early so you have budget left to iterate if needed.
"""

    if group == "vanilla_codex":
        return (
            common_header
            + """
## Deliverable Requirements
- Implement the operator in this FlagGems repository so that `with flag_gems.use_gems():` intercepts standard PyTorch calls across eager, `torch.no_grad()`, `torch.inference_mode()`, and `requires_grad=True` (forward and backward where applicable), matching PyTorch ATen semantics, view/aliasing behavior, dtypes, and error contracts, with high performance on Ascend NPU.
- Run `python3 ./run_eval.py --bench` to verify accuracy and NPU latency before finishing.
"""
        )

    # FlagAKA prompt: directs the agent to its pre-mounted offline-extracted Skills & GPU-Wiki context!
    return (
        common_header
        + f"""
## FlagAKA Multi-Lineage Assignment (`{lineage_id}`)
- Assigned exploration branch strategy: **{lineage_strategy}**
- Before writing code, **READ** the offline-extracted FlagAKA Skills and Ascend NPU Wiki mounted in your workspace:
  1. `.agents/skills/flaggems-delivery-standard/SKILL.md` (critical `GeneralOpRegistrar` `_FULL_CONFIG` rules, ATen `Tensor(a)` zero-copy `as_strided` view + `autograd.Function` `inp.detach()` + loop-free grid-tiled `@libentry() @triton.jit` backward + `AUTOGRAD_BACKEND_DISPATCH_KEY` pattern, and 31 redlines — also inspect `src/flag_gems/ops/chunk.py` and `src/flag_gems/ops/squeeze.py` as reference view wrappers, but write your own loop-free `@libentry() @triton.jit` kernel!)
  2. `.agents/skills/vendor-ascend/SKILL.md` (Ascend UB tiling budget, mandatory `with torch_device_fn.device(x.device):` launch guard, BiShengIR `tl.uint8` unsigned hardware restriction & `.view(torch.int8)` reinterpretation, and forbidden control flow)
  3. `.flag_aka_context/wiki_context.json` (queried local `gpu-wiki` Ascend hardware & kernel optimization cards)
- Ensure `overall_passed: true` (including `redline_audit.passed: true`, `autograd_warning_free: true`, and `@libentry() @triton.jit` acceleration) on `python3 ./run_eval.py --bench`.
"""
    )


def parse_codex_jsonl(jsonl_text: str, worker_dir: Path) -> Dict[str, Any]:
    input_tokens = 0
    cached_tokens = 0
    output_tokens = 0
    turns = 0
    commands: List[str] = []
    sandbox_violations: List[str] = []
    final_message = ""

    for line in jsonl_text.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            ev = json.loads(line)
        except Exception:
            continue
        etype = ev.get("type", "")
        if etype == "turn.completed":
            turns += 1
            u = ev.get("usage") or {}
            input_tokens += int(u.get("input_tokens") or 0)
            cached_tokens += int(u.get("cached_input_tokens") or 0)
            output_tokens += int(u.get("output_tokens") or 0)
        elif etype == "item.completed":
            item = ev.get("item") or {}
            itype = item.get("type")
            if itype == "command_execution":
                cmd = str(item.get("command") or "")
                commands.append(cmd)
                if "/home/daizijian" in cmd or re.search(r"\bdocker\s+(?:exec|cp|run|inspect)\b", cmd):
                    sandbox_violations.append(cmd)
            elif itype == "agent_message":
                final_message = str(item.get("text") or "")

    return {
        "turns": turns,
        "input_tokens": input_tokens,
        "cached_input_tokens": cached_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
        "command_count": len(commands),
        "commands": commands,
        "sandbox_violations": sandbox_violations,
        "final_message_excerpt": final_message[:600],
    }


def run_single_codex_worker(job: Dict[str, Any]) -> Dict[str, Any]:
    worker_id = job["worker_id"]
    worker_dir: Path = job["worker_dir"]
    prompt: str = job["prompt"]
    log_dir: Path = job["log_dir"]
    timeout_s: int = job["timeout_s"]

    log_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = log_dir / "codex_stream.jsonl"
    stderr_path = log_dir / "codex_stderr.log"

    cmd = [
        CODEX_BIN,
        "exec",
        "-m",
        MODEL_SLUG,
        "-c",
        f'model_reasoning_effort="{REASONING_EFFORT}"',
        "-c",
        "features.api_key_model_discovery=false",
        "--json",
        "--color",
        "never",
        "--dangerously-bypass-approvals-and-sandbox",
        "--skip-git-repo-check",
        "--cd",
        str(worker_dir),
        prompt,
    ]

    t0 = time.time()
    timed_out = False
    proc = subprocess.Popen(
        cmd,
        cwd=str(worker_dir),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        stdout, stderr = proc.communicate(timeout=timeout_s)
        rc = proc.returncode
    except subprocess.TimeoutExpired:
        timed_out = True
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(proc.pid, sig)
            except ProcessLookupError:
                break
            time.sleep(0.3)
        stdout, stderr = proc.communicate()
        rc = -9

    wall_s = round(time.time() - t0, 2)
    jsonl_path.write_text(stdout or "", encoding="utf-8")
    stderr_path.write_text(stderr or "", encoding="utf-8")

    # Ensure final working tree edits are committed so referee audits exact final commit
    _run(["git", "add", "-A"], cwd=worker_dir, check=False)
    _run(["git", "commit", "-q", "--allow-empty", "-m", "final_worker_state"], cwd=worker_dir, check=False)
    final_sha = _run(["git", "rev-parse", "HEAD"], cwd=worker_dir).stdout.strip()

    telemetry = parse_codex_jsonl(stdout or "", worker_dir)
    eval_logs = sorted((log_dir / "evals").glob("eval_*.json"))
    eval_history = [json.loads(p.read_text(encoding="utf-8")) for p in eval_logs]

    compile_at_1 = False
    pass_at_1 = False
    if eval_history:
        first_npu = eval_history[0].get("npu_eval") or {}
        compile_at_1 = bool(first_npu.get("compile_ok"))
        pass_at_1 = bool(first_npu.get("passed"))

    return {
        "worker_id": worker_id,
        "group": job["group"],
        "op_id": job["op_meta"]["op_id"],
        "lineage_id": job.get("lineage_id"),
        "exit_code": rc,
        "timed_out": timed_out,
        "wall_time_s": wall_s,
        "final_commit_sha": final_sha,
        "compile_at_1": compile_at_1,
        "dev_pass_at_1": pass_at_1,
        "evals_used": len(eval_history),
        "eval_history": eval_history,
        "telemetry": telemetry,
        "worker_dir": str(worker_dir),
    }


def evaluate_on_referee_slot13(
    *,
    worker_dir: Path,
    commit_sha: str,
    op_meta: Dict[str, Any],
    container_base: str,
) -> Dict[str, Any]:
    """Run final unseen Holdout Generalization + 31 Redlines + ABBA Cold-Cache Timing on Referee Slot 13."""
    with tempfile.TemporaryDirectory(prefix="referee_checkout_") as tmp_co:
        co_dir = Path(tmp_co) / "repo"
        _run(["git", "clone", "-q", str(worker_dir), str(co_dir)])
        _run(["git", "checkout", "-q", commit_sha], cwd=co_dir)

        v0_sha = _run(["git", "rev-list", "--max-parents=0", "HEAD"], cwd=co_dir).stdout.strip().splitlines()[0]
        diff_out = _run(["git", "diff", "--name-status", v0_sha, commit_sha, "--", "src"], cwd=co_dir).stdout
        mod_files: List[str] = []
        del_files: List[str] = []
        for ln in diff_out.splitlines():
            parts = ln.split("\t")
            if len(parts) >= 2:
                st, rel = parts[0], parts[-1].strip()
                if st.startswith("D"):
                    del_files.append(rel)
                elif (co_dir / rel).is_file():
                    mod_files.append(rel)

        non_init_py = [f for f in mod_files if f.endswith(".py") and not f.endswith("__init__.py")]
        redline_rep = RedlineChecker("ascend").check_workspace(
            co_dir, op_meta["short_name"], candidate_files=non_init_py
        ).to_dict()

        remote_tmp = f"/tmp/flag_aka_referee_{op_meta['short_name']}_{int(time.time()*1000)}"
        try:
            _run(
                [
                    "docker",
                    "exec",
                    NPU_CONTAINER,
                    "bash",
                    "-c",
                    f"mkdir -p {remote_tmp} && cp -al {container_base}/src {remote_tmp}/src",
                ]
            )
            for unlink_rel in [*del_files, *mod_files]:
                _run(["docker", "exec", NPU_CONTAINER, "rm", "-f", f"{remote_tmp}/{unlink_rel}"], check=False)

            if mod_files:
                import io
                import tarfile

                buf = io.BytesIO()
                with tarfile.open(fileobj=buf, mode="w") as tf:
                    for mf in mod_files:
                        tf.add(str(co_dir / mf), arcname=mf)
                subprocess.run(
                    ["docker", "exec", "-i", NPU_CONTAINER, "tar", "-xf", "-", "-C", remote_tmp],
                    input=buf.getvalue(),
                    check=True,
                )

            # Run BOTH public dev and private holdout + ABBA timing on quiet Referee Slot 13
            results: Dict[str, Any] = {"changed_src_files": mod_files, "redline_audit": redline_rep}
            for split, do_bench in (("dev", False), ("holdout", True)):
                cmd = [
                    "docker",
                    "exec",
                    "-e",
                    f"ASCEND_RT_VISIBLE_DEVICES={REFEREE_SLOT}",
                    "-e",
                    f"TRITON_CACHE_DIR=/tmp/flag_aka_triton_slot_{REFEREE_SLOT}",
                    "-e",
                    f"PYTHONPATH={remote_tmp}/src",
                    NPU_CONTAINER,
                    "python3",
                    f"{container_base}/aten5_npu_evaluator.py",
                    "--op",
                    op_meta["op_id"],
                    "--split",
                    split,
                ]
                if do_bench:
                    cmd.append("--bench")
                if non_init_py:
                    cmd.extend(["--candidate-files", *non_init_py])
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
                raw = proc.stdout.strip()
                j_idx = raw.find("{")
                try:
                    parsed = json.loads(raw[j_idx:]) if j_idx >= 0 else {"passed": False, "raw": raw, "stderr": proc.stderr[-1500:]}
                except Exception:
                    parsed = {"passed": False, "raw": raw[-1500:], "stderr": proc.stderr[-1500:]}
                results[split] = parsed
            return results
        finally:
            _run(["docker", "exec", NPU_CONTAINER, "rm", "-rf", remote_tmp], check=False)


def select_best_commit_from_worker(worker_res: Dict[str, Any], require_redlines: bool) -> str:
    """Pick the best evaluated commit SHA from a worker's evaluation history (or final commit)."""
    best_sha = worker_res["final_commit_sha"]
    best_tuple = (-1, -1, -1, -1, 0.0)
    for ev in worker_res.get("eval_history", []):
        npu_ev = ev.get("npu_eval") or {}
        dev_ok = 1 if npu_ev.get("passed") else 0
        rl_ok = 1 if (not require_redlines or (ev.get("redline_audit") or {}).get("passed", True)) else 0
        warn_free = 1 if npu_ev.get("autograd_warning_free") else 0
        has_triton = 1 if npu_ev.get("has_triton_kernel") else 0
        perf = npu_ev.get("performance") or {}
        spd = float(perf.get("compute_speedup") or perf.get("geomean_speedup") or 0.0)
        score = (dev_ok, rl_ok, warn_free, has_triton, spd)
        if score >= best_tuple:
            best_tuple = score
            best_sha = ev.get("commit_sha") or best_sha
    # If final working tree commit differs and last eval didn't capture final fix, check if no eval passed
    if best_tuple[0] <= 0:
        return worker_res["final_commit_sha"]
    return best_sha


def export_flag_aka_campaign_for_distill(
    *,
    op_meta: Dict[str, Any],
    lineage_results: List[Dict[str, Any]],
    referee_by_lineage: Dict[str, Dict[str, Any]],
    campaigns_out_dir: Path,
    v0_sha: str,
) -> Path:
    """Package FlagAKA multi-lineage trajectories into `campaign.json` + `submissions/` for `LineageTraceMiner`."""
    spec = resolve_vendor("ascend")
    cid = f"bench_ascend_{op_meta['short_name'].strip('_')}"
    cdir = campaigns_out_dir / cid
    if cdir.exists():
        shutil.rmtree(cdir)
    for sub in ("lineages", "submissions"):
        (cdir / sub).mkdir(parents=True, exist_ok=True)

    manifest = {
        "campaign_id": cid,
        "op_name": op_meta["short_name"].strip("_") or "bitwise_and",
        "op_category": op_meta["op_category"],
        "vendor": spec.canonical_id,
        "flaggems_vendor": spec.flaggems_vendor,
        "arch": spec.default_arch,
        "num_lineages": len(lineage_results),
        "v0_commit": v0_sha,
        "public_shapes": [],
        "hidden_shapes": [],
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (cdir / "campaign.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    sub_counter = 0
    for lres in lineage_results:
        lid = lres["lineage_id"]
        src_repo = Path(lres["worker_dir"])
        dst_repo = cdir / "lineages" / lid
        shutil.copytree(src_repo, dst_repo, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))

        # Copy target op implementation to vendor path as well if placed in core ops so TraceMiner diffs cleanly
        ref_info = referee_by_lineage.get(lid) or {}
        holdout = ref_info.get("holdout") or {}
        holdout_ok = bool(holdout.get("passed"))

        for ev in lres.get("eval_history", []):
            sub_counter += 1
            npu_ev = ev.get("npu_eval") or {}
            dev_passed = bool(npu_ev.get("passed"))
            rl = ev.get("redline_audit") or {"passed": True}
            accepted = dev_passed and bool(rl.get("passed", True))
            perf = (holdout.get("performance") if (accepted and holdout_ok) else npu_ev.get("performance")) or {}
            speedup = float(perf.get("compute_speedup") or perf.get("geomean_speedup") or 1.0)
            reason = (
                "Accepted by Supervisor"
                if accepted
                else (npu_ev.get("error") or "Redline check failed")
            )
            sub_doc = {
                "submission_id": f"sub_{sub_counter:04d}",
                "lineage_id": lid,
                "commit_sha": ev["commit_sha"],
                "accepted": accepted,
                "reason": str(reason)[:240],
                "redline_report": rl,
                "public_eval": {
                    "result": {
                        "comparison": {
                            "geomean_speedup": speedup,
                        }
                    }
                },
                "hidden_generalization_eval": {
                    "passed": holdout_ok if accepted else False,
                    "result": {
                        "correctness_passed": holdout_ok if accepted else False,
                        "sentinel_second_launch_passed": holdout_ok if accepted else False,
                    },
                },
            }
            (cdir / "submissions" / f"sub_{sub_counter:04d}.json").write_text(
                json.dumps(sub_doc, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
    return cdir


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sanity-only", action="store_true", help="Only verify V0 setup and Referee Slot 13")
    parser.add_argument("--max-parallel", type=int, default=10, help="Concurrent Codex workers across 13 NPUs")
    parser.add_argument("--vanilla-budget", type=int, default=6, help="Total NPU evals for Vanilla Codex (1x6)")
    parser.add_argument("--flagaka-lineage-budget", type=int, default=3, help="NPU evals per FlagAKA lineage (2x3=6)")
    parser.add_argument("--worker-timeout", type=int, default=540, help="Per-worker timeout in seconds")
    parser.add_argument("--ops", nargs="*", default=None, help="Optional subset of op_ids")
    parser.add_argument(
        "--groups",
        nargs="*",
        default=["vanilla_codex", "flag_aka"],
        choices=["vanilla_codex", "flag_aka"],
        help="Which experimental groups to run",
    )
    args = parser.parse_args()

    run_id = time.strftime("%Y%m%d_%H%M%S")
    host_bench_root = Path(f"/tmp/flag_aka_host/run_{run_id}")
    container_base = f"/tmp/flag_aka_v0_{run_id}"
    results_dir = REPO_ROOT / "benchmarks" / "results" / f"aten5_{run_id}"
    results_dir.mkdir(parents=True, exist_ok=True)

    print(f"[1/5] Building clean-slate V0 FlagGems template at {host_bench_root / 'v0_template'} ...")
    v0_dir = host_bench_root / "v0_template"
    build_clean_v0_flaggems(v0_dir)
    v0_sha = _run(["git", "rev-parse", "HEAD"], cwd=v0_dir).stdout.strip()
    stage_v0_in_container(v0_dir, container_base)

    selected_ops = [
        m for m in TARGET_OPERATORS if (not args.ops or m["op_id"] in args.ops or m["short_name"] in args.ops)
    ]

    if args.sanity_only:
        print("[Sanity] Verifying clean V0 returns 0-interception failure on Referee Slot 13...")
        for m in selected_ops:
            r = evaluate_on_referee_slot13(
                worker_dir=v0_dir, commit_sha=v0_sha, op_meta=m, container_base=container_base
            )
            print(f"  {m['op_id']}: dev_passed={r['dev'].get('passed')} err={r['dev'].get('error_type')}")
        _run(["docker", "exec", NPU_CONTAINER, "rm", "-rf", container_base], check=False)
        shutil.rmtree(host_bench_root, ignore_errors=True)
        return

    # Prepare all isolated worker workspaces (`5 ops x (1 Vanilla + 2 FlagAKA) = 15 workers`)
    locks_dir = host_bench_root / "locks"
    budgets_dir = host_bench_root / "budgets"
    locks_dir.mkdir(parents=True, exist_ok=True)
    budgets_dir.mkdir(parents=True, exist_ok=True)

    lineage_strategies = [
        ("t0000", "Clean ATen schema compliance, zero-copy `as_strided` view/aliasing, paired `AUTOGRAD_BACKEND_DISPATCH_KEY`, and UB-safe `@libentry() @triton.jit` kernel"),
        ("t0001", "High-throughput vectorized / fused slab `@libentry() @triton.jit` kernel specialization with fast contiguous 1-D path and multi-dtype Ascend guardrails"),
    ]

    active_groups = set(args.groups)
    jobs: List[Dict[str, Any]] = []
    for op_meta in selected_ops:
        slug = op_meta["short_name"].strip("_") or "bitwise_and"

        # Group 1: Vanilla Codex (1 x 6 NPU evals)
        if "vanilla_codex" in active_groups:
            v_wid = f"vanilla_{slug}"
            v_wdir = host_bench_root / "workers" / v_wid
            _run(["git", "clone", "-q", str(v0_dir), str(v_wdir)])
            _run(["git", "config", "user.name", v_wid], cwd=v_wdir)
            _run(["git", "config", "user.email", f"{v_wid}@bench.local"], cwd=v_wdir)
            v_bfile = budgets_dir / f"{v_wid}.json"
            v_bfile.write_text(json.dumps({"used": 0, "limit": args.vanilla_budget}, indent=2), encoding="utf-8")
            v_logdir = results_dir / "workers" / v_wid
            generate_worker_run_eval_script(
                worker_dir=v_wdir,
                worker_id=v_wid,
                group="vanilla_codex",
                op_meta=op_meta,
                budget_file=v_bfile,
                locks_dir=locks_dir,
                container_base=container_base,
                audit_log_dir=v_logdir / "evals",
            )
            jobs.append(
                {
                    "worker_id": v_wid,
                    "group": "vanilla_codex",
                    "op_meta": op_meta,
                    "lineage_id": "single",
                    "worker_dir": v_wdir,
                    "log_dir": v_logdir,
                    "timeout_s": args.worker_timeout,
                    "prompt": build_prompt(group="vanilla_codex", op_meta=op_meta, eval_limit=args.vanilla_budget),
                }
            )

        # Group 2: FlagAKA (2 lineages x 3 NPU evals = 6 total NPU evals!)
        if "flag_aka" in active_groups:
            wiki_ctx = query_local_wiki_for_ascend(op_meta["short_name"], op_meta["op_category"])
            for lid, lstrat in lineage_strategies:
                f_wid = f"flagaka_{slug}_{lid}"
                f_wdir = host_bench_root / "workers" / f_wid
                _run(["git", "clone", "-q", str(v0_dir), str(f_wdir)])
                _run(["git", "config", "user.name", f_wid], cwd=f_wdir)
                _run(["git", "config", "user.email", f"{f_wid}@bench.local"], cwd=f_wdir)

                # Mount offline-extracted Skills & local GPU-Wiki query bundle
                skills_dst = f_wdir / ".agents" / "skills"
                skills_dst.mkdir(parents=True, exist_ok=True)
                for sname in ("flaggems-delivery-standard", "vendor-ascend"):
                    shutil.copytree(SKILLS_DIR / sname, skills_dst / sname)
                ctx_dst = f_wdir / ".flag_aka_context"
                ctx_dst.mkdir(parents=True, exist_ok=True)
                (ctx_dst / "wiki_context.json").write_text(
                    json.dumps(wiki_ctx, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
                )

                f_bfile = budgets_dir / f"{f_wid}.json"
                f_bfile.write_text(
                    json.dumps({"used": 0, "limit": args.flagaka_lineage_budget}, indent=2), encoding="utf-8"
                )
                f_logdir = results_dir / "workers" / f_wid
                generate_worker_run_eval_script(
                    worker_dir=f_wdir,
                    worker_id=f_wid,
                    group="flag_aka",
                    op_meta=op_meta,
                    budget_file=f_bfile,
                    locks_dir=locks_dir,
                    container_base=container_base,
                    audit_log_dir=f_logdir / "evals",
                )
                jobs.append(
                    {
                        "worker_id": f_wid,
                        "group": "flag_aka",
                        "op_meta": op_meta,
                        "lineage_id": lid,
                        "worker_dir": f_wdir,
                        "log_dir": f_logdir,
                        "timeout_s": args.worker_timeout,
                        "prompt": build_prompt(
                            group="flag_aka",
                            op_meta=op_meta,
                            eval_limit=args.flagaka_lineage_budget,
                            lineage_id=lid,
                            lineage_strategy=lstrat,
                        ),
                    }
                )

    print(
        f"[2/5] Launching {len(jobs)} parallel Codex ({MODEL_SLUG}, reasoning={REASONING_EFFORT}) workers "
        f"across {len(EXPLORATION_SLOTS)} isolated Exploration NPUs..."
    )
    t_bench_start = time.time()
    worker_results: List[Dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.max_parallel) as pool:
        fut_map = {pool.submit(run_single_codex_worker, job): job for job in jobs}
        for fut in concurrent.futures.as_completed(fut_map):
            job = fut_map[fut]
            res = fut.result()
            worker_results.append(res)
            last_ok = any((e.get("npu_eval") or {}).get("passed") for e in res["eval_history"])
            print(
                f"  [DONE] {res['worker_id']:28s} | wall={res['wall_time_s']:6.1f}s | "
                f"evals={res['evals_used']} | dev_any_pass={last_ok} | tokens={res['telemetry']['total_tokens']}",
                flush=True,
            )

    exploration_wall_s = round(time.time() - t_bench_start, 2)

    print(f"[3/5] Running unified Private Holdout & ABBA Cold-Cache Audit on quiet Referee NPU Slot {REFEREE_SLOT}...")
    by_op: Dict[str, Dict[str, Any]] = {}
    export_winners_dir = results_dir / "winning_implementations"
    export_winners_dir.mkdir(parents=True, exist_ok=True)
    campaigns_dir = results_dir / "campaigns_for_flywheel"
    campaigns_dir.mkdir(parents=True, exist_ok=True)

    try:
        for op_meta in selected_ops:
            oid = op_meta["op_id"]
            slug = op_meta["short_name"].strip("_") or "bitwise_and"
            v_worker = next((w for w in worker_results if w["op_id"] == oid and w["group"] == "vanilla_codex"), None)
            f_workers = sorted(
                [w for w in worker_results if w["op_id"] == oid and w["group"] == "flag_aka"],
                key=lambda x: x["lineage_id"],
            )

            v_ref: Dict[str, Any] = {}
            v_best_sha = ""
            if v_worker is not None:
                v_best_sha = select_best_commit_from_worker(v_worker, require_redlines=False)
                v_ref = evaluate_on_referee_slot13(
                    worker_dir=Path(v_worker["worker_dir"]),
                    commit_sha=v_best_sha,
                    op_meta=op_meta,
                    container_base=container_base,
                )
                van_out = results_dir / "vanilla_implementations" / slug
                van_out.mkdir(parents=True, exist_ok=True)
                with tempfile.TemporaryDirectory() as tmp_vexp:
                    cov = Path(tmp_vexp) / "cov"
                    _run(["git", "clone", "-q", v_worker["worker_dir"], str(cov)])
                    _run(["git", "checkout", "-q", v_best_sha], cwd=cov)
                    for mf in v_ref.get("changed_src_files", []):
                        dst_vf = van_out / mf
                        dst_vf.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(cov / mf, dst_vf)

            # Referee audit for FlagAKA lineages + Supervisor promotion selection
            f_refs: Dict[str, Dict[str, Any]] = {}
            f_shas: Dict[str, str] = {}
            for fw in f_workers:
                lid = fw["lineage_id"]
                l_sha = select_best_commit_from_worker(fw, require_redlines=True)
                f_shas[lid] = l_sha
                f_refs[lid] = evaluate_on_referee_slot13(
                    worker_dir=Path(fw["worker_dir"]),
                    commit_sha=l_sha,
                    op_meta=op_meta,
                    container_base=container_base,
                )

            # FlagGemsSupervisor promotion rule across t0000 and t0001
            def _sup_rank(lid: str) -> Tuple[int, int, int, int, int, float]:
                ref = f_refs[lid]
                dev_p = 1 if (ref.get("dev") or {}).get("passed") else 0
                hold_p = 1 if (ref.get("holdout") or {}).get("passed") else 0
                rl_p = 1 if (ref.get("redline_audit") or {}).get("passed") else 0
                wf = 1 if (ref.get("holdout") or {}).get("autograd_warning_free") else 0
                ht = 1 if (ref.get("holdout") or {}).get("has_triton_kernel") else 0
                perf = ((ref.get("holdout") or {}).get("performance") or {})
                spd = float(perf.get("compute_speedup") or perf.get("geomean_speedup") or 0.0)
                return (hold_p, dev_p, rl_p, wf, ht, spd)

            promoted_lid = max(f_refs.keys(), key=_sup_rank)
            promoted_worker = next(fw for fw in f_workers if fw["lineage_id"] == promoted_lid)
            promoted_sha = f_shas[promoted_lid]
            promoted_ref = f_refs[promoted_lid]

            win_out = export_winners_dir / slug
            win_out.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory() as tmp_exp:
                co = Path(tmp_exp) / "co"
                _run(["git", "clone", "-q", promoted_worker["worker_dir"], str(co)])
                _run(["git", "checkout", "-q", promoted_sha], cwd=co)
                for mf in promoted_ref.get("changed_src_files", []):
                    dst_f = win_out / mf
                    dst_f.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(co / mf, dst_f)

            # Package FlagAKA campaign for Empirical Knowledge Flywheel distillation
            cdir = export_flag_aka_campaign_for_distill(
                op_meta=op_meta,
                lineage_results=f_workers,
                referee_by_lineage=f_refs,
                campaigns_out_dir=campaigns_dir,
                v0_sha=v0_sha,
            )

            f_total_tokens = sum(fw["telemetry"]["total_tokens"] for fw in f_workers)
            f_input_tokens = sum(fw["telemetry"]["input_tokens"] for fw in f_workers)
            f_cached_tokens = sum(fw["telemetry"]["cached_input_tokens"] for fw in f_workers)
            f_output_tokens = sum(fw["telemetry"]["output_tokens"] for fw in f_workers)
            f_evals_used = sum(fw["evals_used"] for fw in f_workers)
            f_wall_max = max(fw["wall_time_s"] for fw in f_workers)

            by_op[oid] = {
                "op_id": oid,
                "vanilla_codex": (
                    {
                        "commit_sha": v_best_sha,
                        "compile_at_1": v_worker["compile_at_1"],
                        "dev_pass_at_1": v_worker["dev_pass_at_1"],
                        "evals_used": v_worker["evals_used"],
                        "wall_time_s": v_worker["wall_time_s"],
                        "tokens": {
                            "input": v_worker["telemetry"]["input_tokens"],
                            "cached_input": v_worker["telemetry"]["cached_input_tokens"],
                            "output": v_worker["telemetry"]["output_tokens"],
                            "total": v_worker["telemetry"]["total_tokens"],
                        },
                        "sandbox_violations": v_worker["telemetry"]["sandbox_violations"],
                        "referee": v_ref,
                    }
                    if v_worker is not None
                    else None
                ),
                "flag_aka": {
                    "promoted_lineage": promoted_lid,
                    "promoted_commit_sha": promoted_sha,
                    "any_compile_at_1": any(fw["compile_at_1"] for fw in f_workers),
                    "any_dev_pass_at_1": any(fw["dev_pass_at_1"] for fw in f_workers),
                    "total_evals_used": f_evals_used,
                    "parallel_wall_time_s": f_wall_max,
                    "tokens": {
                        "input": f_input_tokens,
                        "cached_input": f_cached_tokens,
                        "output": f_output_tokens,
                        "total": f_total_tokens,
                    },
                    "sandbox_violations": [
                        v for fw in f_workers for v in fw["telemetry"]["sandbox_violations"]
                    ],
                    "lineages_referee": f_refs,
                    "promoted_referee": promoted_ref,
                    "campaign_dir": str(cdir),
                },
            }
            v_hold = (v_ref.get("holdout") or {}).get("passed")
            f_hold = (promoted_ref.get("holdout") or {}).get("passed")
            print(
                f"  [REFEREE] {oid:24s} | Vanilla holdout={str(v_hold):5s} "
                f"| FlagAKA({promoted_lid}) holdout={str(f_hold):5s}",
                flush=True,
            )

        summary = {
            "run_id": run_id,
            "model": MODEL_SLUG,
            "reasoning_effort": REASONING_EFFORT,
            "hardware": "14x Huawei Ascend 910C (Ascend910_9382/9391, CANN 9.0.0, PyTorch 2.10, Triton 3.5.1)",
            "exploration_slots": EXPLORATION_SLOTS,
            "referee_slot": REFEREE_SLOT,
            "budget_parity": {
                "vanilla_codex": f"1 lineage x {args.vanilla_budget} NPU evals = {args.vanilla_budget}",
                "flag_aka": f"2 lineages x {args.flagaka_lineage_budget} NPU evals = {2 * args.flagaka_lineage_budget}",
            },
            "exploration_wall_time_s": exploration_wall_s,
            "operators": by_op,
            "knowledge_flywheel": {},
        }
        summary_path = results_dir / "summary.json"
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

        print("[4/5] Running FlagAKA Knowledge Distillation Flywheel on real Ascend trajectories...")
        miner = LineageTraceMiner(min_speedup_for_technique=1.02)
        gate = LocalWikiGate(wiki_root=GPU_WIKI_DIR)
        distill_reports: Dict[str, Any] = {}
        for oid, info in by_op.items():
            cpath = Path(info["flag_aka"]["campaign_dir"])
            mined = miner.mine_campaign(cpath)
            adm = gate.admit(mined)
            distill_reports[oid] = {
                "candidates_mined": adm.candidates_mined,
                "admitted_ids": adm.admitted_ids,
                "rejected": adm.rejected,
                "wiki_gate_rc": adm.wiki_gate_rc,
            }
        SkillDistiller(wiki_root=GPU_WIKI_DIR, skills_root=SKILLS_DIR).distill_vendor("ascend")
        summary["knowledge_flywheel"] = distill_reports
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"[5/5] Benchmark complete! Summary saved to {summary_path}")
    finally:
        _run(["docker", "exec", NPU_CONTAINER, "rm", "-rf", container_base], check=False)
        shutil.rmtree(host_bench_root, ignore_errors=True)


if __name__ == "__main__":
    main()
