"""Hardware-isolated worker environment & physical slot scheduler for the 4 domestic chips.

Replaces AKA's hardcoded `CUDA_VISIBLE_DEVICES` assumption with vendor-aware environment
routing (`ASCEND_RT_VISIBLE_DEVICES`, `XPU_VISIBLE_DEVICES`, `MLU_VISIBLE_DEVICES`,
`CUDA_VISIBLE_DEVICES` + `PPU_SDK`) while preserving process-group isolation and
deterministic SIGTERM -> SIGKILL cleanup.
"""
from __future__ import annotations

import os
import signal
import subprocess
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, Iterator, List, Mapping, Optional, Sequence, Union

from flag_aka import THIRD_PARTY_DIR
from flag_aka.vendors import DomesticVendorSpec, resolve_vendor

ALL_VISIBILITY_ENV_VARS = (
    "CUDA_VISIBLE_DEVICES",
    "NVIDIA_VISIBLE_DEVICES",
    "HIP_VISIBLE_DEVICES",
    "ROCR_VISIBLE_DEVICES",
    "ASCEND_RT_VISIBLE_DEVICES",
    "XPU_VISIBLE_DEVICES",
    "MLU_VISIBLE_DEVICES",
    "MUSA_VISIBLE_DEVICES",
    "GEMS_VENDOR",
    "FLAGGEMS_VENDOR",
    "PPU_SDK",
)


def build_isolated_worker_env(
    vendor: Union[str, DomesticVendorSpec],
    slot_ids: Union[int, str, Sequence[Union[int, str]]] = 0,
    *,
    base_env: Optional[Mapping[str, str]] = None,
    candidate_overlay_root: Optional[Path] = None,
    flaggems_repo_root: Optional[Path] = None,
    extra_env: Optional[Mapping[str, str]] = None,
) -> Dict[str, str]:
    """Construct a sanitized, hardware-isolated subprocess environment for one vendor worker.

    1. Purges all cross-vendor `*_VISIBLE_DEVICES` & `GEMS_VENDOR` variables from parent env
       so ambient login-node variables never leak across backends.
    2. Sets the target vendor's exact device visibility variable(s) and `GEMS_VENDOR`.
    3. Prepends `candidate_overlay_root/src` and `FlagGems/src` to `PYTHONPATH` so the
       isolated worker imports the exact candidate FlagGems backend tree.
    """
    spec = resolve_vendor(vendor) if isinstance(vendor, str) else vendor
    env: Dict[str, str] = dict(base_env if base_env is not None else os.environ)

    for var in ALL_VISIBILITY_ENV_VARS:
        env.pop(var, None)

    if isinstance(slot_ids, (int, str)):
        slot_str = str(slot_ids).strip()
    else:
        slot_str = ",".join(str(s).strip() for s in slot_ids)

    for vis_var in spec.visible_device_envs:
        env[vis_var] = slot_str

    for k, v in spec.extra_runtime_envs.items():
        env[k] = v

    py_paths: List[str] = []
    if candidate_overlay_root is not None:
        cand_src = candidate_overlay_root / "src"
        py_paths.append(str(cand_src if cand_src.is_dir() else candidate_overlay_root))

    fg_root = flaggems_repo_root or (THIRD_PARTY_DIR / "FlagGems")
    fg_src = fg_root / "src"
    if fg_src.is_dir():
        py_paths.append(str(fg_src))

    existing_py = env.get("PYTHONPATH", "").strip()
    if existing_py:
        py_paths.append(existing_py)
    if py_paths:
        env["PYTHONPATH"] = os.pathsep.join(py_paths)

    if extra_env:
        env.update(extra_env)

    return env


class HardwareSlotScheduler:
    """Thread-safe physical card slot pool and process-group isolated command runner.

    Preserves AKA `LocalScheduler` isolation guarantees:
      - Coding agent sessions never touch accelerator devices directly.
      - Concurrent lineages acquire an exclusive physical device slot before launching
        evaluation or profiling subprocesses.
      - Each worker starts in its own OS session (`start_new_session=True`), and
        timeout/cancellation terminates the entire process group (`SIGTERM` -> `SIGKILL`).
    """

    def __init__(self, vendor: str, slots: Sequence[Union[int, str]] = (0,)) -> None:
        self.spec = resolve_vendor(vendor)
        self._slots: List[str] = [str(s) for s in slots] or ["0"]
        self._available: List[str] = list(self._slots)
        self._cond = threading.Condition()

    @contextmanager
    def acquire_slot(self, timeout_s: float = 300.0) -> Iterator[str]:
        deadline = time.monotonic() + timeout_s
        slot: Optional[str] = None
        with self._cond:
            while not self._available:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(
                        f"Timed out waiting {timeout_s}s for a free {self.spec.canonical_id} device slot"
                    )
                self._cond.wait(timeout=remaining)
            slot = self._available.pop(0)
        try:
            yield slot
        finally:
            with self._cond:
                if slot is not None:
                    self._available.append(slot)
                    self._cond.notify()

    def run_isolated(
        self,
        cmd: Sequence[str],
        *,
        cwd: Path,
        candidate_overlay_root: Optional[Path] = None,
        timeout_s: float = 600.0,
        extra_env: Optional[Mapping[str, str]] = None,
    ) -> subprocess.CompletedProcess[str]:
        """Acquire a physical card slot and execute `cmd` in an isolated process group."""
        with self.acquire_slot(timeout_s=timeout_s) as slot:
            env = build_isolated_worker_env(
                self.spec,
                slot,
                candidate_overlay_root=candidate_overlay_root,
                extra_env=extra_env,
            )
            proc = subprocess.Popen(
                list(cmd),
                cwd=str(cwd),
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                start_new_session=True,
            )
            try:
                stdout, stderr = proc.communicate(timeout=timeout_s)
                return subprocess.CompletedProcess(proc.args, proc.returncode, stdout, stderr)
            except subprocess.TimeoutExpired:
                self._terminate_process_group(proc.pid)
                stdout, stderr = proc.communicate()
                raise TimeoutError(
                    f"Isolated {self.spec.canonical_id} worker timed out after {timeout_s}s on slot {slot}: {stderr}"
                )

    @staticmethod
    def _terminate_process_group(pgid: int) -> None:
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(pgid, sig)
            except ProcessLookupError:
                return
            if sig == signal.SIGTERM:
                time.sleep(0.2)
