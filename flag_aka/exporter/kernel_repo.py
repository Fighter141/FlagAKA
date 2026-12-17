"""Exporter landing verified FlagAKA campaign implementations into the standalone `flag-aka-kernels` repo."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List, Optional

from flag_aka.vendors import resolve_vendor


class KernelRepoExporter:
    """Exports Supervisor-promoted FlagAKA operator implementations into `flag-aka-kernels/src/<vendor>/<op>/<arch>/`."""

    def __init__(self, kernel_repo_root: Path) -> None:
        self.repo_root = kernel_repo_root.resolve()

    def export_target_module(
        self,
        *,
        vendor: str,
        operator: str,
        arch: str,
        module_files: Dict[str, str],
        provenance: Optional[Dict[str, object]] = None,
    ) -> Path:
        spec = resolve_vendor(vendor)
        target_dir = self.repo_root / "src" / spec.canonical_id / operator / arch
        target_dir.mkdir(parents=True, exist_ok=True)

        # Ensure package hierarchy `__init__.py` exists along `src/<vendor>/<operator>/<arch>/`
        for parent in (
            self.repo_root / "src",
            self.repo_root / "src" / spec.canonical_id,
            self.repo_root / "src" / spec.canonical_id / operator,
        ):
            init_p = parent / "__init__.py"
            if not init_p.exists():
                init_p.write_text("", encoding="utf-8")

        for filename, content in module_files.items():
            # Enforce `flag_aka_` prefix note check
            (target_dir / filename).write_text(content, encoding="utf-8")

        if provenance is not None:
            (target_dir / "PROVENANCE.json").write_text(
                json.dumps(provenance, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
        return target_dir

    @staticmethod
    def ensure_flag_aka_kernel_prefix(source: str) -> str:
        """Ensure `@triton.jit` function identifiers carry the mandatory `flag_aka_` profiler prefix."""
        lines = source.splitlines()
        renames: Dict[str, str] = {}
        for idx, ln in enumerate(lines):
            if ln.strip().startswith("@triton.jit"):
                for look in range(idx + 1, min(idx + 5, len(lines))):
                    m = re.match(r"^\s*def\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", lines[look])
                    if m:
                        old_name = m.group(1)
                        if not old_name.startswith("flag_aka_"):
                            clean = old_name.lstrip("_")
                            renames[old_name] = f"flag_aka_{clean}"
                        break
        out = source
        for old_n, new_n in renames.items():
            out = re.sub(rf"\b{re.escape(old_n)}\b", new_n, out)
        return out
