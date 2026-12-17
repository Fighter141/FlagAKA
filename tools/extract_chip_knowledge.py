#!/usr/bin/env python3
"""CLI entrypoint for Track 2 offline extraction: Domestic chip knowledge & GPU-Wiki seeding."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from flag_aka.extractors.chip_knowledge import ChipKnowledgeExtractor


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="Print extraction manifest as JSON")
    args = parser.parse_args()

    extractor = ChipKnowledgeExtractor()
    manifest = extractor.run()
    if args.json:
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
    else:
        print(f"[OK] Built & verified domestic 4-card GPU-Wiki at {manifest['gpu_wiki_dir']}")
        print(f"  - Hardware Wiki records added: {len(manifest['hardware_wiki_records_added'])}")
        print(f"  - Kernel Wiki records added:   {len(manifest['kernel_wiki_records_added'])}")
        print(f"  - Vendor Skills generated:     {len(manifest['vendor_skills_generated'])}")
        for gate_name, res in manifest["wiki_validation_gates"].items():
            print(f"  - Gate [{gate_name}]: rc={res['returncode']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
