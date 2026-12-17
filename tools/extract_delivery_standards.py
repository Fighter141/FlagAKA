#!/usr/bin/env python3
"""CLI entrypoint for Track 1 offline extraction: FlagGems & FlagOS-OP delivery standards."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from flag_aka.extractors.delivery import DeliveryStandardsExtractor


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="Print extraction manifest as JSON")
    args = parser.parse_args()

    extractor = DeliveryStandardsExtractor()
    manifest = extractor.run()
    if args.json:
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
    else:
        print(
            f"[OK] Extracted FlagGems delivery standard ({manifest['structural_review_rules_count']} rules, "
            f"stripped {manifest['stripped_cloud_references_count']} cloud MCP/token refs) -> {manifest['skill_path']}"
        )
        for vendor, info in manifest["backends_inventory"].items():
            print(
                f"  - {vendor:10s}: {info['custom_ops_count']:3d} custom ops, "
                f"{info['tune_config_stats'].get('tuned_operator_count', 0):3d} tuned entries, "
                f"samples={info['golden_samples_copied']}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
