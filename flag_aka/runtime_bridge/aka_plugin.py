"""AKA Core composition plugin (`aka.core.boot`) providing FlagGems cross-chip execution.

Mounts cleanly into `alibaba-atrex-kernel-agent` v0.4.1's synchronous plugin dependency
injection engine without modifying `third_party/alibaba-atrex-kernel-agent/src/aka/`.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict

from flag_aka import GPU_WIKI_DIR, THIRD_PARTY_DIR
from flag_aka.runtime_bridge.flaggems_executor import FlagGemsExecutor
from flag_aka.vendors import FOUR_DOMESTIC_VENDORS

AKA_SRC = THIRD_PARTY_DIR / "alibaba-atrex-kernel-agent" / "src"
if AKA_SRC.is_dir() and str(AKA_SRC) not in sys.path:
    sys.path.insert(0, str(AKA_SRC))

from aka.core.keys import ServiceKey  # type: ignore  # noqa: E402

FLAGGEMS_EXECUTOR = ServiceKey(
    "flaggems_executor",
    "FlagGemsExecutor",
    module="flag_aka.runtime_bridge.flaggems_executor",
)
FLAGGEMS_WIKI_STORE = ServiceKey(
    "flaggems_wiki_store",
    "Path",
    module="pathlib",
)

FLAG_AKA_PROFILES_DIR = Path(__file__).with_name("profiles")

name = "aka-plugin"
provide = ("flaggems_executor", "flaggems_wiki_store")

Config: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "vendor": {
            "type": "string",
            "enum": sorted(FOUR_DOMESTIC_VENDORS.keys()),
        },
        "slots": {
            "type": "array",
            "items": {"type": "integer", "minimum": 0},
        },
        "timeout_s": {"type": "number", "minimum": 1},
        "wiki_root": {"type": "string"},
    },
    "additionalProperties": False,
}

Defaults: Dict[str, Any] = {
    "vendor": "ascend",
    "slots": [0],
    "timeout_s": 600.0,
    "wiki_root": str(GPU_WIKI_DIR),
}


def apply(ctx: Any, config: Dict[str, Any]) -> None:
    executor = FlagGemsExecutor(
        vendor=config["vendor"],
        slots=tuple(config.get("slots") or [0]),
        timeout_s=float(config.get("timeout_s", 600.0)),
    )
    wiki_path = Path(config.get("wiki_root") or str(GPU_WIKI_DIR)).resolve()
    ctx.provide(FLAGGEMS_EXECUTOR, executor)
    ctx.provide(FLAGGEMS_WIKI_STORE, wiki_path)
