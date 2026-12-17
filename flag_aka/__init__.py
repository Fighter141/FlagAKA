"""FlagAKA: Multi-domestic-chip FlagGems Triton operator generation & knowledge flywheel engine.

Bridges Alibaba Atrex Kernel Agent (AKA v0.4.1) with FlagGems cross-chip runtime,
vendor backend delivery conventions, and offline-extracted multi-chip Skills & GPU-Wiki.
"""
from __future__ import annotations

from pathlib import Path

__version__ = "0.1.0"

REPO_ROOT = Path(__file__).resolve().parent.parent
THIRD_PARTY_DIR = REPO_ROOT / "third_party"
ASSETS_DIR = REPO_ROOT / "assets"
SKILLS_DIR = ASSETS_DIR / "skills"
GPU_WIKI_DIR = ASSETS_DIR / "gpu_wiki"
REFERENCE_SAMPLES_DIR = ASSETS_DIR / "reference_samples"
MANIFESTS_DIR = ASSETS_DIR / "extracted_manifests"
CAMPAIGNS_DIR = REPO_ROOT / "campaigns"

__all__ = [
    "__version__",
    "REPO_ROOT",
    "THIRD_PARTY_DIR",
    "ASSETS_DIR",
    "SKILLS_DIR",
    "GPU_WIKI_DIR",
    "REFERENCE_SAMPLES_DIR",
    "MANIFESTS_DIR",
    "CAMPAIGNS_DIR",
]
