"""Multi-branch FlagGems vendor backend workspace, campaign orchestrator, and Supervisor."""
from __future__ import annotations

from .flaggems_workspace import (
    CampaignManifest,
    FlagGemsCampaignManager,
    FlagGemsSupervisor,
    SubmissionVerdict,
)

__all__ = [
    "CampaignManifest",
    "FlagGemsCampaignManager",
    "FlagGemsSupervisor",
    "SubmissionVerdict",
]
