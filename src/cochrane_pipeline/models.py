from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .config import PipelineConfig


@dataclass(frozen=True)
class StageContext:
    config: PipelineConfig
    mode: str
    resume: bool
    force: bool
    project_root: Path


@dataclass
class StageResult:
    outputs: list[Path]
    inputs: list[Path]
    statistics: dict[str, Any]
    external_requests: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
