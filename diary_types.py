from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class ProviderConfig:
    name: str
    kind: str
    enabled: bool = True
    options: dict[str, Any] = field(default_factory=dict)


@dataclass
class DiaryAgentConfig:
    asr_provider: str = "funasr_local"
    summary_provider: str = "rule_based"
    providers: dict[str, ProviderConfig] = field(default_factory=dict)
    raw: dict[str, Any] = field(default_factory=dict)
    source_path: Path | None = None


@dataclass
class TranscriptResult:
    text: str
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class SummaryResult:
    text: str
    provider: str
    meta: dict[str, Any] = field(default_factory=dict)
