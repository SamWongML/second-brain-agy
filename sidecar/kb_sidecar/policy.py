"""Fail-closed commercial-safe license policy guard for models and ETL engines.

Mirrors ADR-004's commercial-safe default:
- Permitted by default: Apache 2.0 / MIT models and ETL tools
  (Qwen3-Embedding-*, Qwen3-Reranker-*, Qwen3-VL-*, MongoDB/voyage-4-nano,
   BGE-*, ColModernVBERT, ColSmol, Docling, Crawl4AI).
- Blocked fail-closed unless `allow_non_commercial=True` is explicitly passed:
  - ColQwen2.5 (Qwen Research License inherited from Qwen2.5-VL-3B backbone)
  - jina-* (CC BY-NC 4.0 non-commercial weights)
  - marker / surya (Modified OpenRAIL-M with commercial revenue thresholds)
  - mineru / magic-pdf (restricted dual commercial revenue/MAU license)
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from kb_sidecar.errors import LicensePolicyError


@dataclass(frozen=True)
class BlockedRule:
    pattern: re.Pattern[str]
    license_name: str
    reason: str


_BLOCKED_RULES: tuple[BlockedRule, ...] = (
    BlockedRule(
        pattern=re.compile(r"(?:^|[/:_-])colqwen2[\._-]?5(?:$|[/:_-]|[^0-9])", re.IGNORECASE),
        license_name="Qwen Research License (non-commercial)",
        reason=(
            "ColQwen2.5 inherits the non-commercial Qwen Research License from Qwen2.5-VL-3B. "
            "Use ColModernVBERT (MIT), ColSmol (Apache 2.0), or Qwen3-VL-Embedding (Apache 2.0), "
            "or pass allow_non_commercial=true explicitly."
        ),
    ),
    BlockedRule(
        pattern=re.compile(r"(?:^|[/:])(?:jinaai/)?jina-", re.IGNORECASE),
        license_name="CC BY-NC 4.0 (non-commercial)",
        reason=(
            "Jina v3/v3.5/v4 open weights carry CC BY-NC 4.0 restrictions. "
            "Use Qwen3-Embedding/Reranker (Apache 2.0), MongoDB/voyage-4-nano (Apache 2.0), "
            "or BGE-* (MIT), or pass allow_non_commercial=true explicitly."
        ),
    ),
    BlockedRule(
        pattern=re.compile(
            r"(?:^|[/:_-])(?:marker(?:-pdf)?|surya(?:-ocr)?)(?:$|[/:_-])",
            re.IGNORECASE,
        ),
        license_name="Modified OpenRAIL-M (restricted commercial)",
        reason=(
            "Marker/Surya weights carry commercial revenue thresholds. "
            "Use Docling (MIT), or pass allow_non_commercial=true explicitly after legal review."
        ),
    ),
    BlockedRule(
        pattern=re.compile(
            r"(?:^|[/:_-])(?:mineru|magic-pdf)(?:$|[/:_-])",
            re.IGNORECASE,
        ),
        license_name="Restricted Dual Commercial License",
        reason=(
            "MinerU weights carry commercial revenue/MAU restrictions. "
            "Use Docling (MIT), or pass allow_non_commercial=true explicitly after legal review."
        ),
    ),
)


def validate_license(target: str, *, allow_non_commercial: bool = False) -> None:
    """Reject restricted or non-commercial models/ETL engines unless explicitly overridden."""
    if allow_non_commercial:
        return

    normalized = target.strip()
    if not normalized:
        return

    for rule in _BLOCKED_RULES:
        if rule.pattern.search(normalized):
            raise LicensePolicyError(
                target=normalized,
                license_name=rule.license_name,
                reason=rule.reason,
            )
