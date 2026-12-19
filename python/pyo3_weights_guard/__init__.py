"""Rust+PyO3 offline binary header, bounds, and VRAM-budget auditor."""

from __future__ import annotations

import json
from typing import Any

from ._native import (
    audit_dir_json,
    audit_file_json,
    get_rules_json,
    get_version,
    run_demo_json,
)

__version__ = get_version()
__all__ = [
    "__version__",
    "get_rules",
    "audit_file",
    "audit_dir",
    "run_demo",
    "audit_file_json",
    "audit_dir_json",
    "get_rules_json",
    "run_demo_json",
]


def get_rules() -> list[dict[str, Any]]:
    return json.loads(get_rules_json())


def audit_file(
    path: str,
    *,
    fmt: str = "json",
    max_header_mb: int = 128,
    align: int | None = None,
    strict: bool = False,
    budget_gib: float | None = None,
    overhead_gib: float = 0.0,
) -> tuple[dict[str, Any], bool]:
    raw, clean = audit_file_json(
        path,
        format=fmt,
        max_header_mb=max_header_mb,
        align=align,
        strict=strict,
        budget_gib=budget_gib,
        overhead_gib=overhead_gib,
    )
    return json.loads(raw), clean


def audit_dir(
    directory: str,
    *,
    fmt: str = "json",
    max_header_mb: int = 128,
    align: int | None = None,
    strict: bool = False,
    budget_gib: float | None = None,
    overhead_gib: float = 0.0,
) -> tuple[dict[str, Any], bool]:
    raw, clean = audit_dir_json(
        directory,
        format=fmt,
        max_header_mb=max_header_mb,
        align=align,
        strict=strict,
        budget_gib=budget_gib,
        overhead_gib=overhead_gib,
    )
    return json.loads(raw), clean


def run_demo() -> tuple[dict[str, Any], bool]:
    raw, ok = run_demo_json()
    return json.loads(raw), ok
