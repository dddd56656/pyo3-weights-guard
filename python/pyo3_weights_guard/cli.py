"""CLI interface for pyo3-weights-guard."""

from __future__ import annotations

import argparse
import sys
from typing import Sequence

from ._native import (
    audit_dir_json,
    audit_file_json,
    get_rules_json,
    get_version,
    run_demo_json,
)


def _add_common_audit_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--format",
        choices=("json", "sarif"),
        default="json",
        help="Output format (default: json).",
    )
    parser.add_argument(
        "--max-header-mb",
        type=int,
        default=128,
        help="Maximum header size in MiB before triggering OOM guard (default: 128).",
    )
    parser.add_argument(
        "--align",
        type=int,
        default=None,
        help="Required tensor offset alignment in bytes (power of two >= 1).",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Flag unexpected gaps and trailing bytes after tensor payloads.",
    )
    parser.add_argument(
        "--budget-gib",
        type=float,
        default=None,
        help="Optional VRAM budget in GiB for tensor_bytes + overhead.",
    )
    parser.add_argument(
        "--overhead-gib",
        type=float,
        default=0.0,
        help="Optional runtime/KV-cache overhead in GiB (default: 0.0).",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pyo3-weights-guard",
        description="Rust+PyO3 offline binary header, bounds, and VRAM-budget auditor for Safetensors and GGUF files.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"pyo3-weights-guard {get_version()}",
    )

    sub = parser.add_subparsers(dest="command")

    sub.add_parser("rules", help="List all audit rules (WGD001..WGD012) as JSON.")

    p_audit = sub.add_parser("audit", help="Audit a single .safetensors or .gguf file.")
    p_audit.add_argument("file", help="Path to the model weights file.")
    _add_common_audit_flags(p_audit)

    p_dir = sub.add_parser("audit-dir", help="Audit all .safetensors and .gguf files in a directory.")
    p_dir.add_argument("dir", help="Path to the directory.")
    _add_common_audit_flags(p_dir)

    sub.add_parser("demo", help="Run synthetic clean & vulnerable fixtures and clean up temp files.")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else 1
        return 0 if code == 0 else 1

    if args.command is None:
        parser.print_help(sys.stderr)
        return 1

    try:
        if args.command == "rules":
            print(get_rules_json())
            return 0

        if args.command == "demo":
            payload, ok = run_demo_json()
            print(payload)
            return 0 if ok else 2

        if args.max_header_mb < 0:
            print("Error: --max-header-mb must be >= 0.", file=sys.stderr)
            return 1
        if args.align is not None and args.align < 0:
            print("Error: --align must be >= 1 and a power of two.", file=sys.stderr)
            return 1

        if args.command == "audit":
            payload, clean = audit_file_json(
                args.file,
                format=args.format,
                max_header_mb=args.max_header_mb,
                align=args.align,
                strict=args.strict,
                budget_gib=args.budget_gib,
                overhead_gib=args.overhead_gib,
            )
            print(payload)
            return 0 if clean else 2

        if args.command == "audit-dir":
            payload, clean = audit_dir_json(
                args.dir,
                format=args.format,
                max_header_mb=args.max_header_mb,
                align=args.align,
                strict=args.strict,
                budget_gib=args.budget_gib,
                overhead_gib=args.overhead_gib,
            )
            print(payload)
            return 0 if clean else 2

        parser.print_help(sys.stderr)
        return 1
    except (OSError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
