"""Unit tests for pyo3-weights-guard Python bindings and CLI."""

from __future__ import annotations

import json
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import pyo3_weights_guard as wg


def make_safetensors(header: dict | str, payload_len: int) -> bytes:
    raw_header = header.encode("utf-8") if isinstance(header, str) else json.dumps(header).encode("utf-8")
    return struct.pack("<Q", len(raw_header)) + raw_header + (b"\x00" * payload_len)


def gguf_str(text: str) -> bytes:
    encoded = text.encode("utf-8")
    return struct.pack("<Q", len(encoded)) + encoded


def make_gguf(
    version: int,
    tensors: list[tuple[str, list[int], int, int]],
    payload_len: int,
    *,
    alignment: int | None = 32,
    extra_kv: list[tuple[str, int, bytes]] | None = None,
) -> bytes:
    buf = bytearray()
    buf.extend(b"GGUF")
    buf.extend(struct.pack("<I", version))
    buf.extend(struct.pack("<Q", len(tensors)))
    kv_entries: list[tuple[str, int, bytes]] = [
        ("general.name", 8, gguf_str("py-unit-test")),
    ]
    if alignment is not None:
        kv_entries.append(("general.alignment", 4, struct.pack("<I", alignment)))
    if extra_kv:
        kv_entries.extend(extra_kv)
    buf.extend(struct.pack("<Q", len(kv_entries)))
    for k, vtype, raw_val in kv_entries:
        buf.extend(gguf_str(k))
        buf.extend(struct.pack("<I", vtype))
        buf.extend(raw_val)
    for name, dims, type_id, offset in tensors:
        buf.extend(gguf_str(name))
        buf.extend(struct.pack("<I", len(dims)))
        for d in dims:
            buf.extend(struct.pack("<Q", d))
        buf.extend(struct.pack("<I", type_id))
        buf.extend(struct.pack("<Q", offset))
    eff_align = alignment if (alignment and alignment >= 1 and (alignment & (alignment - 1)) == 0) else 32
    rem = len(buf) % eff_align
    if rem:
        buf.extend(b"\x00" * (eff_align - rem))
    buf.extend(b"\x00" * payload_len)
    return bytes(buf)


def run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "pyo3_weights_guard", *args],
        capture_output=True,
        text=True,
        check=False,
    )


class TestWeightsGuard(unittest.TestCase):
    def test_version_and_rules(self) -> None:
        self.assertEqual(wg.__version__, "0.1.0")
        rules = wg.get_rules()
        self.assertEqual(len(rules), 12)
        ids = [r["id"] for r in rules]
        self.assertEqual(ids[0], "WGD001")
        self.assertEqual(ids[-1], "WGD012")

        proc = run_cli("--version")
        self.assertEqual(proc.returncode, 0)
        self.assertIn("pyo3-weights-guard 0.1.0", proc.stdout)

        proc_rules = run_cli("rules")
        self.assertEqual(proc_rules.returncode, 0)
        self.assertEqual(len(json.loads(proc_rules.stdout)), 12)

    def test_safetensors_clean_and_cli_exit_0(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "clean.safetensors"
            header = {
                "__metadata__": {"format": "pt"},
                "w1": {"dtype": "F16", "shape": [2, 4], "data_offsets": [0, 16]},
                "w2": {"dtype": "F32", "shape": [4], "data_offsets": [16, 32]},
            }
            p.write_bytes(make_safetensors(header, 32))
            report, clean = wg.audit_file(str(p), align=8, strict=True)
            self.assertTrue(clean)
            self.assertTrue(report["clean"])
            self.assertEqual(report["tensor_count"], 2)
            self.assertEqual(report["total_parameters"], 12)
            self.assertEqual(report["tensor_bytes"], 32)

            proc = run_cli("audit", str(p), "--align", "8", "--strict")
            self.assertEqual(proc.returncode, 0)
            self.assertTrue(json.loads(proc.stdout)["clean"])

    def test_safetensors_defects_and_sarif(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "vuln.safetensors"
            raw_json = (
                '{"__metadata__":{"secret_token":"never-print-this","n":1},'
                '"a":{"dtype":"F32","shape":[4],"data_offsets":[0,8]},'
                '"a":{"dtype":"F32","shape":[4],"data_offsets":[0,16]},'
                '"b":{"dtype":"F32","shape":[4],"data_offsets":[4,20]},'
                '"c":{"dtype":"F32","shape":[4],"data_offsets":[50,66]},'
                '"d":{"dtype":"UNKNOWN_Q","shape":[4],"data_offsets":[20,24]}}'
            )
            p.write_bytes(make_safetensors(raw_json, 32))
            report, clean = wg.audit_file(str(p), align=8, strict=True)
            self.assertFalse(clean)
            hit_rules = {f["rule_id"] for f in report["findings"]}
            for expected in ("WGD002", "WGD004", "WGD005", "WGD006", "WGD007", "WGD008", "WGD009", "WGD010"):
                self.assertIn(expected, hit_rules)
            self.assertNotIn("never-print-this", json.dumps(report))

            proc = run_cli("audit", str(p), "--format", "sarif", "--align", "8", "--strict")
            self.assertEqual(proc.returncode, 2)
            sarif = json.loads(proc.stdout)
            self.assertEqual(sarif["version"], "2.1.0")
            self.assertEqual(len(sarif["runs"][0]["tool"]["driver"]["rules"]), 12)
            self.assertGreater(len(sarif["runs"][0]["results"]), 0)
            self.assertNotIn("never-print-this", proc.stdout)

    def test_safetensors_oom_guard_and_inverted_offsets(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            bomb = Path(td) / "bomb.safetensors"
            bomb.write_bytes(struct.pack("<Q", 64 * 1024 * 1024) + b"{}")
            rep, clean = wg.audit_file(str(bomb), max_header_mb=1)
            self.assertFalse(clean)
            self.assertIn("WGD001", {f["rule_id"] for f in rep["findings"]})

            inv = Path(td) / "inv.safetensors"
            inv.write_bytes(make_safetensors({"x": {"dtype": "F16", "shape": [4], "data_offsets": [8, 0]}}, 8))
            rep2, clean2 = wg.audit_file(str(inv))
            self.assertFalse(clean2)
            self.assertIn("WGD004", {f["rule_id"] for f in rep2["findings"]})

    def test_gguf_clean_and_defects(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            clean_p = Path(td) / "clean.gguf"
            clean_p.write_bytes(
                make_gguf(
                    3,
                    [("q4k", [256], 12, 0), ("q8_1", [32], 9, 160)],
                    196,
                    alignment=32,
                )
            )
            rep, clean = wg.audit_file(str(clean_p), strict=True)
            self.assertTrue(clean, rep["findings"])
            self.assertEqual(rep["tensor_bytes"], 144 + 36)
            self.assertEqual(rep["format_version"], 3)

            bad_p = Path(td) / "bad.gguf"
            bad_p.write_bytes(
                make_gguf(
                    3,
                    [("misalign", [4], 0, 4), ("unknown", [32], 99, 32)],
                    64,
                    alignment=32,
                    extra_kv=[("bad.flag", 7, b"\x05")],
                )
            )
            rep2, clean2 = wg.audit_file(str(bad_p))
            self.assertFalse(clean2)
            rules2 = {f["rule_id"] for f in rep2["findings"]}
            self.assertIn("WGD003", rules2)
            self.assertIn("WGD007", rules2)
            self.assertIn("WGD009", rules2)

    def test_gguf_v2_and_invalid_alignment(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "v2.gguf"
            p.write_bytes(make_gguf(2, [("w", [32], 2, 0)], 18, alignment=None))
            rep, clean = wg.audit_file(str(p), strict=True)
            self.assertTrue(clean, rep["findings"])
            self.assertEqual(rep["format_version"], 2)
            self.assertEqual(rep["tensor_bytes"], 18)

            bad_align = Path(td) / "bad_align.gguf"
            bad_align.write_bytes(make_gguf(3, [("w", [4], 0, 0)], 16, alignment=12))
            rep2, clean2 = wg.audit_file(str(bad_align))
            self.assertFalse(clean2)
            self.assertIn("WGD003", {f["rule_id"] for f in rep2["findings"]})

    def test_budget_and_audit_dir(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p1 = Path(td) / "part1.safetensors"
            p2 = Path(td) / "part2.gguf"
            p1.write_bytes(make_safetensors({"a": {"dtype": "F32", "shape": [256], "data_offsets": [0, 1024]}}, 1024))
            p2.write_bytes(make_gguf(3, [("b", [256], 0, 0)], 1024))

            proc_ok = run_cli("audit", str(p1), "--budget-gib", "1.0")
            self.assertEqual(proc_ok.returncode, 0)
            self.assertFalse(json.loads(proc_ok.stdout)["budget"]["exceeded"])

            proc_over = run_cli("audit", str(p1), "--budget-gib", "0.0000005", "--overhead-gib", "0.0")
            self.assertEqual(proc_over.returncode, 2)
            data_over = json.loads(proc_over.stdout)
            self.assertTrue(data_over["budget"]["exceeded"])
            self.assertIn("WGD011", {f["rule_id"] for f in data_over["findings"]})

            proc_dir = run_cli("audit-dir", td, "--budget-gib", "0.000001")
            self.assertEqual(proc_dir.returncode, 2)
            drep = json.loads(proc_dir.stdout)
            self.assertEqual(drep["files_audited"], 2)
            self.assertEqual(drep["total_tensor_bytes"], 2048)

    def test_missing_file_and_demo(self) -> None:
        proc_miss = run_cli("audit", "does_not_exist_12345.safetensors")
        self.assertEqual(proc_miss.returncode, 1)

        proc_usage = run_cli()
        self.assertEqual(proc_usage.returncode, 1)

        proc_demo = run_cli("demo")
        self.assertEqual(proc_demo.returncode, 0)
        summary = json.loads(proc_demo.stdout)
        self.assertEqual(summary["scenarios_passed"], summary["scenarios_total"])
        self.assertTrue(summary["temp_dir_cleaned"])


if __name__ == "__main__":
    unittest.main()
