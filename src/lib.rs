pub mod budget;
pub mod demo;
pub mod gguf;
pub mod model;
pub mod rules;
pub mod safetensors;

use crate::budget::evaluate_budget;
use crate::model::{
    AuditOptions, AuditReport, BatchAuditReport, DtypeBreakdown, Finding, FormatKind, Severity,
};
use crate::rules::{findings_to_sarif, TOOL_NAME, TOOL_VERSION};
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::Instant;

pub fn detect_format(path: &Path, file: &mut File, file_size: u64) -> FormatKind {
    if file_size >= 4 {
        let mut magic = [0u8; 4];
        if file.read_exact(&mut magic).is_ok() {
            use std::io::{Seek, SeekFrom};
            let _ = file.seek(SeekFrom::Start(0));
            if &magic == b"GGUF" {
                return FormatKind::Gguf;
            }
        }
    }
    match path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .as_deref()
    {
        Some("safetensors") => FormatKind::Safetensors,
        Some("gguf") => FormatKind::Gguf,
        _ => FormatKind::Unknown,
    }
}

pub fn audit_file(path: &Path, opts: &AuditOptions) -> Result<AuditReport, String> {
    let started = Instant::now();
    if !path.exists() {
        return Err(format!("File not found: {}", path.display()));
    }
    let meta = fs::metadata(path).map_err(|e| format!("Cannot stat '{}': {}", path.display(), e))?;
    if !meta.is_file() {
        return Err(format!("Path is not a regular file: {}", path.display()));
    }
    let file_size = meta.len();
    let mut file =
        File::open(path).map_err(|e| format!("Cannot open '{}': {}", path.display(), e))?;
    let file_label = path
        .file_name()
        .and_then(|n| n.to_str())
        .map(str::to_owned)
        .unwrap_or_else(|| path.to_string_lossy().into_owned());

    match detect_format(path, &mut file, file_size) {
        FormatKind::Safetensors => Ok(safetensors::audit_safetensors(
            &mut file,
            &file_label,
            file_size,
            opts,
            started,
        )),
        FormatKind::Gguf => Ok(gguf::audit_gguf(
            &mut file,
            &file_label,
            file_size,
            opts,
            started,
        )),
        FormatKind::Unknown => {
            let findings = vec![Finding {
                rule_id: "WGD001".into(),
                severity: Severity::Error,
                message: "Unrecognized model format (expected .safetensors or GGUF magic).".into(),
                file: file_label.clone(),
                tensor: None,
                byte_offset: Some(0),
            }];
            Ok(AuditReport {
                tool: TOOL_NAME.into(),
                version: TOOL_VERSION.into(),
                file: file_label,
                format: FormatKind::Unknown,
                format_version: None,
                big_endian: None,
                file_size_bytes: file_size,
                header_bytes: 0,
                data_section_start: 0,
                alignment_bytes: 1,
                tensor_count: 0,
                metadata_entry_count: 0,
                total_parameters: 0,
                tensor_bytes: 0,
                unsupported_tensor_count: 0,
                dtype_breakdown: Vec::new(),
                budget: None,
                clean: false,
                findings,
                elapsed_ms: started.elapsed().as_secs_f64() * 1000.0,
            })
        }
    }
}

pub fn audit_dir(dir: &Path, opts: &AuditOptions) -> Result<BatchAuditReport, String> {
    let started = Instant::now();
    if !dir.exists() {
        return Err(format!("Directory not found: {}", dir.display()));
    }
    if !dir.is_dir() {
        return Err(format!("Path is not a directory: {}", dir.display()));
    }

    let mut targets: Vec<PathBuf> = Vec::new();
    let entries =
        fs::read_dir(dir).map_err(|e| format!("Cannot read directory '{}': {}", dir.display(), e))?;
    for entry in entries {
        let entry = entry.map_err(|e| format!("Directory entry error: {}", e))?;
        let p = entry.path();
        if p.is_file() {
            let ext = p
                .extension()
                .and_then(|e| e.to_str())
                .map(|s| s.to_ascii_lowercase());
            if matches!(ext.as_deref(), Some("safetensors") | Some("gguf")) {
                targets.push(p);
            }
        }
    }
    targets.sort();

    let per_file_opts = AuditOptions {
        budget_gib: None,
        overhead_gib: 0.0,
        ..opts.clone()
    };

    let mut reports = Vec::new();
    let mut all_findings = Vec::new();
    let mut agg_dtypes: BTreeMap<String, DtypeBreakdown> = BTreeMap::new();
    let mut total_params = 0u64;
    let mut total_bytes = 0u64;
    let mut files_with_findings = 0usize;

    for target in &targets {
        let rep = audit_file(target, &per_file_opts)?;
        if !rep.clean {
            files_with_findings += 1;
        }
        total_params = total_params.saturating_add(rep.total_parameters);
        total_bytes = total_bytes.saturating_add(rep.tensor_bytes);
        for d in &rep.dtype_breakdown {
            let e = agg_dtypes
                .entry(d.dtype.clone())
                .or_insert_with(|| DtypeBreakdown {
                    dtype: d.dtype.clone(),
                    tensor_count: 0,
                    parameter_count: 0,
                    bytes: 0,
                    supported: d.supported,
                });
            e.tensor_count = e.tensor_count.saturating_add(d.tensor_count);
            e.parameter_count = e.parameter_count.saturating_add(d.parameter_count);
            e.bytes = e.bytes.saturating_add(d.bytes);
        }
        all_findings.extend(rep.findings.clone());
        reports.push(rep);
    }

    let dir_label = dir
        .file_name()
        .and_then(|n| n.to_str())
        .map(str::to_owned)
        .unwrap_or_else(|| dir.to_string_lossy().into_owned());

    let aggregate_budget = evaluate_budget(
        &dir_label,
        total_bytes,
        opts.budget_gib,
        opts.overhead_gib,
        &mut all_findings,
    );
    let clean = all_findings.is_empty();

    Ok(BatchAuditReport {
        tool: TOOL_NAME.into(),
        version: TOOL_VERSION.into(),
        directory: dir_label,
        files_audited: reports.len(),
        files_with_findings,
        total_parameters: total_params,
        total_tensor_bytes: total_bytes,
        aggregate_dtype_breakdown: agg_dtypes,
        aggregate_budget,
        reports,
        findings: all_findings,
        elapsed_ms: started.elapsed().as_secs_f64() * 1000.0,
        clean,
    })
}

pub fn report_to_sarif_json(report: &AuditReport) -> Result<String, String> {
    let val = findings_to_sarif(&report.findings);
    serde_json::to_string_pretty(&val).map_err(|e| format!("SARIF serialization error: {}", e))
}

pub fn batch_report_to_sarif_json(report: &BatchAuditReport) -> Result<String, String> {
    let val = findings_to_sarif(&report.findings);
    serde_json::to_string_pretty(&val).map_err(|e| format!("SARIF serialization error: {}", e))
}

#[cfg(feature = "python")]
mod py_bindings {
    use super::*;
    use crate::model::{DEFAULT_MAX_HEADER_BYTES, DEFAULT_MAX_METADATA_BYTES};
    use pyo3::exceptions::{PyIOError, PyValueError};
    use pyo3::prelude::*;

    fn make_opts(
        max_header_mb: u64,
        align: Option<u64>,
        strict: bool,
        budget_gib: Option<f64>,
        overhead_gib: f64,
    ) -> PyResult<AuditOptions> {
        let max_header_bytes = max_header_mb
            .checked_mul(1024 * 1024)
            .ok_or_else(|| PyValueError::new_err("max_header_mb overflows u64 bytes"))?;
        let eff_max = if max_header_mb == 0 {
            DEFAULT_MAX_HEADER_BYTES
        } else {
            max_header_bytes
        };
        Ok(AuditOptions {
            max_header_bytes: eff_max,
            align,
            strict,
            budget_gib,
            overhead_gib,
            max_metadata_bytes: DEFAULT_MAX_METADATA_BYTES,
        })
    }

    #[pyfunction]
    fn get_version() -> &'static str {
        TOOL_VERSION
    }

    #[pyfunction]
    fn get_rules_json() -> PyResult<String> {
        serde_json::to_string_pretty(&rules::catalog())
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    #[pyfunction]
    #[pyo3(signature = (path, format="json", max_header_mb=128, align=None, strict=false, budget_gib=None, overhead_gib=0.0))]
    fn audit_file_json(
        path: &str,
        format: &str,
        max_header_mb: u64,
        align: Option<u64>,
        strict: bool,
        budget_gib: Option<f64>,
        overhead_gib: f64,
    ) -> PyResult<(String, bool)> {
        let opts = make_opts(max_header_mb, align, strict, budget_gib, overhead_gib)?;
        let report = audit_file(Path::new(path), &opts).map_err(PyIOError::new_err)?;
        let payload = match format {
            "json" => serde_json::to_string_pretty(&report)
                .map_err(|e| PyValueError::new_err(e.to_string()))?,
            "sarif" => report_to_sarif_json(&report).map_err(PyValueError::new_err)?,
            other => {
                return Err(PyValueError::new_err(format!(
                    "Unsupported format '{}' (expected 'json' or 'sarif').",
                    other
                )))
            }
        };
        Ok((payload, report.clean))
    }

    #[pyfunction]
    #[pyo3(signature = (directory, format="json", max_header_mb=128, align=None, strict=false, budget_gib=None, overhead_gib=0.0))]
    fn audit_dir_json(
        directory: &str,
        format: &str,
        max_header_mb: u64,
        align: Option<u64>,
        strict: bool,
        budget_gib: Option<f64>,
        overhead_gib: f64,
    ) -> PyResult<(String, bool)> {
        let opts = make_opts(max_header_mb, align, strict, budget_gib, overhead_gib)?;
        let report = audit_dir(Path::new(directory), &opts).map_err(PyIOError::new_err)?;
        let payload = match format {
            "json" => serde_json::to_string_pretty(&report)
                .map_err(|e| PyValueError::new_err(e.to_string()))?,
            "sarif" => batch_report_to_sarif_json(&report).map_err(PyValueError::new_err)?,
            other => {
                return Err(PyValueError::new_err(format!(
                    "Unsupported format '{}' (expected 'json' or 'sarif').",
                    other
                )))
            }
        };
        Ok((payload, report.clean))
    }

    #[pyfunction]
    fn run_demo_json() -> PyResult<(String, bool)> {
        let summary = demo::run_demo().map_err(PyIOError::new_err)?;
        let ok = summary.scenarios_passed == summary.scenarios_total && summary.temp_dir_cleaned;
        let payload = serde_json::to_string_pretty(&summary)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok((payload, ok))
    }

    #[pymodule]
    fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
        m.add_function(wrap_pyfunction!(get_version, m)?)?;
        m.add_function(wrap_pyfunction!(get_rules_json, m)?)?;
        m.add_function(wrap_pyfunction!(audit_file_json, m)?)?;
        m.add_function(wrap_pyfunction!(audit_dir_json, m)?)?;
        m.add_function(wrap_pyfunction!(run_demo_json, m)?)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::demo::{build_gguf_bytes, build_safetensors_bytes, run_demo, write_gguf_str};
    use std::time::{SystemTime, UNIX_EPOCH};

    fn tmp_path(name: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!("wgd-test-{}-{}-{}", std::process::id(), nanos, name))
    }

    fn has_rule(report: &AuditReport, rule: &str) -> bool {
        report.findings.iter().any(|f| f.rule_id == rule)
    }

    #[test]
    fn safetensors_clean_and_dtypes() {
        let p = tmp_path("clean.safetensors");
        let h = r#"{"__metadata__":{"author":"unit-test"},"a":{"dtype":"F16","shape":[2,4],"data_offsets":[0,16]},"b":{"dtype":"BF16","shape":[4],"data_offsets":[16,24]},"c":{"dtype":"F8_E4M3","shape":[8],"data_offsets":[24,32]},"d":{"dtype":"BOOL","shape":[8],"data_offsets":[32,40]}}"#;
        fs::write(&p, build_safetensors_bytes(h, 40)).unwrap();
        let rep = audit_file(
            &p,
            &AuditOptions {
                align: Some(8),
                strict: true,
                ..AuditOptions::default()
            },
        )
        .unwrap();
        let _ = fs::remove_file(&p);
        assert!(rep.clean, "findings: {:?}", rep.findings);
        assert_eq!(rep.tensor_count, 4);
        assert_eq!(rep.total_parameters, 28);
        assert_eq!(rep.tensor_bytes, 40);
    }

    #[test]
    fn safetensors_oom_header_bomb() {
        let p = tmp_path("oom.safetensors");
        let mut raw = Vec::new();
        raw.extend_from_slice(&(u64::MAX / 2).to_le_bytes());
        raw.extend_from_slice(b"{}");
        fs::write(&p, raw).unwrap();
        let rep = audit_file(&p, &AuditOptions::default()).unwrap();
        let _ = fs::remove_file(&p);
        assert!(!rep.clean);
        assert!(has_rule(&rep, "WGD001"));
    }

    #[test]
    fn safetensors_duplicate_keys_and_metadata_hygiene() {
        let p = tmp_path("dup.safetensors");
        let h = r#"{"__metadata__":{"api_key":"dummy-val-should-not-echo","count":42},"w":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"w":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}"#;
        fs::write(&p, build_safetensors_bytes(h, 8)).unwrap();
        let rep = audit_file(&p, &AuditOptions::default()).unwrap();
        let _ = fs::remove_file(&p);
        assert!(has_rule(&rep, "WGD002"));
        assert!(has_rule(&rep, "WGD010"));
        let serialized = serde_json::to_string(&rep).unwrap();
        assert!(!serialized.contains("dummy-val-should-not-echo"));
    }

    #[test]
    fn safetensors_overflow_inverted_mismatch_overlap_oob_strict_trailing() {
        let p = tmp_path("multi.safetensors");
        let h = concat!(
            r#"{"ovf":{"dtype":"F64","shape":[18446744073709551615,2],"data_offsets":[0,0]},"#,
            r#""inv":{"dtype":"F32","shape":[2],"data_offsets":[16,8]},"#,
            r#""mis":{"dtype":"F32","shape":[4],"data_offsets":[0,8]},"#,
            r#""ovl":{"dtype":"F32","shape":[4],"data_offsets":[4,20]},"#,
            r#""oob":{"dtype":"F32","shape":[4],"data_offsets":[100,116]},"#,
            r#""unk":{"dtype":"CUSTOM_FP4","shape":[4],"data_offsets":[20,24]}}"#
        );
        fs::write(&p, build_safetensors_bytes(h, 40)).unwrap();
        let rep = audit_file(
            &p,
            &AuditOptions {
                align: Some(8),
                strict: true,
                ..AuditOptions::default()
            },
        )
        .unwrap();
        let _ = fs::remove_file(&p);
        assert!(has_rule(&rep, "WGD004"));
        assert!(has_rule(&rep, "WGD005"));
        assert!(has_rule(&rep, "WGD006"));
        assert!(has_rule(&rep, "WGD007"));
        assert!(has_rule(&rep, "WGD008"));
        assert!(has_rule(&rep, "WGD009"));
    }

    #[test]
    fn safetensors_invalid_utf8_header() {
        let p = tmp_path("utf8.safetensors");
        let mut raw = Vec::new();
        raw.extend_from_slice(&4u64.to_le_bytes());
        raw.extend_from_slice(&[0xFF, 0xFE, 0xFD, 0xFC]);
        fs::write(&p, raw).unwrap();
        let rep = audit_file(&p, &AuditOptions::default()).unwrap();
        let _ = fs::remove_file(&p);
        assert!(has_rule(&rep, "WGD002"));
    }

    #[test]
    fn gguf_clean_all_quant_sizes_verified() {
        let p = tmp_path("quants.gguf");
        // Verify exact upstream block byte sizes packed with 32-byte alignment
        let specs: &[(&str, &[u64], u32, u64)] = &[
            ("f32", &[4], 0, 16),
            ("f16", &[4], 1, 8),
            ("q4_0", &[32], 2, 18),
            ("q4_1", &[32], 3, 20),
            ("q5_0", &[32], 6, 22),
            ("q5_1", &[32], 7, 24),
            ("q8_0", &[32], 8, 34),
            ("q8_1", &[32], 9, 36),
            ("q2_k", &[256], 10, 84),
            ("q3_k", &[256], 11, 110),
            ("q4_k", &[256], 12, 144),
            ("q5_k", &[256], 13, 176),
            ("q6_k", &[256], 14, 210),
            ("q8_k", &[256], 15, 292),
            ("i8", &[8], 24, 8),
            ("i16", &[4], 25, 8),
            ("i32", &[2], 26, 8),
            ("i64", &[1], 27, 8),
            ("f64", &[1], 28, 8),
            ("bf16", &[4], 30, 8),
        ];
        let mut cursor = 0u64;
        let mut last_end = 0u64;
        let mut expected_bytes = 0u64;
        let mut built: Vec<(&str, &[u64], u32, u64)> = Vec::new();
        for (name, dims, tid, sz) in specs {
            built.push((*name, *dims, *tid, cursor));
            expected_bytes += *sz;
            let next = cursor + sz;
            last_end = next;
            cursor = if next % 32 == 0 {
                next
            } else {
                next + (32 - (next % 32))
            };
        }
        fs::write(&p, build_gguf_bytes(3, Some(32), &built, last_end as usize)).unwrap();
        let rep = audit_file(
            &p,
            &AuditOptions {
                strict: true,
                ..AuditOptions::default()
            },
        )
        .unwrap();
        let _ = fs::remove_file(&p);
        assert!(rep.clean, "findings: {:?}", rep.findings);
        assert_eq!(rep.tensor_count, 20);
        assert_eq!(rep.tensor_bytes, expected_bytes);
        assert_eq!(rep.format_version, Some(3));
        assert_eq!(rep.big_endian, Some(false));
    }

    #[test]
    fn gguf_v2_and_defects() {
        let p = tmp_path("v2_clean.gguf");
        fs::write(&p, build_gguf_bytes(2, None, &[("w", &[32], 2, 0)], 32)).unwrap();
        let rep = audit_file(&p, &AuditOptions::default()).unwrap();
        let _ = fs::remove_file(&p);
        assert!(rep.clean, "findings: {:?}", rep.findings);
        assert_eq!(rep.format_version, Some(2));

        // Bad general.alignment (not power of two) + bad block divisibility + overlap + unsupported type
        let p2 = tmp_path("bad.gguf");
        let raw = build_gguf_bytes(
            3,
            Some(24),
            &[
                ("bad_blk", &[30], 2, 0),
                ("a", &[16], 0, 0),
                ("b", &[16], 0, 16),
                ("u", &[32], 16, 128),
            ],
            256,
        );
        fs::write(&p2, raw).unwrap();
        let rep2 = audit_file(&p2, &AuditOptions::default()).unwrap();
        let _ = fs::remove_file(&p2);
        assert!(has_rule(&rep2, "WGD003")); // invalid general.alignment = 24
        assert!(has_rule(&rep2, "WGD004")); // q4_0 dim 30 not divisible by 32
        assert!(has_rule(&rep2, "WGD006")); // overlap between a and b
        assert!(has_rule(&rep2, "WGD009")); // IQ2_XXS (16) explicitly unsupported
    }

    #[test]
    fn gguf_alloc_bomb_and_invalid_bool() {
        let p = tmp_path("bomb.gguf");
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&u64::MAX.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        fs::write(&p, buf).unwrap();
        let rep = audit_file(&p, &AuditOptions::default()).unwrap();
        let _ = fs::remove_file(&p);
        assert!(has_rule(&rep, "WGD001"));

        let p2 = tmp_path("badbool.gguf");
        let mut b2 = Vec::new();
        b2.extend_from_slice(b"GGUF");
        b2.extend_from_slice(&3u32.to_le_bytes());
        b2.extend_from_slice(&0u64.to_le_bytes());
        b2.extend_from_slice(&1u64.to_le_bytes());
        write_gguf_str(&mut b2, "flag");
        b2.extend_from_slice(&7u32.to_le_bytes()); // BOOL
        b2.push(2u8); // invalid bool
        fs::write(&p2, b2).unwrap();
        let rep2 = audit_file(&p2, &AuditOptions::default()).unwrap();
        let _ = fs::remove_file(&p2);
        assert!(has_rule(&rep2, "WGD003"));
    }

    #[test]
    fn sarif_schema_and_budget_and_demo() {
        let demo_sum = run_demo().unwrap();
        assert_eq!(demo_sum.scenarios_passed, demo_sum.scenarios_total);
        assert!(demo_sum.temp_dir_cleaned);

        let p = tmp_path("sarif.safetensors");
        fs::write(
            &p,
            build_safetensors_bytes(
                r#"{"w":{"dtype":"F32","shape":[256],"data_offsets":[0,1024]}}"#,
                1024,
            ),
        )
        .unwrap();
        let rep = audit_file(
            &p,
            &AuditOptions {
                budget_gib: Some(0.0000005),
                overhead_gib: 0.0,
                ..AuditOptions::default()
            },
        )
        .unwrap();
        let _ = fs::remove_file(&p);
        assert!(has_rule(&rep, "WGD011"));
        let sarif_str = report_to_sarif_json(&rep).unwrap();
        let sarif: serde_json::Value = serde_json::from_str(&sarif_str).unwrap();
        assert_eq!(sarif["version"], "2.1.0");
        assert_eq!(sarif["runs"][0]["tool"]["driver"]["rules"].as_array().unwrap().len(), 12);
        assert!(!sarif["runs"][0]["results"].as_array().unwrap().is_empty());
    }
}
