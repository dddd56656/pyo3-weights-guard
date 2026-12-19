use crate::audit_file;
use crate::model::{align_up_checked, AuditOptions};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::PathBuf;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DemoScenarioResult {
    pub name: String,
    pub format: String,
    pub expected_rule: Option<String>,
    pub clean: bool,
    pub triggered_rules: Vec<String>,
    pub tensor_bytes: u64,
    pub elapsed_ms: f64,
    pub passed: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DemoSummary {
    pub tool: String,
    pub version: String,
    pub scenarios_total: usize,
    pub scenarios_passed: usize,
    pub total_elapsed_ms: f64,
    pub temp_dir_cleaned: bool,
    pub scenarios: Vec<DemoScenarioResult>,
}

pub fn build_safetensors_bytes(header_json: &str, payload_len: usize) -> Vec<u8> {
    let h = header_json.as_bytes();
    let mut out = Vec::with_capacity(8 + h.len() + payload_len);
    out.extend_from_slice(&(h.len() as u64).to_le_bytes());
    out.extend_from_slice(h);
    out.resize(out.len() + payload_len, 0u8);
    out
}

pub fn build_gguf_bytes(
    version: u32,
    alignment: Option<u32>,
    tensors: &[(&str, &[u64], u32, u64)],
    payload_len: usize,
) -> Vec<u8> {
    let mut buf = Vec::new();
    buf.extend_from_slice(b"GGUF");
    buf.extend_from_slice(&version.to_le_bytes());
    buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    let kv_count: u64 = if alignment.is_some() { 2 } else { 1 };
    buf.extend_from_slice(&kv_count.to_le_bytes());

    write_gguf_str(&mut buf, "general.name");
    buf.extend_from_slice(&8u32.to_le_bytes()); // STRING
    write_gguf_str(&mut buf, "synthetic-demo");

    if let Some(a) = alignment {
        write_gguf_str(&mut buf, "general.alignment");
        buf.extend_from_slice(&4u32.to_le_bytes()); // UINT32
        buf.extend_from_slice(&a.to_le_bytes());
    }

    for (name, dims, type_id, offset) in tensors {
        write_gguf_str(&mut buf, name);
        buf.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for d in *dims {
            buf.extend_from_slice(&d.to_le_bytes());
        }
        buf.extend_from_slice(&type_id.to_le_bytes());
        buf.extend_from_slice(&offset.to_le_bytes());
    }

    let eff_align = alignment.unwrap_or(32) as u64;
    let aligned_start = if eff_align >= 1 && eff_align.is_power_of_two() {
        align_up_checked(buf.len() as u64, eff_align).unwrap_or(buf.len() as u64)
    } else {
        align_up_checked(buf.len() as u64, 32).unwrap_or(buf.len() as u64)
    };
    buf.resize(aligned_start as usize + payload_len, 0u8);
    buf
}

pub fn write_gguf_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

fn unique_temp_dir() -> PathBuf {
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    std::env::temp_dir().join(format!(
        "pyo3-weights-guard-demo-{}-{}",
        std::process::id(),
        stamp
    ))
}

pub fn run_demo() -> Result<DemoSummary, String> {
    let started = Instant::now();
    let dir = unique_temp_dir();
    fs::create_dir_all(&dir).map_err(|e| format!("Failed to create temp demo dir: {}", e))?;

    let mut scenarios = Vec::new();
    let mut exec_case = |name: &str,
                         filename: &str,
                         format: &str,
                         bytes: Vec<u8>,
                         opts: AuditOptions,
                         expected_rule: Option<&str>| {
        let path = dir.join(filename);
        let write_ok = fs::write(&path, bytes);
        if let Err(e) = write_ok {
            scenarios.push(DemoScenarioResult {
                name: name.into(),
                format: format.into(),
                expected_rule: expected_rule.map(str::to_owned),
                clean: false,
                triggered_rules: vec![format!("IO_ERROR:{}", e)],
                tensor_bytes: 0,
                elapsed_ms: 0.0,
                passed: false,
            });
            return;
        }
        match audit_file(&path, &opts) {
            Ok(report) => {
                let mut rules: Vec<String> = report
                    .findings
                    .iter()
                    .map(|f| f.rule_id.clone())
                    .collect();
                rules.sort();
                rules.dedup();
                let passed = match expected_rule {
                    None => report.clean,
                    Some(req) => !report.clean && rules.iter().any(|r| r == req),
                };
                scenarios.push(DemoScenarioResult {
                    name: name.into(),
                    format: format.into(),
                    expected_rule: expected_rule.map(str::to_owned),
                    clean: report.clean,
                    triggered_rules: rules,
                    tensor_bytes: report.tensor_bytes,
                    elapsed_ms: report.elapsed_ms,
                    passed,
                });
            }
            Err(e) => {
                scenarios.push(DemoScenarioResult {
                    name: name.into(),
                    format: format.into(),
                    expected_rule: expected_rule.map(str::to_owned),
                    clean: false,
                    triggered_rules: vec![format!("ERR:{}", e)],
                    tensor_bytes: 0,
                    elapsed_ms: 0.0,
                    passed: false,
                });
            }
        }
    };

    // 1. Clean Safetensors
    exec_case(
        "clean_safetensors",
        "clean.safetensors",
        "safetensors",
        build_safetensors_bytes(
            r#"{"__metadata__":{"format":"pt"},"w1":{"dtype":"F16","shape":[2,4],"data_offsets":[0,16]},"w2":{"dtype":"BF16","shape":[4],"data_offsets":[16,24]}}"#,
            24,
        ),
        AuditOptions {
            align: Some(8),
            strict: true,
            ..AuditOptions::default()
        },
        None,
    );

    // 2. OOM header bomb (declared header_len = 512 MiB > 1 MiB limit)
    let mut oom_bytes = Vec::with_capacity(16);
    oom_bytes.extend_from_slice(&(512u64 * 1024 * 1024).to_le_bytes());
    oom_bytes.extend_from_slice(b"{}");
    exec_case(
        "oom_header_bomb",
        "oom_bomb.safetensors",
        "safetensors",
        oom_bytes,
        AuditOptions {
            max_header_bytes: 1024 * 1024,
            ..AuditOptions::default()
        },
        Some("WGD001"),
    );

    // 3. Span mismatch / overflow
    exec_case(
        "span_mismatch_safetensors",
        "mismatch.safetensors",
        "safetensors",
        build_safetensors_bytes(
            r#"{"w":{"dtype":"F32","shape":[4],"data_offsets":[0,8]}}"#,
            16,
        ),
        AuditOptions::default(),
        Some("WGD004"),
    );

    // 4. Overlapping tensors
    exec_case(
        "overlap_safetensors",
        "overlap.safetensors",
        "safetensors",
        build_safetensors_bytes(
            r#"{"a":{"dtype":"F16","shape":[4],"data_offsets":[0,8]},"b":{"dtype":"F16","shape":[4],"data_offsets":[4,12]}}"#,
            12,
        ),
        AuditOptions::default(),
        Some("WGD006"),
    );

    // 5. Out-of-bounds truncated payload
    exec_case(
        "oob_safetensors",
        "oob.safetensors",
        "safetensors",
        build_safetensors_bytes(
            r#"{"w":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}}"#,
            8,
        ),
        AuditOptions::default(),
        Some("WGD005"),
    );

    // 6. Clean GGUF v3 (Q4_K: 256 elems -> 144 bytes, aligned to 32 -> next at 160)
    exec_case(
        "clean_gguf_q4_k",
        "clean.gguf",
        "gguf",
        build_gguf_bytes(
            3,
            Some(32),
            &[("blk.0.attn_q.weight", &[256], 12, 0), ("blk.0.norm", &[8], 0, 160)],
            192,
        ),
        AuditOptions {
            strict: true,
            ..AuditOptions::default()
        },
        None,
    );

    // 7. Bad alignment in GGUF
    exec_case(
        "bad_alignment_gguf",
        "bad_align.gguf",
        "gguf",
        build_gguf_bytes(
            3,
            Some(32),
            &[("blk.0.w", &[8], 0, 4)],
            36,
        ),
        AuditOptions::default(),
        Some("WGD007"),
    );

    // 8. Unsupported ggml_type ID (999)
    exec_case(
        "unsupported_ggml_type",
        "unsupported_type.gguf",
        "gguf",
        build_gguf_bytes(
            3,
            Some(32),
            &[("blk.0.experimental", &[32], 999, 0)],
            64,
        ),
        AuditOptions::default(),
        Some("WGD009"),
    );

    // 9. VRAM budget exceeded (24-byte model with overhead > budget)
    exec_case(
        "budget_exceeded_safetensors",
        "budget.safetensors",
        "safetensors",
        build_safetensors_bytes(
            r#"{"w":{"dtype":"F32","shape":[256],"data_offsets":[0,1024]}}"#,
            1024,
        ),
        AuditOptions {
            budget_gib: Some(0.000001), // ~1074 bytes? Let's make overhead push over cleanly
            overhead_gib: 0.000002,
            ..AuditOptions::default()
        },
        Some("WGD011"),
    );

    let cleanup_ok = fs::remove_dir_all(&dir).is_ok() && !dir.exists();
    let passed_count = scenarios.iter().filter(|s| s.passed).count();

    Ok(DemoSummary {
        tool: crate::rules::TOOL_NAME.into(),
        version: crate::rules::TOOL_VERSION.into(),
        scenarios_total: scenarios.len(),
        scenarios_passed: passed_count,
        total_elapsed_ms: started.elapsed().as_secs_f64() * 1000.0,
        temp_dir_cleaned: cleanup_ok,
        scenarios,
    })
}
