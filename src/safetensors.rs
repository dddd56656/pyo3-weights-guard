use crate::budget::{aggregate_dtypes, evaluate_budget};
use crate::model::{
    align_up_checked, AuditOptions, AuditReport, Finding, FormatKind, Severity, TensorStat,
};
use crate::rules::{TOOL_NAME, TOOL_VERSION};
use serde::de::{self, MapAccess, SeqAccess, Visitor};
use serde::{Deserialize, Deserializer};
use serde_json::Number;
use std::collections::HashSet;
use std::fmt;
use std::fs::File;
use std::io::Read;
use std::time::Instant;

#[derive(Debug)]
enum StrictValue {
    Null,
    Bool(bool),
    Number(Number),
    String(String),
    Array(Vec<StrictValue>),
    Object(Vec<(String, StrictValue)>),
}

impl<'de> Deserialize<'de> for StrictValue {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct StrictVisitor;

        impl<'de> Visitor<'de> for StrictVisitor {
            type Value = StrictValue;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("any valid JSON value")
            }

            fn visit_bool<E: de::Error>(self, v: bool) -> Result<Self::Value, E> {
                Ok(StrictValue::Bool(v))
            }

            fn visit_i64<E: de::Error>(self, v: i64) -> Result<Self::Value, E> {
                Ok(StrictValue::Number(Number::from(v)))
            }

            fn visit_u64<E: de::Error>(self, v: u64) -> Result<Self::Value, E> {
                Ok(StrictValue::Number(Number::from(v)))
            }

            fn visit_f64<E: de::Error>(self, v: f64) -> Result<Self::Value, E> {
                Number::from_f64(v)
                    .map(StrictValue::Number)
                    .ok_or_else(|| E::custom("non-finite JSON number"))
            }

            fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
                Ok(StrictValue::String(v.to_owned()))
            }

            fn visit_string<E: de::Error>(self, v: String) -> Result<Self::Value, E> {
                Ok(StrictValue::String(v))
            }

            fn visit_unit<E: de::Error>(self) -> Result<Self::Value, E> {
                Ok(StrictValue::Null)
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let mut items = Vec::new();
                while let Some(elem) = seq.next_element::<StrictValue>()? {
                    items.push(elem);
                }
                Ok(StrictValue::Array(items))
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut entries = Vec::new();
                while let Some((k, v)) = map.next_entry::<String, StrictValue>()? {
                    entries.push((k, v));
                }
                Ok(StrictValue::Object(entries))
            }
        }

        deserializer.deserialize_any(StrictVisitor)
    }
}

fn safetensors_elem_bytes(dtype: &str) -> Option<u64> {
    match dtype {
        "BOOL" | "U8" | "I8" | "F8_E4M3" | "F8_E5M2" => Some(1),
        "U16" | "I16" | "F16" | "BF16" => Some(2),
        "U32" | "I32" | "F32" => Some(4),
        "U64" | "I64" | "F64" => Some(8),
        _ => None,
    }
}

fn is_secret_like_key(key: &str) -> bool {
    let lower = key.to_ascii_lowercase();
    const PATTERNS: &[&str] = &[
        "secret",
        "token",
        "api_key",
        "apikey",
        "password",
        "passwd",
        "credential",
        "private_key",
        "auth_token",
        "access_key",
        "bearer",
        "hf_token",
    ];
    PATTERNS.iter().any(|p| lower.contains(p))
}

fn estimated_json_len(val: &StrictValue) -> u64 {
    match val {
        StrictValue::Null => 4,
        StrictValue::Bool(true) => 4,
        StrictValue::Bool(false) => 5,
        StrictValue::Number(n) => n.to_string().len() as u64,
        StrictValue::String(s) => (s.len() as u64).saturating_add(2),
        StrictValue::Array(items) => {
            let mut sum = 2u64;
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    sum = sum.saturating_add(1);
                }
                sum = sum.saturating_add(estimated_json_len(item));
            }
            sum
        }
        StrictValue::Object(entries) => {
            let mut sum = 2u64;
            for (i, (k, v)) in entries.iter().enumerate() {
                if i > 0 {
                    sum = sum.saturating_add(1);
                }
                sum = sum
                    .saturating_add(k.len() as u64)
                    .saturating_add(3)
                    .saturating_add(estimated_json_len(v));
            }
            sum
        }
    }
}

fn check_nested_duplicates(
    file: &str,
    path: &str,
    val: &StrictValue,
    findings: &mut Vec<Finding>,
) {
    match val {
        StrictValue::Object(entries) => {
            let mut seen = HashSet::new();
            for (k, v) in entries {
                if !seen.insert(k.as_str()) {
                    findings.push(Finding {
                        rule_id: "WGD002".into(),
                        severity: Severity::Error,
                        message: format!("Duplicate JSON key '{}' inside '{}'.", k, path),
                        file: file.into(),
                        tensor: if path == "header" {
                            Some(k.clone())
                        } else {
                            Some(path.into())
                        },
                        byte_offset: None,
                    });
                }
                let child = if path == "header" {
                    k.clone()
                } else {
                    format!("{}.{}", path, k)
                };
                check_nested_duplicates(file, &child, v, findings);
            }
        }
        StrictValue::Array(items) => {
            for (idx, item) in items.iter().enumerate() {
                let child = format!("{}[{}]", path, idx);
                check_nested_duplicates(file, &child, item, findings);
            }
        }
        _ => {}
    }
}

fn parse_u64_exact(val: &StrictValue) -> Option<u64> {
    match val {
        StrictValue::Number(n) => n.as_u64(),
        _ => None,
    }
}

pub fn audit_safetensors(
    file: &mut File,
    file_label: &str,
    file_size: u64,
    opts: &AuditOptions,
    started: Instant,
) -> AuditReport {
    let mut findings = Vec::new();
    let check_align = match opts.align {
        Some(a) if a >= 1 && a.is_power_of_two() => a,
        Some(a) => {
            findings.push(Finding {
                rule_id: "WGD003".into(),
                severity: Severity::Error,
                message: format!("Invalid --align value {} (must be a power of two >= 1).", a),
                file: file_label.into(),
                tensor: None,
                byte_offset: None,
            });
            1
        }
        None => 1,
    };

    if file_size < 8 {
        findings.push(Finding {
            rule_id: "WGD001".into(),
            severity: Severity::Error,
            message: format!(
                "Truncated Safetensors header: file size {} bytes < 8-byte length prefix.",
                file_size
            ),
            file: file_label.into(),
            tensor: None,
            byte_offset: Some(0),
        });
        return finalize_empty(file_label, file_size, 0, 0, check_align, findings, started);
    }

    let mut len_buf = [0u8; 8];
    if let Err(e) = file.read_exact(&mut len_buf) {
        findings.push(Finding {
            rule_id: "WGD001".into(),
            severity: Severity::Error,
            message: format!("Failed to read 8-byte Safetensors header length: {}", e),
            file: file_label.into(),
            tensor: None,
            byte_offset: Some(0),
        });
        return finalize_empty(file_label, file_size, 0, 0, check_align, findings, started);
    }

    let header_len = u64::from_le_bytes(len_buf);
    if header_len == 0 {
        findings.push(Finding {
            rule_id: "WGD001".into(),
            severity: Severity::Error,
            message: "Safetensors header length is 0 bytes.".into(),
            file: file_label.into(),
            tensor: None,
            byte_offset: Some(0),
        });
        return finalize_empty(file_label, file_size, 0, 8, check_align, findings, started);
    }

    if header_len > opts.max_header_bytes {
        findings.push(Finding {
            rule_id: "WGD001".into(),
            severity: Severity::Error,
            message: format!(
                "Safetensors header length {} bytes exceeds max_header_bytes limit {} bytes (OOM guard).",
                header_len, opts.max_header_bytes
            ),
            file: file_label.into(),
            tensor: None,
            byte_offset: Some(0),
        });
        return finalize_empty(
            file_label,
            file_size,
            header_len,
            0,
            check_align,
            findings,
            started,
        );
    }

    let data_section_start = match 8u64.checked_add(header_len) {
        Some(v) if v <= file_size => v,
        _ => {
            findings.push(Finding {
                rule_id: "WGD001".into(),
                severity: Severity::Error,
                message: format!(
                    "Safetensors header length {} bytes extends past file size {} bytes.",
                    header_len, file_size
                ),
                file: file_label.into(),
                tensor: None,
                byte_offset: Some(8),
            });
            return finalize_empty(
                file_label,
                file_size,
                header_len,
                0,
                check_align,
                findings,
                started,
            );
        }
    };

    let mut header_bytes = vec![0u8; header_len as usize];
    if let Err(e) = file.read_exact(&mut header_bytes) {
        findings.push(Finding {
            rule_id: "WGD001".into(),
            severity: Severity::Error,
            message: format!("Failed to read Safetensors JSON header: {}", e),
            file: file_label.into(),
            tensor: None,
            byte_offset: Some(8),
        });
        return finalize_empty(
            file_label,
            file_size,
            header_len,
            data_section_start,
            check_align,
            findings,
            started,
        );
    }

    let header_str = match std::str::from_utf8(&header_bytes) {
        Ok(s) => s,
        Err(e) => {
            findings.push(Finding {
                rule_id: "WGD002".into(),
                severity: Severity::Error,
                message: format!("Safetensors header is not valid UTF-8: {}", e),
                file: file_label.into(),
                tensor: None,
                byte_offset: Some(8),
            });
            return finalize_empty(
                file_label,
                file_size,
                header_len,
                data_section_start,
                check_align,
                findings,
                started,
            );
        }
    };

    let root: StrictValue = match serde_json::from_str(header_str) {
        Ok(v) => v,
        Err(e) => {
            findings.push(Finding {
                rule_id: "WGD002".into(),
                severity: Severity::Error,
                message: format!("Invalid Safetensors JSON header: {}", e),
                file: file_label.into(),
                tensor: None,
                byte_offset: Some(8),
            });
            return finalize_empty(
                file_label,
                file_size,
                header_len,
                data_section_start,
                check_align,
                findings,
                started,
            );
        }
    };

    check_nested_duplicates(file_label, "header", &root, &mut findings);

    let entries = match root {
        StrictValue::Object(e) => e,
        _ => {
            findings.push(Finding {
                rule_id: "WGD002".into(),
                severity: Severity::Error,
                message: "Safetensors header root must be a JSON object.".into(),
                file: file_label.into(),
                tensor: None,
                byte_offset: Some(8),
            });
            return finalize_empty(
                file_label,
                file_size,
                header_len,
                data_section_start,
                check_align,
                findings,
                started,
            );
        }
    };

    let payload_size = file_size - data_section_start;
    let mut tensor_stats = Vec::new();
    let mut intervals: Vec<(u64, u64, String)> = Vec::new();
    let mut tensor_count = 0u64;
    let mut metadata_entry_count = 0u64;

    for (key, val) in entries {
        if key == "__metadata__" {
            match val {
                StrictValue::Object(meta_entries) => {
                    let meta_size = estimated_json_len(&StrictValue::Object(Vec::new()));
                    let mut total_meta_size = meta_size;
                    metadata_entry_count = meta_entries.len() as u64;
                    for (mk, mv) in meta_entries {
                        total_meta_size = total_meta_size
                            .saturating_add(mk.len() as u64)
                            .saturating_add(3)
                            .saturating_add(estimated_json_len(&mv));
                        if !matches!(mv, StrictValue::String(_)) {
                            findings.push(Finding {
                                rule_id: "WGD010".into(),
                                severity: Severity::Warning,
                                message: format!(
                                    "__metadata__ entry '{}' must have a string value.",
                                    mk
                                ),
                                file: file_label.into(),
                                tensor: None,
                                byte_offset: None,
                            });
                        }
                        if is_secret_like_key(&mk) {
                            findings.push(Finding {
                                rule_id: "WGD010".into(),
                                severity: Severity::Warning,
                                message: format!(
                                    "__metadata__ contains secret-like key '{}' (value suppressed).",
                                    mk
                                ),
                                file: file_label.into(),
                                tensor: None,
                                byte_offset: None,
                            });
                        }
                    }
                    if total_meta_size > opts.max_metadata_bytes {
                        findings.push(Finding {
                            rule_id: "WGD010".into(),
                            severity: Severity::Warning,
                            message: format!(
                                "__metadata__ size ~{} bytes exceeds max_metadata_bytes limit {} bytes.",
                                total_meta_size, opts.max_metadata_bytes
                            ),
                            file: file_label.into(),
                            tensor: None,
                            byte_offset: None,
                        });
                    }
                }
                _ => {
                    findings.push(Finding {
                        rule_id: "WGD010".into(),
                        severity: Severity::Warning,
                        message: "__metadata__ must be a JSON object of string values.".into(),
                        file: file_label.into(),
                        tensor: None,
                        byte_offset: None,
                    });
                }
            }
            continue;
        }

        tensor_count = tensor_count.saturating_add(1);
        let fields = match val {
            StrictValue::Object(f) => f,
            _ => {
                findings.push(Finding {
                    rule_id: "WGD003".into(),
                    severity: Severity::Error,
                    message: format!("Tensor '{}' descriptor must be a JSON object.", key),
                    file: file_label.into(),
                    tensor: Some(key),
                    byte_offset: None,
                });
                continue;
            }
        };

        let mut dtype_opt: Option<String> = None;
        let mut shape_opt: Option<&[StrictValue]> = None;
        let mut offsets_opt: Option<&[StrictValue]> = None;

        for (fk, fv) in &fields {
            match fk.as_str() {
                "dtype" => {
                    if let StrictValue::String(s) = fv {
                        dtype_opt = Some(s.clone());
                    } else {
                        findings.push(Finding {
                            rule_id: "WGD003".into(),
                            severity: Severity::Error,
                            message: format!("Tensor '{}' field 'dtype' must be a string.", key),
                            file: file_label.into(),
                            tensor: Some(key.clone()),
                            byte_offset: None,
                        });
                    }
                }
                "shape" => {
                    if let StrictValue::Array(arr) = fv {
                        shape_opt = Some(arr.as_slice());
                    } else {
                        findings.push(Finding {
                            rule_id: "WGD003".into(),
                            severity: Severity::Error,
                            message: format!("Tensor '{}' field 'shape' must be an array.", key),
                            file: file_label.into(),
                            tensor: Some(key.clone()),
                            byte_offset: None,
                        });
                    }
                }
                "data_offsets" => {
                    if let StrictValue::Array(arr) = fv {
                        offsets_opt = Some(arr.as_slice());
                    } else {
                        findings.push(Finding {
                            rule_id: "WGD003".into(),
                            severity: Severity::Error,
                            message: format!(
                                "Tensor '{}' field 'data_offsets' must be a 2-element array.",
                                key
                            ),
                            file: file_label.into(),
                            tensor: Some(key.clone()),
                            byte_offset: None,
                        });
                    }
                }
                other => {
                    findings.push(Finding {
                        rule_id: "WGD003".into(),
                        severity: Severity::Error,
                        message: format!(
                            "Tensor '{}' contains unexpected descriptor field '{}'.",
                            key, other
                        ),
                        file: file_label.into(),
                        tensor: Some(key.clone()),
                        byte_offset: None,
                    });
                }
            }
        }

        let dtype = match dtype_opt {
            Some(d) => d,
            None => {
                findings.push(Finding {
                    rule_id: "WGD003".into(),
                    severity: Severity::Error,
                    message: format!("Tensor '{}' is missing required field 'dtype'.", key),
                    file: file_label.into(),
                    tensor: Some(key),
                    byte_offset: None,
                });
                continue;
            }
        };

        let shape_arr = match shape_opt {
            Some(s) => s,
            None => {
                findings.push(Finding {
                    rule_id: "WGD003".into(),
                    severity: Severity::Error,
                    message: format!("Tensor '{}' is missing required field 'shape'.", key),
                    file: file_label.into(),
                    tensor: Some(key),
                    byte_offset: None,
                });
                continue;
            }
        };

        let offsets_arr = match offsets_opt {
            Some(o) if o.len() == 2 => o,
            _ => {
                findings.push(Finding {
                    rule_id: "WGD003".into(),
                    severity: Severity::Error,
                    message: format!(
                        "Tensor '{}' field 'data_offsets' must contain exactly 2 integers.",
                        key
                    ),
                    file: file_label.into(),
                    tensor: Some(key),
                    byte_offset: None,
                });
                continue;
            }
        };

        let mut numel: u64 = 1;
        let mut shape_ok = true;
        let mut numel_overflow = false;
        for (dim_idx, dim_val) in shape_arr.iter().enumerate() {
            match parse_u64_exact(dim_val) {
                Some(d) => match numel.checked_mul(d) {
                    Some(prod) => numel = prod,
                    None => {
                        numel_overflow = true;
                        findings.push(Finding {
                            rule_id: "WGD004".into(),
                            severity: Severity::Error,
                            message: format!(
                                "Tensor '{}' shape element count overflows u64 at dimension {}.",
                                key, dim_idx
                            ),
                            file: file_label.into(),
                            tensor: Some(key.clone()),
                            byte_offset: None,
                        });
                        break;
                    }
                },
                None => {
                    shape_ok = false;
                    findings.push(Finding {
                        rule_id: "WGD003".into(),
                        severity: Severity::Error,
                        message: format!(
                            "Tensor '{}' shape[{}] must be a non-negative u64 integer.",
                            key, dim_idx
                        ),
                        file: file_label.into(),
                        tensor: Some(key.clone()),
                        byte_offset: None,
                    });
                    break;
                }
            }
        }

        let (start, end) = match (
            parse_u64_exact(&offsets_arr[0]),
            parse_u64_exact(&offsets_arr[1]),
        ) {
            (Some(s), Some(e)) => (s, e),
            _ => {
                findings.push(Finding {
                    rule_id: "WGD003".into(),
                    severity: Severity::Error,
                    message: format!(
                        "Tensor '{}' data_offsets must be non-negative u64 integers.",
                        key
                    ),
                    file: file_label.into(),
                    tensor: Some(key),
                    byte_offset: None,
                });
                continue;
            }
        };

        let span_opt = if start > end {
            findings.push(Finding {
                rule_id: "WGD004".into(),
                severity: Severity::Error,
                message: format!(
                    "Tensor '{}' has inverted data_offsets [{}, {}] (start > end).",
                    key, start, end
                ),
                file: file_label.into(),
                tensor: Some(key.clone()),
                byte_offset: Some(data_section_start.saturating_add(start)),
            });
            None
        } else {
            Some(end - start)
        };

        let elem_bytes_opt = safetensors_elem_bytes(&dtype);
        let supported = elem_bytes_opt.is_some();
        let mut reported_bytes = 0u64;

        if let Some(elem_bytes) = elem_bytes_opt {
            if shape_ok && !numel_overflow {
                match numel.checked_mul(elem_bytes) {
                    Some(expected) => {
                        reported_bytes = expected;
                        if let Some(span) = span_opt {
                            if span != expected {
                                findings.push(Finding {
                                    rule_id: "WGD004".into(),
                                    severity: Severity::Error,
                                    message: format!(
                                        "Tensor '{}' declared span {} bytes != expected {} bytes ({} elements * {} bytes for {}).",
                                        key, span, expected, numel, elem_bytes, dtype
                                    ),
                                    file: file_label.into(),
                                    tensor: Some(key.clone()),
                                    byte_offset: Some(data_section_start.saturating_add(start)),
                                });
                            }
                        }
                    }
                    None => {
                        findings.push(Finding {
                            rule_id: "WGD004".into(),
                            severity: Severity::Error,
                            message: format!(
                                "Tensor '{}' byte size overflows u64 ({} elements * {} bytes for {}).",
                                key, numel, elem_bytes, dtype
                            ),
                            file: file_label.into(),
                            tensor: Some(key.clone()),
                            byte_offset: None,
                        });
                    }
                }
            }
        } else {
            findings.push(Finding {
                rule_id: "WGD009".into(),
                severity: Severity::Warning,
                message: format!(
                    "Tensor '{}' uses unsupported Safetensors dtype '{}'; size check skipped.",
                    key, dtype
                ),
                file: file_label.into(),
                tensor: Some(key.clone()),
                byte_offset: Some(data_section_start.saturating_add(start)),
            });
            if let Some(span) = span_opt {
                if end <= payload_size {
                    reported_bytes = span;
                }
            }
        }

        if check_align > 1 && start % check_align != 0 {
            findings.push(Finding {
                rule_id: "WGD007".into(),
                severity: Severity::Warning,
                message: format!(
                    "Tensor '{}' offset {} is not aligned to {} bytes.",
                    key, start, check_align
                ),
                file: file_label.into(),
                tensor: Some(key.clone()),
                byte_offset: Some(data_section_start.saturating_add(start)),
            });
        }

        if start > payload_size || end > payload_size {
            findings.push(Finding {
                rule_id: "WGD005".into(),
                severity: Severity::Error,
                message: format!(
                    "Tensor '{}' data_offsets [{}, {}] exceed payload size {} bytes.",
                    key, start, end, payload_size
                ),
                file: file_label.into(),
                tensor: Some(key.clone()),
                byte_offset: Some(data_section_start.saturating_add(start)),
            });
        } else if let Some(_span) = span_opt {
            intervals.push((start, end, key.clone()));
        }

        tensor_stats.push(TensorStat {
            dtype,
            params: if shape_ok && !numel_overflow {
                numel
            } else {
                0
            },
            bytes: reported_bytes,
            supported,
        });
    }

    intervals.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
    let mut max_end = 0u64;
    let mut prev_name: Option<&str> = None;

    for (start, end, name) in &intervals {
        if end == start {
            continue;
        }
        if prev_name.is_none() {
            if opts.strict && *start > 0 {
                findings.push(Finding {
                    rule_id: "WGD008".into(),
                    severity: Severity::Warning,
                    message: format!(
                        "Unexpected {} leading gap bytes before first tensor '{}'.",
                        start, name
                    ),
                    file: file_label.into(),
                    tensor: Some(name.clone()),
                    byte_offset: Some(data_section_start),
                });
            }
        } else if *start < max_end {
            findings.push(Finding {
                rule_id: "WGD006".into(),
                severity: Severity::Error,
                message: format!(
                    "Tensor '{}' range [{}, {}] overlaps previous tensor '{}' (max_end={}).",
                    name,
                    start,
                    end,
                    prev_name.unwrap_or("unknown"),
                    max_end
                ),
                file: file_label.into(),
                tensor: Some(name.clone()),
                byte_offset: Some(data_section_start.saturating_add(*start)),
            });
        } else if opts.strict && *start > max_end {
            let aligned_prev = align_up_checked(max_end, check_align).unwrap_or(max_end);
            if *start > aligned_prev {
                findings.push(Finding {
                    rule_id: "WGD008".into(),
                    severity: Severity::Warning,
                    message: format!(
                        "Unexpected gap of {} bytes between offset {} and tensor '{}' at offset {}.",
                        start - max_end,
                        max_end,
                        name,
                        start
                    ),
                    file: file_label.into(),
                    tensor: Some(name.clone()),
                    byte_offset: Some(data_section_start.saturating_add(max_end)),
                });
            }
        }
        if *end > max_end {
            max_end = *end;
            prev_name = Some(name.as_str());
        }
    }

    if opts.strict && max_end < payload_size {
        findings.push(Finding {
            rule_id: "WGD008".into(),
            severity: Severity::Warning,
            message: format!(
                "Unexpected {} trailing bytes after last tensor (max_end={}, payload_size={}).",
                payload_size - max_end,
                max_end,
                payload_size
            ),
            file: file_label.into(),
            tensor: None,
            byte_offset: Some(data_section_start.saturating_add(max_end)),
        });
    }

    let (dtype_breakdown, total_parameters, tensor_bytes, unsupported_tensor_count) =
        aggregate_dtypes(&tensor_stats);
    let budget = evaluate_budget(
        file_label,
        tensor_bytes,
        opts.budget_gib,
        opts.overhead_gib,
        &mut findings,
    );
    let clean = findings.is_empty();

    AuditReport {
        tool: TOOL_NAME.into(),
        version: TOOL_VERSION.into(),
        file: file_label.into(),
        format: FormatKind::Safetensors,
        format_version: None,
        big_endian: None,
        file_size_bytes: file_size,
        header_bytes: header_len,
        data_section_start,
        alignment_bytes: check_align,
        tensor_count,
        metadata_entry_count,
        total_parameters,
        tensor_bytes,
        unsupported_tensor_count,
        dtype_breakdown,
        budget,
        findings,
        elapsed_ms: started.elapsed().as_secs_f64() * 1000.0,
        clean,
    }
}

fn finalize_empty(
    file_label: &str,
    file_size: u64,
    header_bytes: u64,
    data_section_start: u64,
    alignment_bytes: u64,
    findings: Vec<Finding>,
    started: Instant,
) -> AuditReport {
    AuditReport {
        tool: TOOL_NAME.into(),
        version: TOOL_VERSION.into(),
        file: file_label.into(),
        format: FormatKind::Safetensors,
        format_version: None,
        big_endian: None,
        file_size_bytes: file_size,
        header_bytes,
        data_section_start,
        alignment_bytes,
        tensor_count: 0,
        metadata_entry_count: 0,
        total_parameters: 0,
        tensor_bytes: 0,
        unsupported_tensor_count: 0,
        dtype_breakdown: Vec::new(),
        budget: None,
        clean: findings.is_empty(),
        findings,
        elapsed_ms: started.elapsed().as_secs_f64() * 1000.0,
    }
}
