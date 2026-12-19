use crate::budget::{aggregate_dtypes, evaluate_budget};
use crate::model::{
    align_up_checked, AuditOptions, AuditReport, Finding, FormatKind, Severity, TensorStat,
    DEFAULT_GGUF_ALIGNMENT, DEFAULT_LARGE_ARRAY_NOTE, DEFAULT_LARGE_COUNT_NOTE,
    DEFAULT_MAX_GGUF_ARRAY_DEPTH, DEFAULT_MAX_GGUF_KV_COUNT, DEFAULT_MAX_GGUF_STRING_BYTES,
    DEFAULT_MAX_GGUF_TENSORS,
};
use crate::rules::{TOOL_NAME, TOOL_VERSION};
use std::collections::HashSet;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::time::Instant;

const GGUF_MAGIC: [u8; 4] = *b"GGUF";
const MAX_DIMS_HARD: u32 = 8;
const MAX_DIMS_NOTE: u32 = 4;

struct GgmlTypeSpec {
    name: &'static str,
    block_size: u64,
    type_size: u64,
}

// Verified directly against ggml-org/ggml include/ggml.h and src/ggml-common.h.
fn lookup_ggml_type(id: u32) -> Option<GgmlTypeSpec> {
    let spec = match id {
        0 => GgmlTypeSpec { name: "F32", block_size: 1, type_size: 4 },
        1 => GgmlTypeSpec { name: "F16", block_size: 1, type_size: 2 },
        2 => GgmlTypeSpec { name: "Q4_0", block_size: 32, type_size: 18 },
        3 => GgmlTypeSpec { name: "Q4_1", block_size: 32, type_size: 20 },
        6 => GgmlTypeSpec { name: "Q5_0", block_size: 32, type_size: 22 },
        7 => GgmlTypeSpec { name: "Q5_1", block_size: 32, type_size: 24 },
        8 => GgmlTypeSpec { name: "Q8_0", block_size: 32, type_size: 34 },
        9 => GgmlTypeSpec { name: "Q8_1", block_size: 32, type_size: 36 },
        10 => GgmlTypeSpec { name: "Q2_K", block_size: 256, type_size: 84 },
        11 => GgmlTypeSpec { name: "Q3_K", block_size: 256, type_size: 110 },
        12 => GgmlTypeSpec { name: "Q4_K", block_size: 256, type_size: 144 },
        13 => GgmlTypeSpec { name: "Q5_K", block_size: 256, type_size: 176 },
        14 => GgmlTypeSpec { name: "Q6_K", block_size: 256, type_size: 210 },
        15 => GgmlTypeSpec { name: "Q8_K", block_size: 256, type_size: 292 },
        24 => GgmlTypeSpec { name: "I8", block_size: 1, type_size: 1 },
        25 => GgmlTypeSpec { name: "I16", block_size: 1, type_size: 2 },
        26 => GgmlTypeSpec { name: "I32", block_size: 1, type_size: 4 },
        27 => GgmlTypeSpec { name: "I64", block_size: 1, type_size: 8 },
        28 => GgmlTypeSpec { name: "F64", block_size: 1, type_size: 8 },
        30 => GgmlTypeSpec { name: "BF16", block_size: 1, type_size: 2 },
        _ => return None,
    };
    Some(spec)
}

fn scalar_size(vtype: u32) -> Option<u64> {
    match vtype {
        0 | 1 | 7 => Some(1),  // UINT8, INT8, BOOL
        2 | 3 => Some(2),      // UINT16, INT16
        4 | 5 | 6 => Some(4),  // UINT32, INT32, FLOAT32
        10 | 11 | 12 => Some(8), // UINT64, INT64, FLOAT64
        _ => None,
    }
}

struct BoundedReader<'a> {
    file: &'a mut File,
    pos: u64,
    limit: u64,
    file_size: u64,
    big_endian: bool,
}

#[derive(Debug)]
enum ReadErr {
    HeaderLimit(u64),
    UnexpectedEof(u64),
    Io(String),
}

impl<'a> BoundedReader<'a> {
    fn new(file: &'a mut File, max_header_bytes: u64, file_size: u64) -> Self {
        Self {
            file,
            pos: 0,
            limit: max_header_bytes,
            file_size,
            big_endian: false,
        }
    }

    fn ensure(&self, len: u64) -> Result<(), ReadErr> {
        let end = self
            .pos
            .checked_add(len)
            .ok_or(ReadErr::HeaderLimit(self.pos))?;
        if end > self.limit {
            return Err(ReadErr::HeaderLimit(self.pos));
        }
        if end > self.file_size {
            return Err(ReadErr::UnexpectedEof(self.pos));
        }
        Ok(())
    }

    fn read_bytes(&mut self, len: usize) -> Result<Vec<u8>, ReadErr> {
        self.ensure(len as u64)?;
        let mut buf = vec![0u8; len];
        self.file
            .read_exact(&mut buf)
            .map_err(|e| ReadErr::Io(e.to_string()))?;
        self.pos += len as u64;
        Ok(buf)
    }

    fn skip(&mut self, len: u64) -> Result<(), ReadErr> {
        self.ensure(len)?;
        let next = self.pos + len;
        self.file
            .seek(SeekFrom::Start(next))
            .map_err(|e| ReadErr::Io(e.to_string()))?;
        self.pos = next;
        Ok(())
    }

    fn read_u8(&mut self) -> Result<u8, ReadErr> {
        Ok(self.read_bytes(1)?[0])
    }

    fn read_u16(&mut self) -> Result<u16, ReadErr> {
        let b: [u8; 2] = self.read_bytes(2)?.try_into().unwrap();
        Ok(if self.big_endian {
            u16::from_be_bytes(b)
        } else {
            u16::from_le_bytes(b)
        })
    }

    fn read_u32(&mut self) -> Result<u32, ReadErr> {
        let b: [u8; 4] = self.read_bytes(4)?.try_into().unwrap();
        Ok(if self.big_endian {
            u32::from_be_bytes(b)
        } else {
            u32::from_le_bytes(b)
        })
    }

    fn read_u64(&mut self) -> Result<u64, ReadErr> {
        let b: [u8; 8] = self.read_bytes(8)?.try_into().unwrap();
        Ok(if self.big_endian {
            u64::from_be_bytes(b)
        } else {
            u64::from_le_bytes(b)
        })
    }

    fn read_string(&mut self, max_str_bytes: u64) -> Result<(String, u64), ReadErr> {
        let len_offset = self.pos;
        let len = self.read_u64()?;
        if len > max_str_bytes {
            return Err(ReadErr::HeaderLimit(len_offset));
        }
        self.ensure(len)?;
        let raw = self.read_bytes(len as usize)?;
        match String::from_utf8(raw) {
            Ok(s) => Ok((s, len_offset)),
            Err(_) => Ok(("__INVALID_UTF8__".into(), u64::MAX)),
        }
    }
}

fn push_read_err(file_label: &str, err: ReadErr, context: &str, findings: &mut Vec<Finding>) {
    match err {
        ReadErr::HeaderLimit(off) => findings.push(Finding {
            rule_id: "WGD001".into(),
            severity: Severity::Error,
            message: format!("GGUF header exceeded safety limit while reading {}.", context),
            file: file_label.into(),
            tensor: None,
            byte_offset: Some(off),
        }),
        ReadErr::UnexpectedEof(off) => findings.push(Finding {
            rule_id: "WGD001".into(),
            severity: Severity::Error,
            message: format!("Truncated GGUF header while reading {}.", context),
            file: file_label.into(),
            tensor: None,
            byte_offset: Some(off),
        }),
        ReadErr::Io(msg) => findings.push(Finding {
            rule_id: "WGD001".into(),
            severity: Severity::Error,
            message: format!("I/O error while reading {}: {}.", context, msg),
            file: file_label.into(),
            tensor: None,
            byte_offset: None,
        }),
    }
}

fn parse_kv_value(
    reader: &mut BoundedReader<'_>,
    file_label: &str,
    key: &str,
    vtype: u32,
    depth: usize,
    findings: &mut Vec<Finding>,
) -> Result<Option<u64>, ()> {
    let is_alignment = key == "general.alignment";
    match vtype {
        0 => {
            let v = reader.read_u8().map_err(|e| push_read_err(file_label, e, "uint8 metadata", findings))?;
            Ok(if is_alignment { Some(v as u64) } else { None })
        }
        1 => {
            let v = reader.read_u8().map_err(|e| push_read_err(file_label, e, "int8 metadata", findings))? as i8;
            if is_alignment && v <= 0 {
                findings.push(Finding {
                    rule_id: "WGD003".into(),
                    severity: Severity::Error,
                    message: format!("Invalid general.alignment value {} (must be power of two >= 1).", v),
                    file: file_label.into(),
                    tensor: None,
                    byte_offset: Some(reader.pos.saturating_sub(1)),
                });
                Ok(None)
            } else {
                Ok(if is_alignment { Some(v as u64) } else { None })
            }
        }
        2 => {
            let v = reader.read_u16().map_err(|e| push_read_err(file_label, e, "uint16 metadata", findings))?;
            Ok(if is_alignment { Some(v as u64) } else { None })
        }
        3 => {
            let v = reader.read_u16().map_err(|e| push_read_err(file_label, e, "int16 metadata", findings))? as i16;
            if is_alignment && v <= 0 {
                findings.push(Finding {
                    rule_id: "WGD003".into(),
                    severity: Severity::Error,
                    message: format!("Invalid general.alignment value {} (must be power of two >= 1).", v),
                    file: file_label.into(),
                    tensor: None,
                    byte_offset: Some(reader.pos.saturating_sub(2)),
                });
                Ok(None)
            } else {
                Ok(if is_alignment { Some(v as u64) } else { None })
            }
        }
        4 => {
            let v = reader.read_u32().map_err(|e| push_read_err(file_label, e, "uint32 metadata", findings))?;
            Ok(if is_alignment { Some(v as u64) } else { None })
        }
        5 => {
            let v = reader.read_u32().map_err(|e| push_read_err(file_label, e, "int32 metadata", findings))? as i32;
            if is_alignment && v <= 0 {
                findings.push(Finding {
                    rule_id: "WGD003".into(),
                    severity: Severity::Error,
                    message: format!("Invalid general.alignment value {} (must be power of two >= 1).", v),
                    file: file_label.into(),
                    tensor: None,
                    byte_offset: Some(reader.pos.saturating_sub(4)),
                });
                Ok(None)
            } else {
                Ok(if is_alignment { Some(v as u64) } else { None })
            }
        }
        6 => {
            reader.skip(4).map_err(|e| push_read_err(file_label, e, "float32 metadata", findings))?;
            Ok(None)
        }
        7 => {
            let off = reader.pos;
            let b = reader.read_u8().map_err(|e| push_read_err(file_label, e, "bool metadata", findings))?;
            if b > 1 {
                findings.push(Finding {
                    rule_id: "WGD003".into(),
                    severity: Severity::Error,
                    message: format!("Metadata key '{}' has invalid bool byte {} (must be 0 or 1).", key, b),
                    file: file_label.into(),
                    tensor: None,
                    byte_offset: Some(off),
                });
            }
            Ok(None)
        }
        8 => {
            let str_off = reader.pos;
            let len = reader.read_u64().map_err(|e| push_read_err(file_label, e, "string length", findings))?;
            if len > DEFAULT_MAX_GGUF_STRING_BYTES {
                findings.push(Finding {
                    rule_id: "WGD001".into(),
                    severity: Severity::Error,
                    message: format!(
                        "Metadata key '{}' string length {} exceeds limit {} bytes.",
                        key, len, DEFAULT_MAX_GGUF_STRING_BYTES
                    ),
                    file: file_label.into(),
                    tensor: None,
                    byte_offset: Some(str_off),
                });
                return Err(());
            }
            if len <= 1024 * 1024 {
                let raw = reader.read_bytes(len as usize).map_err(|e| push_read_err(file_label, e, "string value", findings))?;
                if std::str::from_utf8(&raw).is_err() {
                    findings.push(Finding {
                        rule_id: "WGD002".into(),
                        severity: Severity::Error,
                        message: format!("Metadata key '{}' string value is invalid UTF-8.", key),
                        file: file_label.into(),
                        tensor: None,
                        byte_offset: Some(str_off),
                    });
                }
            } else {
                // Validate chunked UTF-8 without retaining full buffer? Keep bounded skip for >1 MiB strings.
                reader.skip(len).map_err(|e| push_read_err(file_label, e, "large string value", findings))?;
            }
            Ok(None)
        }
        9 => {
            let arr_off = reader.pos;
            if depth >= DEFAULT_MAX_GGUF_ARRAY_DEPTH {
                findings.push(Finding {
                    rule_id: "WGD002".into(),
                    severity: Severity::Error,
                    message: format!(
                        "Metadata key '{}' array nesting exceeds maximum depth {}.",
                        key, DEFAULT_MAX_GGUF_ARRAY_DEPTH
                    ),
                    file: file_label.into(),
                    tensor: None,
                    byte_offset: Some(arr_off),
                });
                return Err(());
            }
            let elem_type = reader.read_u32().map_err(|e| push_read_err(file_label, e, "array elem_type", findings))?;
            let elem_count = reader.read_u64().map_err(|e| push_read_err(file_label, e, "array length", findings))?;
            if elem_count > DEFAULT_LARGE_ARRAY_NOTE && depth == 0 {
                findings.push(Finding {
                    rule_id: "WGD012".into(),
                    severity: Severity::Note,
                    message: format!(
                        "Metadata key '{}' contains a large array ({} elements).",
                        key, elem_count
                    ),
                    file: file_label.into(),
                    tensor: None,
                    byte_offset: Some(arr_off),
                });
            }
            if elem_type == 7 {
                // Validate bool bytes in bounded chunks
                if elem_count > reader.limit - reader.pos || elem_count > reader.file_size - reader.pos {
                    push_read_err(file_label, ReadErr::HeaderLimit(arr_off), "bool array", findings);
                    return Err(());
                }
                let mut remaining = elem_count;
                while remaining > 0 {
                    let chunk = remaining.min(65536) as usize;
                    let base = reader.pos;
                    let bytes = reader.read_bytes(chunk).map_err(|e| push_read_err(file_label, e, "bool array", findings))?;
                    remaining -= chunk as u64;
                    if let Some((idx, &val)) = bytes.iter().enumerate().find(|(_, &b)| b > 1) {
                        findings.push(Finding {
                            rule_id: "WGD003".into(),
                            severity: Severity::Error,
                            message: format!(
                                "Metadata key '{}' bool array contains invalid byte {}.",
                                key, val
                            ),
                            file: file_label.into(),
                            tensor: None,
                            byte_offset: Some(base + idx as u64),
                        });
                        break;
                    }
                }
                if remaining > 0 {
                    reader.skip(remaining).map_err(|e| push_read_err(file_label, e, "bool array tail", findings))?;
                }
            } else if let Some(sz) = scalar_size(elem_type) {
                let total = match elem_count.checked_mul(sz) {
                    Some(v) => v,
                    None => {
                        findings.push(Finding {
                            rule_id: "WGD004".into(),
                            severity: Severity::Error,
                            message: format!(
                                "Metadata key '{}' array byte length overflows u64.",
                                key
                            ),
                            file: file_label.into(),
                            tensor: None,
                            byte_offset: Some(arr_off),
                        });
                        return Err(());
                    }
                };
                reader.skip(total).map_err(|e| push_read_err(file_label, e, "scalar array", findings))?;
            } else if elem_type == 8 || elem_type == 9 {
                let remaining_budget = reader.limit.min(reader.file_size).saturating_sub(reader.pos);
                let min_elem_bytes = 8u64;
                if elem_count > remaining_budget / min_elem_bytes {
                    findings.push(Finding {
                        rule_id: "WGD001".into(),
                        severity: Severity::Error,
                        message: format!(
                            "Metadata key '{}' array count {} exceeds remaining bounded header bytes.",
                            key, elem_count
                        ),
                        file: file_label.into(),
                        tensor: None,
                        byte_offset: Some(arr_off),
                    });
                    return Err(());
                }
                for _ in 0..elem_count {
                    let _ = parse_kv_value(reader, file_label, key, elem_type, depth + 1, findings)?;
                }
            } else {
                findings.push(Finding {
                    rule_id: "WGD003".into(),
                    severity: Severity::Error,
                    message: format!(
                        "Metadata key '{}' array uses unknown value type {}.",
                        key, elem_type
                    ),
                    file: file_label.into(),
                    tensor: None,
                    byte_offset: Some(arr_off),
                });
                return Err(());
            }
            Ok(None)
        }
        10 => {
            let v = reader.read_u64().map_err(|e| push_read_err(file_label, e, "uint64 metadata", findings))?;
            Ok(if is_alignment { Some(v) } else { None })
        }
        11 => {
            let v = reader.read_u64().map_err(|e| push_read_err(file_label, e, "int64 metadata", findings))? as i64;
            if is_alignment && v <= 0 {
                findings.push(Finding {
                    rule_id: "WGD003".into(),
                    severity: Severity::Error,
                    message: format!("Invalid general.alignment value {} (must be power of two >= 1).", v),
                    file: file_label.into(),
                    tensor: None,
                    byte_offset: Some(reader.pos.saturating_sub(8)),
                });
                Ok(None)
            } else {
                Ok(if is_alignment { Some(v as u64) } else { None })
            }
        }
        12 => {
            reader.skip(8).map_err(|e| push_read_err(file_label, e, "float64 metadata", findings))?;
            Ok(None)
        }
        other => {
            findings.push(Finding {
                rule_id: "WGD003".into(),
                severity: Severity::Error,
                message: format!(
                    "Metadata key '{}' uses unknown GGUF value type {}.",
                    key, other
                ),
                file: file_label.into(),
                tensor: None,
                byte_offset: Some(reader.pos),
            });
            Err(())
        }
    }
}

pub fn audit_gguf(
    file: &mut File,
    file_label: &str,
    file_size: u64,
    opts: &AuditOptions,
    started: Instant,
) -> AuditReport {
    let mut findings = Vec::new();
    let user_align = match opts.align {
        Some(a) if a >= 1 && a.is_power_of_two() => Some(a),
        Some(a) => {
            findings.push(Finding {
                rule_id: "WGD003".into(),
                severity: Severity::Error,
                message: format!("Invalid --align value {} (must be a power of two >= 1).", a),
                file: file_label.into(),
                tensor: None,
                byte_offset: None,
            });
            None
        }
        None => None,
    };

    let mut reader = BoundedReader::new(file, opts.max_header_bytes, file_size);
    if file_size < 24 {
        findings.push(Finding {
            rule_id: "WGD001".into(),
            severity: Severity::Error,
            message: format!(
                "Truncated GGUF header: file size {} bytes < 24-byte fixed header.",
                file_size
            ),
            file: file_label.into(),
            tensor: None,
            byte_offset: Some(0),
        });
        return finalize_empty(
            file_label,
            file_size,
            None,
            None,
            0,
            0,
            user_align.unwrap_or(DEFAULT_GGUF_ALIGNMENT),
            findings,
            started,
        );
    }

    let magic = match reader.read_bytes(4) {
        Ok(b) => b,
        Err(e) => {
            push_read_err(file_label, e, "magic", &mut findings);
            return finalize_empty(
                file_label,
                file_size,
                None,
                None,
                reader.pos,
                0,
                DEFAULT_GGUF_ALIGNMENT,
                findings,
                started,
            );
        }
    };
    if magic != GGUF_MAGIC {
        findings.push(Finding {
            rule_id: "WGD001".into(),
            severity: Severity::Error,
            message: "Invalid GGUF magic bytes (expected 'GGUF').".into(),
            file: file_label.into(),
            tensor: None,
            byte_offset: Some(0),
        });
        return finalize_empty(
            file_label,
            file_size,
            None,
            None,
            reader.pos,
            0,
            DEFAULT_GGUF_ALIGNMENT,
            findings,
            started,
        );
    }

    let ver_bytes: [u8; 4] = match reader.read_bytes(4) {
        Ok(b) => b.try_into().unwrap(),
        Err(e) => {
            push_read_err(file_label, e, "version", &mut findings);
            return finalize_empty(
                file_label,
                file_size,
                None,
                None,
                reader.pos,
                0,
                DEFAULT_GGUF_ALIGNMENT,
                findings,
                started,
            );
        }
    };
    let ver_le = u32::from_le_bytes(ver_bytes);
    let ver_be = u32::from_be_bytes(ver_bytes);
    let (format_version, big_endian) = if ver_le == 2 || ver_le == 3 {
        (ver_le, false)
    } else if ver_be == 3 {
        (ver_be, true)
    } else {
        findings.push(Finding {
            rule_id: "WGD001".into(),
            severity: Severity::Error,
            message: format!(
                "Unsupported GGUF version {} (expected v2 or v3).",
                ver_le
            ),
            file: file_label.into(),
            tensor: None,
            byte_offset: Some(4),
        });
        return finalize_empty(
            file_label,
            file_size,
            Some(ver_le),
            None,
            reader.pos,
            0,
            DEFAULT_GGUF_ALIGNMENT,
            findings,
            started,
        );
    };
    reader.big_endian = big_endian;

    let tensor_count = match reader.read_u64() {
        Ok(v) => v,
        Err(e) => {
            push_read_err(file_label, e, "tensor_count", &mut findings);
            return finalize_empty(
                file_label,
                file_size,
                Some(format_version),
                Some(big_endian),
                reader.pos,
                0,
                DEFAULT_GGUF_ALIGNMENT,
                findings,
                started,
            );
        }
    };
    let kv_count = match reader.read_u64() {
        Ok(v) => v,
        Err(e) => {
            push_read_err(file_label, e, "metadata_kv_count", &mut findings);
            return finalize_empty(
                file_label,
                file_size,
                Some(format_version),
                Some(big_endian),
                reader.pos,
                0,
                DEFAULT_GGUF_ALIGNMENT,
                findings,
                started,
            );
        }
    };

    if tensor_count > DEFAULT_MAX_GGUF_TENSORS {
        findings.push(Finding {
            rule_id: "WGD001".into(),
            severity: Severity::Error,
            message: format!(
                "GGUF tensor_count {} exceeds safety cap {} (allocation-bomb guard).",
                tensor_count, DEFAULT_MAX_GGUF_TENSORS
            ),
            file: file_label.into(),
            tensor: None,
            byte_offset: Some(8),
        });
        return finalize_empty(
            file_label,
            file_size,
            Some(format_version),
            Some(big_endian),
            reader.pos,
            0,
            DEFAULT_GGUF_ALIGNMENT,
            findings,
            started,
        );
    }

    if kv_count > DEFAULT_MAX_GGUF_KV_COUNT {
        findings.push(Finding {
            rule_id: "WGD001".into(),
            severity: Severity::Error,
            message: format!(
                "GGUF metadata_kv_count {} exceeds safety cap {} (allocation-bomb guard).",
                kv_count, DEFAULT_MAX_GGUF_KV_COUNT
            ),
            file: file_label.into(),
            tensor: None,
            byte_offset: Some(16),
        });
        return finalize_empty(
            file_label,
            file_size,
            Some(format_version),
            Some(big_endian),
            reader.pos,
            0,
            DEFAULT_GGUF_ALIGNMENT,
            findings,
            started,
        );
    }

    if tensor_count > DEFAULT_LARGE_COUNT_NOTE || kv_count > DEFAULT_LARGE_COUNT_NOTE {
        findings.push(Finding {
            rule_id: "WGD012".into(),
            severity: Severity::Note,
            message: format!(
                "High GGUF header counts detected (tensor_count={}, metadata_kv_count={}).",
                tensor_count, kv_count
            ),
            file: file_label.into(),
            tensor: None,
            byte_offset: Some(8),
        });
    }

    let mut seen_kv_keys = HashSet::new();
    let mut data_alignment = DEFAULT_GGUF_ALIGNMENT;
    let mut kv_ok = true;
    let mut parsed_kv_count = 0u64;

    for _ in 0..kv_count {
        let (key, key_off) = match reader.read_string(DEFAULT_MAX_GGUF_STRING_BYTES) {
            Ok(v) => v,
            Err(e) => {
                push_read_err(file_label, e, "metadata key", &mut findings);
                kv_ok = false;
                break;
            }
        };
        if key_off == u64::MAX {
            findings.push(Finding {
                rule_id: "WGD002".into(),
                severity: Severity::Error,
                message: "GGUF metadata key is not valid UTF-8.".into(),
                file: file_label.into(),
                tensor: None,
                byte_offset: Some(reader.pos),
            });
        } else if key.is_empty() {
            findings.push(Finding {
                rule_id: "WGD003".into(),
                severity: Severity::Error,
                message: "GGUF metadata contains an empty key name.".into(),
                file: file_label.into(),
                tensor: None,
                byte_offset: Some(key_off),
            });
        } else if !seen_kv_keys.insert(key.clone()) {
            findings.push(Finding {
                rule_id: "WGD002".into(),
                severity: Severity::Error,
                message: format!("Duplicate GGUF metadata key '{}'.", key),
                file: file_label.into(),
                tensor: None,
                byte_offset: Some(key_off),
            });
        }

        let vtype_off = reader.pos;
        let vtype = match reader.read_u32() {
            Ok(v) => v,
            Err(e) => {
                push_read_err(file_label, e, "metadata value type", &mut findings);
                kv_ok = false;
                break;
            }
        };
        let is_alignment = key == "general.alignment";
        if is_alignment && !matches!(vtype, 0 | 1 | 2 | 3 | 4 | 5 | 10 | 11) {
            findings.push(Finding {
                rule_id: "WGD003".into(),
                severity: Severity::Error,
                message: format!(
                    "general.alignment metadata key must be an integer type, got type ID {}.",
                    vtype
                ),
                file: file_label.into(),
                tensor: None,
                byte_offset: Some(vtype_off),
            });
        }

        match parse_kv_value(&mut reader, file_label, &key, vtype, 0, &mut findings) {
            Ok(Some(align_val)) if is_alignment => {
                if align_val == 0 || !align_val.is_power_of_two() {
                    findings.push(Finding {
                        rule_id: "WGD003".into(),
                        severity: Severity::Error,
                        message: format!(
                            "Invalid general.alignment value {} (must be a power of two >= 1).",
                            align_val
                        ),
                        file: file_label.into(),
                        tensor: None,
                        byte_offset: Some(vtype_off),
                    });
                } else {
                    data_alignment = align_val;
                }
            }
            Ok(_) => {}
            Err(()) => {
                kv_ok = false;
                break;
            }
        }
        parsed_kv_count += 1;
    }

    let check_align = user_align.unwrap_or(data_alignment);
    let mut seen_tensors = HashSet::new();
    let mut parsed_tensors: Vec<(String, u64, Option<u64>, bool, String, u64)> = Vec::new();
    let mut tensor_stats = Vec::new();

    if kv_ok {
        for _ in 0..tensor_count {
            let (name, name_off) = match reader.read_string(DEFAULT_MAX_GGUF_STRING_BYTES) {
                Ok(v) => v,
                Err(e) => {
                    push_read_err(file_label, e, "tensor name", &mut findings);
                    break;
                }
            };
            if name_off == u64::MAX {
                findings.push(Finding {
                    rule_id: "WGD002".into(),
                    severity: Severity::Error,
                    message: "GGUF tensor name is not valid UTF-8.".into(),
                    file: file_label.into(),
                    tensor: None,
                    byte_offset: Some(reader.pos),
                });
            } else if name.is_empty() {
                findings.push(Finding {
                    rule_id: "WGD003".into(),
                    severity: Severity::Error,
                    message: "GGUF tensor descriptor has empty name.".into(),
                    file: file_label.into(),
                    tensor: None,
                    byte_offset: Some(name_off),
                });
            } else if !seen_tensors.insert(name.clone()) {
                findings.push(Finding {
                    rule_id: "WGD002".into(),
                    severity: Severity::Error,
                    message: format!("Duplicate GGUF tensor name '{}'.", name),
                    file: file_label.into(),
                    tensor: Some(name.clone()),
                    byte_offset: Some(name_off),
                });
            }

            let dims_off = reader.pos;
            let n_dims = match reader.read_u32() {
                Ok(v) => v,
                Err(e) => {
                    push_read_err(file_label, e, "tensor n_dims", &mut findings);
                    break;
                }
            };
            if n_dims > MAX_DIMS_HARD {
                findings.push(Finding {
                    rule_id: "WGD003".into(),
                    severity: Severity::Error,
                    message: format!(
                        "Tensor '{}' n_dims {} exceeds safety cap {}.",
                        name, n_dims, MAX_DIMS_HARD
                    ),
                    file: file_label.into(),
                    tensor: Some(name),
                    byte_offset: Some(dims_off),
                });
                break;
            }
            if n_dims > MAX_DIMS_NOTE {
                findings.push(Finding {
                    rule_id: "WGD012".into(),
                    severity: Severity::Note,
                    message: format!(
                        "Tensor '{}' has rank {} (>4, typical ggml limit).",
                        name, n_dims
                    ),
                    file: file_label.into(),
                    tensor: Some(name.clone()),
                    byte_offset: Some(dims_off),
                });
            }

            let mut dims = Vec::with_capacity(n_dims as usize);
            let mut numel: u64 = 1;
            let mut numel_overflow = false;
            let mut dim_read_failed = false;
            for d_idx in 0..n_dims {
                let d = match reader.read_u64() {
                    Ok(v) => v,
                    Err(e) => {
                        push_read_err(file_label, e, "tensor dimension", &mut findings);
                        dim_read_failed = true;
                        break;
                    }
                };
                dims.push(d);
                if !numel_overflow {
                    match numel.checked_mul(d) {
                        Some(p) => numel = p,
                        None => {
                            numel_overflow = true;
                            findings.push(Finding {
                                rule_id: "WGD004".into(),
                                severity: Severity::Error,
                                message: format!(
                                    "Tensor '{}' element count overflows u64 at dimension {}.",
                                    name, d_idx
                                ),
                                file: file_label.into(),
                                tensor: Some(name.clone()),
                                byte_offset: Some(dims_off),
                            });
                        }
                    }
                }
            }
            if dim_read_failed {
                break;
            }

            let type_id = match reader.read_u32() {
                Ok(v) => v,
                Err(e) => {
                    push_read_err(file_label, e, "tensor ggml_type", &mut findings);
                    break;
                }
            };
            let rel_offset = match reader.read_u64() {
                Ok(v) => v,
                Err(e) => {
                    push_read_err(file_label, e, "tensor offset", &mut findings);
                    break;
                }
            };

            let (dtype_name, byte_len_opt, supported) = match lookup_ggml_type(type_id) {
                Some(spec) => {
                    if numel_overflow {
                        (spec.name.to_owned(), None, true)
                    } else if spec.block_size > 1 {
                        let inner = dims.first().copied().unwrap_or(1);
                        if inner % spec.block_size != 0 || numel % spec.block_size != 0 {
                            findings.push(Finding {
                                rule_id: "WGD004".into(),
                                severity: Severity::Error,
                                message: format!(
                                    "Tensor '{}' ({}) innermost dim {} / numel {} is not divisible by block_size {}.",
                                    name, spec.name, inner, numel, spec.block_size
                                ),
                                file: file_label.into(),
                                tensor: Some(name.clone()),
                                byte_offset: Some(dims_off),
                            });
                            (spec.name.to_owned(), None, true)
                        } else {
                            let blocks = numel / spec.block_size;
                            match blocks.checked_mul(spec.type_size) {
                                Some(sz) => (spec.name.to_owned(), Some(sz), true),
                                None => {
                                    findings.push(Finding {
                                        rule_id: "WGD004".into(),
                                        severity: Severity::Error,
                                        message: format!(
                                            "Tensor '{}' ({}) byte size overflows u64.",
                                            name, spec.name
                                        ),
                                        file: file_label.into(),
                                        tensor: Some(name.clone()),
                                        byte_offset: Some(dims_off),
                                    });
                                    (spec.name.to_owned(), None, true)
                                }
                            }
                        }
                    } else {
                        match numel.checked_mul(spec.type_size) {
                            Some(sz) => (spec.name.to_owned(), Some(sz), true),
                            None => {
                                findings.push(Finding {
                                    rule_id: "WGD004".into(),
                                    severity: Severity::Error,
                                    message: format!(
                                        "Tensor '{}' ({}) byte size overflows u64.",
                                        name, spec.name
                                    ),
                                    file: file_label.into(),
                                    tensor: Some(name.clone()),
                                    byte_offset: Some(dims_off),
                                });
                                (spec.name.to_owned(), None, true)
                            }
                        }
                    }
                }
                None => {
                    findings.push(Finding {
                        rule_id: "WGD009".into(),
                        severity: Severity::Warning,
                        message: format!(
                            "Tensor '{}' uses unsupported ggml_type ID {}; payload size not guessed.",
                            name, type_id
                        ),
                        file: file_label.into(),
                        tensor: Some(name.clone()),
                        byte_offset: Some(dims_off),
                    });
                    (format!("UNKNOWN_{}", type_id), None, false)
                }
            };

            parsed_tensors.push((
                name,
                rel_offset,
                byte_len_opt,
                supported,
                dtype_name,
                if numel_overflow { 0 } else { numel },
            ));
        }
    }

    let header_end = reader.pos;
    let data_section_start = match align_up_checked(header_end, data_alignment) {
        Some(v) => v,
        None => {
            findings.push(Finding {
                rule_id: "WGD004".into(),
                severity: Severity::Error,
                message: "GGUF aligned data_section_start overflows u64.".into(),
                file: file_label.into(),
                tensor: None,
                byte_offset: Some(header_end),
            });
            header_end
        }
    };

    if data_section_start > file_size && tensor_count > 0 {
        findings.push(Finding {
            rule_id: "WGD005".into(),
            severity: Severity::Error,
            message: format!(
                "GGUF aligned data section start {} exceeds file size {} bytes.",
                data_section_start, file_size
            ),
            file: file_label.into(),
            tensor: None,
            byte_offset: Some(header_end),
        });
    }

    let mut intervals: Vec<(u64, u64, String)> = Vec::new();
    for (name, rel_offset, byte_len_opt, supported, dtype_name, params) in parsed_tensors {
        if check_align > 1 && rel_offset % check_align != 0 {
            findings.push(Finding {
                rule_id: "WGD007".into(),
                severity: Severity::Warning,
                message: format!(
                    "Tensor '{}' relative offset {} is not aligned to {} bytes.",
                    name, rel_offset, check_align
                ),
                file: file_label.into(),
                tensor: Some(name.clone()),
                byte_offset: Some(data_section_start.saturating_add(rel_offset)),
            });
        }

        let abs_start = match data_section_start.checked_add(rel_offset) {
            Some(v) => v,
            None => {
                findings.push(Finding {
                    rule_id: "WGD004".into(),
                    severity: Severity::Error,
                    message: format!(
                        "Tensor '{}' absolute offset overflows u64 (data_start={}, offset={}).",
                        name, data_section_start, rel_offset
                    ),
                    file: file_label.into(),
                    tensor: Some(name.clone()),
                    byte_offset: Some(data_section_start),
                });
                tensor_stats.push(TensorStat {
                    dtype: dtype_name,
                    params,
                    bytes: 0,
                    supported,
                });
                continue;
            }
        };

        if let Some(byte_len) = byte_len_opt {
            match abs_start.checked_add(byte_len) {
                Some(abs_end) => {
                    if abs_end > file_size {
                        findings.push(Finding {
                            rule_id: "WGD005".into(),
                            severity: Severity::Error,
                            message: format!(
                                "Tensor '{}' range [{}, {}] exceeds file size {} bytes.",
                                name, abs_start, abs_end, file_size
                            ),
                            file: file_label.into(),
                            tensor: Some(name.clone()),
                            byte_offset: Some(abs_start),
                        });
                    } else {
                        intervals.push((abs_start, abs_end, name));
                    }
                }
                None => {
                    findings.push(Finding {
                        rule_id: "WGD004".into(),
                        severity: Severity::Error,
                        message: format!(
                            "Tensor '{}' end offset overflows u64 (abs_start={}, byte_len={}).",
                            name, abs_start, byte_len
                        ),
                        file: file_label.into(),
                        tensor: Some(name.clone()),
                        byte_offset: Some(abs_start),
                    });
                }
            }
            tensor_stats.push(TensorStat {
                dtype: dtype_name,
                params,
                bytes: byte_len,
                supported,
            });
        } else {
            if abs_start > file_size {
                findings.push(Finding {
                    rule_id: "WGD005".into(),
                    severity: Severity::Error,
                    message: format!(
                        "Tensor '{}' start offset {} exceeds file size {} bytes.",
                        name, abs_start, file_size
                    ),
                    file: file_label.into(),
                    tensor: Some(name),
                    byte_offset: Some(abs_start),
                });
            }
            tensor_stats.push(TensorStat {
                dtype: dtype_name,
                params,
                bytes: 0,
                supported,
            });
        }
    }

    intervals.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
    let mut max_end = data_section_start;
    let mut prev_name: Option<&str> = None;
    for (start, end, name) in &intervals {
        if end == start {
            continue;
        }
        if prev_name.is_none() {
            if opts.strict && *start > data_section_start {
                findings.push(Finding {
                    rule_id: "WGD008".into(),
                    severity: Severity::Warning,
                    message: format!(
                        "Unexpected {} leading gap bytes before first tensor '{}'.",
                        start - data_section_start,
                        name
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
                byte_offset: Some(*start),
            });
        } else if opts.strict && *start > max_end {
            let rel_end = max_end.saturating_sub(data_section_start);
            let aligned_rel = align_up_checked(rel_end, data_alignment).unwrap_or(rel_end);
            let aligned_abs = data_section_start.saturating_add(aligned_rel);
            if *start > aligned_abs {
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
                    byte_offset: Some(max_end),
                });
            }
        }
        if *end > max_end {
            max_end = *end;
            prev_name = Some(name.as_str());
        }
    }

    if opts.strict && prev_name.is_some() && max_end < file_size {
        findings.push(Finding {
            rule_id: "WGD008".into(),
            severity: Severity::Warning,
            message: format!(
                "Unexpected {} trailing bytes after last tensor (max_end={}, file_size={}).",
                file_size - max_end,
                max_end,
                file_size
            ),
            file: file_label.into(),
            tensor: None,
            byte_offset: Some(max_end),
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
        format: FormatKind::Gguf,
        format_version: Some(format_version),
        big_endian: Some(big_endian),
        file_size_bytes: file_size,
        header_bytes: header_end,
        data_section_start,
        alignment_bytes: check_align,
        tensor_count: parsed_tensors_count(&tensor_stats),
        metadata_entry_count: parsed_kv_count,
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

fn parsed_tensors_count(stats: &[TensorStat]) -> u64 {
    stats.len() as u64
}

#[allow(clippy::too_many_arguments)]
fn finalize_empty(
    file_label: &str,
    file_size: u64,
    format_version: Option<u32>,
    big_endian: Option<bool>,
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
        format: FormatKind::Gguf,
        format_version,
        big_endian,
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
