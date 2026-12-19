use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub const DEFAULT_MAX_HEADER_BYTES: u64 = 128 * 1024 * 1024;
pub const DEFAULT_MAX_METADATA_BYTES: u64 = 4 * 1024 * 1024;
pub const DEFAULT_MAX_GGUF_TENSORS: u64 = 1_000_000;
pub const DEFAULT_MAX_GGUF_KV_COUNT: u64 = 500_000;
pub const DEFAULT_MAX_GGUF_STRING_BYTES: u64 = 16 * 1024 * 1024;
pub const DEFAULT_MAX_GGUF_ARRAY_DEPTH: usize = 8;
pub const DEFAULT_LARGE_COUNT_NOTE: u64 = 100_000;
pub const DEFAULT_LARGE_ARRAY_NOTE: u64 = 65_536;
pub const DEFAULT_GGUF_ALIGNMENT: u64 = 32;
pub const GIB: f64 = 1024.0 * 1024.0 * 1024.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Severity {
    Error,
    Warning,
    Note,
}

impl Severity {
    pub fn sarif_level(self) -> &'static str {
        match self {
            Severity::Error => "error",
            Severity::Warning => "warning",
            Severity::Note => "note",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum FormatKind {
    Safetensors,
    Gguf,
    Unknown,
}

impl FormatKind {
    pub fn as_str(self) -> &'static str {
        match self {
            FormatKind::Safetensors => "safetensors",
            FormatKind::Gguf => "gguf",
            FormatKind::Unknown => "unknown",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RuleDef {
    pub id: String,
    pub name: String,
    pub severity: Severity,
    pub short_description: String,
    pub help: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Finding {
    pub rule_id: String,
    pub severity: Severity,
    pub message: String,
    pub file: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tensor: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub byte_offset: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct DtypeBreakdown {
    pub dtype: String,
    pub tensor_count: u64,
    pub parameter_count: u64,
    pub bytes: u64,
    pub supported: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BudgetReport {
    pub budget_bytes: u64,
    pub budget_gib: f64,
    pub overhead_bytes: u64,
    pub overhead_gib: f64,
    pub tensor_bytes: u64,
    pub required_bytes: u64,
    pub required_gib: f64,
    pub headroom_bytes: i128,
    pub headroom_gib: f64,
    pub exceeded: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AuditOptions {
    pub max_header_bytes: u64,
    pub align: Option<u64>,
    pub strict: bool,
    pub budget_gib: Option<f64>,
    pub overhead_gib: f64,
    pub max_metadata_bytes: u64,
}

impl Default for AuditOptions {
    fn default() -> Self {
        Self {
            max_header_bytes: DEFAULT_MAX_HEADER_BYTES,
            align: None,
            strict: false,
            budget_gib: None,
            overhead_gib: 0.0,
            max_metadata_bytes: DEFAULT_MAX_METADATA_BYTES,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AuditReport {
    pub tool: String,
    pub version: String,
    pub file: String,
    pub format: FormatKind,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub format_version: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub big_endian: Option<bool>,
    pub file_size_bytes: u64,
    pub header_bytes: u64,
    pub data_section_start: u64,
    pub alignment_bytes: u64,
    pub tensor_count: u64,
    pub metadata_entry_count: u64,
    pub total_parameters: u64,
    pub tensor_bytes: u64,
    pub unsupported_tensor_count: u64,
    pub dtype_breakdown: Vec<DtypeBreakdown>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub budget: Option<BudgetReport>,
    pub findings: Vec<Finding>,
    pub elapsed_ms: f64,
    pub clean: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BatchAuditReport {
    pub tool: String,
    pub version: String,
    pub directory: String,
    pub files_audited: usize,
    pub files_with_findings: usize,
    pub total_parameters: u64,
    pub total_tensor_bytes: u64,
    pub aggregate_dtype_breakdown: BTreeMap<String, DtypeBreakdown>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub aggregate_budget: Option<BudgetReport>,
    pub reports: Vec<AuditReport>,
    pub findings: Vec<Finding>,
    pub elapsed_ms: f64,
    pub clean: bool,
}

#[derive(Debug, Clone)]
pub(crate) struct TensorStat {
    pub dtype: String,
    pub params: u64,
    pub bytes: u64,
    pub supported: bool,
}

pub(crate) fn align_up_checked(value: u64, align: u64) -> Option<u64> {
    if align == 0 || !align.is_power_of_two() {
        return None;
    }
    let rem = value % align;
    if rem == 0 {
        Some(value)
    } else {
        value.checked_add(align - rem)
    }
}

pub(crate) fn gib_to_bytes_checked(gib: f64) -> Option<u64> {
    if !gib.is_finite() || gib < 0.0 {
        return None;
    }
    let bytes = gib * GIB;
    if !bytes.is_finite() || bytes > u64::MAX as f64 {
        return None;
    }
    Some(bytes.round() as u64)
}
