use crate::model::{Finding, RuleDef, Severity};
use serde_json::{json, Value};

pub const TOOL_NAME: &str = "pyo3-weights-guard";
pub const TOOL_VERSION: &str = env!("CARGO_PKG_VERSION");
pub const SARIF_SCHEMA: &str = "https://json.schemastore.org/sarif-2.1.0.json";
pub const SARIF_VERSION: &str = "2.1.0";

pub fn catalog() -> Vec<RuleDef> {
    vec![
        RuleDef {
            id: "WGD001".into(),
            name: "header-limit-or-magic".into(),
            severity: Severity::Error,
            short_description: "Invalid file magic/version, truncated header, or header size exceeds safety limit.".into(),
            help: "Verify the file is a valid Safetensors or GGUF v2/v3 artifact and that header/count fields stay within configured limits.".into(),
        },
        RuleDef {
            id: "WGD002".into(),
            name: "header-syntax-or-duplicate-key".into(),
            severity: Severity::Error,
            short_description: "Malformed header encoding/JSON, duplicate key, or excessive nesting depth.".into(),
            help: "Ensure strict UTF-8 encoding, unique JSON/metadata/tensor keys, and bounded GGUF array nesting depth.".into(),
        },
        RuleDef {
            id: "WGD003".into(),
            name: "invalid-descriptor".into(),
            severity: Severity::Error,
            short_description: "Missing or invalid tensor descriptor, metadata value type, bool encoding, or alignment value.".into(),
            help: "Ensure every tensor defines valid dtype, shape, and offsets, and GGUF general.alignment is a power of two >= 1.".into(),
        },
        RuleDef {
            id: "WGD004".into(),
            name: "size-overflow-or-mismatch".into(),
            severity: Severity::Error,
            short_description: "Integer overflow, invalid block divisibility, inverted range, or byte-size mismatch.".into(),
            help: "Ensure checked element/block byte calculations match declared data_offsets spans with start <= end.".into(),
        },
        RuleDef {
            id: "WGD005".into(),
            name: "tensor-out-of-bounds".into(),
            severity: Severity::Error,
            short_description: "Tensor data range extends past the end of the file.".into(),
            help: "Ensure the file is not truncated and tensor offsets plus payload sizes fit within file_size_bytes.".into(),
        },
        RuleDef {
            id: "WGD006".into(),
            name: "tensor-overlap".into(),
            severity: Severity::Error,
            short_description: "Two or more tensor payload byte ranges overlap.".into(),
            help: "Regenerate the checkpoint so every tensor occupies a disjoint byte slice.".into(),
        },
        RuleDef {
            id: "WGD007".into(),
            name: "misaligned-offset".into(),
            severity: Severity::Warning,
            short_description: "Tensor offset violates the required byte alignment.".into(),
            help: "Align tensor payloads to the GGUF alignment (default 32 bytes) or the requested --align boundary.".into(),
        },
        RuleDef {
            id: "WGD008".into(),
            name: "layout-gap-or-trailing".into(),
            severity: Severity::Warning,
            short_description: "Unexpected gap between tensor ranges or trailing bytes past the last tensor (strict mode).".into(),
            help: "Inspect unexpected padding, hidden payloads, or leftover bytes when --strict is enabled.".into(),
        },
        RuleDef {
            id: "WGD009".into(),
            name: "unsupported-dtype".into(),
            severity: Severity::Warning,
            short_description: "Unknown or unimplemented tensor dtype or ggml_type ID encountered.".into(),
            help: "Verify the dtype/ggml_type ID against upstream Safetensors or ggml specifications; sizes are never guessed.".into(),
        },
        RuleDef {
            id: "WGD010".into(),
            name: "metadata-hygiene".into(),
            severity: Severity::Warning,
            short_description: "Safetensors __metadata__ contains non-string values, oversized content, or secret-like key names.".into(),
            help: "Keep __metadata__ as concise string-to-string pairs and avoid storing credentials or tokens (raw values are never echoed).".into(),
        },
        RuleDef {
            id: "WGD011".into(),
            name: "vram-budget-exceeded".into(),
            severity: Severity::Error,
            short_description: "Estimated tensor bytes plus overhead exceed the configured VRAM budget.".into(),
            help: "Select a smaller quantization format, reduce runtime overhead, or provision more memory.".into(),
        },
        RuleDef {
            id: "WGD012".into(),
            name: "large-metadata-count".into(),
            severity: Severity::Note,
            short_description: "Very high GGUF tensor count, metadata KV count, tensor rank (>4), or array element count detected.".into(),
            help: "Review unexpectedly large metadata structures or high-rank tensor headers for potential DoS overhead.".into(),
        },
    ]
}

pub fn findings_to_sarif(findings: &[Finding]) -> Value {
    let rules_json: Vec<Value> = catalog()
        .into_iter()
        .map(|r| {
            json!({
                "id": r.id,
                "name": r.name,
                "shortDescription": { "text": r.short_description },
                "help": { "text": r.help },
                "defaultConfiguration": {
                    "level": r.severity.sarif_level()
                }
            })
        })
        .collect();

    let results_json: Vec<Value> = findings
        .iter()
        .map(|f| {
            let mut region = serde_json::Map::new();
            if let Some(off) = f.byte_offset {
                region.insert("byteOffset".into(), json!(off));
            }
            let mut phys = serde_json::Map::new();
            phys.insert(
                "artifactLocation".into(),
                json!({ "uri": f.file.replace('\\', "/") }),
            );
            if !region.is_empty() {
                phys.insert("region".into(), Value::Object(region));
            }
            let mut props = serde_json::Map::new();
            if let Some(t) = &f.tensor {
                props.insert("tensor".into(), json!(t));
            }
            let mut item = json!({
                "ruleId": f.rule_id,
                "level": f.severity.sarif_level(),
                "message": { "text": f.message },
                "locations": [
                    { "physicalLocation": Value::Object(phys) }
                ]
            });
            if !props.is_empty() {
                item.as_object_mut()
                    .unwrap()
                    .insert("properties".into(), Value::Object(props));
            }
            item
        })
        .collect();

    json!({
        "$schema": SARIF_SCHEMA,
        "version": SARIF_VERSION,
        "runs": [
            {
                "tool": {
                    "driver": {
                        "name": TOOL_NAME,
                        "version": TOOL_VERSION,
                        "informationUri": "https://github.com/dddd56656/pyo3-weights-guard",
                        "rules": rules_json
                    }
                },
                "results": results_json
            }
        ]
    })
}
