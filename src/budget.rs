use crate::model::{
    gib_to_bytes_checked, BudgetReport, DtypeBreakdown, Finding, Severity, TensorStat, GIB,
};
use std::collections::BTreeMap;

pub(crate) fn aggregate_dtypes(stats: &[TensorStat]) -> (Vec<DtypeBreakdown>, u64, u64, u64) {
    let mut map: BTreeMap<String, DtypeBreakdown> = BTreeMap::new();
    let mut total_params: u64 = 0;
    let mut total_bytes: u64 = 0;
    let mut unsupported: u64 = 0;

    for st in stats {
        let entry = map.entry(st.dtype.clone()).or_insert_with(|| DtypeBreakdown {
            dtype: st.dtype.clone(),
            tensor_count: 0,
            parameter_count: 0,
            bytes: 0,
            supported: st.supported,
        });
        entry.tensor_count = entry.tensor_count.saturating_add(1);
        entry.parameter_count = entry.parameter_count.saturating_add(st.params);
        entry.bytes = entry.bytes.saturating_add(st.bytes);
        if !st.supported {
            unsupported = unsupported.saturating_add(1);
        }
        total_params = total_params.saturating_add(st.params);
        total_bytes = total_bytes.saturating_add(st.bytes);
    }

    (
        map.into_values().collect(),
        total_params,
        total_bytes,
        unsupported,
    )
}

pub(crate) fn evaluate_budget(
    file: &str,
    tensor_bytes: u64,
    budget_gib: Option<f64>,
    overhead_gib: f64,
    findings: &mut Vec<Finding>,
) -> Option<BudgetReport> {
    let budget_val = budget_gib?;
    let budget_bytes = match gib_to_bytes_checked(budget_val) {
        Some(v) => v,
        None => {
            findings.push(Finding {
                rule_id: "WGD003".into(),
                severity: Severity::Error,
                message: "Invalid --budget-gib value (must be finite and >= 0).".into(),
                file: file.into(),
                tensor: None,
                byte_offset: None,
            });
            return None;
        }
    };
    let overhead_bytes = match gib_to_bytes_checked(overhead_gib) {
        Some(v) => v,
        None => {
            findings.push(Finding {
                rule_id: "WGD003".into(),
                severity: Severity::Error,
                message: "Invalid --overhead-gib value (must be finite and >= 0).".into(),
                file: file.into(),
                tensor: None,
                byte_offset: None,
            });
            return None;
        }
    };

    let required_bytes = tensor_bytes.saturating_add(overhead_bytes);
    let headroom_bytes = budget_bytes as i128 - required_bytes as i128;
    let exceeded = required_bytes > budget_bytes;

    if exceeded {
        findings.push(Finding {
            rule_id: "WGD011".into(),
            severity: Severity::Error,
            message: format!(
                "VRAM budget exceeded: required {} bytes ({:.4} GiB) > budget {} bytes ({:.4} GiB), deficit {} bytes ({:.4} GiB).",
                required_bytes,
                required_bytes as f64 / GIB,
                budget_bytes,
                budget_bytes as f64 / GIB,
                -headroom_bytes,
                (-headroom_bytes) as f64 / GIB,
            ),
            file: file.into(),
            tensor: None,
            byte_offset: None,
        });
    }

    Some(BudgetReport {
        budget_bytes,
        budget_gib: budget_val,
        overhead_bytes,
        overhead_gib,
        tensor_bytes,
        required_bytes,
        required_gib: required_bytes as f64 / GIB,
        headroom_bytes,
        headroom_gib: headroom_bytes as f64 / GIB,
        exceeded,
    })
}
