# pyo3-weights-guard（模型权重二进制头与显存预算离线审计器）

`pyo3-weights-guard` 是一个基于 **Rust + PyO3 0.24.2 + maturin 1.16.0** 构建的离线模型权重结构安全审计与显存预算估算工具，支持 **Safetensors** 与 **GGUF（v2 / v3，含大端序检测）**。

本工具**只读取受限大小的文件头与元数据**，绝不加载完整权重载荷、不执行推理、不联网下载任何模型权重。

## 选题来源与官方参考（均经实时 HTTP 200 校验）

- 选题灵感（`intel/corpus.jsonl`）：
  - `61e732bceb8a383a`：[V3sr/chonk.cpp](https://github.com/V3sr/chonk.cpp)
  - `20ccae6d5783e0ef`：[bartosl/aultrai](https://github.com/bartosl/aultrai)
- 规范与核心依赖参考：
  - [Hugging Face Safetensors 仓库](https://github.com/huggingface/safetensors)
  - [Hugging Face Safetensors 官方文档](https://huggingface.co/docs/safetensors/en/index)
  - [ggml GGUF 格式规范文档](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md)
  - [PyO3 v0.24.2 官方文档](https://pyo3.rs/v0.24.2/)
  - [maturin 官方文档](https://www.maturin.rs/)
  - [OASIS SARIF v2.1.0 规范](https://docs.oasis-open.org/sarif/sarif/v2.1.0/sarif-v2.1.0.html)
  - [serde](https://github.com/serde-rs/serde) 与 [serde_json](https://github.com/serde-rs/json)

## 复用组件与自研边界

| 层级 | 组件 | 职责 |
|---|---|---|
| 核心依赖（零 C/C++ 原生构建依赖） | `serde` / `serde_json` | JSON 解析与严格类型/序列化支持（在此之上封装自定义 `StrictValue` Visitor，全层级检测重复 JSON 键） |
| Python 绑定 | `pyo3 = 0.24.2`（`optional = true`）+ `maturin = 1.16.0` | 通过 `extension-module` feature 暴露 `_native` 模块；默认 `cargo test --locked` 不链接 Python DLL |
| 标准库 | `std::io::{Read, Seek}` + `checked_*` 算术 | 有界只读解析与防溢出字节范围计算 |
| 自研胶水与规则层 | `src/safetensors.rs`、`src/gguf.rs`、`src/budget.rs`、`src/rules.rs`、`src/demo.rs`、`python/pyo3_weights_guard/` | 文件头 OOM 守卫、重复键检测、GGUF 块量化字节校核、区间重叠/越界/对齐/严格模式间隙审计、VRAM 预算汇总、SARIF v2.1.0 输出、CLI 与合成样本演示 |

## 核心功能与规则目录（`WGD001`–`WGD012`）

- **Safetensors 头审计**：校验 8 字节小端 `header_len`（默认上限 `128 MiB`，防 OOM 炸弹）、严格 UTF-8 与 JSON 对象结构、嵌套重复键检测、`dtype`/`shape`/`data_offsets` 字段完整性、checked `numel * elem_bytes` 与 `end - start` 一致性、`start > end` 倒置、越界、区间重叠、对齐（`--align`）、严格模式间隙/尾部字节（`--strict`），以及 `__metadata__` 卫生检查（非字符串值、超大元数据、疑似凭据键名——**仅报告键名，绝不回显原始值**）。
- **GGUF（v2 / v3）头审计**：校验 `GGUF` 魔数、版本（2/3，含 v3 大端序识别）、受限 `tensor_count`/`metadata_kv_count`/字符串/数组嵌套深度（防分配炸弹、不按不可信长度预分配）、严格 KV 类型校验（含 bool 字节必须为 `0`/`1`、`general.alignment` 必须为 `>= 1` 的 2 的幂）、并按上游 `ggml.h` / `ggml-common.h` 验证过的块大小与结构体字节数精确计算：`F32`, `F16`, `BF16`, `F64`, `I8`, `I16`, `I32`, `I64`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q8_1`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_K`。**对于未知或尚未实现的 `ggml_type` ID（如 `IQ*`），显式报告 `WGD009`（unsupported），绝不猜测字节大小。**
- **量化与显存预算估算**：按 dtype/量化类型汇总参数量与字节数，结合可选 `--budget-gib` 与 `--overhead-gib` 输出精确余量/缺口；超额时触发 `WGD011`（退出码 `2`）。
- **退出码约定**：
  - `0`：审计通过（无发现且未超预算）或 `--version` / `rules` / `demo` 成功
  - `1`：命令行参数错误、文件/目录缺失或 I/O 错误
  - `2`：检测到结构/卫生问题或显存预算超限

| 规则 ID | 严重度 | 名称 | 说明 |
|---|---|---|---|
| `WGD001` | `error` | `header-limit-or-magic` | 魔数/版本非法、头截断或头长度/计数超过安全上限 |
| `WGD002` | `error` | `header-syntax-or-duplicate-key` | 非法 UTF-8、JSON/KV 语法错误、重复键或数组嵌套超限 |
| `WGD003` | `error` | `invalid-descriptor` | 缺失或非法描述符、元数据值类型、bool 字节或 `general.alignment` |
| `WGD004` | `error` | `size-overflow-or-mismatch` | 整数溢出、量化块整除性失败、偏移倒置或声明跨度不匹配 |
| `WGD005` | `error` | `tensor-out-of-bounds` | 张量载荷范围超出文件末尾 |
| `WGD006` | `error` | `tensor-overlap` | 多个张量字节区间相互重叠 |
| `WGD007` | `warning` | `misaligned-offset` | 张量偏移未满足要求对齐边界 |
| `WGD008` | `warning` | `layout-gap-or-trailing` | `--strict` 模式下存在非预期区间间隙或尾部残留字节 |
| `WGD009` | `warning` | `unsupported-dtype` | 遇到未知或未实现的 dtype / `ggml_type` ID（不猜测大小） |
| `WGD010` | `warning` | `metadata-hygiene` | Safetensors `__metadata__` 非字符串值、超限或敏感键名（值已脱敏） |
| `WGD011` | `error` | `vram-budget-exceeded` | 张量字节数与额外开销之和超出 `--budget-gib` |
| `WGD012` | `note` | `large-metadata-count` | 异常偏大的张量数、KV 数、秩（>4）或元数据数组长度 |

## 构建、测试与 CLI 使用（Windows 验证命令）

```powershell
cargo test
cargo test --locked
uv venv --python 3.13 .venv
$env:VIRTUAL_ENV = (Resolve-Path .venv).Path
maturin develop --release
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\pyo3-weights-guard.exe --version
.\.venv\Scripts\pyo3-weights-guard.exe rules
.\.venv\Scripts\pyo3-weights-guard.exe demo
.\.venv\Scripts\pyo3-weights-guard.exe audit <model.safetensors|model.gguf> --format json --align 8 --strict --budget-gib 24 --overhead-gib 2
.\.venv\Scripts\pyo3-weights-guard.exe audit <model.safetensors> --format sarif
.\.venv\Scripts\pyo3-weights-guard.exe audit-dir <dir> --budget-gib 36
```

## 已验证结果（Windows 本机实测）

- **工具链版本**：`rustc 1.93.0 (254b59607 2026-01-19)`、`cargo 1.93.0 (083ac5135 2025-12-15)`、`uv 0.9.5`、`maturin 1.16.0`、`CPython 3.13.6`、`pyo3 0.24.2`（`Cargo.lock` 已锁定 28 个包）
- **Rust 单元测试**：
  - `cargo test`：`9 passed; 0 failed; 0 ignored`（0.22s，0 warnings）
  - `cargo test --locked`：`9 passed; 0 failed; 0 ignored`（0.07s，纯 Rust 路径不链接 Python DLL）
- **Python 扩展与测试**：
  - `maturin develop --release`：构建并安装 `pyo3-weights-guard-0.1.0`（0 warnings，48.31s）
  - `.\.venv\Scripts\python.exe -m unittest discover -s tests -v`：`Ran 8 tests in 4.248s — OK`
- **CLI 冒烟与合成演示（退出码验证）**：
  - `--version`：exit `0`（`pyo3-weights-guard 0.1.0`）
  - `rules`：exit `0`（12 条规则：`WGD001`–`WGD012`）
  - `demo`：exit `0`（`9/9` 场景通过，`temp_dir_cleaned=True`，单次耗时 `62.746 ms`）
    - `clean_safetensors`（pass, 4.107 ms）
    - `oom_header_bomb` -> `WGD001`（pass, 3.250 ms）
    - `span_mismatch_safetensors` -> `WGD004`（pass, 3.393 ms）
    - `overlap_safetensors` -> `WGD006`（pass, 3.724 ms）
    - `oob_safetensors` -> `WGD005`（pass, 3.723 ms）
    - `clean_gguf_q4_k`（pass, 4.000 ms）
    - `bad_alignment_gguf` -> `WGD007`（pass, 3.670 ms）
    - `unsupported_ggml_type` -> `WGD009`（pass, 3.370 ms）
    - `budget_exceeded_safetensors` -> `WGD011`（pass, 3.347 ms）
  - `audit` 合规样本（`--align 8 --strict`）：exit `0`
  - `audit` 缺陷样本（`--format sarif --align 8 --strict`）：exit `2`（SARIF `2.1.0`，12 rules，5 results，命中 `WGD004,WGD005,WGD006,WGD007,WGD008`）
  - `audit` 预算超限（`--budget-gib 0.0000005`）：exit `2`
  - `audit` 缺失文件：exit `1`
- **参考链接校验**：README 内全部 `10/10` 个外部参考链接实时 HTTP `200` 验证通过。

## 诚实限制

1. **仅做文件头与结构边界审计**：不读取、不校验张量权重本体数值，不检测 `NaN` / `Inf`、分布异常或模型后门/木马载荷（如对抗性微调）。
2. **不执行模型加载或推理**：VRAM 估算仅基于张量字节数与用户传入的 `--overhead-gib` 线性累加，不建模运行时算子工作区、特定后端内核分块、FlashAttention/KV Cache 动态增长或显存碎片。
3. **未实现量化类型不作猜测**：GGUF 中未在验证表内的 `ggml_type` ID（如部分 `IQ*`、`TQ*`、`MXFP4`、`NVFP4` 等）会显式报告 `WGD009` 并跳过字节尺寸校核；Safetensors 仅校验标准 dtype 集合（`BOOL`, `U8/I8`, `U16/I16`, `U32/I32`, `U64/I64`, `F8_E4M3`, `F8_E5M2`, `F16`, `BF16`, `F32`, `F64`）。
4. **大字符串 UTF-8 采样边界**：GGUF 元数据中超过 `1 MiB` 的单个字符串为保持头审计轻量仅执行有界跳过，不把大字符串完整读入内存做逐字节 UTF-8 扫描；Safetensors 头受 `--max-header-mb` 约束。
5. **跨目录汇总不做重复文件去重**：`audit-dir` 仅扫描给定目录下的直接子文件（非递归），汇总所有 `.safetensors` 与 `.gguf` 文件的字节数。

## 许可

MIT License
