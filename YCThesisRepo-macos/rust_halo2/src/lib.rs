// Shared fixed-point activation/Hermite circuit types and utilities.

use ff::PrimeField;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

// 導出子模組
pub mod circuits;
pub mod hermite;

// Compiled circuit constants. Use scripts/update_constants_from_config.py
// before proving whenever the canonical experiment config changes.
pub const SCALE_IN: u64 = 4194304;
pub const SCALE_STEP: u64 = 32768;
pub const BIAS: u64 = 536870912;
pub const DEFAULT_CONFIG_PATH: &str = "zk_gelu_config.json";
pub const DEFAULT_OUTPUT_DIR: &str = "proofs";
pub const SCALE_COEFF: u64 = 1073741824;

// ==========================================
// 資料結構
// ==========================================

/// Lookup Table 的單行資料
/// 包含區間索引和 Hermite 插值所需的端點值與斜率
#[derive(Debug, Deserialize, Clone)]
pub struct LutRow {
    pub index: usize,
    pub fixed_val_l: i64,
    pub fixed_slope_l: i64,
    pub fixed_val_r: i64,
    pub fixed_slope_r: i64,
}

/// Witness 資料（私密輸入）
/// 包含實際輸入值及其分解後的索引和偏移量
#[derive(Debug, Deserialize, Clone)]
pub struct WitnessRow {
    pub input_int: i64,
    pub index: usize,
    pub offset: usize,
    pub v_l: i64,
    pub m_l: i64,
    pub v_r: i64,
    pub m_r: i64,
    pub hermite_output_int: i64, // ✨ 新增：Hermite 插值的輸出
    pub hermite_remainder_int: u64,
}

#[derive(Debug, Deserialize, Serialize, Clone)]
pub struct ZkActivationConfig {
    pub scale_in: u64,
    pub scale_step: u64,
    pub bias: u64,
    pub scale_coeff: u64,
    pub lut_path: String,
    pub witness_path: String,
    pub input_range: [f64; 2],
    pub activation: String,
    #[serde(default)]
    pub target_activation: Option<String>,
    pub approximation: String,
    #[serde(default)]
    pub budget: Option<u64>,
    #[serde(default)]
    pub layout: Option<String>,
    #[serde(default)]
    pub packed_slots: Option<usize>,
}

pub type ZkGeluConfig = ZkActivationConfig;

impl ZkActivationConfig {
    pub fn activation_id(&self) -> Result<&str, String> {
        let target = self
            .target_activation
            .as_deref()
            .unwrap_or(self.activation.as_str());
        let activation_id = match target {
            "silu" => "silu",
            "erf" | "exact" | "exact_erf" | "gelu_erf" => "gelu_erf",
            "tanh" | "tanh_approx" | "approximate_tanh" | "gelu_tanh" => "gelu_tanh",
            value => return Err(format!("unsupported target_activation: {value}")),
        };

        match (self.activation.as_str(), activation_id) {
            ("silu", "silu") | ("gelu", "gelu_erf") | ("gelu", "gelu_tanh") => Ok(activation_id),
            ("gelu_erf", "gelu_erf") | ("gelu_tanh", "gelu_tanh") => Ok(activation_id),
            (activation, target) => Err(format!(
                "activation {activation} conflicts with target_activation {target}"
            )),
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        self.activation_id()?;
        if self.approximation != "cubic_hermite" {
            return Err(format!(
                "unsupported approximation {}; expected cubic_hermite",
                self.approximation
            ));
        }
        if let Some(layout) = &self.layout {
            if layout != "packed4" {
                return Err(format!("unsupported layout {layout}; expected packed4"));
            }
        }
        if let Some(slots) = self.packed_slots {
            if slots != 4 {
                return Err(format!("packed_slots={slots}; expected 4"));
            }
        }
        if self.scale_step.checked_pow(4).is_none() {
            return Err("scale_step^4 exceeds the unsigned 64-bit limit".to_string());
        }

        self.validate_against_constants()
    }

    pub fn validate_against_constants(&self) -> Result<(), String> {
        let checks = [
            ("scale_in", self.scale_in, SCALE_IN),
            ("scale_step", self.scale_step, SCALE_STEP),
            ("bias", self.bias, BIAS),
            ("scale_coeff", self.scale_coeff, SCALE_COEFF),
        ];

        for (name, config_value, rust_value) in checks {
            if config_value != rust_value {
                return Err(format!(
                    "config {}={} does not match Rust constant {}",
                    name, config_value, rust_value
                ));
            }
        }

        Ok(())
    }
}

#[derive(Debug, Deserialize, Serialize, Clone)]
pub struct PublicInstances {
    pub input: Vec<i64>,
    pub output: Vec<i64>,
}

impl PublicInstances {
    pub fn from_witness(witness: &[WitnessRow]) -> Self {
        Self {
            input: witness.iter().map(|w| w.input_int).collect(),
            output: witness.iter().map(|w| w.hermite_output_int).collect(),
        }
    }

    pub fn to_field_instances<F: PrimeField>(&self) -> (Vec<F>, Vec<F>) {
        let input = self.input.iter().map(|v| i64_to_field::<F>(*v)).collect();
        let output = self.output.iter().map(|v| i64_to_field::<F>(*v)).collect();
        (input, output)
    }

    pub fn to_packed_field_instances<F: PrimeField>(&self, slots: usize) -> Vec<Vec<F>> {
        let mut instances = vec![Vec::new(); slots * 2];
        for (i, value) in self.input.iter().enumerate() {
            let slot = i % slots;
            instances[slot * 2].push(i64_to_field::<F>(*value));
        }
        for (i, value) in self.output.iter().enumerate() {
            let slot = i % slots;
            instances[slot * 2 + 1].push(i64_to_field::<F>(*value));
        }
        instances
    }
}

#[derive(Debug, Default, Deserialize, Serialize, Clone)]
pub struct ProofMetadata {
    pub config_path: String,
    pub lut_path: String,
    pub witness_path: String,
    pub output_dir: String,
    pub activation: String,
    pub layout: String,
    pub packed_slots: usize,
    pub k: u32,
    pub actual_rows: usize,
    pub required_rows: usize,
    pub lut_rows: usize,
    pub range_table_rows: usize,
    pub witness_rows: usize,
    pub original_witness_count: usize,
    pub public_input_count: usize,
    pub public_output_count: usize,
    pub proof_size_bytes: usize,
    pub params_size_bytes: u64,
    pub vk_size_bytes: u64,
    pub public_instances_size_bytes: u64,
    pub params_source: String,
    pub params_time_ms: u128,
    pub keygen_time_ms: u128,
    pub proof_time_ms: u128,
    pub sanity_verify_time_ms: u128,
    pub total_time_ms: u128,
    pub sanity_verification_succeeded: bool,
    pub config_sha256: String,
    pub lut_sha256: String,
    pub witness_sha256: String,
    pub params_sha256: String,
    pub vk_sha256: String,
    pub proof_sha256: String,
    pub public_instances_sha256: String,
}

#[derive(Debug, Default, Deserialize, Serialize, Clone)]
pub struct VerifyMetadata {
    pub config_path: String,
    pub output_dir: String,
    pub activation: String,
    pub layout: String,
    pub packed_slots: usize,
    pub k: u32,
    pub public_input_count: usize,
    pub public_output_count: usize,
    pub proof_size_bytes: usize,
    pub verify_time_ms: u128,
    pub verification_succeeded: bool,
    pub config_sha256: String,
    pub params_sha256: String,
    pub vk_sha256: String,
    pub proof_sha256: String,
    pub public_instances_sha256: String,
}

// ==========================================
// 工具函數
// ==========================================

/// 負數轉換小幫手：將 i64 轉為有限域元素 F
///
/// 在零知識證明中，所有運算都在有限域上進行。
/// 這個函數處理負數到有限域元素的轉換。
///
/// # 參數
/// - `val`: 要轉換的整數值
///
/// # 返回
/// - 對應的有限域元素
pub fn i64_to_field<F: PrimeField>(val: i64) -> F {
    if val >= 0 {
        F::from_u128(val as u128)
    } else {
        // 負數處理： F::from(abs) -> Negate
        -F::from_u128(val.abs() as u128)
    }
}

// ==========================================
// 資料載入工具
// ==========================================

pub fn u64_to_field<F: PrimeField>(val: u64) -> F {
    F::from_u128(val as u128)
}

use std::fs::{File, OpenOptions};
use std::io::{BufReader, Read, Write};
use std::path::{Path, PathBuf};

/// 從 JSON 檔案載入 Lookup Table
pub fn load_lut(path: &str) -> Result<Vec<LutRow>, Box<dyn std::error::Error>> {
    let file = File::open(path)?;
    let lut: Vec<LutRow> = serde_json::from_reader(BufReader::new(file))?;
    Ok(lut)
}

/// 從 JSON 檔案載入 Witness 資料
pub fn load_witness(path: &str) -> Result<Vec<WitnessRow>, Box<dyn std::error::Error>> {
    let file = File::open(path)?;
    let witness: Vec<WitnessRow> = serde_json::from_reader(BufReader::new(file))?;
    Ok(witness)
}

pub fn load_config(path: &str) -> Result<ZkActivationConfig, Box<dyn std::error::Error>> {
    let bytes = std::fs::read(path)?;
    let json_bytes = bytes.strip_prefix(b"\xef\xbb\xbf").unwrap_or(&bytes);
    let config: ZkActivationConfig = serde_json::from_slice(json_bytes)?;
    config
        .validate()
        .map_err(|msg| -> Box<dyn std::error::Error> { msg.into() })?;
    Ok(config)
}

pub fn save_json<T: Serialize>(path: &str, value: &T) -> Result<(), Box<dyn std::error::Error>> {
    let file = File::create(path)?;
    serde_json::to_writer_pretty(file, value)?;
    Ok(())
}

pub fn save_text(path: &str, value: &str) -> Result<(), Box<dyn std::error::Error>> {
    std::fs::write(path, value)?;
    Ok(())
}

pub fn sha256_file(path: &Path) -> Result<String, Box<dyn std::error::Error>> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buffer = [0_u8; 1024 * 1024];
    loop {
        let count = file.read(&mut buffer)?;
        if count == 0 {
            break;
        }
        hasher.update(&buffer[..count]);
    }
    Ok(format!("{:x}", hasher.finalize()))
}

pub fn save_prover_run_records(
    output_dir: &str,
    params_source: &str,
    metadata: &ProofMetadata,
    run_summary: &str,
) -> Result<(PathBuf, PathBuf, PathBuf, PathBuf, PathBuf), Box<dyn std::error::Error>> {
    let output = Path::new(output_dir);
    let metadata_latest = output.join("proof_metadata.json");
    let summary_latest = output.join("run_summary.txt");
    let metadata_by_source = output.join(format!("proof_metadata_{}.json", params_source));
    let summary_by_source = output.join(format!("run_summary_{}.txt", params_source));
    let history_path = output.join("prover_run_history.jsonl");

    save_json(&metadata_latest.to_string_lossy(), metadata)?;
    save_json(&metadata_by_source.to_string_lossy(), metadata)?;
    save_text(&summary_latest.to_string_lossy(), run_summary)?;
    save_text(&summary_by_source.to_string_lossy(), run_summary)?;

    let mut history = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&history_path)?;
    serde_json::to_writer(&mut history, metadata)?;
    history.write_all(b"\n")?;

    Ok((
        metadata_latest,
        summary_latest,
        metadata_by_source,
        summary_by_source,
        history_path,
    ))
}

pub fn load_public_instances(path: &str) -> Result<PublicInstances, Box<dyn std::error::Error>> {
    let file = File::open(path)?;
    let public: PublicInstances = serde_json::from_reader(BufReader::new(file))?;
    Ok(public)
}

pub fn compute_circuit_size(
    lut_rows: usize,
    range_table_rows: usize,
    witness_rows: usize,
) -> (u32, usize, usize) {
    let blinding_rows = 10;
    let required_rows =
        std::cmp::max(std::cmp::max(lut_rows, range_table_rows), witness_rows) + blinding_rows;
    let k = (required_rows as f64).log2().ceil() as u32;
    let actual_rows = 1usize << k;
    (k, actual_rows, required_rows)
}

pub fn compute_packed_circuit_size(
    lut_rows: usize,
    range_table_rows: usize,
    witness_count: usize,
    slots: usize,
) -> (u32, usize, usize, usize) {
    let packed_witness_rows = (witness_count + slots - 1) / slots;
    let (k, actual_rows, required_rows) =
        compute_circuit_size(lut_rows, range_table_rows, packed_witness_rows);
    (k, actual_rows, required_rows, packed_witness_rows)
}
