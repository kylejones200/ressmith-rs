//! Batch-job configuration (Python `workflows/config.py`), TOML primary
//! with YAML support. One typed struct instead of stringly dict sections.

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::error::FlowError;
use crate::schema::ColumnAliases;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RunConfig {
    pub data: DataConfig,
    pub model: ModelConfig,
    #[serde(default)]
    pub economics: Option<EconConfig>,
    #[serde(default)]
    pub output: OutputConfig,
    #[serde(default)]
    pub runner: RunnerSection,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DataConfig {
    pub input_path: PathBuf,
    #[serde(default)]
    pub columns: Option<ColumnAliases>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ModelConfig {
    /// Model name (snake_case, e.g. "arps_hyperbolic").
    pub name: String,
    #[serde(default = "default_horizon")]
    pub horizon: usize,
    /// "D" or "ME" (pandas-compatible aliases).
    #[serde(default = "default_frequency")]
    pub frequency: String,
    #[serde(default = "default_phase")]
    pub phase: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EconConfig {
    #[serde(default)]
    pub oil_price: Option<f64>,
    #[serde(default)]
    pub gas_price: Option<f64>,
    #[serde(default)]
    pub water_price: Option<f64>,
    #[serde(default)]
    pub opex: f64,
    #[serde(default)]
    pub capex: f64,
    #[serde(default = "default_discount_rate")]
    pub discount_rate: f64,
    #[serde(default)]
    pub tax_rate: Option<f64>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct OutputConfig {
    #[serde(default = "default_output_dir")]
    pub dir: PathBuf,
}

impl Default for OutputConfig {
    fn default() -> Self {
        Self {
            dir: default_output_dir(),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RunnerSection {
    #[serde(default = "default_chunk_size")]
    pub chunk_size: usize,
    #[serde(default = "default_max_retries")]
    pub max_retries: u32,
}

impl Default for RunnerSection {
    fn default() -> Self {
        Self {
            chunk_size: default_chunk_size(),
            max_retries: default_max_retries(),
        }
    }
}

fn default_horizon() -> usize {
    24
}
fn default_frequency() -> String {
    "D".into()
}
fn default_phase() -> String {
    "oil".into()
}
fn default_discount_rate() -> f64 {
    0.10
}
fn default_output_dir() -> PathBuf {
    PathBuf::from("ressmith_output")
}
fn default_chunk_size() -> usize {
    256
}
fn default_max_retries() -> u32 {
    1
}

impl RunConfig {
    pub fn from_file(path: &Path) -> Result<Self, FlowError> {
        let text = std::fs::read_to_string(path)?;
        match path.extension().and_then(|e| e.to_str()) {
            Some("toml") => toml::from_str(&text)
                .map_err(|e| FlowError::Config(format!("TOML parse error: {e}"))),
            Some("yaml") | Some("yml") => serde_yaml_ng::from_str(&text)
                .map_err(|e| FlowError::Config(format!("YAML parse error: {e}"))),
            other => Err(FlowError::Config(format!(
                "unsupported config extension: {other:?} (use .toml or .yaml)"
            ))),
        }
    }

    pub fn econ_spec(&self) -> Option<ressmith_core::econ::EconSpec> {
        self.economics
            .as_ref()
            .map(|e| ressmith_core::econ::EconSpec {
                prices: ressmith_core::types::PhaseMap {
                    oil: e.oil_price,
                    gas: e.gas_price,
                    water: e.water_price,
                },
                opex: e.opex,
                capex: e.capex,
                discount_rate: e.discount_rate,
                tax_rate: e.tax_rate,
            })
    }
}
