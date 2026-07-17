//! ressmith CLI: fit | forecast | batch | report.
//!
//! Mirrors the Python `ressmith` entry point (`workflows/cli.py`) with
//! typed flags. Reports are JSON/Markdown (no PDF — by design).

use std::path::PathBuf;

use anyhow::{bail, Context};
use clap::{Parser, Subcommand};
use ressmith_core::types::{Frequency, Phase};
use ressmith_core::uncertainty::params_of;
use ressmith_core::ModelKind;
use ressmith_flow::config::RunConfig;
use ressmith_flow::io::{read_production_csv, write_forecast_csv, write_run_output_csv};
use ressmith_flow::runner::{collect_run_output, run_field, RunnerConfig};
use ressmith_flow::schema::{ColumnAliases, RunOutput};
use ressmith_flow::workflow::{fit_forecast, FitForecastOptions};

#[derive(Parser)]
#[command(
    name = "ressmith",
    version,
    about = "Reservoir engineering: decline fits, forecasts, economics"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Fit a decline model to one well and print/write the parameters.
    Fit {
        /// Production CSV (columns: date + oil/gas/water; well_id optional).
        #[arg(long)]
        input: PathBuf,
        #[arg(long, default_value = "arps_hyperbolic")]
        model: String,
        #[arg(long, default_value = "oil")]
        phase: String,
        /// Write parameters JSON here (stdout when omitted).
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Fit and forecast one well to CSV.
    Forecast {
        #[arg(long)]
        input: PathBuf,
        #[arg(long, default_value = "arps_hyperbolic")]
        model: String,
        #[arg(long, default_value = "oil")]
        phase: String,
        #[arg(long, default_value_t = 24)]
        horizon: usize,
        /// Forecast frequency: D or ME.
        #[arg(long, default_value = "D")]
        frequency: String,
        #[arg(long, default_value = "forecast.csv")]
        output: PathBuf,
    },
    /// Run a multi-well batch from a TOML/YAML config; writes the 3-table
    /// output (parameters/forecasts/events CSVs).
    Batch {
        #[arg(long)]
        config: PathBuf,
    },
    /// Run a batch and write a JSON + Markdown summary report.
    Report {
        #[arg(long)]
        config: PathBuf,
    },
}

fn main() -> anyhow::Result<()> {
    match Cli::parse().command {
        Command::Fit {
            input,
            model,
            phase,
            output,
        } => cmd_fit(&input, &model, &phase, output),
        Command::Forecast {
            input,
            model,
            phase,
            horizon,
            frequency,
            output,
        } => cmd_forecast(&input, &model, &phase, horizon, &frequency, &output),
        Command::Batch { config } => {
            let (run_output, dir) = run_batch(&config)?;
            write_run_output_csv(&run_output, &dir)?;
            eprintln!(
                "batch complete: {} wells ({} failed) -> {}",
                run_output.parameters.len(),
                run_output.parameters.iter().filter(|p| !p.success).count(),
                dir.display()
            );
            Ok(())
        }
        Command::Report { config } => cmd_report(&config),
    }
}

fn parse_phase(phase: &str) -> anyhow::Result<Phase> {
    match phase {
        "oil" => Ok(Phase::Oil),
        "gas" => Ok(Phase::Gas),
        "water" => Ok(Phase::Water),
        other => bail!("unknown phase: {other} (use oil|gas|water)"),
    }
}

fn load_single_well(input: &PathBuf) -> anyhow::Result<(String, ressmith_flow::WellFrame)> {
    let mut wells = read_production_csv(input, &ColumnAliases::default())
        .with_context(|| format!("reading {}", input.display()))?;
    if wells.is_empty() {
        bail!("no wells found in {}", input.display());
    }
    if wells.len() > 1 {
        bail!(
            "{} wells found in {} — `fit`/`forecast` are single-well; use `batch`",
            wells.len(),
            input.display()
        );
    }
    Ok(wells.remove(0))
}

fn cmd_fit(
    input: &PathBuf,
    model: &str,
    phase: &str,
    output: Option<PathBuf>,
) -> anyhow::Result<()> {
    let (well_id, frame) = load_single_well(input)?;
    let kind = ModelKind::parse(model)?;
    let opts = FitForecastOptions {
        phase: parse_phase(phase)?,
        ..Default::default()
    };
    let fitted = fit_forecast(&frame, kind, &opts)?;

    let payload = serde_json::json!({
        "well_id": well_id,
        "model": kind.name(),
        "params": params_of(&fitted.outcome.model)
            .into_iter().collect::<std::collections::BTreeMap<_, _>>(),
        "sse": fitted.outcome.sse,
        "fit_method": fitted.outcome.method,
        "rmse": fitted.diagnostics.metrics.rmse,
        "r_squared": fitted.diagnostics.metrics.r_squared,
        "warnings": fitted.outcome.warnings,
    });
    let text = serde_json::to_string_pretty(&payload)?;
    match output {
        Some(path) => std::fs::write(&path, text)?,
        None => println!("{text}"),
    }
    Ok(())
}

fn cmd_forecast(
    input: &PathBuf,
    model: &str,
    phase: &str,
    horizon: usize,
    frequency: &str,
    output: &PathBuf,
) -> anyhow::Result<()> {
    let (_, frame) = load_single_well(input)?;
    let kind = ModelKind::parse(model)?;
    let opts = FitForecastOptions {
        horizon,
        frequency: Frequency::parse(frequency)?,
        phase: parse_phase(phase)?,
        ..Default::default()
    };
    let fitted = fit_forecast(&frame, kind, &opts)?;
    write_forecast_csv(&fitted.forecast, output)?;
    eprintln!("forecast written to {}", output.display());
    Ok(())
}

fn run_batch(config_path: &PathBuf) -> anyhow::Result<(RunOutput, PathBuf)> {
    let config = RunConfig::from_file(config_path)
        .with_context(|| format!("loading config {}", config_path.display()))?;
    let aliases = config.data.columns.clone().unwrap_or_default();
    let wells = read_production_csv(&config.data.input_path, &aliases)?;
    if wells.is_empty() {
        bail!("no wells found in {}", config.data.input_path.display());
    }

    let opts = FitForecastOptions {
        horizon: config.model.horizon,
        frequency: Frequency::parse(&config.model.frequency)?,
        phase: parse_phase(&config.model.phase)?,
        ..Default::default()
    };
    let runner_cfg = RunnerConfig {
        chunk_size: config.runner.chunk_size,
        max_retries: config.runner.max_retries,
        checkpoint_dir: Some(config.output.dir.join("checkpoints")),
    };
    let kind = ModelKind::parse(&config.model.name)?;
    let outcomes = run_field(&wells, kind, &opts, &runner_cfg)?;
    Ok((collect_run_output(&outcomes), config.output.dir))
}

fn cmd_report(config_path: &PathBuf) -> anyhow::Result<()> {
    let (output, dir) = run_batch(config_path)?;
    write_run_output_csv(&output, &dir)?;

    let succeeded: Vec<_> = output.parameters.iter().filter(|p| p.success).collect();
    let eurs: Vec<f64> = succeeded.iter().filter_map(|p| p.eur).collect();
    let eur_total: f64 = eurs.iter().sum();
    let mean = |v: &[f64]| {
        if v.is_empty() {
            f64::NAN
        } else {
            v.iter().sum::<f64>() / v.len() as f64
        }
    };
    let r2s: Vec<f64> = succeeded.iter().filter_map(|p| p.r_squared).collect();

    let summary = serde_json::json!({
        "wells_total": output.parameters.len(),
        "wells_succeeded": succeeded.len(),
        "wells_failed": output.parameters.len() - succeeded.len(),
        "eur_total": eur_total,
        "eur_mean": mean(&eurs),
        "r_squared_mean": mean(&r2s),
        "events": output.events.len(),
    });
    std::fs::write(
        dir.join("report.json"),
        serde_json::to_string_pretty(&summary)?,
    )?;

    let mut top: Vec<_> = succeeded.iter().filter(|p| p.eur.is_some()).collect();
    top.sort_by(|a, b| {
        b.eur
            .partial_cmp(&a.eur)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut md = String::new();
    md.push_str("# ressmith batch report\n\n");
    md.push_str(&format!(
        "- Wells: {} total, {} succeeded, {} failed\n",
        output.parameters.len(),
        succeeded.len(),
        output.parameters.len() - succeeded.len()
    ));
    md.push_str(&format!("- Total EUR: {eur_total:.1}\n"));
    md.push_str(&format!("- Mean R²: {:.3}\n\n", mean(&r2s)));
    md.push_str("## Top wells by EUR\n\n| well | model | EUR | R² |\n|---|---|---|---|\n");
    for row in top.iter().take(10) {
        md.push_str(&format!(
            "| {} | {} | {:.1} | {:.3} |\n",
            row.well_id,
            row.model,
            row.eur.unwrap_or(f64::NAN),
            row.r_squared.unwrap_or(f64::NAN)
        ));
    }
    std::fs::write(dir.join("report.md"), md)?;
    eprintln!("report written to {}", dir.display());
    Ok(())
}
