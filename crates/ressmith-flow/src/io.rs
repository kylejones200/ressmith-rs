//! CSV IO for production data and results (Python `workflows/io.py` +
//! `data_utils.py`).

use std::collections::BTreeMap;
use std::path::Path;

use chrono::NaiveDate;

use crate::error::FlowError;
use crate::frame::WellFrame;
use crate::schema::{ColumnAliases, RunOutput};

/// Read a production CSV into per-well frames, grouped by well id and
/// sorted by date. A file without a well-id column reads as one well
/// (id "well").
pub fn read_production_csv(
    path: &Path,
    aliases: &ColumnAliases,
) -> Result<Vec<(String, WellFrame)>, FlowError> {
    let mut reader = csv::Reader::from_path(path)?;
    let headers: Vec<String> = reader.headers()?.iter().map(|h| h.to_string()).collect();

    let date_idx = aliases
        .resolve(&headers, "date")
        .ok_or_else(|| FlowError::InvalidInput(format!("no date column found in {headers:?}")))?;
    let well_idx = aliases.resolve(&headers, "well_id");
    let oil_idx = aliases.resolve(&headers, "oil");
    let gas_idx = aliases.resolve(&headers, "gas");
    let water_idx = aliases.resolve(&headers, "water");
    if oil_idx.is_none() && gas_idx.is_none() && water_idx.is_none() {
        return Err(FlowError::InvalidInput(format!(
            "no rate columns (oil/gas/water or aliases) found in {headers:?}"
        )));
    }

    type Row = (NaiveDate, Option<f64>, Option<f64>, Option<f64>);
    let mut wells: BTreeMap<String, Vec<Row>> = BTreeMap::new();
    for record in reader.records() {
        let record = record?;
        let well_id = well_idx
            .map(|i| record[i].to_string())
            .unwrap_or_else(|| "well".to_string());
        let date = parse_date(&record[date_idx])?;
        let value_at = |idx: Option<usize>| -> Result<Option<f64>, FlowError> {
            match idx {
                None => Ok(None),
                Some(i) => {
                    let raw = record[i].trim();
                    if raw.is_empty() {
                        Ok(Some(0.0))
                    } else {
                        raw.parse::<f64>().map(Some).map_err(|_| {
                            FlowError::InvalidInput(format!("bad numeric value: {raw:?}"))
                        })
                    }
                }
            }
        };
        wells.entry(well_id).or_default().push((
            date,
            value_at(oil_idx)?,
            value_at(gas_idx)?,
            value_at(water_idx)?,
        ));
    }

    let mut result = Vec::with_capacity(wells.len());
    for (well_id, mut rows) in wells {
        rows.sort_by_key(|r| r.0);
        let dates: Vec<NaiveDate> = rows.iter().map(|r| r.0).collect();
        let collect = |pick: fn(&Row) -> Option<f64>| -> Option<Vec<f64>> {
            if rows.iter().all(|r| pick(r).is_some()) {
                Some(rows.iter().map(|r| pick(r).unwrap()).collect())
            } else {
                None
            }
        };
        let frame = WellFrame::new(&dates, collect(|r| r.1), collect(|r| r.2), collect(|r| r.3))?;
        result.push((well_id, frame));
    }
    Ok(result)
}

fn parse_date(raw: &str) -> Result<NaiveDate, FlowError> {
    let raw = raw.trim();
    for format in ["%Y-%m-%d", "%m/%d/%Y", "%Y/%m/%d", "%Y-%m-%d %H:%M:%S"] {
        if let Ok(date) = NaiveDate::parse_from_str(raw, format) {
            return Ok(date);
        }
    }
    Err(FlowError::InvalidInput(format!(
        "unparseable date: {raw:?}"
    )))
}

/// Write the 3-table output as `parameters.csv`, `forecasts.csv`,
/// `events.csv` in `dir`.
pub fn write_run_output_csv(output: &RunOutput, dir: &Path) -> Result<(), FlowError> {
    std::fs::create_dir_all(dir)?;

    let mut writer = csv::Writer::from_path(dir.join("parameters.csv"))?;
    for row in &output.parameters {
        writer.serialize(row)?;
    }
    writer.flush()?;

    let mut writer = csv::Writer::from_path(dir.join("forecasts.csv"))?;
    for row in &output.forecasts {
        writer.serialize(row)?;
    }
    writer.flush()?;

    let mut writer = csv::Writer::from_path(dir.join("events.csv"))?;
    for row in &output.events {
        writer.serialize(row)?;
    }
    writer.flush()?;
    Ok(())
}

/// Write a single forecast as CSV (`date,rate` plus optional interval
/// columns) — the `write_csv_results` equivalent.
pub fn write_forecast_csv(
    forecast: &ressmith_core::types::Forecast,
    path: &Path,
) -> Result<(), FlowError> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let mut writer = csv::Writer::from_path(path)?;
    let dates = forecast.grid.dates();
    match &forecast.intervals {
        Some(intervals) => {
            writer.write_record(["date", "rate", "p10", "p50", "p90"])?;
            for (i, date) in dates.iter().enumerate() {
                writer.write_record([
                    date.to_string(),
                    forecast.rate[i].to_string(),
                    intervals.p10[i].to_string(),
                    intervals.p50[i].to_string(),
                    intervals.p90[i].to_string(),
                ])?;
            }
        }
        None => {
            writer.write_record(["date", "rate"])?;
            for (date, rate) in dates.iter().zip(&forecast.rate) {
                writer.write_record([date.to_string(), rate.to_string()])?;
            }
        }
    }
    writer.flush()?;
    Ok(())
}
