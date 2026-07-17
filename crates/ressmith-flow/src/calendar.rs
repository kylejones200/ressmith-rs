//! Calendar and downtime utilities (Python `workflows/calendar.py` +
//! `downtime.py`): day-count weighting of monthly volumes and uptime-based
//! rate reconstruction.

use chrono::{Datelike, NaiveDate};

use crate::error::FlowError;

/// Average days per month, the Python constant.
pub const AVG_DAYS_PER_MONTH: f64 = 30.4375;

/// Days in the month containing `date`.
pub fn days_in_month(date: NaiveDate) -> u32 {
    let (next_year, next_month) = if date.month() == 12 {
        (date.year() + 1, 1)
    } else {
        (date.year(), date.month() + 1)
    };
    let first_next = NaiveDate::from_ymd_opt(next_year, next_month, 1).unwrap();
    let first_this = NaiveDate::from_ymd_opt(date.year(), date.month(), 1).unwrap();
    (first_next - first_this).num_days() as u32
}

/// Normalize monthly volumes to the average month length:
/// v * (30.4375 / days_in_month).
pub fn weight_monthly_volumes_by_days(
    volumes: &[f64],
    dates: &[NaiveDate],
) -> Result<Vec<f64>, FlowError> {
    if volumes.len() != dates.len() {
        return Err(FlowError::InvalidInput(
            "volumes and dates must have same length".into(),
        ));
    }
    Ok(volumes
        .iter()
        .zip(dates)
        .map(|(v, d)| v * (AVG_DAYS_PER_MONTH / days_in_month(*d) as f64))
        .collect())
}

/// Monthly volumes → daily rates: v / days_in_month (or / 30.4375 when day
/// weighting is off).
pub fn convert_monthly_to_daily(
    monthly_volumes: &[f64],
    dates: &[NaiveDate],
    use_day_count_weighting: bool,
) -> Result<Vec<f64>, FlowError> {
    if monthly_volumes.len() != dates.len() {
        return Err(FlowError::InvalidInput(
            "Volumes and dates must have same length".into(),
        ));
    }
    Ok(monthly_volumes
        .iter()
        .zip(dates)
        .map(|(v, d)| {
            let days = if use_day_count_weighting {
                days_in_month(*d) as f64
            } else {
                AVG_DAYS_PER_MONTH
            };
            v / days
        })
        .collect())
}

/// Rate = volume / (uptime * time_period_days), only where uptime is in
/// (0, 1]; other positions are NaN (Python parity). Uptime values above 1
/// are treated as hours and divided by the period's hours.
pub fn reconstruct_rate_from_uptime(
    volumes: &[f64],
    uptime: &[f64],
    time_period_days: f64,
) -> Result<Vec<f64>, FlowError> {
    if volumes.len() != uptime.len() {
        return Err(FlowError::InvalidInput(
            "volumes and uptime must have same length".into(),
        ));
    }
    let treat_as_hours = uptime.iter().cloned().fold(f64::MIN, f64::max) > 1.0;
    let hours_in_period = time_period_days * 24.0;
    Ok(volumes
        .iter()
        .zip(uptime)
        .map(|(v, u)| {
            let fraction = if treat_as_hours {
                u / hours_in_period
            } else {
                *u
            };
            if fraction > 0.0 && fraction <= 1.0 {
                v / (fraction * time_period_days)
            } else {
                f64::NAN
            }
        })
        .collect())
}

/// Flag downtime rows: uptime below `threshold`, keeping only runs lasting
/// at least `min_duration_days` (shorter runs unflagged, Python parity).
pub fn detect_downtime_periods(
    uptime: &[f64],
    dates: &[NaiveDate],
    threshold: f64,
    min_duration_days: i64,
) -> Result<Vec<bool>, FlowError> {
    if uptime.len() != dates.len() {
        return Err(FlowError::InvalidInput(
            "uptime and dates must have same length".into(),
        ));
    }
    let treat_as_hours = uptime.iter().cloned().fold(f64::MIN, f64::max) > 1.0;
    let hours_in_period = AVG_DAYS_PER_MONTH * 24.0;
    let mut flags: Vec<bool> = uptime
        .iter()
        .map(|u| {
            let fraction = if treat_as_hours {
                u / hours_in_period
            } else {
                *u
            };
            !fraction.is_nan() && fraction < threshold
        })
        .collect();

    if min_duration_days > 0 {
        let mut i = 0;
        while i < flags.len() {
            if flags[i] {
                let mut j = i;
                while j + 1 < flags.len() && flags[j + 1] {
                    j += 1;
                }
                let duration = (dates[j] - dates[i]).num_days();
                if duration < min_duration_days {
                    for flag in flags.iter_mut().take(j + 1).skip(i) {
                        *flag = false;
                    }
                }
                i = j + 1;
            } else {
                i += 1;
            }
        }
    }
    Ok(flags)
}
