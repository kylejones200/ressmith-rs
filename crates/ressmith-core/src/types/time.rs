use chrono::{Datelike, Days, NaiveDate};
use serde::{Deserialize, Serialize};

use crate::error::CoreError;

/// Forecast/series frequency. Replaces the pandas "D"/"ME" strings.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Frequency {
    Daily,
    MonthEnd,
}

impl Frequency {
    /// The pandas alias this frequency mirrors.
    pub fn pandas_alias(&self) -> &'static str {
        match self {
            Frequency::Daily => "D",
            Frequency::MonthEnd => "ME",
        }
    }

    pub fn parse(alias: &str) -> Result<Self, CoreError> {
        match alias {
            "D" | "daily" => Ok(Frequency::Daily),
            "ME" | "M" | "month_end" => Ok(Frequency::MonthEnd),
            other => Err(CoreError::TimeGrid(format!(
                "unsupported frequency: {other}"
            ))),
        }
    }
}

/// A date origin plus strictly-increasing f64 day offsets (0-based).
/// The kernel math only ever sees the offsets; dates live here.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TimeGrid {
    pub origin: NaiveDate,
    pub offsets_days: Vec<f64>,
}

impl TimeGrid {
    pub fn len(&self) -> usize {
        self.offsets_days.len()
    }

    pub fn is_empty(&self) -> bool {
        self.offsets_days.is_empty()
    }

    /// Daily grid: origin, origin+1d, ... (pandas `freq="D"`).
    pub fn daily(origin: NaiveDate, periods: usize) -> Self {
        Self {
            origin,
            offsets_days: (0..periods).map(|i| i as f64).collect(),
        }
    }

    /// Month-end grid matching `pd.date_range(start, periods, freq="ME")`:
    /// the first point is the last day of `start`'s month (or `start`
    /// itself if it already is one), then successive month ends. The origin
    /// is the first grid date, so `offsets_days[0] == 0`; use
    /// `forecast_grid` when offsets must stay relative to a fit origin.
    pub fn month_end(start: NaiveDate, periods: usize) -> Result<Self, CoreError> {
        let mut dates = Vec::with_capacity(periods);
        let mut current = last_day_of_month(start.year(), start.month())
            .ok_or_else(|| CoreError::TimeGrid("invalid start date".into()))?;
        if start > current {
            return Err(CoreError::TimeGrid(
                "start date beyond its month end".into(),
            ));
        }
        for _ in 0..periods {
            dates.push(current);
            let (next_year, next_month) = if current.month() == 12 {
                (current.year() + 1, 1)
            } else {
                (current.year(), current.month() + 1)
            };
            current = last_day_of_month(next_year, next_month)
                .ok_or_else(|| CoreError::TimeGrid("date overflow".into()))?;
        }
        Self::from_dates(&dates)
    }

    /// Grid from explicit dates: origin = first date, offsets in whole days.
    pub fn from_dates(dates: &[NaiveDate]) -> Result<Self, CoreError> {
        if dates.is_empty() {
            return Err(CoreError::TimeGrid("empty date list".into()));
        }
        let origin = dates[0];
        let offsets_days: Vec<f64> = dates
            .iter()
            .map(|d| (*d - origin).num_days() as f64)
            .collect();
        for pair in offsets_days.windows(2) {
            if pair[1] <= pair[0] {
                return Err(CoreError::TimeGrid(
                    "dates must be strictly increasing".into(),
                ));
            }
        }
        Ok(Self {
            origin,
            offsets_days,
        })
    }

    /// Grid from raw day offsets (already validated increasing).
    pub fn from_offsets(origin: NaiveDate, offsets_days: Vec<f64>) -> Result<Self, CoreError> {
        for pair in offsets_days.windows(2) {
            if pair[1] <= pair[0] {
                return Err(CoreError::TimeGrid(
                    "offsets must be strictly increasing".into(),
                ));
            }
        }
        Ok(Self {
            origin,
            offsets_days,
        })
    }

    /// The calendar dates of this grid (offsets rounded to whole days).
    pub fn dates(&self) -> Vec<NaiveDate> {
        self.offsets_days
            .iter()
            .map(|&off| {
                self.origin
                    .checked_add_days(Days::new(off as u64))
                    .unwrap_or(self.origin)
            })
            .collect()
    }

    /// A forecast grid of `horizon` periods at `freq`, starting at this
    /// grid's origin — mirrors the Python `pd.date_range(start=start_date,
    /// periods=horizon, freq=frequency)` used by the decline models.
    pub fn forecast_grid(&self, horizon: usize, freq: Frequency) -> Result<TimeGrid, CoreError> {
        match freq {
            Frequency::Daily => Ok(TimeGrid::daily(self.origin, horizon)),
            Frequency::MonthEnd => {
                let grid = TimeGrid::month_end(self.origin, horizon)?;
                // Offsets must stay relative to the fit origin, not the
                // first month end.
                let shift = (grid.origin - self.origin).num_days() as f64;
                Ok(TimeGrid {
                    origin: self.origin,
                    offsets_days: grid.offsets_days.iter().map(|o| o + shift).collect(),
                })
            }
        }
    }
}

fn last_day_of_month(year: i32, month: u32) -> Option<NaiveDate> {
    let (next_year, next_month) = if month == 12 {
        (year + 1, 1)
    } else {
        (year, month + 1)
    };
    NaiveDate::from_ymd_opt(next_year, next_month, 1)?.pred_opt()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn month_end_matches_pandas_semantics() {
        // pd.date_range("2020-01-15", periods=3, freq="ME")
        // -> 2020-01-31, 2020-02-29, 2020-03-31
        let grid = TimeGrid::month_end(NaiveDate::from_ymd_opt(2020, 1, 15).unwrap(), 3).unwrap();
        assert_eq!(
            grid.dates(),
            vec![
                NaiveDate::from_ymd_opt(2020, 1, 31).unwrap(),
                NaiveDate::from_ymd_opt(2020, 2, 29).unwrap(),
                NaiveDate::from_ymd_opt(2020, 3, 31).unwrap(),
            ]
        );
        assert_eq!(grid.offsets_days, vec![0.0, 29.0, 60.0]);
    }

    #[test]
    fn forecast_grid_keeps_fit_origin() {
        let history = TimeGrid::from_dates(&[
            NaiveDate::from_ymd_opt(2020, 1, 31).unwrap(),
            NaiveDate::from_ymd_opt(2020, 2, 29).unwrap(),
        ])
        .unwrap();
        let forecast = history.forecast_grid(2, Frequency::MonthEnd).unwrap();
        assert_eq!(forecast.origin, history.origin);
        assert_eq!(forecast.offsets_days, vec![0.0, 29.0]);
    }
}
