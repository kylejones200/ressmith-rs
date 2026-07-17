//! Leakage-prevention checks (Python `workflows/leakage_check.py`).
//!
//! The behavioral contract (locked by `test_leakage_prevention.py` on the
//! Python side) is: nothing computed for time t may depend on data after t.
//! The kernel enforces this structurally — trapezoid cumulatives are
//! forward-only, smoothing defaults to trailing windows, the backtest fits
//! only on `data[..cut_idx]`. These checks exist for validating externally
//! prepared splits.

use chrono::NaiveDate;
use serde::Serialize;

#[derive(Clone, Debug, Serialize)]
pub struct LeakageReport {
    pub train_before_test: bool,
    pub no_future_data: bool,
    pub no_overlap: bool,
    pub issues: Vec<String>,
}

/// Train window must end strictly before the test window starts.
pub fn validate_training_split(train_end: NaiveDate, test_start: NaiveDate) -> bool {
    train_end < test_start
}

/// Every training date must be on or before the cutoff.
pub fn validate_no_future_data(train_dates: &[NaiveDate], cutoff: NaiveDate) -> bool {
    train_dates.iter().all(|d| *d <= cutoff)
}

/// No date may appear in both train and test.
pub fn validate_no_overlap(train_dates: &[NaiveDate], test_dates: &[NaiveDate]) -> bool {
    let train: std::collections::BTreeSet<_> = train_dates.iter().collect();
    test_dates.iter().all(|d| !train.contains(d))
}

/// Combined report over a train/test split.
pub fn comprehensive_leakage_check(
    train_dates: &[NaiveDate],
    test_dates: &[NaiveDate],
) -> LeakageReport {
    let mut issues = Vec::new();
    let (train_before_test, no_future_data) = match (train_dates.last(), test_dates.first()) {
        (Some(train_end), Some(test_start)) => {
            let ordered = validate_training_split(*train_end, *test_start);
            if !ordered {
                issues.push(format!(
                    "training data ends {train_end} but testing starts {test_start}"
                ));
            }
            let no_future = validate_no_future_data(train_dates, *test_start);
            if !no_future {
                issues.push("training data contains dates at/after the test start".into());
            }
            (ordered, no_future)
        }
        _ => {
            issues.push("empty train or test window".into());
            (false, false)
        }
    };
    let no_overlap = validate_no_overlap(train_dates, test_dates);
    if !no_overlap {
        issues.push("train and test windows share dates".into());
    }
    LeakageReport {
        train_before_test,
        no_future_data,
        no_overlap,
        issues,
    }
}
