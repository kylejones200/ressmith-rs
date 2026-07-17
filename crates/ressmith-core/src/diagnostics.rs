//! Fit-quality diagnostics, transliterated from
//! `ressmith/primitives/diagnostics.py`.

use serde::{Deserialize, Serialize};

use crate::error::CoreError;

/// Rate-based error metrics.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct FitMetrics {
    pub rmse: f64,
    pub mae: f64,
    /// Mean absolute percentage error over q_obs > 0 (inf when no positive
    /// observations, like the Python original).
    pub mape: f64,
    pub r_squared: f64,
}

/// Quality flags from `check_fit_quality`. Options are None when the check
/// needs more data than provided (Python omits the dict key).
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct QualityFlags {
    pub has_negative_predictions: bool,
    pub mostly_declining: Option<bool>,
    pub low_bias: Option<bool>,
    pub few_outliers: Option<bool>,
    pub good_r_squared: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FitDiagnostics {
    pub metrics: FitMetrics,
    pub residuals: Vec<f64>,
    pub flags: QualityFlags,
    pub warnings: Vec<String>,
}

fn mean(values: &[f64]) -> f64 {
    values.iter().sum::<f64>() / values.len() as f64
}

/// Population standard deviation (numpy default ddof = 0).
fn std_pop(values: &[f64]) -> f64 {
    let m = mean(values);
    (values.iter().map(|v| (v - m) * (v - m)).sum::<f64>() / values.len() as f64).sqrt()
}

pub fn compute_fit_metrics(q_obs: &[f64], q_pred: &[f64]) -> Result<FitMetrics, CoreError> {
    if q_obs.len() != q_pred.len() {
        return Err(CoreError::InvalidInput(
            "Observed and predicted arrays must have same length".into(),
        ));
    }
    if q_obs.is_empty() {
        return Err(CoreError::InvalidInput("empty series".into()));
    }
    let residuals: Vec<f64> = q_obs.iter().zip(q_pred).map(|(o, p)| o - p).collect();
    let n = residuals.len() as f64;

    let rmse = (residuals.iter().map(|r| r * r).sum::<f64>() / n).sqrt();
    let mae = residuals.iter().map(|r| r.abs()).sum::<f64>() / n;

    let mut mape_sum = 0.0;
    let mut mape_count = 0usize;
    for (o, r) in q_obs.iter().zip(&residuals) {
        if *o > 0.0 {
            mape_sum += (r / o).abs();
            mape_count += 1;
        }
    }
    let mape = if mape_count > 0 {
        mape_sum / mape_count as f64 * 100.0
    } else {
        f64::INFINITY
    };

    let ss_res: f64 = residuals.iter().map(|r| r * r).sum();
    let obs_mean = mean(q_obs);
    let ss_tot: f64 = q_obs.iter().map(|o| (o - obs_mean) * (o - obs_mean)).sum();
    let r_squared = if ss_tot > 0.0 {
        1.0 - ss_res / ss_tot
    } else {
        0.0
    };

    Ok(FitMetrics {
        rmse,
        mae,
        mape,
        r_squared,
    })
}

pub fn check_fit_quality(q_obs: &[f64], q_pred: &[f64], residuals: &[f64]) -> QualityFlags {
    let has_negative_predictions = q_pred.iter().any(|p| *p < 0.0);

    let mostly_declining = if q_pred.len() > 1 {
        let declining = q_pred.windows(2).filter(|w| w[1] - w[0] < 0.0).count();
        Some(declining as f64 / (q_pred.len() - 1) as f64 > 0.7)
    } else {
        None
    };

    let (low_bias, few_outliers) = if residuals.len() > 3 {
        let mean_residual = mean(residuals);
        let std_residual = std_pop(residuals);
        let low_bias = mean_residual.abs() < std_residual * 0.5;
        let outliers = residuals
            .iter()
            .filter(|r| r.abs() > 3.0 * std_residual)
            .count();
        let few_outliers = (outliers as f64) < residuals.len() as f64 * 0.1;
        (Some(low_bias), Some(few_outliers))
    } else {
        (None, None)
    };

    let ss_res: f64 = residuals.iter().map(|r| r * r).sum();
    let obs_mean = mean(q_obs);
    let ss_tot: f64 = q_obs.iter().map(|o| (o - obs_mean) * (o - obs_mean)).sum();
    let r_squared = if ss_tot > 0.0 {
        1.0 - ss_res / ss_tot
    } else {
        0.0
    };

    QualityFlags {
        has_negative_predictions,
        mostly_declining,
        low_bias,
        few_outliers,
        good_r_squared: r_squared > 0.7,
    }
}

pub fn compute_diagnostics(q_obs: &[f64], q_pred: &[f64]) -> Result<FitDiagnostics, CoreError> {
    let metrics = compute_fit_metrics(q_obs, q_pred)?;
    let residuals: Vec<f64> = q_obs.iter().zip(q_pred).map(|(o, p)| o - p).collect();
    let flags = check_fit_quality(q_obs, q_pred, &residuals);

    let mut warnings = Vec::new();
    if flags.has_negative_predictions {
        warnings.push("Model predicts negative rates".to_string());
    }
    if flags.mostly_declining == Some(false) {
        warnings.push("Model does not show monotonic decline".to_string());
    }
    if flags.low_bias == Some(false) {
        warnings.push("Model shows systematic bias".to_string());
    }
    if !flags.good_r_squared {
        warnings.push(format!("Low R² score: {:.3}", metrics.r_squared));
    }

    Ok(FitDiagnostics {
        metrics,
        residuals,
        flags,
        warnings,
    })
}
