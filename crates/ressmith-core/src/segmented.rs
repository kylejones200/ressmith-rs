//! Segmented decline curves: user-specified segment windows, each fitted
//! independently with the Arps fitters, with an optional continuity check
//! at boundaries.
//!
//! Transliterated from `ressmith/primitives/segmented.py` and the
//! `DeclineSegment` contract in `ressmith/objects/domain.py`.

use serde::{Deserialize, Serialize};

use crate::error::CoreError;
use crate::fit::{fit_decline, ArpsKind, FitOptions};
use crate::models::{arps, DeclineModel, ModelKind, RateModel};

/// One fitted Arps segment. Parameter contract from `DeclineSegment`:
/// qi > 0, di > 0, 0 <= b <= 2.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Segment {
    pub kind: ArpsKind,
    pub qi: f64,
    pub di: f64,
    pub b: f64,
    /// Segment window in day offsets from the series origin.
    pub t_start: f64,
    pub t_end: f64,
}

impl Segment {
    pub fn new(
        kind: ArpsKind,
        qi: f64,
        di: f64,
        b: f64,
        t_start: f64,
        t_end: f64,
    ) -> Result<Self, CoreError> {
        if qi <= 0.0 || qi.is_nan() {
            return Err(CoreError::InvalidParameter(format!(
                "qi must be positive, got {qi}"
            )));
        }
        if di <= 0.0 || di.is_nan() {
            return Err(CoreError::InvalidParameter(format!(
                "di must be positive, got {di}"
            )));
        }
        if !(0.0..=2.0).contains(&b) {
            return Err(CoreError::InvalidParameter(format!(
                "b must be in [0, 2], got {b}"
            )));
        }
        if t_end <= t_start {
            return Err(CoreError::InvalidParameter(format!(
                "segment end ({t_end}) must be after start ({t_start})"
            )));
        }
        Ok(Self {
            kind,
            qi,
            di,
            b,
            t_start,
            t_end,
        })
    }

    /// Rates at day offsets local to the segment start.
    pub fn rate_local(&self, t_local: &[f64]) -> Result<Vec<f64>, CoreError> {
        match self.kind {
            ArpsKind::Exponential => Ok(arps::exponential_rate(t_local, self.qi, self.di, 0.0)),
            ArpsKind::Harmonic => Ok(arps::harmonic_rate(t_local, self.qi, self.di, 0.0)),
            ArpsKind::Hyperbolic => arps::hyperbolic_rate(t_local, self.qi, self.di, self.b, 0.0),
        }
    }
}

/// Fit a single segment (>= 3 points) with the matching Arps fitter.
/// Exponential fixes b = 0, harmonic b = 1, mirroring `fit_segment`.
pub fn fit_segment(
    t_local: &[f64],
    q: &[f64],
    kind: ArpsKind,
    t_start: f64,
    t_end: f64,
    opts: &FitOptions,
) -> Result<Segment, CoreError> {
    if t_local.len() < 3 {
        return Err(CoreError::InvalidInput(format!(
            "Segment must have at least 3 data points, got {}",
            t_local.len()
        )));
    }
    let model_kind = match kind {
        ArpsKind::Exponential => ModelKind::ArpsExponential,
        ArpsKind::Harmonic => ModelKind::ArpsHarmonic,
        ArpsKind::Hyperbolic => ModelKind::ArpsHyperbolic,
    };
    let outcome = fit_decline(model_kind, t_local, q, opts)?;
    let (qi, di, b) = match outcome.model {
        DeclineModel::ArpsExponential(p) => (p.qi, p.di, 0.0),
        DeclineModel::ArpsHarmonic(p) => (p.qi, p.di, 1.0),
        DeclineModel::ArpsHyperbolic(p) => (p.qi, p.di, p.b),
        _ => unreachable!("Arps fit returned non-Arps model"),
    };
    Segment::new(kind, qi, di, b, t_start, t_end)
}

/// Continuity check at a transition: end rate of `first` vs start rate of
/// `second`, within `tolerance` (relative to the larger of the two).
/// Mirrors `check_continuity` (default tolerance 0.01).
pub fn check_continuity(
    first: &Segment,
    second: &Segment,
    t_transition: f64,
    tolerance: f64,
) -> Result<(), String> {
    let t1_local = t_transition - first.t_start;
    let q1_end = first.rate_local(&[t1_local]).map_err(|e| e.to_string())?[0];
    let q2_start = second.rate_local(&[0.0]).map_err(|e| e.to_string())?[0];

    let abs_tolerance = q1_end.max(q2_start) * tolerance;
    if (q1_end - q2_start).abs() > abs_tolerance {
        return Err(format!(
            "Rate discontinuity at transition: segment1 end={q1_end:.2}, segment2 start={q2_start:.2}"
        ));
    }
    Ok(())
}

/// A sequence of fitted segments forming one decline profile.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SegmentedDecline {
    pub segments: Vec<Segment>,
    /// Continuity errors collected at fit time (empty when continuous).
    pub continuity_errors: Vec<String>,
}

impl RateModel for SegmentedDecline {
    /// Rates at global day offsets: each offset is evaluated by the segment
    /// whose [t_start, t_end) window contains it (last segment extends to
    /// infinity for forecasting past the history).
    fn rate_at(&self, t_days: &[f64]) -> Result<Vec<f64>, CoreError> {
        if self.segments.is_empty() {
            return Err(CoreError::InvalidInput("no segments".into()));
        }
        let mut rates = Vec::with_capacity(t_days.len());
        for &ti in t_days {
            let segment = self
                .segments
                .iter()
                .find(|s| ti >= s.t_start && ti < s.t_end)
                .unwrap_or_else(|| self.segments.last().unwrap());
            rates.push(segment.rate_local(&[ti - segment.t_start])?[0]);
        }
        Ok(rates)
    }

    fn kind(&self) -> ModelKind {
        // Segmented profiles are Arps piecewise; report the base family of
        // the first segment for registry purposes.
        match self.segments.first().map(|s| s.kind) {
            Some(ArpsKind::Exponential) => ModelKind::ArpsExponential,
            Some(ArpsKind::Harmonic) => ModelKind::ArpsHarmonic,
            _ => ModelKind::ArpsHyperbolic,
        }
    }
}
