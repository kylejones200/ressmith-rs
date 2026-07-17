//! Per-model parameter bounds, transliterated from
//! `ressmith/primitives/constraints.py::get_default_bounds`.

use crate::models::ModelKind;

/// Box bounds for one parameter; `upper = f64::INFINITY` means unbounded.
#[derive(Clone, Copy, Debug)]
pub struct Bound {
    pub lower: f64,
    pub upper: f64,
}

impl Bound {
    pub const fn new(lower: f64, upper: f64) -> Self {
        Self { lower, upper }
    }

    // Not f64::clamp: max/min maps NaN to the lower bound, which keeps a
    // Nelder-Mead vertex alive after a non-finite excursion instead of
    // propagating NaN through the simplex.
    #[allow(clippy::manual_clamp)]
    pub fn clamp(&self, value: f64) -> f64 {
        value.max(self.lower).min(self.upper)
    }
}

/// Bounds in the model's canonical parameter order (same order as the
/// fitters' optimization vectors).
pub fn default_bounds(kind: ModelKind) -> Vec<Bound> {
    const QI: Bound = Bound::new(0.01, f64::INFINITY);
    match kind {
        ModelKind::ArpsExponential | ModelKind::ArpsHarmonic => {
            vec![QI, Bound::new(1e-6, 1.0)]
        }
        ModelKind::ArpsHyperbolic => {
            vec![QI, Bound::new(1e-6, 1.0), Bound::new(0.01, 0.99)]
        }
        ModelKind::LinearDecline => {
            vec![QI, Bound::new(0.0, f64::INFINITY)]
        }
        ModelKind::PowerLaw => {
            vec![QI, Bound::new(1e-6, 10.0), Bound::new(0.1, 2.0)]
        }
        ModelKind::Duong => {
            vec![QI, Bound::new(1e-6, 10.0), Bound::new(0.1, 2.0)]
        }
        ModelKind::StretchedExponential => {
            vec![QI, Bound::new(1.0, 1000.0), Bound::new(0.1, 1.0)]
        }
        // Composite variants are fitted through their base Arps fit, not a
        // direct parameter search; these bounds cover the base parameters.
        ModelKind::HyperbolicToExponential | ModelKind::FixedTerminalDecline => {
            vec![QI, Bound::new(1e-6, 1.0), Bound::new(0.01, 0.99)]
        }
    }
}
