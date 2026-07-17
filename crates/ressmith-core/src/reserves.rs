//! EUR (Estimated Ultimate Recovery) closed forms, transliterated from
//! `ressmith/primitives/reserves.py`: analytic integrals to the earlier of
//! the economic-limit time and `t_max`.
//!
//! Defaults mirror Python: `t_max = 360.0` (months), `econ_limit = 10.0`.

use crate::error::CoreError;
use crate::models::{DeclineModel, ModelKind};

pub const DEFAULT_T_MAX: f64 = 360.0;
pub const DEFAULT_ECON_LIMIT: f64 = 10.0;

/// EUR for exponential decline: (qi/di) * (1 - exp(-di * t_eff)).
pub fn eur_exponential(qi: f64, di: f64, t_max: f64, econ_limit: f64) -> Result<f64, CoreError> {
    if di <= 0.0 {
        return Err(CoreError::InvalidParameter(
            "Decline rate must be positive".into(),
        ));
    }
    if econ_limit >= qi {
        return Ok(0.0);
    }
    let t_econ = if econ_limit > 0.0 {
        -(econ_limit / qi).ln() / di
    } else {
        t_max
    };
    let t_effective = t_econ.min(t_max);
    Ok((qi / di) * (1.0 - (-di * t_effective).exp()))
}

/// EUR for hyperbolic decline (0 < b < 1), harmonic-routed near b = 1.
pub fn eur_hyperbolic(
    qi: f64,
    di: f64,
    b: f64,
    t_max: f64,
    econ_limit: f64,
) -> Result<f64, CoreError> {
    if di <= 0.0 {
        return Err(CoreError::InvalidParameter(
            "Decline rate must be positive".into(),
        ));
    }
    if b <= 0.0 || b >= 1.0 {
        return Err(CoreError::InvalidParameter(
            "b-factor must be between 0 and 1".into(),
        ));
    }
    if econ_limit >= qi {
        return Ok(0.0);
    }
    let t_econ = if econ_limit > 0.0 {
        (((qi / econ_limit).powf(b) - 1.0) / (b * di)).max(0.0)
    } else {
        t_max
    };
    let t_effective = t_econ.min(t_max);
    let eur = if (b - 1.0).abs() < 1e-6 {
        (qi / di) * (1.0 + di * t_effective).ln()
    } else {
        let term = 1.0 + b * di * t_effective;
        let exponent = -(1.0 - b) / b;
        (qi / (di * (1.0 - b))) * (1.0 - term.powf(exponent))
    };
    Ok(eur.max(0.0))
}

/// EUR for harmonic decline: (qi/di) * ln(1 + di * t_eff).
pub fn eur_harmonic(qi: f64, di: f64, t_max: f64, econ_limit: f64) -> Result<f64, CoreError> {
    if di <= 0.0 {
        return Err(CoreError::InvalidParameter(
            "Decline rate must be positive".into(),
        ));
    }
    if econ_limit >= qi {
        return Ok(0.0);
    }
    let t_econ = if econ_limit > 0.0 {
        ((qi / econ_limit - 1.0) / di).max(0.0)
    } else {
        t_max
    };
    let t_effective = t_econ.min(t_max);
    Ok(((qi / di) * (1.0 + di * t_effective).ln()).max(0.0))
}

/// EUR from a fitted model. Mirrors `calculate_eur_from_params` routing:
/// invalid hyperbolic b falls back to exponential; non-Arps models fall
/// back to exponential when they carry (qi, di); models without an EUR
/// closed form return None (honest N/A, like the Python `None`).
pub fn eur_of_model(model: &DeclineModel, t_max: f64, econ_limit: f64) -> Option<f64> {
    let (qi, di) = match *model {
        DeclineModel::ArpsExponential(p) => (p.qi, p.di),
        DeclineModel::ArpsHyperbolic(p) => (p.qi, p.di),
        DeclineModel::ArpsHarmonic(p) => (p.qi, p.di),
        // Python's `calculate_eur_from_params` routes any non-Arps model
        // exposing (qi, di) through the exponential formula.
        DeclineModel::PowerLaw(p) => (p.qi, p.di),
        DeclineModel::HyperbolicToExponential(p) => (p.qi, p.di),
        DeclineModel::FixedTerminalDecline(p) => (p.qi, p.di),
        // No (qi, di) parameterization — no EUR closed form. Honest N/A.
        DeclineModel::LinearDecline(_)
        | DeclineModel::Duong(_)
        | DeclineModel::StretchedExponential(_) => {
            return None;
        }
    };
    if qi <= 0.0 || di <= 0.0 {
        return None;
    }
    let result = match *model {
        DeclineModel::ArpsHyperbolic(p) if p.b > 0.0 && p.b < 1.0 => {
            eur_hyperbolic(qi, di, p.b, t_max, econ_limit)
        }
        DeclineModel::ArpsHarmonic(_) => eur_harmonic(qi, di, t_max, econ_limit),
        _ => eur_exponential(qi, di, t_max, econ_limit),
    };
    result.ok()
}
