//! Economics: cashflow construction, NPV, IRR, payout.
//!
//! The NPV convention is the canonical one from
//! `pydca/decline_curve/economics.py::npv_from_cashflow` (parity-locked at
//! 1e-12 relative): the discount rate is ANNUAL, applied at the effective
//! per-period rate `(1 + r)^(1/periods_per_year) - 1`, and period 0 is
//! undiscounted (capex at t = 0).

use serde::{Deserialize, Serialize};

use crate::error::CoreError;
use crate::types::{Phase, PhaseMap};

/// Economic assumptions. Replaces the Python `EconSpec` dataclass; prices
/// and tax are typed instead of `dict[str, float]`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EconSpec {
    /// Price per unit by phase (e.g. $/bbl oil, $/mcf gas).
    pub prices: PhaseMap<f64>,
    /// Fixed operating cost per period.
    pub opex: f64,
    /// Up-front capital cost, applied at period 0.
    pub capex: f64,
    /// Annual discount rate (0.10 = 10%/yr).
    pub discount_rate: f64,
    /// Tax rate on positive (revenue + opex) income, if any.
    pub tax_rate: Option<f64>,
}

/// Per-period cashflow table (struct-of-arrays; replaces the pandas frame).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CashflowTable {
    pub revenue: Vec<f64>,
    pub opex: Vec<f64>,
    pub capex: Vec<f64>,
    pub taxes: Option<Vec<f64>>,
    pub net_cashflow: Vec<f64>,
}

/// Economics result. Replaces the Python `EconResult`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EconOutcome {
    pub cashflow: CashflowTable,
    pub npv: f64,
    pub irr: Option<f64>,
    /// First period index where cumulative net cashflow turns non-negative.
    pub payout_period: Option<usize>,
}

/// Build the per-period cashflow from forecast rates.
///
/// `rates` is the primary-phase forecast; `by_phase` (when present)
/// contributes each phase's revenue at its price — mirroring the Python
/// `metadata["phases"]` path in `cashflow_from_forecast`. Without phase
/// data, revenue = rates × the price of `primary_phase` (or the only
/// price given).
pub fn build_cashflow(
    rates: &[f64],
    by_phase: Option<&PhaseMap<Vec<f64>>>,
    primary_phase: Phase,
    spec: &EconSpec,
) -> Result<CashflowTable, CoreError> {
    let n = rates.len();
    if n == 0 {
        return Err(CoreError::InvalidInput("empty forecast".into()));
    }

    let mut revenue = vec![0.0; n];
    match by_phase {
        Some(phases) => {
            for phase in [Phase::Oil, Phase::Gas, Phase::Water] {
                if let (Some(phase_rates), Some(price)) =
                    (phases.get(phase), spec.prices.get(phase))
                {
                    if phase_rates.len() != n {
                        return Err(CoreError::InvalidInput(format!(
                            "{} forecast has {} points, expected {n}",
                            phase.name(),
                            phase_rates.len()
                        )));
                    }
                    for (r, pr) in revenue.iter_mut().zip(phase_rates) {
                        *r += pr * price;
                    }
                }
            }
        }
        None => {
            let price = spec
                .prices
                .get(primary_phase)
                .or(spec.prices.oil.as_ref())
                .or(spec.prices.gas.as_ref())
                .or(spec.prices.water.as_ref())
                .ok_or_else(|| CoreError::InvalidInput("no price assumptions".into()))?;
            for (r, rate) in revenue.iter_mut().zip(rates) {
                *r = rate * price;
            }
        }
    }

    let opex: Vec<f64> = vec![-spec.opex; n];
    let mut capex = vec![0.0; n];
    capex[0] = -spec.capex;

    let (taxes, net_cashflow) = if let Some(tax_rate) = spec.tax_rate {
        let taxes: Vec<f64> = revenue
            .iter()
            .zip(&opex)
            .map(|(r, o)| {
                let taxable = (r + o).max(0.0);
                -taxable * tax_rate
            })
            .collect();
        let net = (0..n)
            .map(|i| revenue[i] + opex[i] + capex[i] + taxes[i])
            .collect();
        (Some(taxes), net)
    } else {
        let net = (0..n).map(|i| revenue[i] + opex[i] + capex[i]).collect();
        (None, net)
    };

    Ok(CashflowTable {
        revenue,
        opex,
        capex,
        taxes,
        net_cashflow,
    })
}

/// NPV of a per-period net cashflow at an annual discount rate.
/// Convention locked to `decline_curve.economics.npv_from_cashflow`.
pub fn npv_of_cashflow(net_cashflow: &[f64], annual_rate: f64, periods_per_year: u32) -> f64 {
    let period_rate = (1.0 + annual_rate).powf(1.0 / periods_per_year as f64) - 1.0;
    // Per-period discount via pow (not running product): numpy_financial
    // computes (1+r)**arange(n) elementwise, and matching it keeps the
    // 1e-12 parity over long horizons.
    net_cashflow
        .iter()
        .enumerate()
        .map(|(i, cf)| cf / (1.0 + period_rate).powf(i as f64))
        .sum()
}

/// Annual IRR: Brent on [-0.99, 10.0]; on bracket failure, the Python grid
/// fallback (linspace(-0.9, 2.0, 1000), first sign change, linear interp).
/// Returns None when no root exists — honest N/A.
pub fn irr_of_cashflow(net_cashflow: &[f64], periods_per_year: u32) -> Option<f64> {
    let npv_at = |rate: f64| npv_of_cashflow(net_cashflow, rate, periods_per_year);

    if let Some(root) = brent(npv_at, -0.99, 10.0, 1e-12, 200) {
        return Some(root);
    }

    let rates = crate::fit::linspace::linspace(-0.9, 2.0, 1000);
    let npvs: Vec<f64> = rates.iter().map(|&r| npv_at(r)).collect();
    for i in 0..npvs.len() - 1 {
        let (n1, n2) = (npvs[i], npvs[i + 1]);
        // Product ≤ 0 brackets a root (including exact zeros). Prefer this
        // over signum(), which never returns 0 and treats ±0.0 as ±1.0.
        if !(n1.is_finite() && n2.is_finite()) || n1 * n2 > 0.0 {
            continue;
        }
        let (r1, r2) = (rates[i], rates[i + 1]);
        if n1 == 0.0 {
            return Some(r1);
        }
        if n2 == 0.0 {
            return Some(r2);
        }
        if n2 != n1 {
            return Some(r1 - n1 * (r2 - r1) / (n2 - n1));
        }
        return Some(r1);
    }
    None
}

/// First period where cumulative net cashflow is >= 0 (Python `EconTask`).
pub fn payout_period(net_cashflow: &[f64]) -> Option<usize> {
    let mut cumulative = 0.0;
    for (i, cf) in net_cashflow.iter().enumerate() {
        cumulative += cf;
        if cumulative >= 0.0 {
            return Some(i);
        }
    }
    None
}

/// Full economics evaluation: cashflow + NPV + IRR + payout.
pub fn evaluate_economics(
    rates: &[f64],
    by_phase: Option<&PhaseMap<Vec<f64>>>,
    primary_phase: Phase,
    spec: &EconSpec,
) -> Result<EconOutcome, CoreError> {
    let cashflow = build_cashflow(rates, by_phase, primary_phase, spec)?;
    let npv = npv_of_cashflow(&cashflow.net_cashflow, spec.discount_rate, 12);
    let irr = irr_of_cashflow(&cashflow.net_cashflow, 12);
    let payout = payout_period(&cashflow.net_cashflow);
    Ok(EconOutcome {
        cashflow,
        npv,
        irr,
        payout_period: payout,
    })
}

/// Brent–Dekker root finder on [a, b]. Returns None when f(a) and f(b) do
/// not bracket a root (mirrors scipy `brentq` raising ValueError).
fn brent<F: Fn(f64) -> f64>(f: F, a: f64, b: f64, tol: f64, max_iters: usize) -> Option<f64> {
    let (mut a, mut b) = (a, b);
    let (mut fa, mut fb) = (f(a), f(b));
    if !fa.is_finite() || !fb.is_finite() || fa * fb > 0.0 {
        return None;
    }
    if fa.abs() < fb.abs() {
        std::mem::swap(&mut a, &mut b);
        std::mem::swap(&mut fa, &mut fb);
    }
    let mut c = a;
    let mut fc = fa;
    let mut mflag = true;
    let mut d = 0.0;

    for _ in 0..max_iters {
        if fb == 0.0 || (b - a).abs() < tol {
            return Some(b);
        }
        let mut s = if fa != fc && fb != fc {
            // Inverse quadratic interpolation.
            a * fb * fc / ((fa - fb) * (fa - fc))
                + b * fa * fc / ((fb - fa) * (fb - fc))
                + c * fa * fb / ((fc - fa) * (fc - fb))
        } else {
            // Secant.
            b - fb * (b - a) / (fb - fa)
        };

        let low = (3.0 * a + b) / 4.0;
        let cond1 = !((low..=b).contains(&s) || (b..=low).contains(&s));
        let cond2 = mflag && (s - b).abs() >= (b - c).abs() / 2.0;
        let cond3 = !mflag && (s - b).abs() >= (c - d).abs() / 2.0;
        let cond4 = mflag && (b - c).abs() < tol;
        let cond5 = !mflag && (c - d).abs() < tol;
        if cond1 || cond2 || cond3 || cond4 || cond5 {
            s = (a + b) / 2.0;
            mflag = true;
        } else {
            mflag = false;
        }

        let fs = f(s);
        d = c;
        c = b;
        fc = fb;
        if fa * fs < 0.0 {
            b = s;
            fb = fs;
        } else {
            a = s;
            fa = fs;
        }
        if fa.abs() < fb.abs() {
            std::mem::swap(&mut a, &mut b);
            std::mem::swap(&mut fa, &mut fb);
        }
    }
    Some(b)
}
