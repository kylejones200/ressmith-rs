//! Decline-curve fitting: bounded Nelder–Mead from ramp-aware initial
//! guesses, with the deterministic grid fallback and the recovery
//! contract from `ressmith/primitives/decline.py`:
//!
//! 1. Run the local optimizer from the ramp-aware guess.
//! 2. If it converged cleanly, return its result (`FitMethod::Optimizer`).
//! 3. Otherwise keep any finite result as a *candidate*, run the grid
//!    search, and return whichever has lower SSE
//!    (`OptimizerRecovered` vs `GridFallback`).
//!
//! Unlike the Python original — where only the Arps trio had the recovery
//! step — the contract applies uniformly to every fitted model. This is an
//! intentional, strictly-SSE-better divergence.

pub mod bounds;
pub mod guess;
pub mod linspace;
pub mod nelder_mead;

use serde::{Deserialize, Serialize};

use crate::error::CoreError;
use crate::models::{
    advanced, arps, variants, ArpsExponential, ArpsHarmonic, ArpsHyperbolic, DeclineModel, Duong,
    FixedTerminalDecline, HyperbolicToExponential, LinearDecline, ModelKind, PowerLaw,
    StretchedExponential,
};
use bounds::default_bounds;
use guess::{initial_guess_exponential, initial_guess_harmonic, initial_guess_hyperbolic};
use linspace::linspace;
use nelder_mead::minimize;

/// How the returned parameters were obtained. Machine-readable honest
/// degradation: consumers can gate on this instead of parsing warnings.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FitMethod {
    /// Local optimizer converged cleanly.
    Optimizer,
    /// Optimizer did not converge, but its candidate beat the grid on SSE.
    OptimizerRecovered,
    /// Grid-search result won (optimizer absent, non-finite, or beaten).
    /// When the optimizer is enabled, the grid winner is Nelder-Mead
    /// polished, so parameters may sit off the raw grid lattice.
    GridFallback,
    /// Closed-form fit (linear least squares, composite variants).
    ClosedForm,
}

#[derive(Clone, Debug)]
pub struct FitOptions {
    /// Maximum Nelder–Mead iterations.
    pub max_iters: usize,
    /// Disable the local optimizer entirely (grid only) — mirrors
    /// `use_scipy=False`.
    pub use_optimizer: bool,
    /// Options for `FixedTerminalDecline` composite fits.
    pub fixed_terminal: FixedTerminalOptions,
}

impl Default for FitOptions {
    fn default() -> Self {
        Self {
            max_iters: 600,
            use_optimizer: true,
            fixed_terminal: FixedTerminalOptions::default(),
        }
    }
}

/// Base decline family for composite fits.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ArpsKind {
    Exponential,
    Harmonic,
    Hyperbolic,
}

/// Transition trigger for fixed terminal decline
/// (`ressmith/primitives/variants.py::fit_fixed_terminal_decline`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Transition {
    /// Switch when the instantaneous decline rate reaches the threshold
    /// (defaults to the terminal monthly rate when no value is given).
    Rate(Option<f64>),
    /// Switch at a fixed time (defaults to 60.0 when no value is given).
    Time(Option<f64>),
}

#[derive(Clone, Copy, Debug)]
pub struct FixedTerminalOptions {
    pub kind: ArpsKind,
    /// Annual terminal decline rate (0.05 = 5%/yr).
    pub terminal_decline_rate: f64,
    pub transition: Transition,
}

impl Default for FixedTerminalOptions {
    fn default() -> Self {
        Self {
            kind: ArpsKind::Hyperbolic,
            terminal_decline_rate: 0.05,
            transition: Transition::Rate(None),
        }
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct FitOutcome {
    pub model: DeclineModel,
    pub sse: f64,
    pub method: FitMethod,
    pub warnings: Vec<String>,
}

fn sse(pred: &[f64], q: &[f64]) -> f64 {
    pred.iter().zip(q).map(|(p, o)| (o - p) * (o - p)).sum()
}

fn validate_series(t: &[f64], q: &[f64]) -> Result<(), CoreError> {
    if t.len() != q.len() {
        return Err(CoreError::InvalidInput(format!(
            "t and q must be aligned, got {} vs {}",
            t.len(),
            q.len()
        )));
    }
    if t.is_empty() {
        return Err(CoreError::InvalidInput("empty series".into()));
    }
    Ok(())
}

/// Fit `kind` to `(t_days, q)`. See module docs for the recovery contract.
pub fn fit_decline(
    kind: ModelKind,
    t: &[f64],
    q: &[f64],
    opts: &FitOptions,
) -> Result<FitOutcome, CoreError> {
    validate_series(t, q)?;
    match kind {
        ModelKind::ArpsExponential => fit_arps_exponential(t, q, opts),
        ModelKind::ArpsHyperbolic => fit_arps_hyperbolic(t, q, opts),
        ModelKind::ArpsHarmonic => fit_arps_harmonic(t, q, opts),
        ModelKind::LinearDecline => fit_linear(t, q),
        ModelKind::PowerLaw => fit_power_law(t, q, opts),
        ModelKind::Duong => fit_duong(t, q, opts),
        ModelKind::StretchedExponential => fit_stretched_exponential(t, q, opts),
        ModelKind::HyperbolicToExponential => fit_hyperbolic_to_exponential(t, q),
        ModelKind::FixedTerminalDecline => fit_fixed_terminal(t, q, &opts.fixed_terminal),
    }
}

/// Shared optimizer-then-grid pipeline. `objective` scores a parameter
/// vector; `grid` yields the deterministic fallback candidates in the
/// exact Python iteration order (first strict improvement wins).
fn optimize_with_recovery<F, G>(
    objective: F,
    x0: Vec<f64>,
    kind: ModelKind,
    opts: &FitOptions,
    grid: G,
) -> (Vec<f64>, f64, FitMethod)
where
    F: Fn(&[f64]) -> f64,
    G: Fn(&dyn Fn(&[f64]) -> f64) -> (Vec<f64>, f64),
{
    let bounds = default_bounds(kind);
    let mut candidate: Option<(Vec<f64>, f64, bool)> = None;
    if opts.use_optimizer {
        let (x, fx, converged) = nm_with_restarts(&objective, &x0, &bounds, opts.max_iters);
        if x.iter().all(|v| v.is_finite()) && fx.is_finite() {
            candidate = Some((x, fx, converged));
        }
    }

    // The grid returns its default with SSE = +inf when no point improved
    // (all-NaN objective), exactly like Python's `best_error = np.inf` —
    // a finite optimizer candidate then wins the comparisons below.
    let (grid_x, mut grid_sse) = grid(&(|x: &[f64]| objective(x)));
    let mut grid_x = grid_x;

    // Polish the grid winner: coarse grids leave SSE on the table that
    // scipy's gradient steps recovered in the oracle. Required to hold the
    // SSE-dominance contract (never worse than Python).
    if opts.use_optimizer && grid_sse.is_finite() {
        let (px, pfx, _) = nm_with_restarts(&objective, &grid_x, &bounds, opts.max_iters);
        if px.iter().all(|v| v.is_finite()) && pfx < grid_sse {
            grid_x = px;
            grid_sse = pfx;
        }
    }

    match candidate {
        Some((x, fx, converged)) if fx <= grid_sse => {
            let method = if converged {
                FitMethod::Optimizer
            } else {
                FitMethod::OptimizerRecovered
            };
            (x, fx, method)
        }
        _ => (grid_x, grid_sse, FitMethod::GridFallback),
    }
}

/// Nelder–Mead with restarts: rebuild the simplex around the incumbent
/// until improvement stalls. Guards against premature simplex collapse,
/// which a single NM run is prone to on these unscaled SSE objectives.
fn nm_with_restarts<F>(
    objective: &F,
    x0: &[f64],
    bounds: &[bounds::Bound],
    max_iters: usize,
) -> (Vec<f64>, f64, bool)
where
    F: Fn(&[f64]) -> f64,
{
    const MAX_RESTARTS: usize = 5;
    const REL_IMPROVEMENT_FLOOR: f64 = 1e-10;

    let mut best = minimize(objective, x0, bounds, max_iters)
        .expect("nelder_mead bounds must match x0 (caller invariant)");
    for _ in 0..MAX_RESTARTS {
        let next = minimize(objective, &best.x, bounds, max_iters)
            .expect("nelder_mead bounds must match x0 (caller invariant)");
        let improved = next.fx < best.fx - REL_IMPROVEMENT_FLOOR * (1.0 + best.fx.abs());
        if next.fx < best.fx {
            best = next;
        }
        if !improved {
            break;
        }
    }
    (best.x, best.fx, best.converged)
}

/// Exhaustive grid scan preserving Python's iteration order and strict `<`
/// improvement rule (ties keep the earlier point).
fn scan_grid(
    ranges: &[Vec<f64>],
    objective: &dyn Fn(&[f64]) -> f64,
    default_x: Vec<f64>,
) -> (Vec<f64>, f64) {
    let mut best_x = default_x;
    let mut best_error = f64::INFINITY;
    let mut index = vec![0usize; ranges.len()];
    let mut x = vec![0.0; ranges.len()];
    'outer: loop {
        for (d, &i) in index.iter().enumerate() {
            x[d] = ranges[d][i];
        }
        let error = objective(&x);
        if error < best_error {
            best_error = error;
            best_x = x.clone();
        }
        // Odometer increment, last dimension fastest (matches the nested
        // Python loops).
        let mut d = ranges.len();
        loop {
            if d == 0 {
                break 'outer;
            }
            d -= 1;
            index[d] += 1;
            if index[d] < ranges[d].len() {
                break;
            }
            index[d] = 0;
        }
    }
    (best_x, best_error)
}

fn q_max(q: &[f64]) -> f64 {
    q.iter().cloned().fold(f64::MIN, f64::max)
}

fn fit_arps_exponential(t: &[f64], q: &[f64], opts: &FitOptions) -> Result<FitOutcome, CoreError> {
    let objective = |x: &[f64]| sse(&arps::exponential_rate(t, x[0], x[1], 0.0), q);
    let g = initial_guess_exponential(t, q);
    let ranges = vec![
        linspace(q_max(q) * 0.5, q_max(q) * 2.0, 50),
        linspace(1e-4, 0.5, 50),
    ];
    let default_x = vec![q[0], 0.1];
    let (x, fx, method) = optimize_with_recovery(
        objective,
        vec![g.qi, g.di],
        ModelKind::ArpsExponential,
        opts,
        |obj| scan_grid(&ranges, obj, default_x.clone()),
    );
    Ok(FitOutcome {
        model: DeclineModel::ArpsExponential(ArpsExponential { qi: x[0], di: x[1] }),
        sse: fx,
        method,
        warnings: Vec::new(),
    })
}

fn fit_arps_hyperbolic(t: &[f64], q: &[f64], opts: &FitOptions) -> Result<FitOutcome, CoreError> {
    let objective = |x: &[f64]| match arps::hyperbolic_rate(t, x[0], x[1], x[2], 0.0) {
        Ok(pred) => sse(&pred, q),
        Err(_) => f64::INFINITY,
    };
    let g = initial_guess_hyperbolic(t, q);
    let ranges = vec![
        linspace(q_max(q) * 0.5, q_max(q) * 2.0, 30),
        linspace(1e-4, 0.5, 30),
        linspace(0.1, 0.9, 20),
    ];
    let default_x = vec![q[0], 0.1, 0.5];
    let (x, fx, method) = optimize_with_recovery(
        objective,
        vec![g.qi, g.di, g.b],
        ModelKind::ArpsHyperbolic,
        opts,
        |obj| scan_grid(&ranges, obj, default_x.clone()),
    );
    Ok(FitOutcome {
        model: DeclineModel::ArpsHyperbolic(ArpsHyperbolic {
            qi: x[0],
            di: x[1],
            b: x[2],
        }),
        sse: fx,
        method,
        warnings: Vec::new(),
    })
}

fn fit_arps_harmonic(t: &[f64], q: &[f64], opts: &FitOptions) -> Result<FitOutcome, CoreError> {
    let objective = |x: &[f64]| sse(&arps::harmonic_rate(t, x[0], x[1], 0.0), q);
    let g = initial_guess_harmonic(t, q);
    let ranges = vec![
        linspace(q_max(q) * 0.5, q_max(q) * 2.0, 50),
        linspace(1e-4, 0.5, 50),
    ];
    let default_x = vec![q[0], 0.1];
    let (x, fx, method) = optimize_with_recovery(
        objective,
        vec![g.qi, g.di],
        ModelKind::ArpsHarmonic,
        opts,
        |obj| scan_grid(&ranges, obj, default_x.clone()),
    );
    Ok(FitOutcome {
        model: DeclineModel::ArpsHarmonic(ArpsHarmonic { qi: x[0], di: x[1] }),
        sse: fx,
        method,
        warnings: Vec::new(),
    })
}

fn fit_power_law(t: &[f64], q: &[f64], opts: &FitOptions) -> Result<FitOutcome, CoreError> {
    let objective = |x: &[f64]| sse(&advanced::power_law_rate(t, x[0], x[1], x[2], 0.0), q);
    let g = initial_guess_hyperbolic(t, q);
    let x0 = vec![g.qi, g.di, 0.5];
    let ranges = vec![
        linspace(q_max(q) * 0.5, q_max(q) * 2.0, 20),
        linspace(1e-4, 1.0, 20),
        linspace(0.1, 1.5, 15),
    ];
    let (x, fx, method) =
        optimize_with_recovery(objective, x0.clone(), ModelKind::PowerLaw, opts, |obj| {
            scan_grid(&ranges, obj, x0.clone())
        });
    Ok(FitOutcome {
        model: DeclineModel::PowerLaw(PowerLaw {
            qi: x[0],
            di: x[1],
            n: x[2],
        }),
        sse: fx,
        method,
        warnings: Vec::new(),
    })
}

fn fit_duong(t: &[f64], q: &[f64], opts: &FitOptions) -> Result<FitOutcome, CoreError> {
    let objective = |x: &[f64]| sse(&advanced::duong_rate(t, x[0], x[1], x[2], 0.0), q);
    let g = initial_guess_hyperbolic(t, q);
    let x0 = vec![g.qi, 0.1, 0.5];
    let ranges = vec![
        linspace(q_max(q) * 0.5, q_max(q) * 2.0, 20),
        linspace(1e-4, 2.0, 20),
        linspace(0.1, 1.5, 15),
    ];
    let (x, fx, method) =
        optimize_with_recovery(objective, x0.clone(), ModelKind::Duong, opts, |obj| {
            scan_grid(&ranges, obj, x0.clone())
        });
    Ok(FitOutcome {
        model: DeclineModel::Duong(Duong {
            qi: x[0],
            a: x[1],
            m: x[2],
        }),
        sse: fx,
        method,
        warnings: Vec::new(),
    })
}

fn fit_stretched_exponential(
    t: &[f64],
    q: &[f64],
    opts: &FitOptions,
) -> Result<FitOutcome, CoreError> {
    let objective = |x: &[f64]| {
        sse(
            &advanced::stretched_exponential_rate(t, x[0], x[1], x[2], 0.0),
            q,
        )
    };
    let g = initial_guess_hyperbolic(t, q);
    let t_last = t[t.len() - 1];
    let x0 = vec![g.qi, t_last * 0.5, 0.5];
    let tau_start = if t.len() > 1 { t[1] } else { 1.0 };
    let ranges = vec![
        linspace(q_max(q) * 0.5, q_max(q) * 2.0, 20),
        linspace(tau_start, t_last * 2.0, 20),
        linspace(0.1, 1.0, 15),
    ];
    let (x, fx, method) = optimize_with_recovery(
        objective,
        x0.clone(),
        ModelKind::StretchedExponential,
        opts,
        |obj| scan_grid(&ranges, obj, x0.clone()),
    );
    Ok(FitOutcome {
        model: DeclineModel::StretchedExponential(StretchedExponential {
            qi: x[0],
            tau: x[1],
            beta: x[2],
        }),
        sse: fx,
        method,
        warnings: Vec::new(),
    })
}

fn fit_linear(t: &[f64], q: &[f64]) -> Result<FitOutcome, CoreError> {
    let (q0, m) = variants::fit_linear(t, q)?;
    let model = DeclineModel::LinearDecline(LinearDecline { q0, m });
    let pred = variants::linear_rate(t, q0, m);
    Ok(FitOutcome {
        model,
        sse: sse(&pred, q),
        method: FitMethod::ClosedForm,
        warnings: Vec::new(),
    })
}

/// Guess-based fit, parity with the Python
/// `HyperbolicToExponentialSwitchModel.fit`: hyperbolic initial guess,
/// `t_switch = 0.67 * t_span`, `di_exp = di` guess.
fn fit_hyperbolic_to_exponential(t: &[f64], q: &[f64]) -> Result<FitOutcome, CoreError> {
    let g = initial_guess_hyperbolic(t, q);
    let t_span = if t.len() > 1 {
        t[t.len() - 1] - t[0]
    } else {
        1.0
    };
    let params = HyperbolicToExponential {
        qi: g.qi,
        di: g.di,
        b: g.b,
        t_switch: t_span * 0.67,
        di_exp: g.di,
    };
    let pred = crate::models::switch::hyperbolic_to_exponential_rate(
        t,
        params.qi,
        params.di,
        params.b,
        params.t_switch,
        params.di_exp,
    )?;
    Ok(FitOutcome {
        model: DeclineModel::HyperbolicToExponential(params),
        sse: sse(&pred, q),
        method: FitMethod::ClosedForm,
        warnings: vec![
            "hyperbolic_to_exponential fit is guess-based (initial-guess parameters, \
             t_switch = 0.67 * span); parity with the Python model"
                .into(),
        ],
    })
}

/// Composite fit from `ressmith/primitives/variants.py::fit_fixed_terminal_decline`:
/// fit the base Arps model, then place the switch by rate threshold or time.
fn fit_fixed_terminal(
    t: &[f64],
    q: &[f64],
    opts: &FixedTerminalOptions,
) -> Result<FitOutcome, CoreError> {
    let base_opts = FitOptions::default();
    let (qi, di, b) = match opts.kind {
        ArpsKind::Exponential => {
            let outcome = fit_arps_exponential(t, q, &base_opts)?;
            match outcome.model {
                DeclineModel::ArpsExponential(p) => (p.qi, p.di, 0.0),
                _ => unreachable!(),
            }
        }
        ArpsKind::Harmonic => {
            let outcome = fit_arps_harmonic(t, q, &base_opts)?;
            match outcome.model {
                DeclineModel::ArpsHarmonic(p) => (p.qi, p.di, 1.0),
                _ => unreachable!(),
            }
        }
        ArpsKind::Hyperbolic => {
            let outcome = fit_arps_hyperbolic(t, q, &base_opts)?;
            match outcome.model {
                DeclineModel::ArpsHyperbolic(p) => (p.qi, p.di, p.b),
                _ => unreachable!(),
            }
        }
    };

    let terminal_decline_monthly = opts.terminal_decline_rate / 12.0;
    let t_last = t[t.len() - 1];
    let t_switch = match opts.transition {
        Transition::Time(value) => value.unwrap_or(60.0),
        Transition::Rate(value) => {
            let threshold = value.unwrap_or(terminal_decline_monthly);
            if b > 0.0 {
                // D(t) = di / (1 + b*di*t) = threshold  =>  t = (di/th - 1)/(b*di)
                ((di / threshold - 1.0) / (b * di)).clamp(0.0, t_last * 2.0)
            } else {
                0.0
            }
        }
    };

    let params = FixedTerminalDecline {
        qi,
        di,
        b,
        t_switch,
        di_terminal: terminal_decline_monthly,
    };
    let pred =
        variants::fixed_terminal_decline_rate(t, qi, di, b, t_switch, terminal_decline_monthly)?;
    Ok(FitOutcome {
        model: DeclineModel::FixedTerminalDecline(params),
        sse: sse(&pred, q),
        method: FitMethod::ClosedForm,
        warnings: Vec::new(),
    })
}
