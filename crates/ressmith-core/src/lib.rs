//! ressmith-core: reservoir-engineering kernel.
//!
//! Pure numerical kernel: decline-curve models, fitting, reserves,
//! economics, diagnostics, and uncertainty. No IO, no plotting, no
//! parallelism — those live in `ressmith-flow`.
//!
//! Numerical contracts are locked to the Python `ressmith` oracle via
//! golden fixtures in `parity/fixtures` (see `tests/parity.rs`).

pub mod diagnostics;
pub mod econ;
pub mod ensemble;
pub mod error;
pub mod fit;
pub mod models;
pub mod physics;
pub mod preprocess;
pub mod reserves;
pub mod segmented;
pub mod typecurve;
pub mod types;
pub mod uncertainty;
pub mod yields;

pub use error::CoreError;
pub use fit::{fit_decline, FitMethod, FitOptions, FitOutcome};
pub use models::{DeclineModel, ModelKind, RateModel};
