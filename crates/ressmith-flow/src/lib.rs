//! ressmith-flow: workflows, IO, and the field-scale runner over the
//! `ressmith-core` kernel.
//!
//! Layering is enforced by the crate boundary: everything here reaches the
//! kernel only through `ressmith-core`'s public API. No plotting; heavy
//! parallelism lives in `runner` (rayon) only.

pub mod backtest;
pub mod calendar;
pub mod config;
pub mod ensemble;
pub mod error;
pub mod evaluate;
pub mod frame;
pub mod io;
pub mod leakage;
pub mod multiphase;
pub mod physics;
pub mod portfolio;
pub mod runner;
pub mod scenario;
pub mod schema;
pub mod uncertainty;
pub mod workflow;

pub use error::FlowError;
pub use frame::WellFrame;
pub use workflow::{fit_forecast, full_run, FitForecast, FitForecastOptions};
