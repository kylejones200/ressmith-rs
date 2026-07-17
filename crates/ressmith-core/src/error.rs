use thiserror::Error;

/// Errors raised by the kernel.
#[derive(Debug, Error)]
pub enum CoreError {
    #[error("invalid parameter: {0}")]
    InvalidParameter(String),

    #[error("invalid input: {0}")]
    InvalidInput(String),

    #[error("fit failed: {0}")]
    FitFailed(String),

    #[error("time grid error: {0}")]
    TimeGrid(String),
}
