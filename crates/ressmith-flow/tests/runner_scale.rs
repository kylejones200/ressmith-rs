//! Field-runner scale test: a synthetic 10k-well batch with injected
//! failures must complete with correct per-well accounting, in input order.

use chrono::NaiveDate;
use ressmith_core::models::arps;
use ressmith_core::types::Frequency;
use ressmith_core::ModelKind;
use ressmith_flow::frame::WellFrame;
use ressmith_flow::runner::{collect_run_output, run_field, RunnerConfig};
use ressmith_flow::workflow::FitForecastOptions;

fn synthetic_well(seed: u64, broken: bool) -> WellFrame {
    let n = 24usize;
    let start = NaiveDate::from_ymd_opt(2019, 1, 31).unwrap();
    let dates: Vec<NaiveDate> = (0..n)
        .map(|i| start + chrono::Months::new(i as u32))
        .collect();
    let t: Vec<f64> = dates
        .iter()
        .map(|d| (*d - dates[0]).num_days() as f64)
        .collect();

    let qi = 200.0 + (seed % 1800) as f64;
    let di = 0.002 + (seed % 17) as f64 * 0.001;
    let mut q = arps::hyperbolic_rate(&t, qi, di, 0.6, 0.0).unwrap();
    // Deterministic wobble.
    let mut state = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
    for v in q.iter_mut() {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        let wobble = ((state >> 33) as f64 / (1u64 << 31) as f64) - 0.5;
        *v = (*v * (1.0 + 0.05 * wobble)).max(0.0);
    }
    if broken {
        // Injected failure: negative rates violate the input contract.
        q[3] = -1.0;
    }
    WellFrame {
        grid: ressmith_core::types::TimeGrid::from_dates(&dates).unwrap(),
        oil: Some(q),
        gas: None,
        water: None,
    }
}

#[test]
fn ten_thousand_wells_with_injected_failures() {
    const N: usize = 10_000;
    const FAILURE_EVERY: usize = 97;

    let wells: Vec<(String, WellFrame)> = (0..N)
        .map(|i| {
            let broken = i % FAILURE_EVERY == 0;
            (format!("WELL-{i:05}"), synthetic_well(i as u64, broken))
        })
        .collect();

    let opts = FitForecastOptions {
        horizon: 12,
        frequency: Frequency::MonthEnd,
        // Grid-only fits keep this scale test fast; optimizer coverage
        // lives in the parity/differential suites.
        fit: ressmith_core::fit::FitOptions {
            use_optimizer: false,
            ..Default::default()
        },
        ..FitForecastOptions::default()
    };
    let cfg = RunnerConfig {
        chunk_size: 512,
        max_retries: 1,
        checkpoint_dir: None,
    };

    let outcomes = run_field(&wells, ModelKind::ArpsExponential, &opts, &cfg).unwrap();
    assert_eq!(outcomes.len(), N);

    // Input order preserved.
    for (i, outcome) in outcomes.iter().enumerate() {
        assert_eq!(outcome.well_id, format!("WELL-{i:05}"));
    }

    let expected_failures = N.div_ceil(FAILURE_EVERY);
    let failures = outcomes.iter().filter(|o| o.result.is_err()).count();
    assert_eq!(
        failures, expected_failures,
        "exactly the injected wells fail"
    );

    // Failed wells exhausted retries; successful wells needed one attempt.
    for outcome in &outcomes {
        match &outcome.result {
            Ok(_) => assert_eq!(outcome.attempts, 1),
            Err(message) => {
                assert_eq!(outcome.attempts, cfg.max_retries + 1);
                assert!(
                    message.contains("negative"),
                    "unexpected failure: {message}"
                );
            }
        }
    }

    let output = collect_run_output(&outcomes);
    assert_eq!(output.parameters.len(), N);
    assert_eq!(
        output.parameters.iter().filter(|p| !p.success).count(),
        expected_failures
    );
    // Every failed well leaves an error event; forecasts exist only for
    // successful wells.
    assert!(
        output
            .events
            .iter()
            .filter(|e| e.event_type == "error")
            .count()
            == expected_failures
    );
    assert_eq!(
        output.forecasts.len(),
        (N - expected_failures) * opts.horizon
    );
}
