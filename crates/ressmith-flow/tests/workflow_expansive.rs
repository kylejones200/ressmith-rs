//! Integration coverage for flow workflows beyond the differential harness.

use chrono::NaiveDate;
use ressmith_core::econ::EconSpec;
use ressmith_core::fit::{ArpsKind, FitOptions};
use ressmith_core::types::{Frequency, Phase, PhaseMap};
use ressmith_core::ModelKind;
use ressmith_flow::backtest::walk_forward_backtest;
use ressmith_flow::calendar::{
    convert_monthly_to_daily, days_in_month, weight_monthly_volumes_by_days,
};
use ressmith_flow::ensemble::{ensemble_forecast, EnsembleMethod};
use ressmith_flow::leakage::comprehensive_leakage_check;
use ressmith_flow::multiphase::{forecast_with_yields, YieldKind};
use ressmith_flow::portfolio::analyze_portfolio;
use ressmith_flow::scenario::{evaluate_scenarios, scenario_summary, EconOverride};
use ressmith_flow::uncertainty::probabilistic_forecast;
use ressmith_flow::workflow::{
    compare_models, estimate_eur, fit_forecast, fit_segmented_forecast, full_run,
    FitForecastOptions, SegmentWindow,
};
use ressmith_flow::WellFrame;

fn synthetic_frame(n: usize) -> WellFrame {
    let start = NaiveDate::from_ymd_opt(2020, 1, 1).unwrap();
    let dates: Vec<NaiveDate> = (0..n)
        .map(|i| start + chrono::Days::new(i as u64 * 30))
        .collect();
    let oil: Vec<f64> = (0..n).map(|i| 1000.0 * (-0.03 * i as f64).exp()).collect();
    let gas: Vec<f64> = oil.iter().map(|q| 1.2 * q).collect();
    WellFrame::new(&dates, Some(oil), Some(gas), None).unwrap()
}

fn base_econ() -> EconSpec {
    EconSpec {
        prices: PhaseMap {
            oil: Some(60.0),
            gas: Some(3.0),
            water: None,
        },
        opex: 5.0,
        capex: 50_000.0,
        discount_rate: 0.10,
        tax_rate: Some(0.2),
    }
}

#[test]
fn compare_models_and_full_run() {
    let frame = synthetic_frame(36);
    let opts = FitForecastOptions {
        horizon: 12,
        frequency: Frequency::MonthEnd,
        phase: Phase::Oil,
        ..FitForecastOptions::default()
    };

    let rows = compare_models(
        &frame,
        &[
            ModelKind::ArpsExponential,
            ModelKind::ArpsHyperbolic,
            ModelKind::ArpsHarmonic,
        ],
        &opts,
    );
    assert_eq!(rows.len(), 3);
    assert!(rows.iter().all(|r| r.error.is_none()));
    assert!(rows.iter().all(|r| r.rmse.is_finite() && r.eur.is_some()));

    let (fitted, econ) =
        full_run(&frame, ModelKind::ArpsHyperbolic, &opts, Some(&base_econ())).unwrap();
    assert_eq!(fitted.forecast.rate.len(), 12);
    let econ = econ.expect("econ requested");
    assert!(econ.npv.is_finite());

    let (fitted_only, none) = full_run(&frame, ModelKind::ArpsExponential, &opts, None).unwrap();
    assert!(none.is_none());
    assert!(fitted_only.diagnostics.metrics.r_squared.is_finite());
}

#[test]
fn estimate_eur_and_segmented() {
    let frame = synthetic_frame(48);
    let eur = estimate_eur(
        &frame,
        ModelKind::ArpsHyperbolic,
        Phase::Oil,
        10_000.0,
        1.0,
        &FitOptions::default(),
    )
    .unwrap();
    assert!(eur.eur > 0.0);
    assert_eq!(eur.model, ModelKind::ArpsHyperbolic);

    let opts = FitForecastOptions {
        horizon: 6,
        frequency: Frequency::MonthEnd,
        phase: Phase::Oil,
        ..FitForecastOptions::default()
    };
    let windows = [
        SegmentWindow {
            start_day: 0.0,
            end_day: 360.0,
            kind: ArpsKind::Hyperbolic,
        },
        SegmentWindow {
            start_day: 360.0,
            end_day: 1440.0,
            kind: ArpsKind::Exponential,
        },
    ];
    let (forecast, profile) = fit_segmented_forecast(&frame, &windows, &opts, true).unwrap();
    assert_eq!(forecast.rate.len(), 6);
    assert_eq!(profile.segments.len(), 2);
}

#[test]
fn ensemble_and_probabilistic() {
    let frame = synthetic_frame(36);
    let opts = FitForecastOptions {
        horizon: 12,
        frequency: Frequency::MonthEnd,
        phase: Phase::Oil,
        ..FitForecastOptions::default()
    };
    let kinds = [
        ModelKind::ArpsExponential,
        ModelKind::ArpsHyperbolic,
        ModelKind::ArpsHarmonic,
    ];

    let median = ensemble_forecast(&frame, &kinds, EnsembleMethod::Median, &opts).unwrap();
    assert_eq!(median.rate.len(), 12);
    assert!(median.rate.iter().all(|r| r.is_finite() && *r > 0.0));

    let weighted = ensemble_forecast(
        &frame,
        &kinds,
        EnsembleMethod::Weighted(Some(vec![0.5, 0.3, 0.2])),
        &opts,
    )
    .unwrap();
    assert_eq!(weighted.rate.len(), 12);

    let conf = ensemble_forecast(&frame, &kinds, EnsembleMethod::Confidence, &opts).unwrap();
    assert_eq!(conf.rate.len(), 12);

    assert!(ensemble_forecast(&frame, &[], EnsembleMethod::Median, &opts).is_err());

    let mc =
        probabilistic_forecast(&frame, ModelKind::ArpsExponential, &opts, 100, None, 42).unwrap();
    let intervals = mc.intervals.expect("MC intervals");
    assert_eq!(intervals.p10.len(), 12);
    for i in 0..12 {
        assert!(intervals.p10[i] <= intervals.p50[i] + 1e-9);
        assert!(intervals.p50[i] <= intervals.p90[i] + 1e-9);
    }
}

#[test]
fn backtest_portfolio_scenarios() {
    let frame = synthetic_frame(60);
    let opts = FitForecastOptions {
        horizon: 12,
        frequency: Frequency::MonthEnd,
        phase: Phase::Oil,
        ..FitForecastOptions::default()
    };

    let rows =
        walk_forward_backtest(&frame, ModelKind::ArpsExponential, &[3, 6], 24, 6, &opts).unwrap();
    assert!(!rows.is_empty());
    assert!(rows.iter().any(|r| r.error.is_none() && r.rmse.is_finite()));

    let wells = vec![
        ("A".to_string(), synthetic_frame(36)),
        ("B".to_string(), synthetic_frame(40)),
    ];
    let portfolio = analyze_portfolio(&wells, ModelKind::ArpsHyperbolic, &opts, Some(&base_econ()));
    assert_eq!(portfolio.len(), 2);
    assert!(portfolio.iter().all(|w| w.success));
    assert!(portfolio.iter().all(|w| w.eur.is_some() && w.npv.is_some()));

    let fitted = fit_forecast(&frame, ModelKind::ArpsExponential, &opts).unwrap();
    let scenarios = evaluate_scenarios(
        &fitted.forecast.rate,
        None,
        Phase::Oil,
        &base_econ(),
        &[
            ("base".into(), EconOverride::default()),
            (
                "high_price".into(),
                EconOverride {
                    prices: Some(PhaseMap {
                        oil: Some(80.0),
                        gas: None,
                        water: None,
                    }),
                    ..EconOverride::default()
                },
            ),
        ],
    )
    .unwrap();
    assert_eq!(scenarios.len(), 2);
    assert!(scenarios[1].outcome.npv > scenarios[0].outcome.npv);

    let summary = scenario_summary(&scenarios);
    assert_eq!(summary[0].name, "base");
    assert!(summary[1].npv.is_finite());
}

#[test]
fn leakage_calendar_multiphase() {
    let start = NaiveDate::from_ymd_opt(2021, 1, 1).unwrap();
    let train: Vec<NaiveDate> = (0..10).map(|i| start + chrono::Days::new(i * 30)).collect();
    let test: Vec<NaiveDate> = (10..15)
        .map(|i| start + chrono::Days::new(i * 30))
        .collect();
    let ok = comprehensive_leakage_check(&train, &test);
    assert!(ok.train_before_test && ok.no_future_data && ok.no_overlap);
    assert!(ok.issues.is_empty());

    let bad = comprehensive_leakage_check(&test, &train);
    assert!(!bad.train_before_test);
    assert!(!bad.issues.is_empty());

    let feb = NaiveDate::from_ymd_opt(2020, 2, 1).unwrap(); // leap year
    assert_eq!(days_in_month(feb), 29);
    let volumes = vec![290.0];
    let weighted = weight_monthly_volumes_by_days(&volumes, &[feb]).unwrap();
    assert!((weighted[0] - 290.0 * (30.4375 / 29.0)).abs() < 1e-9);
    let daily = convert_monthly_to_daily(&volumes, &[feb], true).unwrap();
    assert!((daily[0] - 10.0).abs() < 1e-12);

    let frame = synthetic_frame(36);
    let opts = FitForecastOptions {
        horizon: 6,
        frequency: Frequency::MonthEnd,
        phase: Phase::Oil,
        ..FitForecastOptions::default()
    };
    let multi = forecast_with_yields(
        &frame,
        Phase::Oil,
        &[Phase::Gas],
        ModelKind::ArpsExponential,
        YieldKind::Constant,
        &opts,
    )
    .unwrap();
    assert!(multi.by_phase.gas.as_ref().unwrap().len() == 6);
    assert!(multi.yield_models.gas.is_some());
}
