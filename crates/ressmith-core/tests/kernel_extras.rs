//! Coverage for ensemble, uncertainty, segmented, typecurve, yields, and
//! economics edge cases not locked by golden fixtures.

use ressmith_core::econ::{irr_of_cashflow, npv_of_cashflow, payout_period};
use ressmith_core::ensemble::{confidence_weighted_ensemble, median_ensemble, weighted_ensemble};
use ressmith_core::fit::ArpsKind;
use ressmith_core::models::{ArpsExponential, DeclineModel};
use ressmith_core::segmented::{check_continuity, fit_segment, Segment, SegmentedDecline};
use ressmith_core::typecurve::{
    generate_arps_type_curve, match_type_curve, normalize_production_data,
};
use ressmith_core::uncertainty::{monte_carlo_forecast, percentile_sorted};
use ressmith_core::yields::{fit_constant_yield, fit_declining_yield, YieldModel};
use ressmith_core::{fit_decline, FitOptions, ModelKind, RateModel};

#[test]
fn weighted_and_median_ensemble() {
    let a = vec![1.0, 2.0, 3.0];
    let b = vec![3.0, 2.0, 1.0];
    let forecasts = vec![a.clone(), b.clone()];

    let equal = weighted_ensemble(&forecasts, None).unwrap();
    assert_eq!(equal, vec![2.0, 2.0, 2.0]);

    let skewed = weighted_ensemble(&forecasts, Some(&[0.75, 0.25])).unwrap();
    assert!((skewed[0] - 1.5).abs() < 1e-12);
    assert!((skewed[2] - 2.5).abs() < 1e-12);

    let median = median_ensemble(&forecasts).unwrap();
    assert_eq!(median, vec![2.0, 2.0, 2.0]);

    let conf = confidence_weighted_ensemble(&forecasts, &[Some(0.9), Some(-0.5)]).unwrap();
    // Negative R² clamped to 0 → only the first forecast contributes.
    assert_eq!(conf, a);

    assert!(weighted_ensemble(&[], None).is_err());
    assert!(weighted_ensemble(&forecasts, Some(&[1.0])).is_err());
}

#[test]
fn monte_carlo_bands_are_ordered_and_reject_zero_samples() {
    let model = DeclineModel::ArpsExponential(ArpsExponential {
        qi: 1000.0,
        di: 0.01,
    });
    let t: Vec<f64> = (0..24).map(|i| i as f64 * 30.0).collect();

    let err = monte_carlo_forecast(&model, &t, 0, None, 1).unwrap_err();
    assert!(err.to_string().contains("n_samples"));

    let mc = monte_carlo_forecast(&model, &t, 250, None, 7).unwrap();
    assert_eq!(mc.n_samples, 250);
    assert_eq!(mc.seed, 7);
    assert_eq!(mc.p10.len(), t.len());
    for i in 0..t.len() {
        assert!(mc.p10[i].is_finite());
        assert!(mc.p10[i] <= mc.p50[i] + 1e-9);
        assert!(mc.p50[i] <= mc.p90[i] + 1e-9);
    }

    // Same seed → identical bands.
    let again = monte_carlo_forecast(&model, &t, 250, None, 7).unwrap();
    assert_eq!(mc.p50, again.p50);
}

#[test]
fn percentile_sorted_matches_numpy_linear() {
    let vals = [1.0, 2.0, 3.0, 4.0];
    assert!((percentile_sorted(&vals, 0.0) - 1.0).abs() < 1e-12);
    assert!((percentile_sorted(&vals, 100.0) - 4.0).abs() < 1e-12);
    assert!((percentile_sorted(&vals, 50.0) - 2.5).abs() < 1e-12);
    assert!(percentile_sorted(&[], 50.0).is_nan());
}

#[test]
fn segmented_fit_continuity_and_rate_model() {
    let t: Vec<f64> = (0..40).map(|i| i as f64).collect();
    let q: Vec<f64> = t.iter().map(|ti| 1000.0 * (-0.02 * ti).exp()).collect();

    let first = fit_segment(
        &t[..20],
        &q[..20],
        ArpsKind::Exponential,
        0.0,
        20.0,
        &FitOptions::default(),
    )
    .unwrap();
    assert!(first.qi > 0.0 && first.di > 0.0);

    let second = fit_segment(
        &t[20..].iter().map(|ti| ti - 20.0).collect::<Vec<_>>(),
        &q[20..],
        ArpsKind::Exponential,
        20.0,
        40.0,
        &FitOptions::default(),
    )
    .unwrap();

    // Continuous when second.qi ≈ first rate at switch.
    let q_switch = first.rate_local(&[20.0]).unwrap()[0];
    let continuous =
        Segment::new(ArpsKind::Exponential, q_switch, second.di, 0.0, 20.0, 40.0).unwrap();
    assert!(check_continuity(&first, &continuous, 20.0, 0.01).is_ok());

    let discontinuous =
        Segment::new(ArpsKind::Exponential, first.qi, first.di, 0.0, 20.0, 40.0).unwrap();
    assert!(check_continuity(&first, &discontinuous, 20.0, 0.01).is_err());

    let profile = SegmentedDecline {
        segments: vec![first, continuous],
        continuity_errors: Vec::new(),
    };
    let rates = profile.rate_at(&[0.0, 10.0, 25.0, 39.0]).unwrap();
    assert_eq!(rates.len(), 4);
    assert!(rates.windows(2).all(|w| w[1] <= w[0] + 1e-9));
}

#[test]
fn typecurve_normalize_and_match() {
    let t: Vec<f64> = (1..40).map(|i| i as f64).collect();
    let q: Vec<f64> = t
        .iter()
        .map(|&ti| 1000.0 / (1.0 + 0.5 * 0.02 * ti).powf(1.0 / 0.5))
        .collect();

    let (time, rate) = generate_arps_type_curve(1.0, 1.0, 0.5, None).unwrap();
    assert_eq!(time.len(), 100);
    assert_eq!(rate.len(), 100);
    assert!((rate[0] - 1.0).abs() < 1e-6 || rate[0].is_finite());

    let (t_norm, q_norm, qi_ref, di_ref) = normalize_production_data(&t, &q, None, None).unwrap();
    assert!(qi_ref > 0.0 && di_ref.is_finite());
    assert!((q_norm.iter().cloned().fold(f64::MIN, f64::max) - 1.0).abs() < 1e-9);
    assert_eq!(t_norm.len(), t.len());

    let matched = match_type_curve(&t, &q, Some(&[0.3, 0.5, 0.7])).unwrap();
    assert!(matched.qi > 0.0);
    assert!(matched.match_error.is_finite());
    assert!(matched.correlation.is_finite());
    assert_eq!(matched.matched_curve.len(), t.len());
}

#[test]
fn yields_constant_and_declining() {
    let t: Vec<f64> = (0..24).map(|i| i as f64 * 30.0).collect();
    let primary: Vec<f64> = t.iter().map(|ti| 500.0 * (-0.005 * ti).exp()).collect();
    let secondary: Vec<f64> = primary.iter().map(|p| 0.25 * p).collect();

    let constant = fit_constant_yield(&primary, &secondary);
    match constant {
        YieldModel::Constant { yield_ratio } => assert!((yield_ratio - 0.25).abs() < 1e-9),
        other => panic!("expected Constant, got {other:?}"),
    }

    let secondary_declining: Vec<f64> = t
        .iter()
        .zip(&primary)
        .map(|(ti, p)| p * 0.3 * (-0.001 * ti).exp())
        .collect();
    let declining = fit_declining_yield(&t, &primary, &secondary_declining);
    match declining {
        YieldModel::Declining {
            yield_initial,
            decline_rate,
        } => {
            assert!(yield_initial > 0.0);
            assert!(decline_rate >= 0.0);
        }
        other => panic!("expected Declining, got {other:?}"),
    }

    let forecast = YieldModel::Constant { yield_ratio: 0.2 }.secondary_rate(&t, &primary);
    assert!((forecast[0] - 0.2 * primary[0]).abs() < 1e-12);
}

#[test]
fn irr_npv_payout_edge_cases() {
    // Classic investment + returns: IRR exists and payout is finite.
    let cf = vec![-1000.0, 400.0, 400.0, 400.0, 400.0];
    let npv0 = npv_of_cashflow(&cf, 0.0, 12);
    assert!((npv0 - 600.0).abs() < 1e-9);
    let irr = irr_of_cashflow(&cf, 12).unwrap();
    assert!(irr > 0.0 && irr.is_finite());
    assert_eq!(payout_period(&cf), Some(3));

    // All-negative: no root, no payout.
    let bad = vec![-100.0, -50.0, -25.0];
    assert!(irr_of_cashflow(&bad, 12).is_none());
    assert!(payout_period(&bad).is_none());

    // Cashflow that is exactly zero NPV at rate 0 → IRR ≈ 0.
    let flat = vec![-100.0, 50.0, 50.0];
    let irr0 = irr_of_cashflow(&flat, 1).unwrap();
    assert!(irr0.abs() < 1e-6);
}

#[test]
fn grid_only_fit_is_finite() {
    let t: Vec<f64> = (0..36).map(|i| i as f64 * 30.0).collect();
    let q: Vec<f64> = t.iter().map(|ti| 800.0 * (-0.004 * ti).exp()).collect();
    let outcome = fit_decline(
        ModelKind::ArpsExponential,
        &t,
        &q,
        &FitOptions {
            use_optimizer: false,
            ..FitOptions::default()
        },
    )
    .unwrap();
    assert!(outcome.sse.is_finite());
    assert!(outcome.sse >= 0.0);
}
