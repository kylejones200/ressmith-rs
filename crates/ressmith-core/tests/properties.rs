//! Property-based stability invariants for the kernel
//! (mirrors `test_numerical_stability_comprehensive.py`).

use proptest::prelude::*;

use ressmith_core::fit::{fit_decline, FitOptions};
use ressmith_core::models::{advanced, arps, ModelKind};

fn t_grid() -> impl Strategy<Value = Vec<f64>> {
    // Uneven, strictly increasing grids up to ~10 years.
    prop::collection::vec(0.1f64..90.0, 3..40).prop_map(|steps| {
        let mut t = Vec::with_capacity(steps.len() + 1);
        let mut acc = 0.0;
        t.push(0.0);
        for s in steps {
            acc += s;
            t.push(acc);
        }
        t
    })
}

proptest! {
    #[test]
    fn arps_rate_starts_at_qi(qi in 0.01f64..1e6, di in 1e-6f64..1.0, b in 0.01f64..0.99) {
        prop_assert_eq!(arps::exponential_rate(&[0.0], qi, di, 0.0)[0], qi);
        prop_assert_eq!(arps::harmonic_rate(&[0.0], qi, di, 0.0)[0], qi);
        prop_assert_eq!(arps::hyperbolic_rate(&[0.0], qi, di, b, 0.0).unwrap()[0], qi);
        prop_assert_eq!(advanced::power_law_rate(&[0.0], qi, di, 0.5, 0.0)[0], qi);
        prop_assert_eq!(advanced::stretched_exponential_rate(&[0.0], qi, 100.0, 0.5, 0.0)[0], qi);
    }

    #[test]
    fn arps_rates_finite_nonneg_and_declining(
        t in t_grid(),
        qi in 0.01f64..1e6,
        di in 1e-6f64..1.0,
        b in 0.01f64..0.99,
    ) {
        for rates in [
            arps::exponential_rate(&t, qi, di, 0.0),
            arps::harmonic_rate(&t, qi, di, 0.0),
            arps::hyperbolic_rate(&t, qi, di, b, 0.0).unwrap(),
        ] {
            for pair in rates.windows(2) {
                prop_assert!(pair[0].is_finite() && pair[0] >= 0.0);
                prop_assert!(pair[1] <= pair[0], "decline must be monotone non-increasing");
            }
        }
    }

    #[test]
    fn arps_cums_monotone_and_bounded(
        t in t_grid(),
        qi in 0.01f64..1e6,
        di in 1e-5f64..1.0,
        b in 0.01f64..0.98,
    ) {
        let cum = arps::hyperbolic_cum(&t, qi, di, b, 0.0).unwrap();
        let limit = qi / (di * (1.0 - b));
        for pair in cum.windows(2) {
            prop_assert!(pair[1] >= pair[0], "cum must be monotone non-decreasing");
        }
        for c in &cum {
            prop_assert!(c.is_finite());
            prop_assert!(*c <= limit * (1.0 + 1e-12), "cum must stay under the b<1 asymptote");
        }
    }

    #[test]
    fn b_routing_is_continuous(
        qi in 0.01f64..1e6,
        di in 1e-5f64..0.5,
    ) {
        let t = [0.0, 100.0, 500.0, 2000.0];
        // Near b=0 the hyperbolic must sit on the exponential curve.
        let near_exp = arps::hyperbolic_rate(&t, qi, di, 5e-7, 0.0).unwrap();
        let exp = arps::exponential_rate(&t, qi, di, 0.0);
        // Near b=1 it must sit on the harmonic curve.
        let near_harm = arps::hyperbolic_rate(&t, qi, di, 1.0 - 5e-7, 0.0).unwrap();
        let harm = arps::harmonic_rate(&t, qi, di, 0.0);
        for i in 0..t.len() {
            prop_assert_eq!(near_exp[i], exp[i]);
            prop_assert_eq!(near_harm[i], harm[i]);
        }
    }
}

proptest! {
    // Fits scan full grids; keep the case count moderate.
    #![proptest_config(ProptestConfig::with_cases(24))]

    #[test]
    fn fit_never_panics_and_returns_finite_sse(
        t in t_grid(),
        qi in 1.0f64..5000.0,
        di in 1e-4f64..0.05,
        noise_seed in 0u64..1000,
    ) {
        // Adversarial-ish input: clean decline plus deterministic wobble,
        // some zeros injected.
        let mut q = arps::hyperbolic_rate(&t, qi, di, 0.7, 0.0).unwrap();
        let mut state = noise_seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        for v in q.iter_mut() {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let wobble = ((state >> 33) as f64 / (1u64 << 31) as f64) - 0.5;
            *v = (*v * (1.0 + 0.1 * wobble)).max(0.0);
        }
        if q.len() > 5 {
            q[2] = 0.0;
        }
        for kind in [
            ModelKind::ArpsExponential,
            ModelKind::ArpsHyperbolic,
            ModelKind::ArpsHarmonic,
            ModelKind::PowerLaw,
            ModelKind::Duong,
            ModelKind::StretchedExponential,
            ModelKind::LinearDecline,
            ModelKind::HyperbolicToExponential,
            ModelKind::FixedTerminalDecline,
        ] {
            let outcome = fit_decline(kind, &t, &q, &FitOptions::default()).unwrap();
            prop_assert!(outcome.sse.is_finite(), "{kind:?}: non-finite SSE");
            prop_assert!(outcome.sse >= 0.0);
        }
    }

    #[test]
    fn fit_survives_degenerate_series(constant in 1.0f64..1000.0) {
        let t: Vec<f64> = (0..12).map(|i| i as f64 * 30.44).collect();
        let zeros = vec![0.0; 12];
        let flat = vec![constant; 12];
        for q in [&zeros, &flat] {
            for kind in [ModelKind::ArpsExponential, ModelKind::ArpsHyperbolic, ModelKind::ArpsHarmonic] {
                // Must not panic; Err is acceptable, Ok must carry finite params.
                if let Ok(outcome) = fit_decline(kind, &t, q, &FitOptions::default()) {
                    prop_assert!(outcome.sse.is_finite() || q == &zeros);
                }
            }
        }
    }
}
