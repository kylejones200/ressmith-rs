//! Golden-fixture parity harness.
//!
//! Loads every `parity/fixtures/*.json` family and checks the Rust kernel
//! against the Python oracle values. Unknown families FAIL — nothing is
//! silently skipped.

use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;

use serde::Deserialize;
use serde_json::Value;

use ressmith_core::fit::{fit_decline, FitOptions};
use ressmith_core::models::{advanced, arps, switch, variants, DeclineModel, ModelKind};

#[derive(Deserialize)]
struct FixtureFile {
    family: String,
    cases: Vec<Case>,
}

#[derive(Deserialize)]
struct Case {
    name: String,
    inputs: Value,
    expected: Value,
    rtol: f64,
    atol: f64,
    comparison: String,
}

fn fixtures_dir() -> PathBuf {
    if let Ok(dir) = std::env::var("RESSMITH_FIXTURES") {
        return PathBuf::from(dir);
    }
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../parity/fixtures")
}

fn f64s(value: &Value) -> Vec<f64> {
    value
        .as_array()
        .expect("expected array")
        .iter()
        .map(|v| match v {
            Value::Number(n) => n.as_f64().expect("expected number"),
            // Non-finite oracle values are string-encoded (JSON has no inf).
            Value::String(s) => match s.as_str() {
                "inf" => f64::INFINITY,
                "-inf" => f64::NEG_INFINITY,
                "nan" => f64::NAN,
                other => panic!("unexpected string value {other}"),
            },
            other => panic!("unexpected value {other}"),
        })
        .collect()
}

fn f(value: &Value, key: &str) -> f64 {
    value[key]
        .as_f64()
        .unwrap_or_else(|| panic!("missing {key}"))
}

fn assert_allclose(actual: &[f64], expected: &[f64], rtol: f64, atol: f64, label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
    for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
        if !e.is_finite() {
            // Non-finite oracle values must be reproduced in kind:
            // inf == inf, nan matches nan.
            assert!(
                a == e || (a.is_nan() && e.is_nan()),
                "{label}[{i}]: {a} vs non-finite oracle {e}"
            );
            continue;
        }
        let tol = atol + rtol * e.abs();
        assert!(
            (a - e).abs() <= tol,
            "{label}[{i}]: {a} vs {e} (diff {}, tol {tol})",
            (a - e).abs()
        );
    }
}

fn model_rate(inputs: &Value, t: &[f64]) -> Vec<f64> {
    match inputs["model"].as_str().unwrap() {
        "arps_exponential" => arps::exponential_rate(t, f(inputs, "qi"), f(inputs, "di"), 0.0),
        "arps_hyperbolic" => {
            arps::hyperbolic_rate(t, f(inputs, "qi"), f(inputs, "di"), f(inputs, "b"), 0.0).unwrap()
        }
        "arps_harmonic" => arps::harmonic_rate(t, f(inputs, "qi"), f(inputs, "di"), 0.0),
        "power_law" => {
            advanced::power_law_rate(t, f(inputs, "qi"), f(inputs, "di"), f(inputs, "n"), 0.0)
        }
        "duong" => advanced::duong_rate(t, f(inputs, "qi"), f(inputs, "a"), f(inputs, "m"), 0.0),
        "stretched_exponential" => advanced::stretched_exponential_rate(
            t,
            f(inputs, "qi"),
            f(inputs, "tau"),
            f(inputs, "beta"),
            0.0,
        ),
        "hyperbolic_to_exponential" => switch::hyperbolic_to_exponential_rate(
            t,
            f(inputs, "qi"),
            f(inputs, "di"),
            f(inputs, "b"),
            f(inputs, "t_switch"),
            f(inputs, "di_exp"),
        )
        .unwrap(),
        "fixed_terminal_decline" => variants::fixed_terminal_decline_rate(
            t,
            f(inputs, "qi"),
            f(inputs, "di"),
            f(inputs, "b"),
            f(inputs, "t_switch"),
            f(inputs, "di_terminal"),
        )
        .unwrap(),
        other => panic!("unknown model {other}"),
    }
}

fn model_cum(inputs: &Value, t: &[f64]) -> Vec<f64> {
    match inputs["model"].as_str().unwrap() {
        "arps_exponential" => arps::exponential_cum(t, f(inputs, "qi"), f(inputs, "di"), 0.0),
        "arps_hyperbolic" => {
            arps::hyperbolic_cum(t, f(inputs, "qi"), f(inputs, "di"), f(inputs, "b"), 0.0).unwrap()
        }
        "arps_harmonic" => arps::harmonic_cum(t, f(inputs, "qi"), f(inputs, "di"), 0.0),
        other => panic!("no closed-form cum for {other}"),
    }
}

fn check_rate_case(case: &Case) {
    let t = f64s(&case.inputs["t"]);
    let actual = model_rate(&case.inputs, &t);
    let expected = f64s(&case.expected["q"]);
    assert_allclose(&actual, &expected, case.rtol, case.atol, &case.name);
}

fn check_cum_case(case: &Case) {
    let t = f64s(&case.inputs["t"]);
    let actual = model_cum(&case.inputs, &t);
    let expected = f64s(&case.expected["cum"]);
    assert_allclose(&actual, &expected, case.rtol, case.atol, &case.name);
}

fn check_fit_case(case: &Case) {
    let t = f64s(&case.inputs["t"]);
    let q = f64s(&case.inputs["q"]);
    let kind = ModelKind::parse(case.inputs["model"].as_str().unwrap()).unwrap();
    let grid_only = case.inputs["grid_only"].as_bool().unwrap_or(false);
    let opts = FitOptions {
        use_optimizer: !grid_only,
        ..FitOptions::default()
    };
    let outcome = fit_decline(kind, &t, &q, &opts).unwrap();

    match case.comparison.as_str() {
        "sse_dominance" => {
            // Contract: sse_rust <= sse_python * (1 + rtol).
            let expected_sse = f(&case.expected, "sse");
            assert!(
                outcome.sse <= expected_sse * (1.0 + case.rtol),
                "{}: Rust SSE {} exceeds Python SSE {} (allowed {})",
                case.name,
                outcome.sse,
                expected_sse,
                expected_sse * (1.0 + case.rtol)
            );
        }
        "allclose" => {
            // Grid-only fits: parameters bit-identical to the Python grid.
            let expected: HashMap<String, f64> =
                serde_json::from_value(case.expected["params"].clone()).unwrap();
            let actual = params_of(&outcome.model);
            for (key, expected_value) in &expected {
                let actual_value = actual[key.as_str()];
                assert!(
                    (actual_value - expected_value).abs()
                        <= case.atol + case.rtol * expected_value.abs(),
                    "{}: param {key} = {actual_value} vs {expected_value}",
                    case.name
                );
            }
        }
        other => panic!("unknown comparison {other}"),
    }
}

fn params_of(model: &DeclineModel) -> HashMap<&'static str, f64> {
    let mut map = HashMap::new();
    match *model {
        DeclineModel::ArpsExponential(p) => {
            map.insert("qi", p.qi);
            map.insert("di", p.di);
        }
        DeclineModel::ArpsHyperbolic(p) => {
            map.insert("qi", p.qi);
            map.insert("di", p.di);
            map.insert("b", p.b);
        }
        DeclineModel::ArpsHarmonic(p) => {
            map.insert("qi", p.qi);
            map.insert("di", p.di);
        }
        DeclineModel::PowerLaw(p) => {
            map.insert("qi", p.qi);
            map.insert("di", p.di);
            map.insert("n", p.n);
        }
        DeclineModel::Duong(p) => {
            map.insert("qi", p.qi);
            map.insert("a", p.a);
            map.insert("m", p.m);
        }
        DeclineModel::StretchedExponential(p) => {
            map.insert("qi", p.qi);
            map.insert("tau", p.tau);
            map.insert("beta", p.beta);
        }
        _ => panic!("params_of: unsupported model"),
    }
    map
}

#[test]
fn golden_fixtures() {
    let dir = fixtures_dir();
    let entries: Vec<_> = fs::read_dir(&dir)
        .unwrap_or_else(|e| panic!("cannot read fixtures dir {dir:?}: {e}"))
        .filter_map(Result::ok)
        .filter(|e| e.path().extension().is_some_and(|x| x == "json"))
        .collect();
    assert!(!entries.is_empty(), "no fixtures found in {dir:?}");

    let mut total = 0usize;
    for entry in entries {
        let text = fs::read_to_string(entry.path()).unwrap();
        let file: FixtureFile = serde_json::from_str(&text).unwrap();
        for case in &file.cases {
            match file.family.as_str() {
                "arps_rates" | "advanced_rates" | "variant_rates" => check_rate_case(case),
                "arps_cums" => check_cum_case(case),
                "fits" => check_fit_case(case),
                other => panic!("unhandled fixture family: {other} (add a checker)"),
            }
            total += 1;
        }
    }
    println!("parity: {total} golden cases passed");
}
