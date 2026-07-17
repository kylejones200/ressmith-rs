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

use ressmith_core::diagnostics::compute_diagnostics;
use ressmith_core::econ::{irr_of_cashflow, npv_of_cashflow};
use ressmith_core::fit::{fit_decline, FitOptions};
use ressmith_core::models::{advanced, arps, switch, variants, DeclineModel, ModelKind};
use ressmith_core::preprocess::{cum_from_rate, rate_from_cum, smooth_rate, SmoothMethod};
use ressmith_core::reserves::{eur_exponential, eur_harmonic, eur_hyperbolic};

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

fn scalar_close(actual: f64, expected: f64, rtol: f64, atol: f64, label: &str) {
    if !expected.is_finite() {
        assert!(
            actual == expected || (actual.is_nan() && expected.is_nan()),
            "{label}: {actual} vs non-finite oracle {expected}"
        );
        return;
    }
    assert!(
        (actual - expected).abs() <= atol + rtol * expected.abs(),
        "{label}: {actual} vs {expected}"
    );
}

fn check_eur_case(case: &Case) {
    let i = &case.inputs;
    let (qi, di) = (f(i, "qi"), f(i, "di"));
    let (t_max, econ) = (f(i, "t_max"), f(i, "econ_limit"));
    let actual = match i["kind"].as_str().unwrap() {
        "exponential" => eur_exponential(qi, di, t_max, econ),
        "harmonic" => eur_harmonic(qi, di, t_max, econ),
        "hyperbolic" => eur_hyperbolic(qi, di, f(i, "b"), t_max, econ),
        other => panic!("unknown EUR kind {other}"),
    }
    .unwrap();
    scalar_close(
        actual,
        f(&case.expected, "eur"),
        case.rtol,
        case.atol,
        &case.name,
    );
}

fn check_npv_case(case: &Case) {
    let cf = f64s(&case.inputs["net_cashflow"]);
    let rate = f(&case.inputs, "annual_rate");
    let ppy = case.inputs["periods_per_year"].as_u64().unwrap() as u32;
    let actual = npv_of_cashflow(&cf, rate, ppy);
    scalar_close(
        actual,
        f(&case.expected, "npv"),
        case.rtol,
        case.atol,
        &case.name,
    );
}

fn check_irr_case(case: &Case) {
    let cf = f64s(&case.inputs["net_cashflow"]);
    let ppy = case.inputs["periods_per_year"].as_u64().unwrap() as u32;
    let actual = irr_of_cashflow(&cf, ppy);
    match case.expected["irr"].as_f64() {
        Some(expected) => {
            let actual =
                actual.unwrap_or_else(|| panic!("{}: Rust found no IRR, oracle did", case.name));
            scalar_close(actual, expected, case.rtol, case.atol, &case.name);
        }
        None => assert!(
            actual.is_none(),
            "{}: oracle has no IRR, Rust found {actual:?}",
            case.name
        ),
    }
}

fn check_diagnostics_case(case: &Case) {
    let q_obs = f64s(&case.inputs["q_obs"]);
    let q_pred = f64s(&case.inputs["q_pred"]);
    let d = compute_diagnostics(&q_obs, &q_pred).unwrap();
    let e = &case.expected;
    scalar_close(
        d.metrics.rmse,
        f(e, "rmse"),
        case.rtol,
        case.atol,
        &format!("{}:rmse", case.name),
    );
    scalar_close(
        d.metrics.mae,
        f(e, "mae"),
        case.rtol,
        case.atol,
        &format!("{}:mae", case.name),
    );
    scalar_close(
        d.metrics.mape,
        match &e["mape"] {
            Value::String(s) if s == "inf" => f64::INFINITY,
            v => v.as_f64().unwrap(),
        },
        case.rtol,
        case.atol,
        &format!("{}:mape", case.name),
    );
    scalar_close(
        d.metrics.r_squared,
        f(e, "r_squared"),
        case.rtol,
        case.atol,
        &format!("{}:r2", case.name),
    );
    let flags = e["flags"].as_object().unwrap();
    let actual_flags = [
        (
            "has_negative_predictions",
            Some(d.flags.has_negative_predictions),
        ),
        ("mostly_declining", d.flags.mostly_declining),
        ("low_bias", d.flags.low_bias),
        ("few_outliers", d.flags.few_outliers),
        ("good_r_squared", Some(d.flags.good_r_squared)),
    ];
    for (key, actual) in actual_flags {
        if let Some(expected) = flags.get(key).and_then(|v| v.as_bool()) {
            assert_eq!(actual, Some(expected), "{}: flag {key}", case.name);
        }
    }
}

fn check_preprocess_case(case: &Case) {
    let i = &case.inputs;
    let t = f64s(&i["t"]);
    let values = f64s(&i["values"]);
    let actual = match i["op"].as_str().unwrap() {
        "cum_from_rate" => cum_from_rate(&t, &values).unwrap(),
        "rate_from_cum" => rate_from_cum(&t, &values).unwrap(),
        "smooth" => {
            let window = i["window"].as_u64().unwrap() as usize;
            let method = match i["method"].as_str().unwrap() {
                "median" => SmoothMethod::Median,
                "mean" => SmoothMethod::Mean,
                other => panic!("unknown method {other}"),
            };
            smooth_rate(&values, window, method, i["center"].as_bool().unwrap())
        }
        other => panic!("unknown op {other}"),
    };
    let expected = f64s(&case.expected["out"]);
    assert_allclose(&actual, &expected, case.rtol, case.atol, &case.name);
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
                "eur" => check_eur_case(case),
                "npv" => check_npv_case(case),
                "irr" => check_irr_case(case),
                "diagnostics" => check_diagnostics_case(case),
                "preprocess" => check_preprocess_case(case),
                other => panic!("unhandled fixture family: {other} (add a checker)"),
            }
            total += 1;
        }
    }
    println!("parity: {total} golden cases passed");
}
