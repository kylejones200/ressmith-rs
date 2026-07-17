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

fn expected_scalar(expected: &Value) -> f64 {
    match &expected["value"] {
        Value::Number(n) => n.as_f64().unwrap(),
        Value::String(s) if s == "inf" => f64::INFINITY,
        Value::String(s) if s == "-inf" => f64::NEG_INFINITY,
        Value::String(s) if s == "nan" => f64::NAN,
        other => panic!("expected scalar value, got {other}"),
    }
}

fn check_physics_case(case: &Case) {
    use ressmith_core::physics::{
        coning, drilling, eor, formation_pressure, geostats, interference, ipr, pvt,
        relative_permeability, rock_mechanics, volumetrics, well_control,
    };

    let i = &case.inputs;
    let op = i["op"].as_str().unwrap();

    match op {
        "linear_ipr" => {
            let actual = ipr::linear_ipr(
                f(i, "reservoir_pressure"),
                f(i, "flowing_pressure"),
                f(i, "productivity_index"),
            );
            scalar_close(
                actual,
                expected_scalar(&case.expected),
                case.rtol,
                case.atol,
                &case.name,
            );
        }
        "vogel_ipr" => {
            let actual = ipr::vogel_ipr(
                f(i, "reservoir_pressure"),
                f(i, "flowing_pressure"),
                i.get("max_rate").and_then(|v| v.as_f64()),
                i.get("productivity_index").and_then(|v| v.as_f64()),
                i.get("bubble_point_pressure").and_then(|v| v.as_f64()),
            )
            .unwrap();
            scalar_close(
                actual,
                expected_scalar(&case.expected),
                case.rtol,
                case.atol,
                &case.name,
            );
        }
        "fetkovich_ipr" => {
            let actual = ipr::fetkovich_ipr(
                f(i, "reservoir_pressure"),
                f(i, "flowing_pressure"),
                f(i, "max_rate"),
                f(i, "n"),
            )
            .unwrap();
            scalar_close(
                actual,
                expected_scalar(&case.expected),
                case.rtol,
                case.atol,
                &case.name,
            );
        }
        "composite_ipr" => {
            let layer_p = f64s(&i["layer_pressures"]);
            let layer_j = f64s(&i["layer_productivity_indices"]);
            let actual = ipr::composite_ipr(f(i, "flowing_pressure"), &layer_p, &layer_j).unwrap();
            scalar_close(
                actual,
                expected_scalar(&case.expected),
                case.rtol,
                case.atol,
                &case.name,
            );
        }
        "original_oil_in_place" => {
            let actual = volumetrics::original_oil_in_place(
                f(i, "area"),
                f(i, "net_pay"),
                f(i, "porosity"),
                f(i, "oil_saturation"),
                f(i, "fvf"),
            )
            .unwrap();
            scalar_close(
                actual,
                expected_scalar(&case.expected),
                case.rtol,
                case.atol,
                &case.name,
            );
        }
        "original_gas_in_place" => {
            let actual = volumetrics::original_gas_in_place(
                f(i, "area"),
                f(i, "net_pay"),
                f(i, "porosity"),
                f(i, "gas_saturation"),
                f(i, "fvf"),
            )
            .unwrap();
            scalar_close(
                actual,
                expected_scalar(&case.expected),
                case.rtol,
                case.atol,
                &case.name,
            );
        }
        "recovery_factor" => {
            let actual = volumetrics::recovery_factor(
                f(i, "initial_pressure"),
                f(i, "abandonment_pressure"),
                i["drive_mechanism"].as_str().unwrap(),
            )
            .unwrap();
            scalar_close(
                actual,
                expected_scalar(&case.expected),
                case.rtol,
                case.atol,
                &case.name,
            );
        }
        "darcy_flow_rate" => {
            let actual = volumetrics::darcy_flow_rate(
                f(i, "permeability"),
                f(i, "thickness"),
                f(i, "pressure_drawdown"),
                f(i, "viscosity"),
                f(i, "fvf"),
                f(i, "drainage_radius"),
                f(i, "wellbore_radius"),
                f(i, "skin"),
            )
            .unwrap();
            scalar_close(
                actual,
                expected_scalar(&case.expected),
                case.rtol,
                case.atol,
                &case.name,
            );
        }
        "hydrostatic_pressure" => {
            let actual = drilling::hydrostatic_pressure(f(i, "tvd"), f(i, "mud_weight")).unwrap();
            scalar_close(
                actual,
                expected_scalar(&case.expected),
                case.rtol,
                case.atol,
                &case.name,
            );
        }
        "equivalent_circulating_density" => {
            let actual = drilling::equivalent_circulating_density(
                f(i, "mud_weight"),
                f(i, "annular_pressure_loss"),
                f(i, "tvd"),
            )
            .unwrap();
            scalar_close(
                actual,
                expected_scalar(&case.expected),
                case.rtol,
                case.atol,
                &case.name,
            );
        }
        "annular_velocity" => {
            let actual = drilling::annular_velocity(
                f(i, "flow_rate_gpm"),
                f(i, "hole_diameter"),
                f(i, "pipe_od"),
            )
            .unwrap();
            scalar_close(
                actual,
                expected_scalar(&case.expected),
                case.rtol,
                case.atol,
                &case.name,
            );
        }
        "casing_burst" => {
            let actual = drilling::casing_burst(
                f(i, "internal_pressure"),
                f(i, "external_pressure"),
                f(i, "yield_strength"),
                f(i, "wall_thickness"),
                f(i, "od"),
            );
            scalar_close(
                actual.burst_pressure_psi,
                f(&case.expected, "burst_pressure_psi"),
                case.rtol,
                case.atol,
                &format!("{}:burst", case.name),
            );
            scalar_close(
                actual.safety_factor,
                f(&case.expected, "safety_factor"),
                case.rtol,
                case.atol,
                &format!("{}:sf", case.name),
            );
            assert_eq!(
                actual.status,
                case.expected["status"].as_str().unwrap(),
                "{}: status",
                case.name
            );
        }
        "bit_hydraulics" => {
            let actual = drilling::bit_hydraulics(
                f(i, "pump_pressure"),
                f(i, "flow_rate"),
                f(i, "parasitic_loss"),
            );
            scalar_close(
                actual.bit_pressure_psi,
                f(&case.expected, "bit_pressure_psi"),
                case.rtol,
                case.atol,
                &format!("{}:pbit", case.name),
            );
            scalar_close(
                actual.hydraulic_horsepower,
                f(&case.expected, "hydraulic_horsepower"),
                case.rtol,
                case.atol,
                &format!("{}:hhp", case.name),
            );
            scalar_close(
                actual.impact_force_lbs,
                f(&case.expected, "impact_force_lbs"),
                case.rtol,
                case.atol,
                &format!("{}:impact", case.name),
            );
        }
        "formation_pressure_from_sidpp" => {
            let actual = well_control::formation_pressure_from_sidpp(
                f(i, "sidpp"),
                f(i, "mud_weight"),
                f(i, "tvd"),
            );
            scalar_close(
                actual,
                expected_scalar(&case.expected),
                case.rtol,
                case.atol,
                &case.name,
            );
        }
        "kick_intensity" => {
            let actual = well_control::kick_intensity(f(i, "formation_pressure"), f(i, "tvd"));
            scalar_close(
                actual,
                expected_scalar(&case.expected),
                case.rtol,
                case.atol,
                &case.name,
            );
        }
        "calculate_kill_mud_weight" => {
            let actual = well_control::calculate_kill_mud_weight(
                f(i, "formation_pressure"),
                f(i, "tvd"),
                f(i, "safety_margin"),
            );
            scalar_close(
                actual,
                expected_scalar(&case.expected),
                case.rtol,
                case.atol,
                &case.name,
            );
        }
        "calculate_initial_circulating_pressure" => {
            let actual =
                well_control::calculate_initial_circulating_pressure(f(i, "spr"), f(i, "sidpp"));
            scalar_close(
                actual,
                expected_scalar(&case.expected),
                case.rtol,
                case.atol,
                &case.name,
            );
        }
        "calculate_final_circulating_pressure" => {
            let actual = well_control::calculate_final_circulating_pressure(
                f(i, "spr"),
                f(i, "kill_mud_weight"),
                f(i, "original_mud_weight"),
            );
            scalar_close(
                actual,
                expected_scalar(&case.expected),
                case.rtol,
                case.atol,
                &case.name,
            );
        }
        "variogram_model" => {
            let actual = geostats::variogram_model(
                i["model"].as_str().unwrap(),
                f(i, "h"),
                f(i, "range"),
                f(i, "sill"),
                f(i, "nugget"),
            );
            scalar_close(
                actual,
                expected_scalar(&case.expected),
                case.rtol,
                case.atol,
                &case.name,
            );
        }
        "calculate_youngs_modulus" => {
            let actual =
                rock_mechanics::calculate_youngs_modulus(f(i, "vp"), f(i, "vs"), f(i, "density"));
            scalar_close(
                actual,
                expected_scalar(&case.expected),
                case.rtol,
                case.atol,
                &case.name,
            );
        }
        "calculate_poissons_ratio" => {
            let actual = rock_mechanics::calculate_poissons_ratio(f(i, "vp"), f(i, "vs"));
            scalar_close(
                actual,
                expected_scalar(&case.expected),
                case.rtol,
                case.atol,
                &case.name,
            );
        }
        "calculate_bulk_modulus" => {
            let actual =
                rock_mechanics::calculate_bulk_modulus(f(i, "vp"), f(i, "vs"), f(i, "density"));
            scalar_close(
                actual,
                expected_scalar(&case.expected),
                case.rtol,
                case.atol,
                &case.name,
            );
        }
        "calculate_shear_modulus" => {
            let actual = rock_mechanics::calculate_shear_modulus(f(i, "vs"), f(i, "density"));
            scalar_close(
                actual,
                expected_scalar(&case.expected),
                case.rtol,
                case.atol,
                &case.name,
            );
        }
        "sonic_to_velocity" => {
            let actual = rock_mechanics::sonic_to_velocity(f(i, "dt"));
            scalar_close(
                actual,
                expected_scalar(&case.expected),
                case.rtol,
                case.atol,
                &case.name,
            );
        }
        "ucs_from_sonic" => {
            let actual = rock_mechanics::ucs_from_sonic(f(i, "dt_compressional"));
            scalar_close(
                actual,
                expected_scalar(&case.expected),
                case.rtol,
                case.atol,
                &case.name,
            );
        }
        "tensile_strength_from_ucs" => {
            let actual = rock_mechanics::tensile_strength_from_ucs(f(i, "ucs"), f(i, "ratio"));
            scalar_close(
                actual,
                expected_scalar(&case.expected),
                case.rtol,
                case.atol,
                &case.name,
            );
        }
        "corey_relative_permeability" => {
            let actual = relative_permeability::corey_relative_permeability(
                f(i, "saturation"),
                f(i, "saturation_irreducible"),
                f(i, "saturation_residual"),
                f(i, "exponent"),
                f(i, "endpoint"),
            );
            scalar_close(
                actual,
                expected_scalar(&case.expected),
                case.rtol,
                case.atol,
                &case.name,
            );
        }
        "let_relative_permeability" => {
            let actual = relative_permeability::let_relative_permeability(
                f(i, "saturation"),
                f(i, "saturation_irreducible"),
                f(i, "saturation_residual"),
                f(i, "l"),
                f(i, "e"),
                f(i, "t"),
                f(i, "endpoint"),
            );
            scalar_close(
                actual,
                expected_scalar(&case.expected),
                case.rtol,
                case.atol,
                &case.name,
            );
        }
        "oil_water_corey_pair" => {
            let (krw, kro) = relative_permeability::oil_water_corey_pair(
                f(i, "water_saturation"),
                f(i, "oil_saturation_irreducible"),
                f(i, "water_saturation_residual"),
                f(i, "n_w"),
                f(i, "n_o"),
            );
            scalar_close(
                krw,
                f(&case.expected, "krw"),
                case.rtol,
                case.atol,
                &format!("{}:krw", case.name),
            );
            scalar_close(
                kro,
                f(&case.expected, "kro"),
                case.rtol,
                case.atol,
                &format!("{}:kro", case.name),
            );
        }
        "meyer_gardner_critical_rate" => {
            let actual = coning::meyer_gardner_critical_rate(
                f(i, "oil_density"),
                f(i, "water_density"),
                f(i, "permeability"),
                f(i, "reservoir_thickness"),
                f(i, "well_completion_interval"),
                f(i, "oil_viscosity"),
                f(i, "fvf"),
            );
            scalar_close(
                actual,
                expected_scalar(&case.expected),
                case.rtol,
                case.atol,
                &case.name,
            );
        }
        "coning_index" => {
            let actual = coning::coning_index(f(i, "production_rate"), f(i, "critical_rate"));
            scalar_close(
                actual,
                expected_scalar(&case.expected),
                case.rtol,
                case.atol,
                &case.name,
            );
        }
        "areal_sweep_efficiency" => {
            let actual = eor::areal_sweep_efficiency(
                i["pattern_type"].as_str().unwrap(),
                f(i, "mobility_ratio"),
                f(i, "pore_volumes_injected"),
            );
            scalar_close(
                actual,
                expected_scalar(&case.expected),
                case.rtol,
                case.atol,
                &case.name,
            );
        }
        "displacement_efficiency" => {
            let actual = eor::displacement_efficiency(
                f(i, "oil_saturation_initial"),
                f(i, "oil_saturation_residual"),
            );
            scalar_close(
                actual,
                expected_scalar(&case.expected),
                case.rtol,
                case.atol,
                &case.name,
            );
        }
        "vertical_sweep_efficiency" => {
            let actual = eor::vertical_sweep_efficiency(
                f(i, "mobility_ratio"),
                f(i, "permeability_variation"),
                f(i, "pore_volumes_injected"),
            );
            scalar_close(
                actual,
                expected_scalar(&case.expected),
                case.rtol,
                case.atol,
                &case.name,
            );
        }
        "injection_efficiency" => {
            let actual = eor::injection_efficiency(
                f(i, "injection_rate"),
                f(i, "production_rate"),
                f(i, "vrr"),
            );
            scalar_close(
                actual,
                expected_scalar(&case.expected),
                case.rtol,
                case.atol,
                &case.name,
            );
        }
        "well_distance_ft" => {
            let actual = interference::well_distance_ft(
                f(i, "lat1"),
                f(i, "lon1"),
                f(i, "lat2"),
                f(i, "lon2"),
            );
            scalar_close(
                actual,
                expected_scalar(&case.expected),
                case.rtol,
                case.atol,
                &case.name,
            );
        }
        "drainage_radius" => {
            let actual = interference::drainage_radius(
                f(i, "permeability"),
                f(i, "porosity"),
                f(i, "total_compressibility"),
                f(i, "production_time"),
                f(i, "viscosity"),
            );
            scalar_close(
                actual,
                expected_scalar(&case.expected),
                case.rtol,
                case.atol,
                &case.name,
            );
        }
        "interference_factor" => {
            let actual = interference::interference_factor(
                f(i, "distance"),
                f(i, "drainage_radius_1"),
                f(i, "drainage_radius_2"),
            );
            scalar_close(
                actual,
                expected_scalar(&case.expected),
                case.rtol,
                case.atol,
                &case.name,
            );
        }
        "production_interference_percent" => {
            let actual = interference::production_interference_percent(
                f(i, "distance"),
                f(i, "drainage_radius_1"),
                f(i, "drainage_radius_2"),
            );
            scalar_close(
                actual,
                expected_scalar(&case.expected),
                case.rtol,
                case.atol,
                &case.name,
            );
        }
        "estimate_overburden_from_depth" => {
            let actual = formation_pressure::estimate_overburden_from_depth(
                f(i, "depth"),
                f(i, "water_depth"),
                f(i, "average_density"),
            );
            scalar_close(
                actual.overburden_pressure_psi,
                f(&case.expected, "overburden_pressure_psi"),
                case.rtol,
                case.atol,
                &format!("{}:ob", case.name),
            );
            scalar_close(
                actual.gradient_psi_ft,
                f(&case.expected, "gradient_psi_ft"),
                case.rtol,
                case.atol,
                &format!("{}:grad", case.name),
            );
            scalar_close(
                actual.equivalent_mud_weight_ppg,
                f(&case.expected, "equivalent_mud_weight_ppg"),
                case.rtol,
                case.atol,
                &format!("{}:emw", case.name),
            );
        }
        "normal_compaction_trend" => {
            let actual = formation_pressure::normal_compaction_trend(
                f(i, "depth"),
                f(i, "surface_porosity"),
                f(i, "compaction_constant"),
            );
            scalar_close(
                actual,
                expected_scalar(&case.expected),
                case.rtol,
                case.atol,
                &case.name,
            );
        }
        "eatons_method" => {
            let actual = formation_pressure::eatons_method(
                f(i, "observed_parameter"),
                f(i, "normal_parameter"),
                f(i, "overburden_gradient"),
                f(i, "depth"),
                f(i, "normal_pressure_gradient"),
                f(i, "exponent"),
            );
            scalar_close(
                actual.pore_pressure_gradient_psi_ft,
                f(&case.expected, "pore_pressure_gradient_psi_ft"),
                case.rtol,
                case.atol,
                &format!("{}:grad", case.name),
            );
            scalar_close(
                actual.equivalent_mud_weight_ppg,
                f(&case.expected, "equivalent_mud_weight_ppg"),
                case.rtol,
                case.atol,
                &format!("{}:emw", case.name),
            );
            scalar_close(
                actual.pore_pressure_psi,
                f(&case.expected, "pore_pressure_psi"),
                case.rtol,
                case.atol,
                &format!("{}:pp", case.name),
            );
        }
        "standing_rs" => {
            let actual = pvt::standing_rs(
                f(i, "pressure"),
                f(i, "temperature"),
                f(i, "api_gravity"),
                f(i, "gas_gravity"),
            );
            scalar_close(
                actual,
                expected_scalar(&case.expected),
                case.rtol,
                case.atol,
                &case.name,
            );
        }
        "standing_bo" => {
            let actual = pvt::standing_bo(
                f(i, "rs"),
                f(i, "temperature"),
                f(i, "api_gravity"),
                f(i, "gas_gravity"),
            );
            scalar_close(
                actual,
                expected_scalar(&case.expected),
                case.rtol,
                case.atol,
                &case.name,
            );
        }
        "gas_z_factor" => {
            let actual =
                pvt::gas_z_factor(f(i, "pressure"), f(i, "temperature"), f(i, "gas_gravity"));
            scalar_close(
                actual,
                expected_scalar(&case.expected),
                case.rtol,
                case.atol,
                &case.name,
            );
        }
        "vasquez_beggs_rs" => {
            let actual = pvt::vasquez_beggs_rs(
                f(i, "pressure"),
                f(i, "temperature"),
                f(i, "api_gravity"),
                f(i, "gas_gravity"),
                f(i, "pressure_sep"),
                f(i, "temperature_sep"),
            );
            scalar_close(
                actual,
                expected_scalar(&case.expected),
                case.rtol,
                case.atol,
                &case.name,
            );
        }
        other => panic!("unknown physics op: {other}"),
    }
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
                "physics" => check_physics_case(case),
                other => panic!("unhandled fixture family: {other} (add a checker)"),
            }
            total += 1;
        }
    }
    println!("parity: {total} golden cases passed");
}
