//! Flow-level differential tests against the Python oracle
//! (`parity/fixtures/flow/*.json`).

use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;

use chrono::NaiveDate;
use ressmith_core::econ::{
    build_cashflow, irr_of_cashflow, npv_of_cashflow, payout_period, EconSpec,
};
use ressmith_core::models::{ArpsExponential, ArpsHyperbolic};
use ressmith_core::types::{Frequency, Phase, PhaseMap};
use ressmith_core::{DeclineModel, ModelKind, RateModel};
use ressmith_flow::workflow::{fit_forecast, FitForecastOptions};
use ressmith_flow::WellFrame;
use serde::Deserialize;
use serde_json::Value;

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
}

fn fixtures_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../parity/fixtures/flow")
}

fn f64s(value: &Value) -> Vec<f64> {
    value
        .as_array()
        .expect("expected array")
        .iter()
        .map(|v| match v {
            Value::Number(n) => n.as_f64().unwrap(),
            Value::String(s) if s == "inf" => f64::INFINITY,
            Value::String(s) if s == "-inf" => f64::NEG_INFINITY,
            Value::String(s) if s == "nan" => f64::NAN,
            other => panic!("unexpected value {other}"),
        })
        .collect()
}

fn frame_from_case(case: &Case) -> WellFrame {
    let start: NaiveDate = case.inputs["start_date"].as_str().unwrap().parse().unwrap();
    let t = f64s(&case.inputs["t"]);
    let q = f64s(&case.inputs["q"]);
    let dates: Vec<NaiveDate> = t
        .iter()
        .map(|&off| start + chrono::Days::new(off as u64))
        .collect();
    WellFrame::new(&dates, Some(q), None, None).unwrap()
}

fn check_workflow_case(case: &Case) {
    let frame = frame_from_case(case);
    let q = f64s(&case.inputs["q"]);
    let kind = ModelKind::parse(case.inputs["model"].as_str().unwrap()).unwrap();
    let frequency = Frequency::parse(case.inputs["frequency"].as_str().unwrap()).unwrap();
    let horizon = case.inputs["horizon"].as_u64().unwrap() as usize;

    let opts = FitForecastOptions {
        horizon,
        frequency,
        phase: Phase::Oil,
        ..FitForecastOptions::default()
    };
    let fitted = fit_forecast(&frame, kind, &opts).unwrap();

    // (a) SSE dominance over the Python fit.
    let expected_sse = case.expected["sse"].as_f64().unwrap();
    assert!(
        fitted.outcome.sse <= expected_sse * (1.0 + 1e-6),
        "{}: Rust SSE {} exceeds Python {}",
        case.name,
        fitted.outcome.sse,
        expected_sse
    );

    // (b) Given the PYTHON parameters, the Rust forecast grid and values
    // must reproduce the Python forecast exactly.
    let params: HashMap<String, f64> =
        serde_json::from_value(case.expected["params"].clone()).unwrap();
    let python_model = match kind {
        ModelKind::ArpsHyperbolic => DeclineModel::ArpsHyperbolic(ArpsHyperbolic {
            qi: params["qi"],
            di: params["di"],
            b: params["b"],
        }),
        ModelKind::ArpsExponential => DeclineModel::ArpsExponential(ArpsExponential {
            qi: params["qi"],
            di: params["di"],
        }),
        other => panic!("unhandled kind {other:?}"),
    };

    let grid = frame.grid.forecast_grid(horizon, frequency).unwrap();
    let epoch = NaiveDate::from_ymd_opt(1970, 1, 1).unwrap();
    let actual_days: Vec<i64> = grid
        .dates()
        .iter()
        .map(|d| (*d - epoch).num_days())
        .collect();
    let expected_days: Vec<i64> = case.expected["forecast_epoch_days"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_i64().unwrap())
        .collect();
    assert_eq!(
        actual_days, expected_days,
        "{}: forecast dates diverge from pandas",
        case.name
    );

    let yhat = python_model.rate_at(&grid.offsets_days).unwrap();
    let expected_yhat = f64s(&case.expected["yhat"]);
    for (i, (a, e)) in yhat.iter().zip(&expected_yhat).enumerate() {
        assert!(
            (a - e).abs() <= case.atol + case.rtol * e.abs(),
            "{}: yhat[{i}] {a} vs {e}",
            case.name
        );
    }

    // Sanity: the fit consumed the same rates the fixture carries.
    assert_eq!(frame.rate(Phase::Oil).unwrap(), q.as_slice());
}

fn check_econ_workflow_case(case: &Case) {
    let rates = f64s(&case.inputs["rates"]);
    let spec = EconSpec {
        prices: PhaseMap {
            oil: case.inputs["oil_price"].as_f64(),
            gas: None,
            water: None,
        },
        opex: case.inputs["opex"].as_f64().unwrap(),
        capex: case.inputs["capex"].as_f64().unwrap(),
        discount_rate: case.inputs["discount_rate"].as_f64().unwrap(),
        tax_rate: case.inputs["tax_rate"].as_f64(),
    };
    let cashflow = build_cashflow(&rates, None, Phase::Oil, &spec).unwrap();

    let expected_net = f64s(&case.expected["net_cashflow"]);
    for (i, (a, e)) in cashflow.net_cashflow.iter().zip(&expected_net).enumerate() {
        assert!(
            (a - e).abs() <= case.atol + case.rtol * e.abs(),
            "{}: net_cashflow[{i}] {a} vs {e}",
            case.name
        );
    }

    let npv = npv_of_cashflow(&cashflow.net_cashflow, spec.discount_rate, 12);
    let expected_npv = case.expected["npv"].as_f64().unwrap();
    assert!(
        (npv - expected_npv).abs() <= case.atol + case.rtol * expected_npv.abs(),
        "{}: npv {npv} vs {expected_npv}",
        case.name
    );

    let irr = irr_of_cashflow(&cashflow.net_cashflow, 12);
    match case.expected["irr"].as_f64() {
        Some(expected_irr) => {
            let irr = irr.unwrap_or_else(|| panic!("{}: no IRR found", case.name));
            assert!(
                (irr - expected_irr).abs() <= 1e-6 + 1e-6 * expected_irr.abs(),
                "{}: irr {irr} vs {expected_irr}",
                case.name
            );
        }
        None => assert!(irr.is_none(), "{}: oracle has no IRR", case.name),
    }

    let payout = payout_period(&cashflow.net_cashflow);
    let expected_payout = case.expected["payout_period"].as_u64().map(|v| v as usize);
    assert_eq!(payout, expected_payout, "{}: payout", case.name);
}

#[test]
fn flow_differential() {
    let dir = fixtures_dir();
    let entries: Vec<_> = fs::read_dir(&dir)
        .unwrap_or_else(|e| panic!("cannot read flow fixtures {dir:?}: {e}"))
        .filter_map(Result::ok)
        .filter(|e| e.path().extension().is_some_and(|x| x == "json"))
        .collect();
    assert!(!entries.is_empty(), "no flow fixtures in {dir:?}");

    let mut total = 0usize;
    for entry in entries {
        let file: FixtureFile =
            serde_json::from_str(&fs::read_to_string(entry.path()).unwrap()).unwrap();
        for case in &file.cases {
            match file.family.as_str() {
                "workflow" => check_workflow_case(case),
                "econ_workflow" => check_econ_workflow_case(case),
                other => panic!("unhandled flow fixture family: {other}"),
            }
            total += 1;
        }
    }
    println!("flow differential: {total} cases passed");
}
