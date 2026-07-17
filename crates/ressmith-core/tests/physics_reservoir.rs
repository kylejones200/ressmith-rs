//! Inline reservoir-physics contracts (IPR/PVT/relperm/coning/EOR/etc).

use ressmith_core::physics::{
    coning, darcy_radial_flow_rate, eor, interference, ipr, material_balance,
    pressure_normalization, production_ops, pvt, relative_permeability, rta, units, vlp, well_test,
};

#[test]
fn ipr_models_and_validation() {
    assert_eq!(ipr::linear_ipr(5000.0, 3000.0, 1.0), 2000.0);
    assert_eq!(ipr::linear_ipr(3000.0, 5000.0, 1.0), 0.0);

    let vogel = ipr::vogel_ipr(5000.0, 2000.0, None, Some(1.0), Some(3000.0)).unwrap();
    assert!(vogel > 0.0);
    assert!(ipr::vogel_ipr(5000.0, 2000.0, None, None, None).is_err());

    let fetk = ipr::fetkovich_ipr(5000.0, 3000.0, 1000.0, 0.5).unwrap();
    assert!(fetk > 0.0 && fetk < 1000.0);
    assert!(ipr::fetkovich_ipr(5000.0, 3000.0, 1000.0, 0.0).is_err());

    let composite = ipr::composite_ipr(2000.0, &[4000.0, 3500.0], &[0.5, 0.8]).unwrap();
    assert!(composite > 0.0);
    assert!(ipr::composite_ipr(2000.0, &[4000.0], &[0.5, 0.8]).is_err());
}

#[test]
fn pvt_and_units_helpers() {
    let props = pvt::calculate_pvt_properties(5000.0, 200.0, 30.0, 0.65);
    assert!(props.bo >= 1.0);
    assert!(props.rs >= 0.0);
    assert!(props.z > 0.0 && props.z <= 1.5);

    let rs = pvt::standing_rs(3000.0, 180.0, 35.0, 0.7);
    assert!(rs > 0.0);
    assert!(pvt::vasquez_beggs_rs(3000.0, 180.0, 35.0, 0.7, 100.0, 60.0) >= 0.0);
    assert!((units::api_to_specific_gravity(30.0) - 141.5 / 161.5).abs() < 1e-12);
    assert!(units::hydrostatic_pressure(1000.0, 0.433) > 0.0);
}

#[test]
fn relative_permeability_and_capillary() {
    let (krw, kro) = relative_permeability::oil_water_corey_pair(0.4, 0.2, 0.2, 2.0, 2.0);
    assert!((0.0..=1.0).contains(&krw));
    assert!((0.0..=1.0).contains(&kro));

    let let_kr =
        relative_permeability::let_relative_permeability(0.5, 0.2, 0.2, 1.0, 1.0, 1.0, 1.0);
    assert!((0.0..=1.0).contains(&let_kr));

    let pc = relative_permeability::brooks_corey_capillary_pressure(0.4, 0.2, 0.2, 2.0, 2.0);
    assert!(pc > 0.0);
}

#[test]
fn coning_eor_interference_ops() {
    let qc = coning::meyer_gardner_critical_rate(50.0, 62.4, 100.0, 50.0, 20.0, 1.0, 1.2);
    assert!(qc > 0.0);
    assert!(coning::coning_index(500.0, qc) > 0.0);
    assert!(
        coning::breakthrough_time(500.0, qc, 50.0, 0.15, 100.0, 1.0).is_some()
            || coning::coning_index(500.0, qc) < 1.0
    );

    let er = eor::recovery_efficiency("five_spot", 2.0, 0.5, 0.7, 0.25, 0.5);
    assert!((0.0..=1.0).contains(&er));
    assert_eq!(eor::injection_efficiency(0.0, 100.0, 1.0), 0.0);

    assert_eq!(interference::interference_factor(2000.0, 500.0, 500.0), 0.0);
    assert_eq!(interference::interference_factor(0.0, 500.0, 500.0), 1.0);
    let d = interference::well_distance_ft(32.0, -97.0, 32.001, -97.001);
    assert!(d > 0.0);

    let rates = pressure_normalization::pressure_normalized_rates(
        &[100.0, 80.0],
        &[2000.0, 1800.0],
        2500.0,
    );
    assert_eq!(rates.len(), 2);
    assert!(rates[0] > 100.0);

    let alloc = production_ops::allocate_production(100.0, &[1.0, 3.0]);
    assert!((alloc.iter().sum::<f64>() - 100.0).abs() < 1e-12);
    assert_eq!(
        production_ops::apply_rate_constraint(50.0, Some(10.0), Some(40.0)),
        40.0
    );
}

#[test]
fn material_balance_rta_well_test_vlp() {
    let we = material_balance::fetkovich_water_influx(365.0, 5000.0, 4500.0, 1e8, 0.1);
    assert!(we >= 0.0);
    let p = material_balance::gas_reservoir_pressure(1e9, 5e9, 5000.0, 1.0, 0.9).unwrap();
    assert!(p > 0.0 && p < 5000.0);

    let mbt = rta::material_balance_time(&[1.0, 2.0], &[100.0, 80.0], &[100.0, 180.0]);
    assert_eq!(mbt.len(), 2);
    let nr = rta::normalized_rate(&[100.0, 80.0], &[500.0, 0.0]);
    assert_eq!(nr[1], 0.0);

    assert!(well_test::productivity_index(500.0, 4000.0, 3000.0) > 0.0);
    assert_eq!(well_test::productivity_index(500.0, 3000.0, 4000.0), 0.0);

    let pwf = vlp::calculate_tubing_performance(
        1000.0, 500.0, 5000.0, 2.441, 500.0, 0.0, 30.0, 0.65, 0.015, 60.0,
    );
    assert!(pwf >= 500.0);

    let q = darcy_radial_flow_rate(100.0, 50.0, 500.0, 1.0, 1.2, 1000.0, 0.3, 0.0).unwrap();
    assert!(q > 0.0);
}
