//! Expansive drilling physics contracts.

use ressmith_core::physics::drilling;

#[test]
fn hydrostatic_pressure_matches_formula() {
    assert!((drilling::hydrostatic_pressure(10_000.0, 10.0).unwrap() - 5200.0).abs() < 1e-12);
    assert_eq!(drilling::hydrostatic_pressure(0.0, 10.0).unwrap(), 0.0);
}

#[test]
fn hydrostatic_pressure_rejects_invalid_inputs() {
    assert!(drilling::hydrostatic_pressure(-1.0, 10.0).is_err());
    assert!(drilling::hydrostatic_pressure(10_000.0, -1.0).is_err());
}

#[test]
fn ecd_matches_formula() {
    let ecd = drilling::equivalent_circulating_density(10.5, 300.0, 10_000.0).unwrap();
    assert!((ecd - (10.5 + 300.0 / (0.052 * 10_000.0))).abs() < 1e-12);
    assert_eq!(
        drilling::equivalent_circulating_density(10.5, 0.0, 10_000.0).unwrap(),
        10.5
    );
}

#[test]
fn annular_velocity_formula_and_geometry() {
    let expected = 400.0 / ((8.5_f64.powi(2) - 5.0_f64.powi(2)) / 1029.4);
    assert!((drilling::annular_velocity(400.0, 8.5, 5.0).unwrap() - expected).abs() < 1e-9);
    assert!(drilling::annular_velocity(400.0, 5.0, 5.0).is_err());
}

#[test]
fn circulating_pressure_loss_positive_and_rejects_invalid() {
    let laminar = drilling::circulating_pressure_loss(10.0, 50.0, 1000.0, 4.0).unwrap();
    let turbulent = drilling::circulating_pressure_loss(500.0, 1.0, 1000.0, 4.0).unwrap();
    assert!(laminar > 0.0);
    assert!(turbulent > 0.0);
    assert!(drilling::circulating_pressure_loss(0.0, 1.0, 1.0, 1.0).is_err());
}

#[test]
fn surge_equals_swab_magnitude() {
    let surge = drilling::surge_pressure(5.0, 8.5, 60.0, 30.0).unwrap();
    let swab = drilling::swab_pressure(5.0, 8.5, 60.0, 30.0).unwrap();
    assert!((surge - swab).abs() < 1e-12);
    assert!(surge > 0.0);
}

#[test]
fn bit_hydraulics_and_casing_burst() {
    let h = drilling::bit_hydraulics(3000.0, 400.0, 500.0);
    assert_eq!(h.bit_pressure_psi, 2500.0);
    assert!(h.hydraulic_horsepower > 0.0);
    assert!(h.impact_force_lbs > 0.0);

    let burst = drilling::casing_burst(5000.0, 1000.0, 80_000.0, 0.545, 9.625);
    assert!((burst.burst_pressure_psi - (2.0 * 80_000.0 * 0.545 / 9.625)).abs() < 1e-9);
    assert!(burst.safety_factor.is_finite());
    assert!(burst.status == "SAFE" || burst.status == "UNSAFE");
}

#[test]
fn hookload_and_critical_rpm() {
    assert_eq!(drilling::hookload(100_000.0, 0.85), 85_000.0);
    assert!(drilling::critical_rpm(5.0, 4.276, 30.0) > 0.0);
    assert_eq!(drilling::critical_rpm(5.0, 4.276, 0.0), 0.0);
}
