//! Expansive volumetrics contracts.

use ressmith_core::physics::volumetrics;

#[test]
fn ooip_and_ogip_formulas() {
    let ooip = volumetrics::original_oil_in_place(640.0, 50.0, 0.20, 0.70, 1.2).unwrap();
    assert!((ooip - 7758.0 * 640.0 * 50.0 * 0.20 * 0.70 / 1.2).abs() < 1e-6);

    let ogip = volumetrics::original_gas_in_place(640.0, 50.0, 0.15, 0.75, 0.005).unwrap();
    assert!((ogip - 43_560.0 * 640.0 * 50.0 * 0.15 * 0.75 / 0.005).abs() < 1e-3);
}

#[test]
fn in_place_scales_with_area() {
    let small = volumetrics::original_oil_in_place(320.0, 50.0, 0.2, 0.7, 1.2).unwrap();
    let large = volumetrics::original_oil_in_place(640.0, 50.0, 0.2, 0.7, 1.2).unwrap();
    assert!((large - 2.0 * small).abs() < 1e-6);
}

#[test]
fn darcy_flow_linear_in_permeability() {
    let low =
        volumetrics::darcy_flow_rate(50.0, 50.0, 500.0, 1.0, 1.2, 1000.0, 0.328, 0.0).unwrap();
    let high =
        volumetrics::darcy_flow_rate(200.0, 50.0, 500.0, 1.0, 1.2, 1000.0, 0.328, 0.0).unwrap();
    assert!(low > 0.0);
    assert!((high - 4.0 * low).abs() < 1e-9);
}

#[test]
fn recovery_factor_ordering() {
    let solution = volumetrics::recovery_factor(4000.0, 400.0, "solution_gas").unwrap();
    let water = volumetrics::recovery_factor(4000.0, 400.0, "water_drive").unwrap();
    assert!(solution > 0.0 && solution < water && water < 1.0);
    assert!(volumetrics::recovery_factor(400.0, 4000.0, "solution_gas").is_err());
}

#[test]
fn ooip_rejects_nonphysical_inputs() {
    assert!(volumetrics::original_oil_in_place(0.0, 50.0, 0.2, 0.7, 1.2).is_err());
    assert!(volumetrics::original_oil_in_place(640.0, 50.0, 1.2, 0.7, 1.2).is_err());
    assert!(volumetrics::original_oil_in_place(640.0, 50.0, 0.2, 1.5, 1.2).is_err());
}

#[test]
fn permeability_and_skin_from_buildup() {
    let k = volumetrics::permeability_from_buildup(50.0, 1.0, 1.2, 100.0, 20.0).unwrap();
    assert!(k > 0.0);
    let skin =
        volumetrics::skin_factor_from_buildup(2500.0, 2400.0, 50.0, 100.0, 0.2, 1.0, 1e-5, 0.3)
            .unwrap();
    assert!(skin.is_finite());
}
