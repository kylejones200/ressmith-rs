//! Formation pressure, rock mechanics, well control, geostats, drilling fluids.

use ressmith_core::physics::{
    drilling_fluids, formation_pressure, geostats, rock_mechanics, well_control,
};

#[test]
fn overburden_and_eaton_contracts() {
    let onshore = formation_pressure::estimate_overburden_from_depth(10_000.0, 0.0, 2.31);
    assert!(onshore.overburden_pressure_psi > 0.0);
    assert!(onshore.equivalent_mud_weight_ppg > 0.0);

    let offshore = formation_pressure::estimate_overburden_from_depth(10_000.0, 500.0, 2.31);
    assert!(offshore.overburden_pressure_psi > 0.0);

    let zero = formation_pressure::estimate_overburden_from_depth(0.0, 0.0, 2.31);
    assert_eq!(zero.gradient_psi_ft, 0.0);
    assert_eq!(zero.equivalent_mud_weight_ppg, 0.0);

    let phi = formation_pressure::normal_compaction_trend(5000.0, 0.4, 0.0003);
    assert!(phi > 0.0 && phi < 0.4);

    let eaton = formation_pressure::eatons_method(80.0, 100.0, 1.0, 10_000.0, 0.465, 3.0);
    assert!(eaton.pore_pressure_psi > 0.0);
    assert!(eaton.equivalent_mud_weight_ppg > 0.0);

    let fg = formation_pressure::hubert_willis_fracture_gradient(1.0, 0.465);
    assert!((fg - (0.465 + 0.33 * (1.0 - 0.465))).abs() < 1e-12);

    let window = formation_pressure::drilling_window(0.465, 0.8, 0.5);
    assert!(window.window_width_ppg >= 0.0);
    assert!(
        window.mud_weight_max_ppg >= window.mud_weight_min_ppg || window.window_width_ppg == 0.0
    );
}

#[test]
fn rock_mechanics_elastic_properties() {
    assert_eq!(rock_mechanics::sonic_to_velocity(100.0), 10_000.0);
    assert_eq!(rock_mechanics::sonic_to_velocity(0.0), 0.0);

    let e = rock_mechanics::calculate_youngs_modulus(12_000.0, 7000.0, 2.4);
    assert!(e > 0.0);
    assert_eq!(
        rock_mechanics::calculate_youngs_modulus(5000.0, 7000.0, 2.4),
        0.0
    );

    let nu = rock_mechanics::calculate_poissons_ratio(12_000.0, 7000.0);
    assert!((0.0..=0.5).contains(&nu));
    assert_eq!(
        rock_mechanics::calculate_poissons_ratio(5000.0, 7000.0),
        0.5
    );

    assert!(rock_mechanics::calculate_bulk_modulus(12_000.0, 7000.0, 2.4).is_finite());
    assert!(rock_mechanics::calculate_shear_modulus(7000.0, 2.4) > 0.0);
    assert!(rock_mechanics::ucs_from_sonic(90.0) > 0.0);
    assert_eq!(
        rock_mechanics::tensile_strength_from_ucs(10_000.0, 0.1),
        1000.0
    );

    let (min_ppg, max_ppg) = rock_mechanics::mud_weight_window(4000.0, 7000.0, 10_000.0);
    assert!(min_ppg > 0.0 && max_ppg > min_ppg);
    assert_eq!(
        rock_mechanics::mud_weight_window(4000.0, 7000.0, 0.0),
        (0.0, 0.0)
    );
}

#[test]
fn well_control_kick_and_circulating_pressures() {
    let p = well_control::formation_pressure_from_sidpp(200.0, 10.0, 10_000.0);
    assert!((p - (0.052 * 10.0 * 10_000.0 + 200.0)).abs() < 1e-12);
    assert_eq!(
        well_control::kick_intensity(p, 10_000.0),
        p / (0.052 * 10_000.0)
    );
    assert_eq!(well_control::kick_intensity(p, 0.0), 0.0);

    let kill = well_control::calculate_kill_mud_weight(p, 10_000.0, 0.5);
    assert!((kill - (well_control::kick_intensity(p, 10_000.0) + 0.5)).abs() < 1e-12);

    assert_eq!(
        well_control::calculate_initial_circulating_pressure(400.0, 200.0),
        600.0
    );
    assert_eq!(
        well_control::calculate_final_circulating_pressure(400.0, 12.0, 10.0),
        480.0
    );
    assert_eq!(
        well_control::calculate_final_circulating_pressure(400.0, 12.0, 0.0),
        400.0
    );

    let none = well_control::detect_kick(0.0, 0.0, false, false, false);
    assert!(!none.kick_detected);
    assert_eq!(none.severity, 0);

    let severe = well_control::detect_kick(20.0, 20.0, true, true, true);
    assert!(severe.kick_detected);
    assert_eq!(severe.severity, 3);

    let study = well_control::detect_and_analyze_kick(20.0, 200.0, 10.0, 10_000.0);
    assert!(study.kill_mud_weight_ppg > 10.0);
    assert!(study.severity >= 1);
}

#[test]
fn geostats_variogram_models() {
    assert_eq!(geostats::spherical(0.0, 100.0, 1.0, 0.1), 0.1);
    assert!((geostats::spherical(100.0, 100.0, 1.0, 0.1) - 1.1).abs() < 1e-12);
    let mid = geostats::spherical(50.0, 100.0, 1.0, 0.0);
    assert!((mid - (1.5 * 0.5 - 0.5 * 0.5_f64.powi(3))).abs() < 1e-12);

    assert!(geostats::exponential(50.0, 100.0, 1.0, 0.0) > 0.0);
    assert!(geostats::gaussian(50.0, 100.0, 1.0, 0.0) > 0.0);
    assert_eq!(geostats::linear(0.0, 100.0, 1.0, 0.2), 0.2);
    assert!((geostats::linear(100.0, 100.0, 1.0, 0.2) - 1.2).abs() < 1e-12);
    assert!(geostats::power(50.0, 100.0, 1.0, 0.0) > 0.0);

    assert_eq!(
        geostats::variogram_model("unknown", 100.0, 100.0, 1.0, 0.1),
        geostats::spherical(100.0, 100.0, 1.0, 0.1)
    );
    assert_eq!(
        geostats::variogram_model("exponential", 50.0, 100.0, 1.0, 0.0),
        geostats::exponential(50.0, 100.0, 1.0, 0.0)
    );
}

#[test]
fn drilling_fluids_conversions_and_bingham() {
    assert!((drilling_fluids::ppg_to_sg(8.33) - 1.0).abs() < 1e-12);
    assert!((drilling_fluids::sg_to_ppg(1.0) - 8.33).abs() < 1e-12);
    assert!((drilling_fluids::ppg_to_psi_per_ft(10.0) - 0.52).abs() < 1e-12);
    assert_eq!(
        drilling_fluids::mud_hydrostatic_pressure(10.0, 10_000.0),
        5200.0
    );
    assert_eq!(
        drilling_fluids::increase_mud_weight(10.0, 9.0, 1000.0, 4.2),
        0.0
    );
    assert!(drilling_fluids::increase_mud_weight(10.0, 12.0, 1000.0, 4.2) > 0.0);
    let (pv, yp) = drilling_fluids::bingham_plastic_pv_yp(60.0, 40.0);
    assert_eq!(pv, 20.0);
    assert_eq!(yp, 20.0);
}
