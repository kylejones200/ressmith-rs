//! Rock-mechanics elastic property helpers from petrosmith consolidation.

pub fn sonic_to_velocity(dt: f64) -> f64 {
    if dt <= 0.0 {
        0.0
    } else {
        1_000_000.0 / dt
    }
}

pub fn calculate_youngs_modulus(vp: f64, vs: f64, density: f64) -> f64 {
    let rho = density * 62.4;
    if vp.powi(2) <= vs.powi(2) {
        return 0.0;
    }
    let e = (rho * vs.powi(2) * (3.0 * vp.powi(2) - 4.0 * vs.powi(2))) / (vp.powi(2) - vs.powi(2));
    e / 144.0
}

pub fn calculate_poissons_ratio(vp: f64, vs: f64) -> f64 {
    if vp.powi(2) <= vs.powi(2) {
        return 0.5;
    }
    let nu = (vp.powi(2) - 2.0 * vs.powi(2)) / (2.0 * (vp.powi(2) - vs.powi(2)));
    nu.clamp(0.0, 0.5)
}

pub fn calculate_bulk_modulus(vp: f64, vs: f64, density: f64) -> f64 {
    let rho = density * 62.4;
    let k = rho * (vp.powi(2) - (4.0 / 3.0) * vs.powi(2));
    k / 144.0
}

pub fn calculate_shear_modulus(vs: f64, density: f64) -> f64 {
    let rho = density * 62.4;
    (rho * vs.powi(2)) / 144.0
}

pub fn ucs_from_sonic(dt_compressional: f64) -> f64 {
    // Default correlation: UCS = 10^(6.0 - log10(dt)) = 1e6 / dt (psi).
    // Matches `ressmith.primitives.rock_mechanics.ucs_from_sonic(..., "default")`.
    if dt_compressional <= 0.0 {
        return 0.0;
    }
    10f64.powf(6.0 - dt_compressional.log10())
}

pub fn tensile_strength_from_ucs(ucs: f64, ratio: f64) -> f64 {
    ucs * ratio
}

pub fn mud_weight_window(
    collapse_pressure_psi: f64,
    fracture_pressure_psi: f64,
    depth_ft: f64,
) -> (f64, f64) {
    if depth_ft <= 0.0 {
        return (0.0, 0.0);
    }
    let min_ppg = collapse_pressure_psi / (0.052 * depth_ft);
    let max_ppg = fracture_pressure_psi / (0.052 * depth_ft);
    (min_ppg, max_ppg)
}
