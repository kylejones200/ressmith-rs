//! Drilling-fluid conversion and mud-weight helpers.

use super::constants::HYDROSTATIC_GRADIENT;

pub fn ppg_to_sg(ppg: f64) -> f64 {
    ppg / 8.33
}

pub fn sg_to_ppg(sg: f64) -> f64 {
    sg * 8.33
}

pub fn ppg_to_psi_per_ft(ppg: f64) -> f64 {
    HYDROSTATIC_GRADIENT * ppg
}

pub fn mud_hydrostatic_pressure(mud_weight: f64, depth: f64) -> f64 {
    HYDROSTATIC_GRADIENT * mud_weight * depth
}

pub fn increase_mud_weight(
    current_weight: f64,
    desired_weight: f64,
    current_volume: f64,
    additive_sg: f64,
) -> f64 {
    if desired_weight <= current_weight || additive_sg <= current_weight / 8.33 {
        return 0.0;
    }
    let current_sg = current_weight / 8.33;
    let desired_sg = desired_weight / 8.33;
    // Volume of additive (gal) to raise mud weight.
    current_volume * (desired_sg - current_sg) / (additive_sg - desired_sg)
}

pub fn bingham_plastic_pv_yp(reading_600: f64, reading_300: f64) -> (f64, f64) {
    let pv = reading_600 - reading_300;
    let yp = reading_300 - pv;
    (pv, yp)
}
