//! Formation-pressure helpers from petrosmith consolidation.

use super::constants::{HYDROSTATIC_GRADIENT, NORMAL_PORE_PRESSURE_GRAD};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OverburdenEstimate {
    pub depth_ft: f64,
    pub overburden_pressure_psi: f64,
    pub gradient_psi_ft: f64,
    pub equivalent_mud_weight_ppg: f64,
}

pub fn estimate_overburden_from_depth(
    depth: f64,
    water_depth: f64,
    average_density: f64,
) -> OverburdenEstimate {
    let total_overburden = if water_depth > 0.0 {
        NORMAL_PORE_PRESSURE_GRAD * water_depth + 0.433 * average_density * (depth - water_depth)
    } else {
        0.433 * average_density * depth
    };
    let gradient = if depth > 0.0 {
        total_overburden / depth
    } else {
        0.0
    };
    let emw = if gradient > 0.0 {
        gradient / HYDROSTATIC_GRADIENT
    } else {
        0.0
    };
    OverburdenEstimate {
        depth_ft: depth,
        overburden_pressure_psi: total_overburden.round(),
        gradient_psi_ft: (gradient * 1000.0).round() / 1000.0,
        equivalent_mud_weight_ppg: (emw * 100.0).round() / 100.0,
    }
}

pub fn normal_compaction_trend(depth: f64, surface_porosity: f64, compaction_constant: f64) -> f64 {
    surface_porosity * (-compaction_constant * depth).exp()
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EatonResult {
    pub pore_pressure_gradient_psi_ft: f64,
    pub pore_pressure_psi: f64,
    pub equivalent_mud_weight_ppg: f64,
}

pub fn eatons_method(
    observed_parameter: f64,
    normal_parameter: f64,
    overburden_gradient: f64,
    depth: f64,
    normal_pressure_gradient: f64,
    exponent: f64,
) -> EatonResult {
    let ratio = if normal_parameter.abs() > 1e-12 {
        (observed_parameter / normal_parameter).abs()
    } else {
        1.0
    };
    let ppg = overburden_gradient
        - (overburden_gradient - normal_pressure_gradient) * ratio.powf(exponent);
    EatonResult {
        pore_pressure_gradient_psi_ft: ppg,
        pore_pressure_psi: ppg * depth,
        equivalent_mud_weight_ppg: ppg / HYDROSTATIC_GRADIENT,
    }
}

pub fn hubert_willis_fracture_gradient(
    overburden_gradient: f64,
    pore_pressure_gradient: f64,
) -> f64 {
    pore_pressure_gradient + 0.33 * (overburden_gradient - pore_pressure_gradient)
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DrillingWindow {
    pub pore_pressure_ppg: f64,
    pub fracture_gradient_ppg: f64,
    pub mud_weight_min_ppg: f64,
    pub mud_weight_max_ppg: f64,
    pub window_width_ppg: f64,
}

pub fn drilling_window(
    pore_pressure_gradient: f64,
    fracture_gradient: f64,
    kick_tolerance_ppg: f64,
) -> DrillingWindow {
    let pore_ppg = pore_pressure_gradient / HYDROSTATIC_GRADIENT;
    let frac_ppg = fracture_gradient / HYDROSTATIC_GRADIENT;
    let mud_min = pore_ppg + kick_tolerance_ppg;
    let mud_max = frac_ppg - kick_tolerance_ppg;
    DrillingWindow {
        pore_pressure_ppg: pore_ppg,
        fracture_gradient_ppg: frac_ppg,
        mud_weight_min_ppg: mud_min,
        mud_weight_max_ppg: mud_max,
        window_width_ppg: (mud_max - mud_min).max(0.0),
    }
}
