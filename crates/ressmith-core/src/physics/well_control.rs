//! Well-control helpers from petrosmith consolidation.

use super::constants::HYDROSTATIC_GRADIENT;

pub fn formation_pressure_from_sidpp(
    shut_in_drillpipe_pressure: f64,
    mud_weight: f64,
    tvd: f64,
) -> f64 {
    HYDROSTATIC_GRADIENT * mud_weight * tvd + shut_in_drillpipe_pressure
}

pub fn kick_intensity(formation_pressure: f64, tvd: f64) -> f64 {
    if tvd <= 0.0 {
        0.0
    } else {
        formation_pressure / (HYDROSTATIC_GRADIENT * tvd)
    }
}

pub fn calculate_kill_mud_weight(formation_pressure: f64, tvd: f64, safety_margin: f64) -> f64 {
    kick_intensity(formation_pressure, tvd) + safety_margin
}

pub fn calculate_initial_circulating_pressure(
    slow_pump_rate_pressure: f64,
    shut_in_drillpipe_pressure: f64,
) -> f64 {
    slow_pump_rate_pressure + shut_in_drillpipe_pressure
}

pub fn calculate_final_circulating_pressure(
    slow_pump_rate_pressure: f64,
    kill_mud_weight: f64,
    original_mud_weight: f64,
) -> f64 {
    if original_mud_weight <= 0.0 {
        return slow_pump_rate_pressure;
    }
    slow_pump_rate_pressure * (kill_mud_weight / original_mud_weight)
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KickDetection {
    pub kick_detected: bool,
    pub severity: i32,
    pub indicators: u32,
}

pub fn detect_kick(
    pit_volume_gain: f64,
    flow_rate_increase: f64,
    pump_rate_decrease: bool,
    drilling_break: bool,
    connection_flow: bool,
) -> KickDetection {
    let mut indicators = 0u32;
    if pit_volume_gain > 5.0 {
        indicators += 1;
    }
    if flow_rate_increase > 10.0 {
        indicators += 1;
    }
    if pump_rate_decrease {
        indicators += 1;
    }
    if drilling_break {
        indicators += 1;
    }
    if connection_flow {
        indicators += 1;
    }
    let severity = match indicators {
        0 => 0,
        1 => 1,
        2 => 2,
        _ => 3,
    };
    KickDetection {
        kick_detected: indicators >= 1,
        severity,
        indicators,
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KickAnalysis {
    pub formation_pressure_psi: f64,
    pub kick_intensity_ppg: f64,
    pub kill_mud_weight_ppg: f64,
    pub severity: i32,
}

pub fn detect_and_analyze_kick(
    pit_gain: f64,
    sidpp: f64,
    mud_weight: f64,
    tvd: f64,
) -> KickAnalysis {
    let detection = detect_kick(pit_gain, 0.0, false, false, false);
    let formation_pressure = formation_pressure_from_sidpp(sidpp, mud_weight, tvd);
    KickAnalysis {
        formation_pressure_psi: formation_pressure,
        kick_intensity_ppg: kick_intensity(formation_pressure, tvd),
        kill_mud_weight_ppg: calculate_kill_mud_weight(formation_pressure, tvd, 0.5),
        severity: detection.severity,
    }
}
