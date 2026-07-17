//! Workflow-level orchestration over `ressmith-core::physics`.

use ressmith_core::physics;
use ressmith_core::CoreError;

#[derive(Debug, Clone, PartialEq)]
pub struct NodalAnalysis {
    pub operating_rate: f64,
    pub operating_pressure: f64,
    pub ipr_rates: Vec<f64>,
    pub vlp_pressures: Vec<f64>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ConingAnalysis {
    pub critical_rate: f64,
    pub breakthrough_time: Option<f64>,
    pub coning_index: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct WaterfloodAnalysis {
    pub areal_sweep_efficiency: f64,
    pub displacement_efficiency: f64,
    pub vertical_sweep_efficiency: f64,
    pub recovery_efficiency: f64,
    pub injection_efficiency: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct InterferenceAnalysis {
    pub distance_ft: f64,
    pub drainage_radius_ft: f64,
    pub interference_factor: f64,
    pub estimated_interference_percent: f64,
}

pub fn perform_nodal_analysis(
    reservoir_pressure: f64,
    productivity_index: f64,
    wellhead_pressure: f64,
    tubing_depth: f64,
    num_points: usize,
) -> Result<NodalAnalysis, CoreError> {
    let n = num_points.max(2);
    let qmax = productivity_index * reservoir_pressure;
    let mut best_rate = 0.0;
    let mut best_pressure = wellhead_pressure;
    let mut best_delta = f64::INFINITY;
    let mut ipr_rates = Vec::with_capacity(n);
    let mut vlp_pressures = Vec::with_capacity(n);

    for i in 0..n {
        let frac = i as f64 / (n - 1) as f64;
        let pwf = wellhead_pressure + frac * (reservoir_pressure - wellhead_pressure);
        let rate = physics::ipr::linear_ipr(reservoir_pressure, pwf, productivity_index);
        let vlp = physics::vlp::calculate_tubing_performance(
            rate,
            wellhead_pressure,
            tubing_depth,
            2.441,
            500.0,
            0.0,
            30.0,
            0.65,
            0.015,
            60.0,
        );
        let delta = (vlp - pwf).abs();
        if delta < best_delta && rate <= qmax {
            best_delta = delta;
            best_rate = rate;
            best_pressure = pwf;
        }
        ipr_rates.push(rate);
        vlp_pressures.push(vlp);
    }

    Ok(NodalAnalysis {
        operating_rate: best_rate,
        operating_pressure: best_pressure,
        ipr_rates,
        vlp_pressures,
    })
}

pub fn analyze_coning(
    production_rate: f64,
    oil_density: f64,
    water_density: f64,
    permeability: f64,
    reservoir_thickness: f64,
    completion_interval: f64,
) -> ConingAnalysis {
    let critical_rate = physics::coning::meyer_gardner_critical_rate(
        oil_density,
        water_density,
        permeability,
        reservoir_thickness,
        completion_interval,
        1.0,
        1.2,
    );
    ConingAnalysis {
        critical_rate,
        breakthrough_time: physics::coning::breakthrough_time(
            production_rate,
            critical_rate,
            reservoir_thickness,
            0.15,
            permeability,
            1.0,
        ),
        coning_index: physics::coning::coning_index(production_rate, critical_rate),
    }
}

#[allow(clippy::too_many_arguments)]
pub fn analyze_waterflood(
    pattern_type: &str,
    injection_rate: f64,
    production_rate: f64,
    mobility_ratio: f64,
    oil_saturation_initial: f64,
    oil_saturation_residual: f64,
    pore_volumes_injected: f64,
    permeability_variation: f64,
    voidage_replacement_ratio: f64,
) -> WaterfloodAnalysis {
    let areal_sweep_efficiency =
        physics::eor::areal_sweep_efficiency(pattern_type, mobility_ratio, pore_volumes_injected);
    let displacement_efficiency =
        physics::eor::displacement_efficiency(oil_saturation_initial, oil_saturation_residual);
    let vertical_sweep_efficiency = physics::eor::vertical_sweep_efficiency(
        mobility_ratio,
        permeability_variation,
        pore_volumes_injected,
    );
    WaterfloodAnalysis {
        areal_sweep_efficiency,
        displacement_efficiency,
        vertical_sweep_efficiency,
        recovery_efficiency: areal_sweep_efficiency
            * displacement_efficiency
            * vertical_sweep_efficiency,
        injection_efficiency: physics::eor::injection_efficiency(
            injection_rate,
            production_rate,
            voidage_replacement_ratio,
        ),
    }
}

#[allow(clippy::too_many_arguments)]
pub fn analyze_interference(
    lat1: f64,
    lon1: f64,
    lat2: f64,
    lon2: f64,
    permeability: f64,
    porosity: f64,
    total_compressibility: f64,
    production_time: f64,
    viscosity: f64,
) -> InterferenceAnalysis {
    let distance_ft = physics::interference::well_distance_ft(lat1, lon1, lat2, lon2);
    let drainage_radius_ft = physics::interference::drainage_radius(
        permeability,
        porosity,
        total_compressibility,
        production_time,
        viscosity,
    );
    let interference_factor = physics::interference::interference_factor(
        distance_ft,
        drainage_radius_ft,
        drainage_radius_ft,
    );
    InterferenceAnalysis {
        distance_ft,
        drainage_radius_ft,
        interference_factor,
        estimated_interference_percent: interference_factor * 30.0,
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KickStudy {
    pub formation_pressure_psi: f64,
    pub kick_intensity_ppg: f64,
    pub kill_mud_weight_ppg: f64,
    pub severity: i32,
}

pub fn kick_analysis_study(pit_gain: f64, sidpp: f64, mud_weight: f64, tvd: f64) -> KickStudy {
    let out = physics::well_control::detect_and_analyze_kick(pit_gain, sidpp, mud_weight, tvd);
    KickStudy {
        formation_pressure_psi: out.formation_pressure_psi,
        kick_intensity_ppg: out.kick_intensity_ppg,
        kill_mud_weight_ppg: out.kill_mud_weight_ppg,
        severity: out.severity,
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FormationPressureStudy {
    pub overburden_pressure_psi: f64,
    pub pore_pressure_psi: f64,
    pub fracture_gradient_psi_ft: f64,
    pub mud_weight_min_ppg: f64,
    pub mud_weight_max_ppg: f64,
}

pub fn formation_pressure_study(
    depth: f64,
    mud_weight: f64,
    overburden_gradient: f64,
    water_depth: f64,
) -> FormationPressureStudy {
    let _ = mud_weight;
    let overburden = physics::formation_pressure::estimate_overburden_from_depth(
        depth,
        water_depth,
        overburden_gradient / 0.433,
    );
    let eaton = physics::formation_pressure::eatons_method(
        1.0,
        1.0,
        overburden_gradient,
        depth,
        physics::constants::NORMAL_PORE_PRESSURE_GRAD,
        3.0,
    );
    let fracture = physics::formation_pressure::hubert_willis_fracture_gradient(
        overburden_gradient,
        eaton.pore_pressure_gradient_psi_ft,
    );
    let window = physics::formation_pressure::drilling_window(
        eaton.pore_pressure_gradient_psi_ft,
        fracture,
        0.5,
    );
    FormationPressureStudy {
        overburden_pressure_psi: overburden.overburden_pressure_psi,
        pore_pressure_psi: eaton.pore_pressure_psi,
        fracture_gradient_psi_ft: fracture,
        mud_weight_min_ppg: window.mud_weight_min_ppg,
        mud_weight_max_ppg: window.mud_weight_max_ppg,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn waterflood_analysis_is_bounded() {
        let out = analyze_waterflood("five_spot", 1000.0, 800.0, 2.0, 0.7, 0.25, 0.5, 0.5, 1.0);
        assert!((0.0..=1.0).contains(&out.recovery_efficiency));
        assert!((0.0..=1.0).contains(&out.injection_efficiency));
    }

    #[test]
    fn coning_analysis_reports_risk_index() {
        let out = analyze_coning(500.0, 50.0, 62.4, 100.0, 50.0, 20.0);
        assert!(out.critical_rate > 0.0);
        assert!(out.coning_index.is_finite());
    }

    #[test]
    fn kick_study_returns_kill_weight() {
        let out = kick_analysis_study(20.0, 200.0, 10.0, 10000.0);
        assert!(out.kill_mud_weight_ppg > 10.0);
    }
}
