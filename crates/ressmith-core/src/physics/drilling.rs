//! Drilling engineering calculations from petrosmith consolidation.

use std::f64::consts::PI;

use crate::CoreError;

use super::constants::{
    BURST_SAFETY_FACTOR, HYDRAULIC_HP_CONVERSION, HYDROSTATIC_GRADIENT, IMPACT_FORCE_CONSTANT,
    SURGE_SWAB_CONSTANT, WATER_DENSITY_LB_GAL,
};

pub fn hydrostatic_pressure(true_vertical_depth: f64, mud_weight: f64) -> Result<f64, CoreError> {
    if mud_weight <= 0.0 {
        return Err(CoreError::InvalidInput(
            "Mud weight must be positive".into(),
        ));
    }
    if true_vertical_depth < 0.0 {
        return Err(CoreError::InvalidInput("TVD cannot be negative".into()));
    }
    Ok(HYDROSTATIC_GRADIENT * mud_weight * true_vertical_depth)
}

pub fn circulating_pressure_loss(
    pump_rate: f64,
    viscosity: f64,
    pipe_length: f64,
    pipe_id: f64,
) -> Result<f64, CoreError> {
    if !(pump_rate > 0.0 && viscosity > 0.0 && pipe_length > 0.0 && pipe_id > 0.0) {
        return Err(CoreError::InvalidInput(
            "All parameters must be positive".into(),
        ));
    }
    let velocity = pump_rate / (PI * (pipe_id / 12.0).powi(2));
    let reynolds = (928.0 * velocity * pipe_id) / viscosity;
    let friction_factor = if reynolds < 2100.0 {
        16.0 / reynolds
    } else {
        0.046 / reynolds.powf(0.2)
    };
    Ok(friction_factor * pipe_length * velocity.powi(2) / (25.8 * pipe_id))
}

pub fn annular_velocity(
    flow_rate_gpm: f64,
    hole_diameter: f64,
    pipe_od: f64,
) -> Result<f64, CoreError> {
    if flow_rate_gpm <= 0.0 {
        return Err(CoreError::InvalidInput("Flow rate must be positive".into()));
    }
    if hole_diameter <= pipe_od {
        return Err(CoreError::InvalidInput(
            "Hole diameter must be greater than pipe OD".into(),
        ));
    }
    let annular_area = (hole_diameter.powi(2) - pipe_od.powi(2)) / 1029.4;
    Ok(flow_rate_gpm / annular_area)
}

pub fn surge_pressure(
    pipe_od: f64,
    hole_id: f64,
    pipe_speed: f64,
    mud_viscosity: f64,
) -> Result<f64, CoreError> {
    if pipe_od >= hole_id {
        return Err(CoreError::InvalidInput(
            "Pipe OD must be less than hole ID".into(),
        ));
    }
    let clearance = (hole_id - pipe_od) / 2.0;
    Ok(mud_viscosity * pipe_speed / (SURGE_SWAB_CONSTANT * clearance.powi(2)))
}

pub fn swab_pressure(
    pipe_od: f64,
    hole_id: f64,
    pipe_speed: f64,
    mud_viscosity: f64,
) -> Result<f64, CoreError> {
    surge_pressure(pipe_od, hole_id, pipe_speed, mud_viscosity)
}

pub fn equivalent_circulating_density(
    mud_weight: f64,
    annular_pressure_loss: f64,
    true_vertical_depth: f64,
) -> Result<f64, CoreError> {
    if true_vertical_depth <= 0.0 {
        return Err(CoreError::InvalidInput("TVD must be positive".into()));
    }
    Ok(mud_weight + annular_pressure_loss / (HYDROSTATIC_GRADIENT * true_vertical_depth))
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BitHydraulics {
    pub bit_pressure_psi: f64,
    pub hydraulic_horsepower: f64,
    pub impact_force_lbs: f64,
}

pub fn bit_hydraulics(pump_pressure: f64, flow_rate: f64, parasitic_loss: f64) -> BitHydraulics {
    let bit_pressure = pump_pressure - parasitic_loss;
    BitHydraulics {
        bit_pressure_psi: bit_pressure,
        hydraulic_horsepower: (bit_pressure * flow_rate) / HYDRAULIC_HP_CONVERSION,
        impact_force_lbs: (flow_rate * (bit_pressure * WATER_DENSITY_LB_GAL).sqrt())
            / IMPACT_FORCE_CONSTANT,
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct CasingBurst {
    pub burst_pressure_psi: f64,
    pub safety_factor: f64,
    pub status: &'static str,
}

pub fn casing_burst(
    internal_pressure: f64,
    external_pressure: f64,
    yield_strength: f64,
    wall_thickness: f64,
    od: f64,
) -> CasingBurst {
    let burst_pressure = (2.0 * yield_strength * wall_thickness) / od;
    let differential = internal_pressure - external_pressure;
    let safety_factor = if differential > 0.0 {
        burst_pressure / differential
    } else {
        f64::INFINITY
    };
    CasingBurst {
        burst_pressure_psi: burst_pressure,
        safety_factor,
        status: if safety_factor > BURST_SAFETY_FACTOR {
            "SAFE"
        } else {
            "UNSAFE"
        },
    }
}

pub fn hookload(string_weight: f64, buoyancy_factor: f64) -> f64 {
    string_weight * buoyancy_factor
}

pub fn critical_rpm(pipe_od: f64, pipe_id: f64, length: f64) -> f64 {
    if length <= 0.0 {
        return 0.0;
    }
    let i = (PI / 64.0) * (pipe_od.powi(4) - pipe_id.powi(4));
    (4.76e6 * i.sqrt() / length.powi(2)).max(0.0)
}
