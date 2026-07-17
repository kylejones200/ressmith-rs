//! Volumetric OOIP/OGIP and PTA helpers from petrosmith consolidation.

use crate::CoreError;

use super::constants::{
    ACRE_TO_SQ_FT, BBL_PER_ACRE_FT, DARCY_FLOW_CONSTANT, LOG_SLOPE_TO_PERM, SKIN_FACTOR_RATIO,
};

pub fn original_oil_in_place(
    area: f64,
    net_pay: f64,
    porosity: f64,
    oil_saturation: f64,
    formation_volume_factor: f64,
) -> Result<f64, CoreError> {
    if area <= 0.0 || net_pay <= 0.0 || formation_volume_factor <= 0.0 {
        return Err(CoreError::InvalidInput(
            "Area, net pay, and FVF must be positive".into(),
        ));
    }
    if !(0.0 < porosity && porosity <= 1.0) {
        return Err(CoreError::InvalidInput(
            "Porosity must be between 0 and 1".into(),
        ));
    }
    if !(0.0..=1.0).contains(&oil_saturation) {
        return Err(CoreError::InvalidInput(
            "Oil saturation must be between 0 and 1".into(),
        ));
    }
    Ok(BBL_PER_ACRE_FT * area * net_pay * porosity * oil_saturation / formation_volume_factor)
}

pub fn original_gas_in_place(
    area: f64,
    net_pay: f64,
    porosity: f64,
    gas_saturation: f64,
    formation_volume_factor: f64,
) -> Result<f64, CoreError> {
    if area <= 0.0 || net_pay <= 0.0 || formation_volume_factor <= 0.0 {
        return Err(CoreError::InvalidInput(
            "Area, net pay, and FVF must be positive".into(),
        ));
    }
    if !(0.0 < porosity && porosity <= 1.0) {
        return Err(CoreError::InvalidInput(
            "Porosity must be between 0 and 1".into(),
        ));
    }
    if !(0.0..=1.0).contains(&gas_saturation) {
        return Err(CoreError::InvalidInput(
            "Gas saturation must be between 0 and 1".into(),
        ));
    }
    Ok(ACRE_TO_SQ_FT * area * net_pay * porosity * gas_saturation / formation_volume_factor)
}

pub fn recovery_factor(
    initial_pressure: f64,
    abandonment_pressure: f64,
    drive_mechanism: &str,
) -> Result<f64, CoreError> {
    if initial_pressure <= abandonment_pressure {
        return Err(CoreError::InvalidInput(
            "Initial pressure must be greater than abandonment pressure".into(),
        ));
    }
    let base_rf = match drive_mechanism.to_ascii_lowercase().as_str() {
        "solution_gas" => 0.20,
        "gas_cap" => 0.40,
        "water_drive" => 0.50,
        "gravity_drainage" => 0.60,
        "combination" => 0.45,
        _ => 0.30,
    };
    let pressure_ratio = (initial_pressure - abandonment_pressure) / initial_pressure;
    Ok((base_rf * pressure_ratio).min(0.70))
}

#[allow(clippy::too_many_arguments)]
pub fn darcy_flow_rate(
    permeability: f64,
    thickness: f64,
    pressure_drawdown: f64,
    viscosity: f64,
    formation_volume_factor: f64,
    drainage_radius: f64,
    wellbore_radius: f64,
    skin_factor: f64,
) -> Result<f64, CoreError> {
    if permeability <= 0.0 || thickness <= 0.0 || viscosity <= 0.0 || formation_volume_factor <= 0.0
    {
        return Err(CoreError::InvalidInput(
            "Permeability, thickness, viscosity, and FVF must be positive".into(),
        ));
    }
    if pressure_drawdown < 0.0 {
        return Err(CoreError::InvalidInput(
            "Pressure drawdown cannot be negative".into(),
        ));
    }
    if drainage_radius <= wellbore_radius {
        return Err(CoreError::InvalidInput(
            "Drainage radius must be greater than wellbore radius".into(),
        ));
    }
    let numerator = DARCY_FLOW_CONSTANT * permeability * thickness * pressure_drawdown;
    let denominator = viscosity
        * formation_volume_factor
        * ((drainage_radius / wellbore_radius).ln() + skin_factor);
    Ok(numerator / denominator)
}

pub fn permeability_from_buildup(
    thickness: f64,
    viscosity: f64,
    formation_volume_factor: f64,
    flow_rate: f64,
    pressure_buildup_slope: f64,
) -> Result<f64, CoreError> {
    if thickness <= 0.0
        || viscosity <= 0.0
        || formation_volume_factor <= 0.0
        || flow_rate <= 0.0
        || pressure_buildup_slope <= 0.0
    {
        return Err(CoreError::InvalidInput(
            "All inputs must be positive".into(),
        ));
    }
    Ok(
        LOG_SLOPE_TO_PERM * flow_rate * viscosity * formation_volume_factor
            / (thickness * pressure_buildup_slope),
    )
}

#[allow(clippy::too_many_arguments)]
pub fn skin_factor_from_buildup(
    shut_in_pressure: f64,
    flowing_pressure_1hr: f64,
    horner_slope: f64,
    permeability: f64,
    porosity: f64,
    viscosity: f64,
    total_compressibility: f64,
    wellbore_radius: f64,
) -> Result<f64, CoreError> {
    if horner_slope <= 0.0
        || permeability <= 0.0
        || porosity <= 0.0
        || viscosity <= 0.0
        || total_compressibility <= 0.0
        || wellbore_radius <= 0.0
    {
        return Err(CoreError::InvalidInput(
            "All physical parameters must be positive".into(),
        ));
    }
    let delta_p_1hr = shut_in_pressure - flowing_pressure_1hr;
    let log_term = (permeability
        / (porosity * viscosity * total_compressibility * wellbore_radius.powi(2)))
    .log10();
    Ok(SKIN_FACTOR_RATIO * ((delta_p_1hr / horner_slope) - log_term + 3.23))
}
