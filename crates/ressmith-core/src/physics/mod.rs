//! Reservoir-physics primitives ported from the Python `ressmith.primitives`
//! layer. These routines stay scalar/vector-only and avoid IO or plotting.

use crate::CoreError;

pub mod constants;
pub mod drilling;
pub mod drilling_fluids;
pub mod formation_pressure;
pub mod geostats;
pub mod rock_mechanics;
pub mod volumetrics;
pub mod well_control;

fn clamp01(x: f64) -> f64 {
    x.clamp(0.0, 1.0)
}

fn require_positive(name: &str, value: f64) -> Result<(), CoreError> {
    if value > 0.0 && value.is_finite() {
        Ok(())
    } else {
        Err(CoreError::InvalidInput(format!("{name} must be positive")))
    }
}

pub mod units {
    pub const PSI_PER_FT_WATER: f64 = 0.433;
    pub const FT3_PER_BBL: f64 = 5.614_583;
    pub const STB_PER_ACRE_FT: f64 = 7_758.0;

    pub fn api_to_specific_gravity(api: f64) -> f64 {
        141.5 / (api + 131.5)
    }

    pub fn specific_gravity_to_api(sg: f64) -> f64 {
        141.5 / sg - 131.5
    }

    pub fn hydrostatic_pressure(depth_ft: f64, gradient_psi_per_ft: f64) -> f64 {
        (depth_ft * gradient_psi_per_ft).max(0.0)
    }

    pub fn bbl_to_ft3(bbl: f64) -> f64 {
        bbl * FT3_PER_BBL
    }

    pub fn ft3_to_bbl(ft3: f64) -> f64 {
        ft3 / FT3_PER_BBL
    }
}

pub mod ipr {
    use crate::CoreError;

    use super::require_positive;

    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct IprPoint {
        pub rate: f64,
        pub pwf: f64,
        pub productivity_index: f64,
        pub max_rate: f64,
    }

    pub fn linear_ipr(
        reservoir_pressure: f64,
        flowing_pressure: f64,
        productivity_index: f64,
    ) -> f64 {
        if flowing_pressure >= reservoir_pressure {
            return 0.0;
        }
        (productivity_index * (reservoir_pressure - flowing_pressure)).max(0.0)
    }

    pub fn vogel_ipr(
        reservoir_pressure: f64,
        flowing_pressure: f64,
        max_rate: Option<f64>,
        productivity_index: Option<f64>,
        bubble_point_pressure: Option<f64>,
    ) -> Result<f64, CoreError> {
        if flowing_pressure >= reservoir_pressure {
            return Ok(0.0);
        }
        require_positive("reservoir_pressure", reservoir_pressure)?;
        let bubble_point_pressure = bubble_point_pressure.unwrap_or(reservoir_pressure);
        let mut max_rate = match max_rate {
            Some(qmax) => qmax,
            None => {
                let j = productivity_index.ok_or_else(|| {
                    CoreError::InvalidInput(
                        "Either max_rate or productivity_index must be provided".into(),
                    )
                })?;
                j * reservoir_pressure / 1.8
            }
        };
        max_rate = max_rate.max(0.0);
        let mut productivity_index =
            productivity_index.unwrap_or(max_rate * 1.8 / reservoir_pressure);

        if reservoir_pressure > bubble_point_pressure && flowing_pressure >= bubble_point_pressure {
            return Ok(productivity_index * (reservoir_pressure - flowing_pressure));
        }

        if flowing_pressure < bubble_point_pressure {
            if productivity_index <= 0.0 {
                productivity_index = max_rate * 1.8 / reservoir_pressure;
            }
            let qb = if reservoir_pressure > bubble_point_pressure {
                productivity_index * (reservoir_pressure - bubble_point_pressure)
            } else {
                0.0
            };
            let pwf_norm = flowing_pressure / bubble_point_pressure;
            let q_vogel = max_rate * (1.0 - 0.2 * pwf_norm - 0.8 * pwf_norm.powi(2));
            return Ok((qb + q_vogel).max(0.0));
        }

        let pwf_norm = flowing_pressure / reservoir_pressure;
        Ok((max_rate * (1.0 - 0.2 * pwf_norm - 0.8 * pwf_norm.powi(2))).max(0.0))
    }

    pub fn fetkovich_ipr(
        reservoir_pressure: f64,
        flowing_pressure: f64,
        max_rate: f64,
        n: f64,
    ) -> Result<f64, CoreError> {
        if flowing_pressure >= reservoir_pressure {
            return Ok(0.0);
        }
        require_positive("Fetkovich exponent n", n)?;
        let pwf_norm = flowing_pressure / reservoir_pressure;
        Ok((max_rate * (1.0 - pwf_norm.powf(n))).max(0.0))
    }

    pub fn composite_ipr(
        flowing_pressure: f64,
        layer_pressures: &[f64],
        layer_productivity_indices: &[f64],
    ) -> Result<f64, CoreError> {
        if layer_pressures.len() != layer_productivity_indices.len() {
            return Err(CoreError::InvalidInput(
                "layer pressures and productivity indices must align".into(),
            ));
        }
        Ok(layer_pressures
            .iter()
            .zip(layer_productivity_indices)
            .map(|(p, j)| linear_ipr(*p, flowing_pressure, *j))
            .sum())
    }
}

pub mod pvt {
    use super::units::api_to_specific_gravity;

    #[derive(Debug, Clone, Copy, PartialEq)]
    pub struct PvtProperties {
        pub bo: f64,
        pub rs: f64,
        pub bg: f64,
        pub muo: f64,
        pub mug: f64,
        pub bw: f64,
        pub muw: f64,
        pub z: f64,
    }

    pub fn standing_rs(pressure: f64, temperature: f64, api_gravity: f64, gas_gravity: f64) -> f64 {
        let x = 0.0125 * api_gravity - 0.00091 * temperature;
        (gas_gravity * ((pressure / 18.2 + 1.4) * 10_f64.powf(x)).powf(1.2048)).max(0.0)
    }

    pub fn standing_bo(rs: f64, temperature: f64, api_gravity: f64, gas_gravity: f64) -> f64 {
        let gamma_o = api_to_specific_gravity(api_gravity);
        let f = rs * (gas_gravity / gamma_o).sqrt() + 1.25 * temperature;
        (0.9759 + 0.00012 * f.powf(1.2)).max(1.0)
    }

    pub fn vasquez_beggs_rs(
        pressure: f64,
        temperature: f64,
        api_gravity: f64,
        gas_gravity: f64,
        pressure_sep: f64,
        temperature_sep: f64,
    ) -> f64 {
        let gamma_gs = gas_gravity
            * (1.0 + 5.912e-5 * api_gravity * temperature_sep * (pressure_sep / 114.7).log10());
        let (c1, c2, c3) = if api_gravity <= 30.0 {
            (0.0362, 1.0937, 25.7240)
        } else {
            (0.0178, 1.1870, 23.9310)
        };
        (c1 * gamma_gs * pressure.powf(c2) * (c3 * api_gravity / (temperature + 460.0)).exp())
            .max(0.0)
    }

    pub fn gas_z_factor(pressure: f64, temperature: f64, gas_gravity: f64) -> f64 {
        let ppc = 677.0 + 15.0 * gas_gravity - 37.5 * gas_gravity.powi(2);
        let tpc = 168.0 + 325.0 * gas_gravity - 12.5 * gas_gravity.powi(2);
        let ppr = pressure / ppc;
        let tpr = (temperature + 460.0) / tpc;
        if tpr < 1.0 || ppr < 0.1 {
            return 1.0;
        }
        let z = 1.0
            + (0.31506 - 1.0467 / tpr - 0.5783 / tpr.powi(3)) * ppr
            + (0.5353 - 0.6123 / tpr + 0.6815 / tpr.powi(3)) * ppr.powi(2);
        z.clamp(0.1, 1.5)
    }

    pub fn gas_bg(pressure: f64, temperature: f64, z: f64) -> f64 {
        0.00504 * z * (temperature + 460.0) / pressure
    }

    pub fn dead_oil_viscosity_beggs_robinson(temperature: f64, api_gravity: f64) -> f64 {
        let z = 3.0324 - 0.02023 * api_gravity;
        let y = 10_f64.powf(z);
        let x = y * temperature.powf(-1.163);
        (10_f64.powf(x) - 1.0).max(0.01)
    }

    pub fn calculate_pvt_properties(
        pressure: f64,
        temperature: f64,
        api_gravity: f64,
        gas_gravity: f64,
    ) -> PvtProperties {
        let rs = standing_rs(pressure, temperature, api_gravity, gas_gravity);
        let bo = standing_bo(rs, temperature, api_gravity, gas_gravity);
        let z = gas_z_factor(pressure, temperature, gas_gravity);
        PvtProperties {
            bo,
            rs,
            bg: gas_bg(pressure, temperature, z),
            muo: dead_oil_viscosity_beggs_robinson(temperature, api_gravity),
            mug: 0.01,
            bw: 1.0,
            muw: 0.5,
            z,
        }
    }
}

pub mod material_balance {
    use crate::CoreError;

    pub fn fetkovich_water_influx(
        time: f64,
        aquifer_pressure: f64,
        reservoir_pressure: f64,
        aquifer_volume: f64,
        aquifer_productivity_index: f64,
    ) -> f64 {
        if aquifer_volume <= 0.0 || aquifer_pressure <= 0.0 {
            return 0.0;
        }
        let exp_term =
            (-aquifer_productivity_index * aquifer_pressure * time / aquifer_volume).exp();
        (aquifer_volume * (1.0 - exp_term) * (aquifer_pressure - reservoir_pressure)
            / aquifer_pressure)
            .max(0.0)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn carter_tracy_water_influx(
        time: f64,
        aquifer_pressure: f64,
        reservoir_pressure: f64,
        aquifer_radius: f64,
        reservoir_radius: f64,
        aquifer_permeability: f64,
        aquifer_thickness: f64,
        aquifer_porosity: f64,
        total_compressibility: f64,
    ) -> f64 {
        if aquifer_pressure <= 0.0 || reservoir_radius <= 0.0 {
            return 0.0;
        }
        let k_darcy = aquifer_permeability / 1000.0;
        let td = 0.00634 * k_darcy * time
            / (aquifer_porosity * total_compressibility * reservoir_radius.powi(2));
        let pd = (aquifer_pressure - reservoir_pressure) / aquifer_pressure;
        let u = 1.119
            * aquifer_porosity
            * total_compressibility
            * aquifer_thickness
            * (aquifer_radius.powi(2) - reservoir_radius.powi(2));
        (u * pd * td.ln_1p()).max(0.0)
    }

    pub fn gas_reservoir_pressure(
        cumulative_gas_produced: f64,
        original_gas_in_place: f64,
        initial_pressure: f64,
        initial_z: f64,
        current_z: f64,
    ) -> Result<f64, CoreError> {
        if original_gas_in_place <= 0.0 {
            return Err(CoreError::InvalidInput(
                "original gas in place must be positive".into(),
            ));
        }
        let recovery_fraction = cumulative_gas_produced / original_gas_in_place;
        Ok((initial_pressure / initial_z * (1.0 - recovery_fraction) * current_z).max(0.0))
    }
}

pub mod relative_permeability {
    use super::clamp01;

    pub fn corey_relative_permeability(
        saturation: f64,
        saturation_irreducible: f64,
        saturation_residual: f64,
        exponent: f64,
        endpoint: f64,
    ) -> f64 {
        let s = saturation.clamp(saturation_irreducible, 1.0 - saturation_residual);
        let denom = 1.0 - saturation_irreducible - saturation_residual;
        if denom <= 0.0 {
            return 0.0;
        }
        let s_norm = clamp01((s - saturation_irreducible) / denom);
        (endpoint * s_norm.powf(exponent)).clamp(0.0, endpoint)
    }

    pub fn let_relative_permeability(
        saturation: f64,
        saturation_irreducible: f64,
        saturation_residual: f64,
        l: f64,
        e: f64,
        t: f64,
        endpoint: f64,
    ) -> f64 {
        let s = saturation.clamp(saturation_irreducible, 1.0 - saturation_residual);
        let denom = 1.0 - saturation_irreducible - saturation_residual;
        if denom <= 0.0 {
            return 0.0;
        }
        let sn = clamp01((s - saturation_irreducible) / denom);
        let numerator = sn.powf(l);
        let denominator = numerator + e * (1.0 - sn).powf(t);
        (endpoint * numerator / denominator.max(1e-10)).clamp(0.0, endpoint)
    }

    pub fn brooks_corey_capillary_pressure(
        saturation: f64,
        irreducible_water_saturation: f64,
        residual_oil_saturation: f64,
        entry_pressure: f64,
        pore_size_index: f64,
    ) -> f64 {
        let denom = 1.0 - irreducible_water_saturation - residual_oil_saturation;
        if denom <= 0.0 {
            return entry_pressure;
        }
        let se = clamp01((saturation - irreducible_water_saturation) / denom).max(1e-10);
        entry_pressure * se.powf(-1.0 / pore_size_index)
    }

    pub fn oil_water_corey_pair(
        water_saturation: f64,
        oil_saturation_irreducible: f64,
        water_saturation_residual: f64,
        n_w: f64,
        n_o: f64,
    ) -> (f64, f64) {
        let krw = corey_relative_permeability(
            water_saturation,
            water_saturation_residual,
            oil_saturation_irreducible,
            n_w,
            1.0,
        );
        let kro = corey_relative_permeability(
            1.0 - water_saturation,
            oil_saturation_irreducible,
            water_saturation_residual,
            n_o,
            1.0,
        );
        (krw, kro)
    }
}

pub mod vlp {
    use std::f64::consts::PI;

    use super::units::api_to_specific_gravity;

    #[allow(clippy::too_many_arguments)]
    pub fn calculate_tubing_performance(
        rate: f64,
        wellhead_pressure: f64,
        tubing_depth: f64,
        tubing_diameter: f64,
        gas_liquid_ratio: f64,
        water_cut: f64,
        oil_gravity: f64,
        gas_gravity: f64,
        temperature_gradient: f64,
        surface_temperature: f64,
    ) -> f64 {
        if rate <= 0.0 {
            return wellhead_pressure;
        }
        let avg_temperature = surface_temperature + temperature_gradient * tubing_depth / 2.0;
        let avg_pressure = wellhead_pressure + 0.5 * tubing_depth * 0.433;
        let oil_density = api_to_specific_gravity(oil_gravity) * 62.4;
        let water_density = 62.4;
        let liquid_density = (1.0 - water_cut) * oil_density + water_cut * water_density;
        let gas_density = 2.7 * gas_gravity * avg_pressure / (avg_temperature + 460.0);
        let liquid_holdup = (0.5 + 0.00001 * gas_liquid_ratio).clamp(0.1, 0.95);
        let mixture_density = liquid_holdup * liquid_density + (1.0 - liquid_holdup) * gas_density;
        let reynolds = rate * liquid_density * tubing_diameter / (1.0 * 0.000672);
        let friction_factor = if reynolds > 0.0 {
            if reynolds < 100_000.0 {
                0.316 / reynolds.powf(0.25)
            } else {
                0.014
            }
        } else {
            0.02
        };
        let hydrostatic = mixture_density * tubing_depth / 144.0;
        let area = PI * (tubing_diameter / 12.0).powi(2) / 4.0;
        let velocity = rate / (86_400.0 * area);
        let friction = friction_factor * mixture_density * velocity.powi(2) * tubing_depth
            / (2.0 * 32.2 * (tubing_diameter / 12.0) * 144.0);
        wellhead_pressure.max(wellhead_pressure + hydrostatic + friction)
    }
}

pub mod coning {
    pub fn meyer_gardner_critical_rate(
        oil_density: f64,
        water_density: f64,
        permeability: f64,
        reservoir_thickness: f64,
        well_completion_interval: f64,
        oil_viscosity: f64,
        formation_volume_factor: f64,
    ) -> f64 {
        let density_diff = water_density - oil_density;
        let qc = 0.001535 * permeability * reservoir_thickness.powi(2) * density_diff
            / (oil_viscosity * formation_volume_factor);
        (qc * well_completion_interval / reservoir_thickness).max(0.0)
    }

    pub fn coning_index(production_rate: f64, critical_rate: f64) -> f64 {
        if critical_rate <= 0.0 {
            f64::INFINITY
        } else {
            production_rate / critical_rate
        }
    }

    pub fn breakthrough_time(
        production_rate: f64,
        critical_rate: f64,
        reservoir_thickness: f64,
        porosity: f64,
        permeability: f64,
        oil_viscosity: f64,
    ) -> Option<f64> {
        let index = coning_index(production_rate, critical_rate);
        if index < 1.0 {
            return None;
        }
        let base_time =
            porosity * reservoir_thickness.powi(2) * oil_viscosity / permeability.max(1e-10);
        Some((base_time / (index - 1.0).max(0.1)).max(1.0))
    }
}

pub mod eor {
    use super::clamp01;

    pub fn areal_sweep_efficiency(
        pattern_type: &str,
        mobility_ratio: f64,
        pore_volumes_injected: f64,
    ) -> f64 {
        let pv = pore_volumes_injected.min(2.0);
        let ea = match pattern_type {
            "line_drive" => 0.72 + 0.28 * (1.0 - (-0.18 * mobility_ratio * pv).exp()),
            "peripheral" => 0.85 + 0.15 * (1.0 - (-0.15 * mobility_ratio * pv).exp()),
            _ => 0.546 + 0.454 * (1.0 - (-0.214 * mobility_ratio * pv).exp()),
        };
        clamp01(ea)
    }

    pub fn displacement_efficiency(
        oil_saturation_initial: f64,
        oil_saturation_residual: f64,
    ) -> f64 {
        if oil_saturation_initial <= 0.0 {
            return 0.0;
        }
        clamp01((oil_saturation_initial - oil_saturation_residual) / oil_saturation_initial)
    }

    pub fn vertical_sweep_efficiency(
        mobility_ratio: f64,
        permeability_variation: f64,
        pore_volumes_injected: f64,
    ) -> f64 {
        let pv = pore_volumes_injected.min(2.0);
        clamp01(1.0 - permeability_variation * (1.0 - (-mobility_ratio * pv).exp()))
    }

    pub fn injection_efficiency(
        injection_rate: f64,
        production_rate: f64,
        voidage_replacement_ratio: f64,
    ) -> f64 {
        if injection_rate <= 0.0 {
            return 0.0;
        }
        clamp01((production_rate / injection_rate) * voidage_replacement_ratio)
    }

    pub fn recovery_efficiency(
        pattern_type: &str,
        mobility_ratio: f64,
        pore_volumes_injected: f64,
        oil_saturation_initial: f64,
        oil_saturation_residual: f64,
        permeability_variation: f64,
    ) -> f64 {
        areal_sweep_efficiency(pattern_type, mobility_ratio, pore_volumes_injected)
            * displacement_efficiency(oil_saturation_initial, oil_saturation_residual)
            * vertical_sweep_efficiency(
                mobility_ratio,
                permeability_variation,
                pore_volumes_injected,
            )
    }
}

pub mod interference {
    use std::f64::consts::PI;

    pub fn well_distance_ft(lat1: f64, lon1: f64, lat2: f64, lon2: f64) -> f64 {
        let radius_ft = 20_902_231.0;
        let phi1 = lat1.to_radians();
        let phi2 = lat2.to_radians();
        let dphi = (lat2 - lat1).to_radians();
        let dlambda = (lon2 - lon1).to_radians();
        let a =
            (dphi / 2.0).sin().powi(2) + phi1.cos() * phi2.cos() * (dlambda / 2.0).sin().powi(2);
        radius_ft * 2.0 * a.sqrt().atan2((1.0 - a).sqrt())
    }

    pub fn drainage_radius(
        permeability: f64,
        porosity: f64,
        total_compressibility: f64,
        production_time: f64,
        viscosity: f64,
    ) -> f64 {
        ((permeability * production_time) / (948.0 * porosity * viscosity * total_compressibility))
            .sqrt()
            .clamp(10.0, 10_000.0)
    }

    pub fn interference_factor(
        distance: f64,
        drainage_radius_1: f64,
        drainage_radius_2: f64,
    ) -> f64 {
        if distance >= drainage_radius_1 + drainage_radius_2 {
            return 0.0;
        }
        if distance <= (drainage_radius_1 - drainage_radius_2).abs() {
            return 1.0;
        }
        let r1 = drainage_radius_1;
        let r2 = drainage_radius_2;
        let d = distance.max(1e-10);
        let term1 = r1.powi(2) * ((d.powi(2) + r1.powi(2) - r2.powi(2)) / (2.0 * d * r1)).acos();
        let term2 = r2.powi(2) * ((d.powi(2) + r2.powi(2) - r1.powi(2)) / (2.0 * d * r2)).acos();
        let term3 = 0.5 * ((-d + r1 + r2) * (d + r1 - r2) * (d - r1 + r2) * (d + r1 + r2)).sqrt();
        let overlap_area = term1 + term2 - term3;
        let min_area = PI * r1.min(r2).powi(2);
        (overlap_area / min_area).clamp(0.0, 1.0)
    }

    pub fn production_interference_percent(
        distance: f64,
        drainage_radius_1: f64,
        drainage_radius_2: f64,
    ) -> f64 {
        (interference_factor(distance, drainage_radius_1, drainage_radius_2) * 30.0)
            .clamp(0.0, 100.0)
    }
}

pub mod pressure_normalization {
    pub fn normalize_rate_to_pressure(rate: f64, pressure: f64, reference_pressure: f64) -> f64 {
        if pressure <= 0.0 {
            return rate;
        }
        rate * reference_pressure / pressure
    }

    pub fn pseudopressure(pressure: f64, viscosity: f64, z_factor: f64) -> f64 {
        pressure.powi(2) / (2.0 * viscosity.max(1e-12) * z_factor.max(1e-12))
    }

    pub fn pressure_normalized_rates(
        rates: &[f64],
        pressures: &[f64],
        reference_pressure: f64,
    ) -> Vec<f64> {
        rates
            .iter()
            .zip(pressures)
            .map(|(q, p)| normalize_rate_to_pressure(*q, *p, reference_pressure))
            .collect()
    }
}

pub mod production_ops {
    pub fn allocate_production(total_rate: f64, weights: &[f64]) -> Vec<f64> {
        let total_weight: f64 = weights.iter().copied().filter(|w| *w > 0.0).sum();
        if total_weight <= 0.0 {
            return vec![0.0; weights.len()];
        }
        weights
            .iter()
            .map(|w| total_rate * w.max(0.0) / total_weight)
            .collect()
    }

    pub fn apply_rate_constraint(rate: f64, min_rate: Option<f64>, max_rate: Option<f64>) -> f64 {
        let mut out = rate;
        if let Some(min_rate) = min_rate {
            out = out.max(min_rate);
        }
        if let Some(max_rate) = max_rate {
            out = out.min(max_rate);
        }
        out
    }

    pub fn uptime_adjusted_rate(volume: f64, days: f64, uptime_fraction: f64) -> f64 {
        if days <= 0.0 || uptime_fraction <= 0.0 {
            return 0.0;
        }
        volume / (days * uptime_fraction)
    }
}

pub mod rta {
    pub fn material_balance_time(time: &[f64], rate: &[f64], cumulative: &[f64]) -> Vec<f64> {
        time.iter()
            .zip(rate)
            .zip(cumulative)
            .map(|((t, q), gp)| if *q > 0.0 { gp / q } else { *t })
            .collect()
    }

    pub fn normalized_rate(rate: &[f64], pressure_drop: &[f64]) -> Vec<f64> {
        rate.iter()
            .zip(pressure_drop)
            .map(|(q, dp)| if *dp > 0.0 { q / dp } else { 0.0 })
            .collect()
    }
}

pub mod well_test {
    pub fn productivity_index(rate: f64, reservoir_pressure: f64, flowing_pressure: f64) -> f64 {
        let drawdown = reservoir_pressure - flowing_pressure;
        if drawdown <= 0.0 {
            0.0
        } else {
            rate / drawdown
        }
    }

    pub fn skin_factor(
        measured_pressure_drop: f64,
        ideal_pressure_drop: f64,
        permeability: f64,
        thickness: f64,
        rate: f64,
        viscosity: f64,
        formation_volume_factor: f64,
    ) -> f64 {
        let denom = 141.2 * rate * viscosity * formation_volume_factor;
        if denom <= 0.0 {
            return 0.0;
        }
        (measured_pressure_drop - ideal_pressure_drop) * permeability * thickness / denom
    }
}

#[allow(clippy::too_many_arguments)]
pub fn darcy_radial_flow_rate(
    permeability: f64,
    thickness: f64,
    pressure_drop: f64,
    viscosity: f64,
    formation_volume_factor: f64,
    drainage_radius: f64,
    wellbore_radius: f64,
    skin: f64,
) -> Result<f64, CoreError> {
    require_positive("viscosity", viscosity)?;
    require_positive("formation_volume_factor", formation_volume_factor)?;
    require_positive("drainage_radius", drainage_radius)?;
    require_positive("wellbore_radius", wellbore_radius)?;
    let denom = 141.2
        * viscosity
        * formation_volume_factor
        * ((drainage_radius / wellbore_radius).ln() + skin);
    Ok((permeability * thickness * pressure_drop / denom).max(0.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ipr_matches_python_examples() {
        assert_eq!(ipr::linear_ipr(5000.0, 3000.0, 1.0), 2000.0);
        let q = ipr::fetkovich_ipr(5000.0, 3000.0, 1000.0, 0.5).unwrap();
        assert!(q > 0.0 && q < 1000.0);
    }

    #[test]
    fn relative_permeability_is_bounded() {
        let (krw, kro) = relative_permeability::oil_water_corey_pair(0.35, 0.2, 0.2, 2.0, 2.0);
        assert!((0.0..=1.0).contains(&krw));
        assert!((0.0..=1.0).contains(&kro));
    }

    #[test]
    fn interference_far_apart_is_zero() {
        assert_eq!(interference::interference_factor(2000.0, 500.0, 500.0), 0.0);
    }

    #[test]
    fn production_allocation_conserves_total() {
        let allocation = production_ops::allocate_production(100.0, &[1.0, 2.0, 1.0]);
        let total: f64 = allocation.iter().sum();
        assert!((total - 100.0).abs() < 1e-12);
    }

    #[test]
    fn volumetrics_ooip_matches_formula() {
        let ooip = volumetrics::original_oil_in_place(640.0, 50.0, 0.2, 0.7, 1.2).unwrap();
        assert!((ooip - 7758.0 * 640.0 * 50.0 * 0.2 * 0.7 / 1.2).abs() < 1e-6);
    }

    #[test]
    fn drilling_hydrostatic_matches_python() {
        assert_eq!(
            drilling::hydrostatic_pressure(10000.0, 12.0).unwrap(),
            6240.0
        );
    }

    #[test]
    fn well_control_kill_weight_includes_margin() {
        let p = well_control::formation_pressure_from_sidpp(200.0, 10.0, 10000.0);
        let kill = well_control::calculate_kill_mud_weight(p, 10000.0, 0.5);
        assert!(kill > 10.0);
    }

    #[test]
    fn geostats_spherical_at_range_is_sill() {
        let g = geostats::spherical(100.0, 100.0, 1.0, 0.1);
        assert!((g - 1.1).abs() < 1e-12);
    }
}
