//! Variogram model kernels from petrosmith consolidation.

pub fn spherical(h: f64, range: f64, sill: f64, nugget: f64) -> f64 {
    if h <= 0.0 {
        return nugget;
    }
    if h >= range {
        return nugget + sill;
    }
    let hr = h / range;
    nugget + sill * (1.5 * hr - 0.5 * hr.powi(3))
}

pub fn exponential(h: f64, range: f64, sill: f64, nugget: f64) -> f64 {
    if h <= 0.0 {
        nugget
    } else {
        nugget + sill * (1.0 - (-3.0 * h / range).exp())
    }
}

pub fn gaussian(h: f64, range: f64, sill: f64, nugget: f64) -> f64 {
    if h <= 0.0 {
        nugget
    } else {
        nugget + sill * (1.0 - (-3.0 * (h / range).powi(2)).exp())
    }
}

pub fn linear(h: f64, range: f64, sill: f64, nugget: f64) -> f64 {
    if h <= 0.0 {
        nugget
    } else if h >= range {
        nugget + sill
    } else {
        nugget + sill * h / range
    }
}

pub fn power(h: f64, range: f64, sill: f64, nugget: f64) -> f64 {
    if h <= 0.0 {
        nugget
    } else {
        nugget + sill * (h / range.max(1e-6)).powf(1.5)
    }
}

pub fn variogram_model(model: &str, h: f64, range: f64, sill: f64, nugget: f64) -> f64 {
    match model {
        "exponential" => exponential(h, range, sill, nugget),
        "gaussian" => gaussian(h, range, sill, nugget),
        "linear" => linear(h, range, sill, nugget),
        "power" => power(h, range, sill, nugget),
        _ => spherical(h, range, sill, nugget),
    }
}
