//! numpy-compatible linspace: per-index `start + i*step`, endpoint forced
//! to `stop` exactly, matching `np.linspace(..., endpoint=True)` bit-for-bit
//! so grid-fallback fits select identical parameter values.

pub fn linspace(start: f64, stop: f64, num: usize) -> Vec<f64> {
    if num == 0 {
        return Vec::new();
    }
    if num == 1 {
        return vec![start];
    }
    // Match numpy's operation order exactly (numpy >= 2 uses
    // step = delta/div; y = arange * step; y += start; y[-1] = stop).
    // Any other grouping differs by 1 ULP on some grids and breaks
    // grid-fit bit-parity.
    let step = (stop - start) / (num - 1) as f64;
    let mut values: Vec<f64> = (0..num).map(|i| i as f64 * step + start).collect();
    values[num - 1] = stop;
    values
}

#[cfg(test)]
mod tests {
    use super::linspace;

    #[test]
    fn endpoint_is_exact() {
        let v = linspace(1e-4, 0.5, 50);
        assert_eq!(v.len(), 50);
        assert_eq!(v[0], 1e-4);
        assert_eq!(v[49], 0.5);
    }
}
