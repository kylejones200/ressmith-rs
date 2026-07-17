//! Bounded Nelder–Mead simplex minimizer.
//!
//! Replaces scipy's L-BFGS-B in the fit pipeline. Derivative-free, so it is
//! robust on the unscaled SSE objectives that made L-BFGS-B exit ABNORMAL
//! (the failure the recovery contract exists for). Box constraints are
//! enforced by projecting every candidate vertex onto the bounds.
//!
//! Parity with scipy is behavioral, not bitwise: the fit pipeline holds the
//! SSE-dominance contract (see `fit::mod`), not parameter-level identity.

use crate::error::CoreError;
use crate::fit::bounds::Bound;

#[derive(Debug)]
pub struct NelderMeadResult {
    pub x: Vec<f64>,
    pub fx: f64,
    /// True when the simplex met the size/value tolerances before max_iters.
    pub converged: bool,
}

const ALPHA: f64 = 1.0; // reflection
const GAMMA: f64 = 2.0; // expansion
const RHO: f64 = 0.5; // contraction
const SIGMA: f64 = 0.5; // shrink
const F_TOL: f64 = 1e-12;
const X_TOL: f64 = 1e-10;

fn project(x: &mut [f64], bounds: &[Bound]) {
    for (xi, bound) in x.iter_mut().zip(bounds) {
        *xi = bound.clamp(*xi);
    }
}

/// Minimize `f` over the box `bounds`, starting from `x0` (projected).
///
/// Returns `Err` when `bounds.len() != x0.len()` — a real check (not
/// `debug_assert`) because this function is public and a length mismatch
/// would otherwise index out of bounds in release builds.
pub fn minimize<F>(
    f: F,
    x0: &[f64],
    bounds: &[Bound],
    max_iters: usize,
) -> Result<NelderMeadResult, CoreError>
where
    F: Fn(&[f64]) -> f64,
{
    let n = x0.len();
    if bounds.len() != n {
        return Err(CoreError::InvalidInput(format!(
            "nelder_mead: bounds length {} != x0 length {n}",
            bounds.len()
        )));
    }

    // Initial simplex: scipy-style perturbations of x0.
    let mut simplex: Vec<Vec<f64>> = Vec::with_capacity(n + 1);
    let mut start = x0.to_vec();
    project(&mut start, bounds);
    simplex.push(start.clone());
    for i in 0..n {
        let mut vertex = start.clone();
        if vertex[i] != 0.0 {
            vertex[i] *= 1.05;
        } else {
            vertex[i] = 0.00025;
        }
        project(&mut vertex, bounds);
        // A projected vertex identical to the start would collapse the
        // simplex in that dimension; nudge inward instead.
        if vertex[i] == start[i] {
            let span = if bounds[i].upper.is_finite() {
                (bounds[i].upper - bounds[i].lower) * 0.05
            } else {
                start[i].abs().max(1.0) * 0.05
            };
            vertex[i] = bounds[i].clamp(start[i] - span);
            if vertex[i] == start[i] {
                vertex[i] = bounds[i].clamp(start[i] + span);
            }
        }
        simplex.push(vertex);
    }

    let mut fvals: Vec<f64> = simplex.iter().map(|v| f(v)).collect();

    let mut converged = false;
    for _ in 0..max_iters {
        // Order vertices by objective value (NaN sorts last).
        let mut order: Vec<usize> = (0..=n).collect();
        order.sort_by(|&a, &b| {
            fvals[a]
                .partial_cmp(&fvals[b])
                .unwrap_or(std::cmp::Ordering::Greater)
        });
        let simplex_sorted: Vec<Vec<f64>> = order.iter().map(|&i| simplex[i].clone()).collect();
        let fvals_sorted: Vec<f64> = order.iter().map(|&i| fvals[i]).collect();
        simplex = simplex_sorted;
        fvals = fvals_sorted;

        let f_spread = (fvals[n] - fvals[0]).abs();
        let x_spread = (0..n)
            .map(|j| {
                simplex
                    .iter()
                    .map(|v| (v[j] - simplex[0][j]).abs())
                    .fold(0.0, f64::max)
            })
            .fold(0.0, f64::max);
        if f_spread <= F_TOL * (1.0 + fvals[0].abs())
            && x_spread <= X_TOL * (1.0 + norm(&simplex[0]))
        {
            converged = true;
            break;
        }

        // Centroid of all but the worst vertex.
        let mut centroid = vec![0.0; n];
        for vertex in simplex.iter().take(n) {
            for j in 0..n {
                centroid[j] += vertex[j] / n as f64;
            }
        }

        // Reflection.
        let mut reflected: Vec<f64> = (0..n)
            .map(|j| centroid[j] + ALPHA * (centroid[j] - simplex[n][j]))
            .collect();
        project(&mut reflected, bounds);
        let f_reflected = f(&reflected);

        if f_reflected < fvals[0] {
            // Expansion.
            let mut expanded: Vec<f64> = (0..n)
                .map(|j| centroid[j] + GAMMA * (reflected[j] - centroid[j]))
                .collect();
            project(&mut expanded, bounds);
            let f_expanded = f(&expanded);
            if f_expanded < f_reflected {
                simplex[n] = expanded;
                fvals[n] = f_expanded;
            } else {
                simplex[n] = reflected;
                fvals[n] = f_reflected;
            }
        } else if f_reflected < fvals[n - 1] {
            simplex[n] = reflected;
            fvals[n] = f_reflected;
        } else {
            // Contraction (outside if the reflection improved on the worst).
            let (base, f_base) = if f_reflected < fvals[n] {
                (reflected.clone(), f_reflected)
            } else {
                (simplex[n].clone(), fvals[n])
            };
            let mut contracted: Vec<f64> = (0..n)
                .map(|j| centroid[j] + RHO * (base[j] - centroid[j]))
                .collect();
            project(&mut contracted, bounds);
            let f_contracted = f(&contracted);
            if f_contracted < f_base {
                simplex[n] = contracted;
                fvals[n] = f_contracted;
            } else {
                // Shrink toward the best vertex.
                let best = simplex[0].clone();
                for i in 1..=n {
                    for (j, &best_j) in best.iter().enumerate() {
                        simplex[i][j] = best_j + SIGMA * (simplex[i][j] - best_j);
                    }
                    project(&mut simplex[i], bounds);
                    fvals[i] = f(&simplex[i]);
                }
            }
        }
    }

    let mut order: Vec<usize> = (0..=n).collect();
    order.sort_by(|&a, &b| {
        fvals[a]
            .partial_cmp(&fvals[b])
            .unwrap_or(std::cmp::Ordering::Greater)
    });
    Ok(NelderMeadResult {
        x: simplex[order[0]].clone(),
        fx: fvals[order[0]],
        converged,
    })
}

fn norm(x: &[f64]) -> f64 {
    x.iter().map(|v| v * v).sum::<f64>().sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fit::bounds::Bound;

    #[test]
    fn rejects_bounds_length_mismatch() {
        let err = minimize(|x| x[0] * x[0], &[1.0, 2.0], &[Bound::new(0.0, 10.0)], 10).unwrap_err();
        assert!(err.to_string().contains("bounds length"));
    }

    #[test]
    fn accepts_matching_bounds() {
        let result = minimize(
            |x| (x[0] - 3.0).powi(2),
            &[0.0],
            &[Bound::new(-10.0, 10.0)],
            200,
        )
        .unwrap();
        assert!((result.x[0] - 3.0).abs() < 1e-3);
    }
}
