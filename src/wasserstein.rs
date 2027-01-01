//! Wasserstein distances between measures on the line, and optimal transport
//! for any cost.

use crate::{CostMatrix, DenseMatrix, DiscreteMeasure, TransportPlan};

/// Exact distances. Each returns NaN if a measure is not valid (see
/// [`DiscreteMeasure::is_valid`]).
pub struct WassersteinDistance;

/// Most entries of a cost matrix that `earth_movers` solves.
pub const MAX_EMD_ENTRIES: usize = 40_000;

/// The monotone coupling of two valid measures: (source, target, mass).
pub(crate) fn coupling(mu: &DiscreteMeasure, nu: &DiscreteMeasure) -> Vec<(usize, usize, f64)> {
    let (a, b) = (mu.order(), nu.order());
    let mut out = Vec::new();
    let (mut i, mut j) = (0, 0);
    let (mut left_a, mut left_b) = (mu.weights[a[0]], nu.weights[b[0]]);
    loop {
        let mass = left_a.min(left_b);
        if mass > 0.0 {
            out.push((a[i], b[j], mass));
        }
        left_a -= mass;
        left_b -= mass;
        // At least one side is used up.
        if left_a <= left_b && i + 1 < a.len() {
            i += 1;
            left_a += mu.weights[a[i]];
        } else if j + 1 < b.len() {
            j += 1;
            left_b += nu.weights[b[j]];
        } else if i + 1 < a.len() {
            i += 1;
            left_a += mu.weights[a[i]];
        } else {
            return out;
        }
    }
}

impl WassersteinDistance {
    pub fn w1(mu: &DiscreteMeasure, nu: &DiscreteMeasure) -> f64 {
        Self::wp(mu, nu, 1.0)
    }

    pub fn w2(mu: &DiscreteMeasure, nu: &DiscreteMeasure) -> f64 {
        Self::wp(mu, nu, 2.0)
    }

    /// NaN unless `p` is finite and at least 1.
    pub fn wp(mu: &DiscreteMeasure, nu: &DiscreteMeasure, p: f64) -> f64 {
        if !mu.is_valid() || !nu.is_valid() || !(p.is_finite() && p >= 1.0) {
            return f64::NAN;
        }
        // Masses below 1e-12 are rounding left over from the weights.
        let pairs: Vec<(f64, f64)> = coupling(mu, nu)
            .into_iter()
            .filter(|&(_, _, m)| m > 1e-12)
            .map(|(i, j, m)| ((mu.support[i] - nu.support[j]).abs(), m))
            .collect();
        let largest = pairs.iter().fold(0.0_f64, |a, &(d, _)| a.max(d));
        if largest == 0.0 || largest.is_infinite() {
            return largest;
        }
        // Scaled by the largest step so that large p does not overflow.
        let sum: f64 = pairs.iter().map(|&(d, m)| m * (d / largest).powf(p)).sum();
        largest * sum.powf(1.0 / p)
    }

    /// Optimal transport for any finite cost matrix, by successive shortest
    /// paths. Returns the cost and a plan.
    pub fn earth_movers(
        mu: &DiscreteMeasure,
        nu: &DiscreteMeasure,
        cost: &CostMatrix,
    ) -> Result<(f64, TransportPlan), String> {
        check_problem(mu, nu, cost, MAX_EMD_ENTRIES)?;
        let (n, m) = (mu.n(), nu.n());
        let c = |i: usize, j: usize| cost.costs.get(i, j);
        let largest = (0..n)
            .flat_map(|i| (0..m).map(move |j| (i, j)))
            .fold(0.0_f64, |a, (i, j)| a.max(c(i, j).abs()));
        // Paths are compared in whole numbers, so that no tolerance can hide
        // a real difference: the largest cost becomes about 2^110.
        let shift = if largest > 0.0 {
            110 - largest.log2().floor() as i32
        } else {
            0
        };
        // In two factors: one alone could overflow.
        let half = shift / 2;
        let whole: Vec<Vec<i128>> = (0..n)
            .map(|i| {
                (0..m)
                    .map(|j| (c(i, j) * 2f64.powi(half) * 2f64.powi(shift - half)).round() as i128)
                    .collect()
            })
            .collect();
        let mut supply = mu.weights.clone();
        let mut demand = nu.weights.clone();
        let mut flow = vec![vec![0.0_f64; m]; n];
        for _ in 0..4 * (n * m + n + m) {
            if supply.iter().all(|&s| s <= 1e-12) || demand.iter().all(|&d| d <= 1e-12) {
                let mut plan = DenseMatrix::zeros(n, m);
                let mut total = 0.0;
                let mut used = 1.0_f64;
                for (i, row) in flow.iter().enumerate() {
                    for (j, &x) in row.iter().enumerate() {
                        plan.set(i, j, x);
                        total += x * c(i, j);
                        if x > 1e-12 {
                            used = used.max(c(i, j).abs());
                        }
                    }
                }
                // What rounding to whole numbers may have lost.
                if largest * 2f64.powi(-100) > 1e-9 * used {
                    return Err("could not solve: costs too far apart".into());
                }
                return Ok((total, TransportPlan::new(mu.clone(), nu.clone(), plan)));
            }
            // Bellman-Ford from every source that still has mass.
            let mut row_dist: Vec<i128> = supply
                .iter()
                .map(|&s| if s > 1e-12 { 0 } else { i128::MAX })
                .collect();
            let mut col_dist = vec![i128::MAX; m];
            let mut row_from = vec![usize::MAX; n];
            let mut col_from = vec![usize::MAX; m];
            for _ in 0..n + m {
                let mut changed = false;
                for i in 0..n {
                    for j in 0..m {
                        if row_dist[i] != i128::MAX && row_dist[i] + whole[i][j] < col_dist[j] {
                            col_dist[j] = row_dist[i] + whole[i][j];
                            col_from[j] = i;
                            changed = true;
                        }
                        if flow[i][j] > 1e-15
                            && col_dist[j] != i128::MAX
                            && col_dist[j] - whole[i][j] < row_dist[i]
                        {
                            row_dist[i] = col_dist[j] - whole[i][j];
                            row_from[i] = j;
                            changed = true;
                        }
                    }
                }
                if !changed {
                    break;
                }
            }
            let Some(end) = (0..m)
                .filter(|&j| demand[j] > 1e-12 && col_from[j] != usize::MAX)
                .min_by_key(|&j| col_dist[j])
            else {
                break;
            };
            // Walk back to the source, then push the smallest amount along.
            let mut path = Vec::new();
            let mut j = end;
            let start = loop {
                let i = col_from[j];
                path.push((i, j));
                if row_from[i] == usize::MAX {
                    break i;
                }
                if path.len() > n + m {
                    return Err("could not solve: costs too far apart".into());
                }
                j = row_from[i];
            };
            let mut amount = supply[start].min(demand[end]);
            for pair in path.windows(2) {
                amount = amount.min(flow[pair[0].0][pair[1].1]);
            }
            for &(i, j) in &path {
                flow[i][j] += amount;
            }
            for pair in path.windows(2) {
                flow[pair[0].0][pair[1].1] -= amount;
            }
            supply[start] -= amount;
            demand[end] -= amount;
        }
        Err("could not solve".into())
    }
}

pub(crate) fn check_problem(
    mu: &DiscreteMeasure,
    nu: &DiscreteMeasure,
    cost: &CostMatrix,
    limit: usize,
) -> Result<(), String> {
    if !mu.is_valid() || !nu.is_valid() {
        return Err("both measures must be probability measures".into());
    }
    if mu.n().saturating_mul(nu.n()) > limit {
        return Err(format!("too large: at most {limit} cost entries"));
    }
    let fits = cost.costs.rows() == mu.n()
        && cost.costs.cols() == nu.n()
        && cost.costs.is_rectangular()
        && cost.costs.data().iter().flatten().all(|c| c.is_finite());
    if !fits {
        return Err("costs must be finite and one per pair of points".into());
    }
    Ok(())
}
