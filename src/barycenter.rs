//! W2 barycenters on the line: the weighted average of quantile functions.

use crate::{DiscreteMeasure, WassersteinDistance};

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct WassersteinBarycenter;

/// Most support points of a computed barycenter.
pub const MAX_SUPPORT: usize = 100_000;

impl WassersteinBarycenter {
    /// The barycenter sampled at `n_support` equally weighted quantiles. An
    /// approximation that improves with `n_support`.
    pub fn compute(
        measures: &[DiscreteMeasure],
        weights: &[f64],
        n_support: usize,
    ) -> Result<DiscreteMeasure, String> {
        let shares = shares(measures, weights)?;
        if n_support == 0 || n_support > MAX_SUPPORT {
            return Err(format!("n_support must be 1 to {MAX_SUPPORT}"));
        }
        if measures.iter().map(|m| m.n()).sum::<usize>() > 10_000 {
            return Err("at most 10000 points in all".into());
        }
        let support = (0..n_support)
            .map(|k| average(measures, &shares, (k as f64 + 0.5) / n_support as f64))
            .collect();
        Ok(DiscreteMeasure::new(
            support,
            vec![1.0 / n_support as f64; n_support],
        ))
    }

    /// Is the candidate's weighted sum of squared W2 distances within
    /// `tolerance` of the smallest possible?
    pub fn is_barycenter(
        candidate: &DiscreteMeasure,
        measures: &[DiscreteMeasure],
        weights: &[f64],
        tolerance: f64,
    ) -> bool {
        let Ok(shares) = shares(measures, weights) else {
            return false;
        };
        if measures.iter().map(|m| m.n()).sum::<usize>() > 10_000 {
            return false;
        }
        // The exact barycenter jumps only where some cumulative weight does.
        let mut breaks = vec![0.0, 1.0];
        for m in measures {
            let mut total = 0.0;
            for i in m.order() {
                total += m.weights[i];
                if total < 1.0 {
                    breaks.push(total);
                }
            }
        }
        breaks.sort_by(f64::total_cmp);
        let (support, mass): (Vec<f64>, Vec<f64>) = breaks
            .windows(2)
            .filter(|w| w[1] - w[0] > 1e-12)
            .map(|w| (average(measures, &shares, (w[0] + w[1]) / 2.0), w[1] - w[0]))
            .unzip();
        let mut best = DiscreteMeasure::new(support, mass);
        best.normalize();
        let objective = |c: &DiscreteMeasure| -> f64 {
            measures
                .iter()
                .zip(&shares)
                .map(|(m, w)| w * WassersteinDistance::w2(c, m).powi(2))
                .sum()
        };
        objective(candidate) - objective(&best) <= tolerance
    }
}

/// The weights scaled to sum to 1.
fn shares(measures: &[DiscreteMeasure], weights: &[f64]) -> Result<Vec<f64>, String> {
    let total: f64 = weights.iter().sum();
    let fine = !measures.is_empty()
        && measures.len() == weights.len()
        && measures.iter().all(DiscreteMeasure::is_valid)
        && weights.iter().all(|w| *w >= 0.0)
        && total > 0.0
        && total.is_finite();
    if !fine {
        return Err("need probability measures and one non-negative weight for each".into());
    }
    Ok(weights.iter().map(|w| w / total).collect())
}

fn average(measures: &[DiscreteMeasure], shares: &[f64], t: f64) -> f64 {
    measures
        .iter()
        .zip(shares)
        .map(|(m, w)| w * m.quantile(t))
        .sum()
}
