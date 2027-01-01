//! JKO steps restricted to shifting and rescaling a measure.

use crate::{DiscreteMeasure, WassersteinDistance};

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct JKOFlow;

impl JKOFlow {
    /// Lower `tau * F(nu) + W2(current, nu)^2 / 2` over measures `nu` that are
    /// `current` shifted and rescaled about its mean. A local search from
    /// `current`; it is not the full JKO minimiser over all measures.
    pub fn step(
        current: &DiscreteMeasure,
        functional: &dyn Fn(&DiscreteMeasure) -> f64,
        tau: f64,
    ) -> Result<DiscreteMeasure, String> {
        if !current.is_valid() || !(tau > 0.0 && tau.is_finite()) {
            return Err("need a probability measure and a positive finite tau".into());
        }
        let mean = current.mean();
        let trial = |shift: f64, scale: f64| {
            let support = current
                .support
                .iter()
                .map(|x| mean + shift + (x - mean) * scale)
                .collect();
            DiscreteMeasure::new(support, current.weights.clone())
        };
        let objective = |nu: &DiscreteMeasure| {
            tau * functional(nu) + WassersteinDistance::w2(current, nu).powi(2) / 2.0
        };
        let mut best = current.clone();
        let mut best_value = objective(current);
        if !best_value.is_finite() {
            return Err("the functional is not finite at the current measure".into());
        }
        let mut at = (0.0, 1.0);
        let mut size = (current.variance().sqrt().max(1.0), 0.5);
        for _ in 0..1000 {
            let mut moved = false;
            for (ds, dk) in [(size.0, 0.0), (-size.0, 0.0), (0.0, size.1), (0.0, -size.1)] {
                let next = (at.0 + ds, at.1 + dk);
                if next.1 < 0.0 {
                    continue;
                }
                let nu = trial(next.0, next.1);
                let value = objective(&nu);
                if nu.is_valid() && value.is_finite() && value < best_value {
                    (best, best_value, at, moved) = (nu, value, next, true);
                }
            }
            if !moved {
                size = (size.0 / 2.0, size.1 / 2.0);
                if size.0 < 1e-9 && size.1 < 1e-9 {
                    break;
                }
            }
        }
        Ok(best)
    }

    /// The initial measure and `steps` (at most 10000) further ones.
    pub fn run(
        initial: &DiscreteMeasure,
        functional: &dyn Fn(&DiscreteMeasure) -> f64,
        tau: f64,
        steps: usize,
    ) -> Result<Vec<DiscreteMeasure>, String> {
        if steps > 10_000 {
            return Err("at most 10000 steps".into());
        }
        let mut trajectory = vec![initial.clone()];
        for i in 0..steps {
            trajectory.push(Self::step(&trajectory[i], functional, tau)?);
        }
        Ok(trajectory)
    }
}
