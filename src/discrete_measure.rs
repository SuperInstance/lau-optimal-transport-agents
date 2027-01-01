use serde::{Deserialize, Serialize};

/// A probability measure on a discrete space.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DiscreteMeasure {
    pub support: Vec<f64>,
    pub weights: Vec<f64>,
}

impl DiscreteMeasure {
    pub fn new(support: Vec<f64>, weights: Vec<f64>) -> Self {
        Self { support, weights }
    }

    pub fn uniform(support: Vec<f64>) -> Self {
        let n = support.len();
        let w = 1.0 / n as f64;
        Self {
            support,
            weights: vec![w; n],
        }
    }

    pub fn dirac(x: f64) -> Self {
        Self {
            support: vec![x],
            weights: vec![1.0],
        }
    }

    /// Is this a probability measure: as many weights as points, at least
    /// one, all finite, weights not negative and summing to 1 (within 1e-9)?
    pub fn is_valid(&self) -> bool {
        !self.support.is_empty()
            && self.support.len() == self.weights.len()
            && self.support.iter().all(|x| x.is_finite())
            && self.is_probability()
    }

    pub fn n(&self) -> usize {
        self.support.len()
    }

    pub fn total_mass(&self) -> f64 {
        self.weights.iter().sum()
    }

    pub fn mean(&self) -> f64 {
        let m = self.total_mass();
        self.support
            .iter()
            .zip(self.weights.iter())
            .map(|(x, w)| x * w)
            .sum::<f64>()
            / m
    }

    pub fn variance(&self) -> f64 {
        let m = self.total_mass();
        let mu = self.mean();
        self.support
            .iter()
            .zip(self.weights.iter())
            .map(|(x, w)| w * (x - mu).powi(2))
            .sum::<f64>()
            / m
    }

    pub fn is_probability(&self) -> bool {
        self.weights.iter().all(|w| *w >= 0.0) && (self.total_mass() - 1.0).abs() < 1e-9
    }

    pub fn normalize(&mut self) {
        let m = self.total_mass();
        if m > 0.0 {
            for w in &mut self.weights {
                *w /= m;
            }
        }
    }

    /// Empirical CDF value at x.
    pub fn cdf(&self, x: f64) -> f64 {
        self.support
            .iter()
            .zip(self.weights.iter())
            .filter(|(s, _)| **s <= x)
            .map(|(_, w)| w)
            .sum()
    }

    /// The smallest point with cumulative weight at least `t`. NaN if the
    /// measure is not valid or `t` is NaN.
    pub fn quantile(&self, t: f64) -> f64 {
        if !self.is_valid() || t.is_nan() {
            return f64::NAN;
        }
        let mut cumulative = 0.0;
        let order = self.order();
        for &idx in &order {
            cumulative += self.weights[idx];
            if self.weights[idx] > 0.0 && cumulative >= t - 1e-12 {
                return self.support[idx];
            }
        }
        let last = order.iter().rev().find(|&&i| self.weights[i] > 0.0);
        last.map_or(f64::NAN, |&i| self.support[i])
    }

    /// Indices of the points from smallest to largest.
    pub(crate) fn order(&self) -> Vec<usize> {
        let mut order: Vec<usize> = (0..self.support.len()).collect();
        order.sort_by(|&a, &b| self.support[a].total_cmp(&self.support[b]));
        order
    }
}
