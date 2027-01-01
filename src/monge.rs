//! Monge maps: transport that sends each source point to one target point.

use crate::wasserstein::coupling;
use crate::{CostMatrix, DenseMatrix, DiscreteMeasure, TransportPlan};
use serde::{Deserialize, Serialize};

/// A deterministic map: source point `i` goes to target point `mapping[i]`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct MongeMap {
    pub mapping: Vec<usize>,
}

impl MongeMap {
    pub fn new(mapping: Vec<usize>) -> Self {
        Self { mapping }
    }

    /// Does the map push `mu` onto `nu`, within `tolerance` at every point?
    pub fn is_monge_map(&self, mu: &DiscreteMeasure, nu: &DiscreteMeasure, tolerance: f64) -> bool {
        if !mu.is_valid() || !nu.is_valid() || self.mapping.len() != mu.n() {
            return false;
        }
        let mut pushforward = vec![0.0; nu.n()];
        for (&j, w) in self.mapping.iter().zip(&mu.weights) {
            match pushforward.get_mut(j) {
                Some(total) => *total += w,
                None => return false,
            }
        }
        pushforward
            .iter()
            .zip(&nu.weights)
            .all(|(a, b)| (a - b).abs() <= tolerance)
    }

    /// Sum of `mu`'s weights times the cost of each move. NaN if the sizes do
    /// not fit.
    pub fn transport_cost(&self, mu: &DiscreteMeasure, cost: &CostMatrix) -> f64 {
        if !mu.is_valid() || self.mapping.len() != mu.n() || cost.costs.rows() != mu.n() {
            return f64::NAN;
        }
        self.mapping
            .iter()
            .zip(&mu.weights)
            .enumerate()
            .map(|(i, (&j, w))| w * cost.costs.get(i, j))
            .sum()
    }

    /// The map as a transport plan from `mu` to `nu`. `None` if it does not
    /// push `mu` onto `nu`.
    pub fn to_transport_plan(
        &self,
        mu: &DiscreteMeasure,
        nu: &DiscreteMeasure,
    ) -> Option<TransportPlan> {
        if !self.is_monge_map(mu, nu, 1e-9) {
            return None;
        }
        let mut plan = DenseMatrix::zeros(mu.n(), nu.n());
        for (i, (&j, &w)) in self.mapping.iter().zip(&mu.weights).enumerate() {
            if !plan.set(i, j, w) {
                return None;
            }
        }
        Some(TransportPlan::new(mu.clone(), nu.clone(), plan))
    }
}

/// The monotone (Brenier) map on the line.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BrenierMap;

impl BrenierMap {
    /// The non-decreasing map that pushes `mu` onto `nu`. An error if a point's
    /// mass would have to be split: then no monotone map exists.
    pub fn compute(mu: &DiscreteMeasure, nu: &DiscreteMeasure) -> Result<MongeMap, String> {
        if !mu.is_valid() || !nu.is_valid() {
            return Err("both measures must be probability measures".into());
        }
        let mut best = vec![(0.0_f64, 0_usize); mu.n()];
        for (i, j, mass) in coupling(mu, nu) {
            if mass > best[i].0 {
                best[i] = (mass, j);
            }
        }
        // A point without mass goes where its left neighbour goes.
        let mut last = nu.order()[0];
        for i in mu.order() {
            if mu.weights[i] > 0.0 {
                last = best[i].1;
            } else {
                best[i].1 = last;
            }
        }
        let map = MongeMap::new(best.into_iter().map(|(_, j)| j).collect());
        if map.is_monge_map(mu, nu, 1e-9) {
            Ok(map)
        } else {
            Err("no monotone map: a point's mass would be split".into())
        }
    }

    /// Does the map keep the order of the points that carry mass? `false` if
    /// the map does not fit the two measures.
    pub fn is_monotone(mu: &DiscreteMeasure, nu: &DiscreteMeasure, monge: &MongeMap) -> bool {
        if !mu.is_valid() || !nu.is_valid() || monge.mapping.len() != mu.n() {
            return false;
        }
        let images: Option<Vec<f64>> = mu
            .order()
            .into_iter()
            .filter(|&i| mu.weights[i] > 0.0)
            .map(|i| nu.support.get(monge.mapping[i]).copied())
            .collect();
        images.is_some_and(|y| y.windows(2).all(|w| w[0] <= w[1]))
    }
}
