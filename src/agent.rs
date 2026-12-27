use serde::{Deserialize, Serialize};

use crate::{DiscreteMeasure, WassersteinDistance};

/// An agent point in the distribution.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct AgentPoint {
    pub id: String,
    pub position: f64,
    pub capability: f64,
}

/// Agents as a probability distribution.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentDistribution {
    pub agents: Vec<AgentPoint>,
    pub measure: DiscreteMeasure,
}

impl AgentDistribution {
    pub fn new(agents: Vec<AgentPoint>) -> Self {
        let n = agents.len();
        let support: Vec<f64> = agents.iter().map(|a| a.position).collect();
        let weights = vec![1.0 / n as f64; n];
        let measure = DiscreteMeasure::new(support, weights);
        Self { agents, measure }
    }

    /// Shift the distribution by amount in the given direction.
    pub fn shift(&mut self, direction: f64, amount: f64) {
        if !(direction * amount).is_finite() {
            return;
        }
        for agent in &mut self.agents {
            agent.position += direction * amount;
        }
        for s in &mut self.measure.support {
            *s += direction * amount;
        }
    }

    /// Increase variance by scaling positions outward from the mean.
    pub fn spread(&mut self, amount: f64) {
        if !amount.is_finite() {
            return;
        }
        let mean = self.measure.mean();
        for agent in &mut self.agents {
            agent.position = mean + (agent.position - mean) * (1.0 + amount);
        }
        for s in &mut self.measure.support {
            *s = mean + (*s - mean) * (1.0 + amount);
        }
    }

    /// Decrease variance by scaling positions inward toward the mean.
    pub fn concentrate(&mut self, amount: f64) {
        if !amount.is_finite() {
            return;
        }
        let mean = self.measure.mean();
        let factor = (1.0 - amount).max(0.0);
        for agent in &mut self.agents {
            agent.position = mean + (agent.position - mean) * factor;
        }
        for s in &mut self.measure.support {
            *s = mean + (*s - mean) * factor;
        }
    }

    /// W₂ distance to another agent distribution.
    pub fn w_distance(&self, other: &AgentDistribution) -> f64 {
        WassersteinDistance::w2(&self.measure, &other.measure)
    }

    /// The W2 interpolation towards `other`: agents are paired in order of
    /// position. `None` unless both have the same non-zero number of agents
    /// and `alpha` is in [0, 1].
    pub fn barycenter_with(
        &self,
        other: &AgentDistribution,
        alpha: f64,
    ) -> Option<AgentDistribution> {
        let n = self.agents.len();
        if n == 0 || other.agents.len() != n || !(0.0..=1.0).contains(&alpha) {
            return None;
        }
        let sorted = |agents: &[AgentPoint]| {
            let mut v = agents.to_vec();
            v.sort_by(|a, b| a.position.total_cmp(&b.position));
            v
        };
        let agents = sorted(&self.agents)
            .iter()
            .zip(sorted(&other.agents))
            .enumerate()
            .map(|(i, (a, b))| AgentPoint {
                id: format!("interp_{i}"),
                position: (1.0 - alpha) * a.position + alpha * b.position,
                capability: (1.0 - alpha) * a.capability + alpha * b.capability,
            })
            .collect();
        Some(AgentDistribution::new(agents))
    }
}
