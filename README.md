# lau-optimal-transport-agents

> Sinkhorn algorithm, Wasserstein distances, and barycenters for agent distribution alignment

## What This Does

Optimal transport between distributions on the real line: Wasserstein distances, transport plans for any cost, entropy-regularised (Sinkhorn) plans, monotone maps and barycenters, plus a few operations on groups of agents placed on a line.

## The Key Idea

Imagine you have two piles of sand (probability distributions) and want to reshape one into the other with minimum effort. That's the optimal transport problem. The Wasserstein distance measures this minimum effort. Unlike KL divergence (which is infinite if distributions have different supports), Wasserstein distance always gives a meaningful answer. The Sinkhorn algorithm solves this efficiently by adding a small amount of entropy, making the problem smooth and differentiable.

## Install

```toml
[dependencies]
lau-optimal-transport-agents = { git = "https://github.com/SuperInstance/lau-optimal-transport-agents" }
```

## Quick Start

```rust
use lau_optimal_transport_agents::*;

let mu = DiscreteMeasure::new(vec![0.0, 1.0], vec![0.5, 0.5]);
let nu = DiscreteMeasure::new(vec![1.0, 2.0], vec![0.3, 0.7]);

// Exact distances on the line
println!("W1 = {:.4}", WassersteinDistance::w1(&mu, &nu));
println!("W2 = {:.4}", WassersteinDistance::w2(&mu, &nu));

// Optimal plan for any cost
let cost = CostMatrix::from_euclidean_squared(&mu.support, &nu.support);
let (total, plan) = WassersteinDistance::earth_movers(&mu, &nu, &cost).unwrap();
assert!(plan.marginals_valid(1e-9));
println!("cost = {total:.4}");

// Regularised plan: an error if it does not converge
let mut sinkhorn = SinkhornAlgorithm::new(0.1, 10_000, 1e-6);
let (soft, _) = sinkhorn.compute(&cost, &mu, &nu).unwrap();
println!("{}", soft.plan);

// Barycenter
let middle = WassersteinBarycenter::compute(&[mu, nu], &[0.5, 0.5], 10).unwrap();
println!("mean = {:.4}", middle.mean());
```

## API Reference

| Item | What it does |
|------|--------------|
| `DiscreteMeasure` | Points on the line with weights. `is_valid` says whether it is a probability measure. |
| `WassersteinDistance::{w1, w2, wp}` | Exact distances. NaN for an invalid measure. |
| `WassersteinDistance::earth_movers` | Optimal plan for any finite cost matrix, up to 40,000 entries. |
| `SinkhornAlgorithm::compute` | Entropy-regularised plan, or an error if it did not converge. |
| `BrenierMap::compute` | Monotone map, or an error if mass would have to be split. |
| `WassersteinBarycenter` | Barycenter sampled at equally weighted quantiles, and a check against the exact one. |
| `JKOFlow` | JKO steps restricted to shifting and rescaling a measure. |
| `AgentDistribution` | Agents on a line: shift, spread, concentrate, W2 distance and interpolation. |

## How It Works

1. **Distances**: on the line the sorted (monotone) coupling is optimal.
2. **Any cost**: successive shortest paths.
3. **Sinkhorn**: log-domain updates with the regularisation lowered step by step. Small values converge slowly.
4. **Barycenter**: the weighted average of the quantile functions.

## The Math

- **Monge-Kantorovich Problem**: min_T Σ c_ij T_ij subject to T1 = a, Tᵀ1 = b, T ≥ 0.
- **Wasserstein p-distance**: W_p(μ, ν) = (inf_π ∫ |x-y|ᵖ dπ)^{1/p}

## Testing

`cargo test`. The solver for general costs is compared with brute force over all assignments.

## License

MIT
