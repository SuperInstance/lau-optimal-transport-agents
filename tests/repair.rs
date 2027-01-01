use lau_optimal_transport_agents::*;

/// Smallest average cost over all one-to-one assignments.
fn brute(cost: &[Vec<f64>], used: &mut Vec<usize>) -> f64 {
    let i = used.len();
    if i == cost.len() {
        return 0.0;
    }
    let mut best = f64::INFINITY;
    for j in 0..cost.len() {
        if !used.contains(&j) {
            used.push(j);
            best = best.min(cost[i][j] / cost.len() as f64 + brute(cost, used));
            used.pop();
        }
    }
    best
}

#[test]
fn earth_movers_matches_brute_force_for_any_cost() {
    let mut seed = 5u64;
    let mut next = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        ((seed >> 33) % 21) as f64 - 5.0
    };
    for case in 0..500 {
        let n = 1 + case % 5;
        let table: Vec<Vec<f64>> = (0..n).map(|_| (0..n).map(|_| next()).collect()).collect();
        let points: Vec<f64> = (0..n).map(|i| i as f64).collect();
        let mu = DiscreteMeasure::uniform(points.clone());
        let cost = CostMatrix::from_custom(&points, &points, &|x, y| table[x as usize][y as usize]);
        let (got, plan) = WassersteinDistance::earth_movers(&mu, &mu, &cost).unwrap();
        assert!(plan.marginals_valid(1e-9), "case {case}");
        let want = brute(&table, &mut Vec::new());
        assert!((got - want).abs() < 1e-9, "case {case}: {got} {want}");
    }
}

#[test]
fn a_flow_with_nothing_to_lower_stays_put() {
    let start = DiscreteMeasure::uniform(vec![-1.0, 1.0]);
    let next = JKOFlow::step(&start, &|_| 0.0, 0.1).unwrap();
    assert_eq!(next, start);
}

#[test]
fn a_linear_functional_shifts_by_tau() {
    let start = DiscreteMeasure::uniform(vec![-1.0, 1.0]);
    let next = JKOFlow::step(&start, &|m| m.mean(), 0.25).unwrap();
    assert!((next.mean() + 0.25).abs() < 1e-6, "{}", next.mean());
}

#[test]
fn split_mass_has_no_monge_map() {
    let mu = DiscreteMeasure::dirac(0.0);
    let nu = DiscreteMeasure::uniform(vec![1.0, 2.0]);
    assert!(BrenierMap::compute(&mu, &nu).is_err());
}

#[test]
fn bad_input_is_not_a_number_or_an_error() {
    let empty = DiscreteMeasure::new(vec![], vec![]);
    let nan = DiscreteMeasure::uniform(vec![f64::NAN]);
    let one = DiscreteMeasure::dirac(0.0);
    for bad in [&empty, &nan] {
        assert!(WassersteinDistance::w1(bad, &one).is_nan());
        assert!(BrenierMap::compute(bad, &one).is_err());
        assert!(WassersteinBarycenter::compute(std::slice::from_ref(bad), &[1.0], 4).is_err());
    }
    let cost = CostMatrix::from_euclidean(&[0.0], &[0.0]);
    assert!(SinkhornAlgorithm::new(0.1, 0, 1e-6)
        .compute(&cost, &one, &one)
        .is_err());
}

/// The merged coupling against an independent integral of the quantiles.
#[test]
fn wp_matches_a_fine_quantile_sum() {
    let mu = DiscreteMeasure::new(vec![3.0, -1.0, 0.0], vec![0.2, 0.3, 0.5]);
    let nu = DiscreteMeasure::new(vec![1.0, 5.0], vec![0.75, 0.25]);
    let steps = 2000;
    let sum: f64 = (0..steps)
        .map(|k| {
            let t = (k as f64 + 0.5) / steps as f64;
            (mu.quantile(t) - nu.quantile(t)).abs().powi(3)
        })
        .sum::<f64>()
        / steps as f64;
    let got = WassersteinDistance::wp(&mu, &nu, 3.0);
    assert!((got - sum.cbrt()).abs() < 1e-9, "{got}");
}

/// A large "forbidden" cost, or very small costs, must not blur the others.
#[test]
fn earth_movers_is_exact_when_costs_differ_widely() {
    let mut seed = 9u64;
    let mut next = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        (seed >> 33) % 1000
    };
    for case in 0..600 {
        let n = 2 + case % 4;
        let (unit, forbidden) = [(1e-3, 1e13), (1e-16, 1e-13), (1e-3, 1e18)][case % 3];
        let table: Vec<Vec<f64>> = (0..n)
            .map(|_| {
                (0..n)
                    .map(|_| match next() {
                        x if x < 200 => forbidden,
                        x => x as f64 * unit,
                    })
                    .collect()
            })
            .collect();
        let points: Vec<f64> = (0..n).map(|i| i as f64).collect();
        let mu = DiscreteMeasure::uniform(points.clone());
        let cost = CostMatrix::from_custom(&points, &points, &|x, y| table[x as usize][y as usize]);
        let (got, _) = WassersteinDistance::earth_movers(&mu, &mu, &cost).unwrap();
        let want = brute(&table, &mut Vec::new());
        assert!(
            (got - want).abs() <= 1e-9 * want.abs(),
            "case {case}: {got} {want}"
        );
    }
}

#[test]
fn earth_movers_refuses_costs_it_cannot_tell_apart() {
    let mu = DiscreteMeasure::uniform(vec![0.0, 1.0]);
    let table = [[2.0, 1.0], [1.0, 1e300]];
    let cost = CostMatrix::from_custom(&[0.0, 1.0], &[0.0, 1.0], &|x, y| {
        table[x as usize][y as usize]
    });
    assert!(WassersteinDistance::earth_movers(&mu, &mu, &cost).is_err());
}

#[test]
fn an_empty_matrix_of_any_width_does_not_panic() {
    assert_eq!(DenseMatrix::zeros(0, usize::MAX).rows(), 0);
}
