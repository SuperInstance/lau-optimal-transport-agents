# Changelog

## 0.2.0

- `earth_movers` returned the sorted (monotone) plan for any cost; it now solves the problem for the cost given.
- `JKOFlow::step` moved a measure with nothing to lower. It now searches shifts and rescalings from the current measure, and is documented as restricted to those.
- `BrenierMap::compute` returned a wrong map when mass had to be split; it is now an error.
- `compute` of Sinkhorn returns an error instead of an unconverged plan, and lowers the regularisation step by step.
- `earth_movers` compares paths exactly, so a very large cost or very small costs no longer blur the others; costs too far apart to tell are an error.
- Invalid measures give NaN or an error instead of a panic or a number.
- Signatures changed: `earth_movers`, Sinkhorn and Brenier `compute`, barycenter `compute`, JKO `step`/`run`, `transport_cost`, `to_transport_plan`, `is_monotone`, `multiply`, `barycenter_with`.
- `barycenter_with` pairs agents in order of position.
- README rewritten: it described an API that did not exist.
