# Changelog

All notable changes to `vlang-science/vsciml` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.2] - 2026-12-31

### Performance
- `neural_ode/neural_ode.v`: Replaced the per-stage dynamic `vtl.autograd`
  graph inside `neural_ode_adjoint_rhs` with the analytical VJP for the
  2-layer `tanh` MLP (`@[direct_array_access]`), removing the unused
  `vtl.autograd` import (#15).
- `neural_ode/neural_ode.v`: Eliminated the duplicate forward RK45 integration
  in `NeuralOde.fit` via `adjoint_gradients_from_forward`, packing parameters
  once per epoch (#15).
- `neural_ode/neural_ode.v`: Added zero-alloc `neural_ode_rhs_into` reused
  across all 4 RK4 stages in `NeuralOde.forward_rk4` (#15).
- Benchmark (`VJOBS=1`, `neural_ode/neural_ode_test.v`, `-prod`):
  `test_neural_ode_learns_exponential_decay_dynamics` improved from 206.973 ms
  to 4.427 ms (46.8x faster); full test file from 209.013 ms to 6.691 ms
  (31.2x faster) (#15).

### Tests
- `neural_ode/neural_ode_test.v`: Verified all 33 harmonic oscillator
  parameters against finite differences and added
  `test_forward_rk4_matches_rk45` (#15).

## [0.1.1] - 2026-12-28

### Added
- Organization standards parity: transparent vector SVG/PNG logo (`assets/vsciml-logo.svg`),
  badges, `MAINTAINERS.md`, `CITATION.cff`, `CODE_OF_CONDUCT.md`, `Makefile`, `docs/adr/`,
  linter configs, Dependabot, MegaLinter, and path-filtered `CI Gate` / `V Lint Gate` workflows.

### Changed
- Upgraded toolchain to V `0.5.3` master (`d339825c96`), adopting `vlib/simd` and
  `sync.parallel_for` across compute-intensive kernels.
- Migrated repository tooling scripts to V (`.vsh`).
- Bumped `vsl` and `vtl` dependency pins to `v0.2.0-beta.7`.

## [0.1.0] - 2026-12-11

### Added
- `vsciml.pinn`: 1D Poisson and Heat PINNs using `vtl.autograd` exact derivatives with Adam and
  L-BFGS.
- `vsciml.neural_ode`: Continuous-depth `NeuralOde` over `vsl.ode.solve_rk45` with continuous
  adjoint sensitivity.
- `vsciml.operators`: `Fno1d` (`SpectralConv1d` over `vsl.fft`) and `DeepONet` (`vtl.nn` +
  `AdamOptimizer`).
- `vsciml.sindy`: STLSQ sparse dynamics identification via `vsl.la.lstsq` and `vsl.ode.solve_rk45`.
- `vsciml.uq`: Deep ensembles (`vsl.stats`) and Gauss-Newton Laplace posterior (`vsl.la`) with
  calibration diagnostics.
