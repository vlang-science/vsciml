# Changelog

All notable changes to `vlang-science/vsciml` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Organization standards parity: transparent vector SVG/PNG logo (`assets/vsciml-logo.svg`),
  badges, `MAINTAINERS.md`, `CITATION.cff`, `CODE_OF_CONDUCT.md`, `Makefile`, `docs/adr/`,
  linter configs, Dependabot, MegaLinter, and path-filtered `CI Gate` / `V Lint Gate` workflows.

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
