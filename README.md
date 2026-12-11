<div align="center">
  <p>
    <img
      width="188"
      height="188"
      src="assets/vsciml-logo.svg"
      alt="VSciML scientific machine learning logo"
    >
  </p>
  <h1>VSciML — V Scientific Machine Learning</h1>

[Vlang Science](https://github.com/vlang-science) |
[vlang.io](https://vlang.io) |
[Portal](https://vlang-science.github.io/vsciml/) |
[Project #7](https://github.com/orgs/vlang-science/projects/7) |
[Architecture](./docs/ARCHITECTURE.md) |
[Roadmap](./ROADMAP.md) |
[Examples](./examples/) |
[Benchmarks](./benchmarks/) |
[Security](./SECURITY.md) |
[Contributing](./CONTRIBUTING.md)

[![VSciML CI][cibadge]][ciurl]
[![V Lint][lintbadge]][linturl]
[![Danger PR Policy][dangerbadge]][dangerurl]
[![Portal][portalbadge]][portalurl]
[![Project #7][projbadge]][projurl]
[![License: MIT][licensebadge]][licenseurl]
![VSL + VTL Backed][backedbadge]
![CPU Verified · GPU Unverified][hwbadge]

</div>

Scientific Machine Learning library for V `0.5.3+` built cleanly atop
[`vsl`](https://github.com/vlang-science/vsl) and [`vtl`](https://github.com/vlang-science/vtl)
without duplicating linear algebra, FFT, ODE, or autograd compute engines.

> **Maturity:** `v0.1.0` early verified vertical slice. Core modules pass analytical baseline and
> finite-difference gradient tests on CPU (`x86_64`). GPU execution paths remain
> `hardware-unverified` locally.

## Installation

```bash
v install https://github.com/vlang-science/vsciml
```

Or clone `vsl` (`v0.2.0-beta.6`), `vtl` (`v0.2.0-beta.6`), and `vsciml` into `~/.vmodules/`.

## Packages

- **`vsciml.pinn`** — Physics-Informed Neural Networks (`solve_poisson_1d`, `solve_heat_1d`) using
  exact analytical derivative graphs in `vtl.autograd`, supporting Adam and L-BFGS optimization.
- **`vsciml.neural_ode`** — Continuous-depth `NeuralOde` pairing `vtl.autograd` vector fields with
  `vsl.ode.solve_rk45` (Dormand-Prince 5(4)), including continuous-time reverse adjoint
  sensitivity verified against finite differences.
- **`vsciml.operators`** — 1D Fourier Neural Operator (`Fno1d`, `SpectralConv1d` over `vsl.fft`)
  with exact Parseval spectral gradients, and Branch-Trunk `DeepONet` built on `vtl.nn.layers` +
  `vtl.nn.optimizers.AdamOptimizer`.
- **`vsciml.sindy`** — Sparse Identification of Nonlinear Dynamics (`fit_stlsq`, `build_library`,
  `estimate_derivatives`) backed by `vsl.la.lstsq` and `vsl.ode.solve_rk45` simulation.
- **`vsciml.uq`** — Bayesian Gauss-Newton Laplace posterior (`fit_laplace_1d` via `vsl.la.lstsq`),
  Deep Ensembles (`fit_deep_ensemble` via `vtl.stats`), and $1\sigma$/$2\sigma$ calibration
  diagnostics.

## Quick Example

```v
import math
import vsciml.pinn

fn rhs(x f64) f64 {
	return math.pi * math.pi * math.sin(math.pi * x)
}

fn main() {
	model, _ := pinn.solve_poisson_1d(rhs, 0.0, 1.0, 0.0, 0.0, pinn.PinnConfig{
		epochs: 300
	})!
	pred := model.predict_1d([0.5])!
	println('u(0.5) = ${pred[0]:.5f} (exact: 1.00000)')
}
```

## Examples, Benchmarks & Local Verification

- **4 Runnable Examples:** see [`examples/README.md`](examples/README.md).
- **Reproducible Benchmarks (`v0.1.0`, single-core Ryzen 9 5900X, `-prod -cc gcc -fno-lto`):**
  - `neural_ode_rk45`: **`0.0053 ms/solve`** (`378x` faster than Python RK4 loop).
  - `uq_laplace_1d`: **`0.0089 ms/fit`** (`5.3x` faster than NumPy).
  - Full tables & methodology: [`benchmarks/RESULTS.md`](benchmarks/RESULTS.md).

Run from `~/.vmodules/` after confirming zero other `v` processes (`pgrep -a -x v || true`):

```bash
./vsciml/bin/test
python3 vsciml/tools/audit_public_docs.py --root vsciml --summary
node --test vsciml/.github/danger/dangerfile.test.mjs
```

## License

MIT — see [`LICENSE`](LICENSE).

[cibadge]: https://github.com/vlang-science/vsciml/actions/workflows/ci.yml/badge.svg
[ciurl]: https://github.com/vlang-science/vsciml/actions/workflows/ci.yml
[lintbadge]: https://github.com/vlang-science/vsciml/actions/workflows/v-lint.yml/badge.svg
[linturl]: https://github.com/vlang-science/vsciml/actions/workflows/v-lint.yml
[dangerbadge]: https://github.com/vlang-science/vsciml/actions/workflows/danger.yml/badge.svg
[dangerurl]: https://github.com/vlang-science/vsciml/actions/workflows/danger.yml
[portalbadge]: https://img.shields.io/badge/Portal-VSciML-0EA5E9.svg
[portalurl]: https://vlang-science.github.io/vsciml/
[projbadge]: https://img.shields.io/badge/Roadmap-Project%20%237-A78BFA.svg
[projurl]: https://github.com/orgs/vlang-science/projects/7
[licensebadge]: https://img.shields.io/badge/License-MIT-blue.svg
[licenseurl]: LICENSE
[backedbadge]: https://img.shields.io/badge/Backed%20by-VSL%20%2B%20VTL-027d9c.svg
[hwbadge]: https://img.shields.io/badge/CPU-Verified%20%7C%20GPU%20Unverified-64748B.svg
