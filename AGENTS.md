# AGENTS.md — Maintainer & AI Agent Guide for `vlang-science/vsciml`

This file is the canonical operational contract for human maintainers and AI coding agents working
on `vlang-science/vsciml`. Read it together with [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)
and [`ROADMAP.md`](ROADMAP.md) before modifying code.

---

## 1. Purpose and Ecosystem Boundary

`vsciml` (`v.mod`: `name: 'vsciml'`, `version: '0.1.0'`,
`dependencies: ['vsl@v0.2.0-beta.6', 'vtl@v0.2.0-beta.6']`) is the **Scientific Machine Learning
library** in the Vlang Science stack.

- `vsciml` **MUST NOT** duplicate dense linear algebra, FFT, ODE integrators, or reverse-mode
  autograd engines already provided by `vsl` (`vsl.ode`, `vsl.la`, `vsl.fft`, `vsl.dist`,
  `vsl.stats`) and `vtl` (`vtl`, `vtl.autograd`, `vtl.nn`).
- `vsciml` **MUST NEVER** be imported by `vsl`, `vtl`, `vql`, `vpqc`, or `vdl`.
- Every public `fn`, `struct`, `interface`, `enum`, `type`, and `const` outside tests, examples,
  benchmarks, and C bindings MUST have an immediate `//` doc comment (`missing_public_docs=0`).

---

## 2. Repository and Module Map

| Path | Responsibility | Underlying Engine Reused |
|---|---|---|
| `pinn/` | Physics-Informed Neural Networks (`Pinn1D`, `Pinn2D`, Poisson & Heat PDEs, Adam + L-BFGS) | `vtl.autograd`, `vtl.nn.optimizers`, `vsl.dist` |
| `neural_ode/` | Continuous-depth `NeuralOde`, continuous adjoint sensitivity, trajectory fitting | `vsl.ode` (`solve_rk45`), `vtl.autograd`, `vsl.dist` |
| `operators/` | Fourier Neural Operator (`Fno1d`, `SpectralConv1d`) and `DeepONet` | `vsl.fft`, `vtl`, `vtl.autograd`, `vtl.nn` |
| `sindy/` | Sparse Identification of Nonlinear Dynamics (STLSQ, polynomial/trig library) | `vsl.la` (`lstsq`, `Matrix`), `vsl.ode` |
| `uq/` | Deep ensembles, Gauss-Newton Laplace posterior, $1\sigma$/$2\sigma$ calibration | `vsl.la`, `vsl.stats`, `vsl.dist`, `vtl` |
| `examples/` | Standalone runnable `main.v` scientific ML programs | Compiled & executed by `bin/test` |
| `benchmarks/` | Reproducible `-prod` single-core benchmarks vs `vsl.ode` & Python/NumPy | Warm-up outside timing loops |
| `assets/` | Transparent SVG & PNG brand logos (`vsciml-logo.{svg,png}`) | QA-verified on light & dark themes |
| `bin/`, `tools/`, `.github/` | Sequential runner (`bin/test`), `audit_public_docs.py`, Danger.js, CI/MegaLinter workflows | |
| `docs/` | Architecture specification, ADRs (`docs/adr/`), and verification contracts | |

Do **not** introduce new top-level directories or `*/v.mod` submodules without updating this map,
`docs/ARCHITECTURE.md`, and `knownTopLevelDirs` in `.github/danger/danger-core.mjs`.

---

## 3. Verification Commands (Workstation Safe)

Run all V commands sequentially, one package at a time, after confirming zero competing `v`
processes (`pgrep -a -x v || true`), from `~/.vmodules/` (not inside `./vsciml`), wrapped in
`flock` + `systemd-run`:

```bash
./vsciml/bin/test
python3 vsciml/tools/audit_public_docs.py --root vsciml --summary
node --test vsciml/.github/danger/dangerfile.test.mjs
```
