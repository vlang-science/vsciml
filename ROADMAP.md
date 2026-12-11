# VSciML Roadmap

## v0.1.0 (Initial Verified Vertical Slice)

- [x] `pinn/`: 1D Poisson (`-u'' = pi^2 sin(pi x)`) and 1D Heat (`u_t - alpha u_xx = 0`) PINNs
  with exact analytical derivative graphs in `vtl.autograd`, Adam and L-BFGS optimizers, and
  analytical $L_2$ accuracy checks.
- [x] `neural_ode/`: Continuous-depth `NeuralOde` over `vsl.ode.solve_rk45` with continuous-time
  adjoint sensitivity via `vtl.autograd` VJP, finite-difference gradient verification, and
  trajectory fitting.
- [x] `operators/`: Fourier Neural Operator (`Fno1d`, `SpectralConv1d` via `vsl.fft`) and
  `DeepONet` (Branch + Trunk `vtl.nn` networks) with forward and training verification.
- [x] `sindy/`: STLSQ sparse equation discovery via `vsl.la.lstsq` recovering Lotka-Volterra and
  Lorenz dynamics from clean and noisy trajectories.
- [x] `uq/`: Deep ensembles (`vsl.stats`) and Gauss-Newton Laplace posterior (`vsl.la`) with
  $1\sigma$/$2\sigma$ calibration and OOD uncertainty checks.

## Planned (v0.2.0+)

- [ ] Higher-dimensional PINN PDE domains (2D Poisson, 1D viscous Burgers, Navier-Stokes cavity).
- [ ] Stiff Neural ODE training over `vsl.ode.solve_implicit_euler` and checkpointed adjoints.
- [ ] FNO-2D over 2D `vsl.fft` spectral grids and multi-grid DeepONet training suites.
- [ ] Weak-form SINDy (`WSINDy`) and SINDy with control (`SINDYc`) for `vsim` integration.
