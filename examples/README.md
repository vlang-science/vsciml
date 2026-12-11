# VSciML Examples

Run any example from `~/.vmodules/` after checking `pgrep -a -x v`:

- `examples/pinn_poisson_1d/main.v` — 1D Poisson PINN solved with `vtl.autograd` + Adam and
  checked against $\sin(\pi x)$.
- `examples/neural_ode_oscillator/main.v` — Continuous-depth `NeuralOde` over
  `vsl.ode.solve_rk45` trained via continuous adjoints.
- `examples/sindy_lorenz_uq/main.v` — Sparse Lotka-Volterra equation discovery via `vsl.la.lstsq`
  + Laplace posterior UQ calibration.
- `examples/fno_deeponet_smoke/main.v` — `Fno1d` (`vsl.fft`) antiderivative training and
  `DeepONet` forward pass.
