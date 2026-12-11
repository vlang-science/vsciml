# ADR-007: VSciML Scientific Machine Learning Architecture

**Status:** Accepted  
**Organization Reference:** `vlang-science` `ADR-007`

## Decision

1. **`pinn/`:** Physics-Informed Neural Networks build exact differential residuals via
   `vtl.autograd` and optimize via `vtl.nn.optimizers` and L-BFGS, validated against analytical PDE
   solutions.
2. **`neural_ode/`:** Continuous-depth Neural ODEs delegate adaptive RK45 forward/adjoint ODE solves
   to `vsl.ode.solve_rk45` and verify gradients against central finite differences.
3. **`operators/`:** `Fno1d` delegates spectral transforms to `vsl.fft` and `DeepONet` composes
   `vtl.nn.layers` + `vtl.nn.optimizers`.
4. **`sindy/` & `uq/`:** Sparse regression and Gauss-Newton Laplace covariances delegate to
   `vsl.la.lstsq`, `vsl.stats`, and `vsl.dist.RNG`.
5. **Honest Hardware Disclosure:** CPU (`x86_64`) verification is covered in CI; GPU paths remain
   `hardware-unverified` until verified on dedicated GPU hardware.
