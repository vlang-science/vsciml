# VSciML Architecture

`vsciml` sits directly above `vsl` and `vtl` in the Vlang Science dependency DAG:

```text
vsl (v0.2.0-beta.6) ──▶ vtl (v0.2.0-beta.6) ──▶ vsciml (v0.1.0)
```

## Core Design Principles

1. **Zero Duplicate Compute Engines:**
   - **ODE Integration (`neural_ode`, `sindy`):** Delegates adaptive Dormand-Prince RK45
     integration (both forward $t_0 \to t_1$ and backward adjoint $t_1 \to t_0$) to
     `vsl.ode.solve_rk45`.
   - **Spectral Convolutions (`operators`):** Uses `vsl.fft` (`create_complex_plan_f64`,
     `forward_complex_f64`, `backward_complex_f64`, `destroy_plan`) for Fourier modes.
   - **Linear Algebra & Least Squares (`sindy`, `uq`):** Uses `vsl.la.Matrix[f64]` and
     `vsl.la.lstsq` (Jacobi SVD / LAPACK) for STLSQ regression and Laplace posterior covariance.
   - **Automatic Differentiation & Layers (`pinn`, `neural_ode`, `operators`, `uq`):** Uses
     `vtl.Tensor[f64]`, `vtl.autograd.Context[f64]`, `vtl.autograd.Variable[f64]`, `vtl.nn.layers`,
     and `vtl.nn.optimizers.AdamOptimizer[f64]`.
   - **Deterministic Seeding & Statistics (`pinn`, `neural_ode`, `operators`, `uq`):** Uses
     `vsl.dist.RNG` and `vsl.stats`.

2. **Analytical & Differential Verification:**
   - Every PDE, ODE, operator, sparse regression, and Bayesian UQ module is validated against
     closed-form analytical solutions or central finite-difference baselines.

3. **Bounded Memory & Input Validation:**
   - All configs validate dimensions, grid sizes, collocation counts, tolerances, and finiteness
     before allocating tensors or launching solver loops.
