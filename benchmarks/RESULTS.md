# VSciML Reproducible Benchmark Results (`v0.1.0`)

Measured on `AMD Ryzen 9 5900X` (`x86_64`, `taskset -c 0`, `VJOBS=1`, `OPENBLAS_NUM_THREADS=1`,
`OMP_NUM_THREADS=1`), V `0.5.3` (`-no-parallel -prod -cc gcc -cflags -fno-lto`) vs
`Python 3.14.10` / `NumPy 2.5.5` (single-threaded, Pure-V `vsl.la` Jacobi SVD & `vsl.fft`).

| Workload | VSciML (`-prod`) | Baseline Reference | Notes |
|---|---|---|---|
| `pinn_poisson_1d` (`200` epochs) | `94.461 ms` | `rel_l2 = 0.004170` | `vtl.autograd` exact derivatives |
| `neural_ode_rk45` (oscillator) | `0.0053 ms/solve` | `0.0055 ms` (`vsl.ode`) / `2.0051 ms` (`py_rk4`) | `378x` faster than Python loop |
| `fno1d_forward` (`grid=64, w=16`) | `0.2604 ms/eval` | `0.1226 ms` (`numpy.fft`) | `vsl.fft` PocketFFT + `vtl` |
| `sindy_lorenz_stlsq` (`400` pts) | `0.9839 ms/fit` | `0.1716 ms` (`numpy.linalg.lstsq`) | `7` exact sparse terms recovered |
| `uq_laplace_1d` (`100` pts, `d=3`) | `0.0089 ms/fit` | `0.0473 ms` (`numpy`) | `5.3x` faster than NumPy |
