# VSciML Reproducible Benchmarks

This directory provides reproducible single-core (`taskset -c 0`) `-prod` benchmarks comparing
`vsciml` against classical `vsl.ode.solve_rk45` and single-threaded Python/NumPy baselines.

## Methodology

- **V compiler flags:** `v -no-parallel -prod -cc gcc -cflags -fno-lto`
- **CPU & Thread Pinning:** `taskset -c 0`, `VJOBS=1`, `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`
- **Memory Cap:** `MemoryMax=2G`, `MemorySwapMax=0`
- **Warm-up:** One full workload execution runs outside every timing loop.

## Running

```bash
python3 vsciml/benchmarks/run_benchmarks.py
```
