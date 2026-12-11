#!/usr/bin/env python3
"""Reproducible single-core benchmark comparing VSciML (-prod) vs Python/NumPy baselines."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np


def bench_python_numpy() -> dict[str, float]:
    # 1. Classical RK45-equivalent fixed/adaptive loop cost (NumPy vectorised RK4 steps)
    def osc(y: np.ndarray) -> np.ndarray:
        return np.array([y[1], -y[0]], dtype=np.float64)

    def run_rk4(n_steps: int = 250) -> np.ndarray:
        y = np.array([1.0, 0.0], dtype=np.float64)
        h = 5.0 / n_steps
        for _ in range(n_steps):
            k1 = osc(y)
            k2 = osc(y + 0.5 * h * k1)
            k3 = osc(y + 0.5 * h * k2)
            k4 = osc(y + h * k3)
            y = y + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        return y

    run_rk4()
    t0 = time.perf_counter()
    for _ in range(40):
        run_rk4()
    py_rk4_ms = (time.perf_counter() - t0) * 1000.0 / 40.0

    # 2. FNO-1D spectral block equivalent (NumPy FFT + matmul)
    rng = np.random.default_rng(17)
    x = np.sin(2.0 * np.pi * np.arange(64) / 64.0)[None, :]
    w_lift = rng.normal(size=(1, 16))
    w_re = rng.normal(size=(16, 16, 16))
    w_im = rng.normal(size=(16, 16, 16))
    w_skip = rng.normal(size=(16, 16))
    w_proj = rng.normal(size=(16, 1))

    def fno_numpy(field: np.ndarray) -> np.ndarray:
        h = (field.T @ w_lift).T
        for layer in range(2):
            x_hat = np.fft.fft(h, axis=1)
            out_hat = np.zeros_like(x_hat)
            r = w_re + 1j * w_im
            out_hat[:, :16] = np.einsum("cm,ocm->om", x_hat[:, :16], r)
            out_hat[:, -15:] = np.conj(out_hat[:, 1:16][:, ::-1])
            spec = np.fft.ifft(out_hat, axis=1).real
            skip = (h.T @ w_skip).T
            h = spec + skip
            if layer == 0:
                h = np.tanh(h)
        return (h.T @ w_proj).T

    fno_numpy(x)
    t1 = time.perf_counter()
    for _ in range(100):
        fno_numpy(x)
    py_fno_ms = (time.perf_counter() - t1) * 1000.0 / 100.0

    # 3. SINDy STLSQ (NumPy lstsq on 400 x 9 quadratic library)
    theta = rng.normal(size=(400, 9))
    dx = rng.normal(size=(400, 3))

    def sindy_numpy() -> None:
        for s in range(3):
            w, _, _, _ = np.linalg.lstsq(theta, dx[:, s], rcond=None)
            for _ in range(10):
                active = np.abs(w) >= 0.5
                if not np.any(active):
                    break
                sub_w, _, _, _ = np.linalg.lstsq(theta[:, active], dx[:, s], rcond=None)
                w[:] = 0.0
                w[active] = sub_w

    sindy_numpy()
    t2 = time.perf_counter()
    for _ in range(20):
        sindy_numpy()
    py_sindy_ms = (time.perf_counter() - t2) * 1000.0 / 20.0

    # 4. Laplace UQ (100 samples, degree 3)
    ux = np.linspace(-1.0, 1.0, 100)
    uy = 0.5 - 1.2 * ux + 0.8 * ux * ux

    def laplace_numpy() -> None:
        phi = np.vstack([ux ** d for d in range(4)]).T
        hess = (phi.T @ phi) / 0.01 + 0.01 * np.eye(4)
        rhs = np.column_stack([(phi.T @ uy) / 0.01, np.eye(4)])
        sol = np.linalg.lstsq(hess, rhs, rcond=None)[0]
        cov = sol[:, 1:]
        _ = np.sqrt(0.01 + np.einsum("ij,jk,ik->i", phi, cov, phi))

    laplace_numpy()
    t3 = time.perf_counter()
    for _ in range(20):
        laplace_numpy()
    py_uq_ms = (time.perf_counter() - t3) * 1000.0 / 20.0

    return {
        "py_rk4_ms": py_rk4_ms,
        "py_fno_ms": py_fno_ms,
        "py_sindy_ms": py_sindy_ms,
        "py_uq_ms": py_uq_ms,
    }


def main() -> int:
    bench_bin = Path("/tmp/vsciml_bench_prod")
    vmodules_root = Path(__file__).resolve().parents[2]
    cmd_build = [
        "flock",
        "/tmp/vlang_science_v.lock",
        "systemd-run",
        "--user",
        "--scope",
        "--quiet",
        "-p",
        "MemoryMax=2G",
        "-p",
        "MemorySwapMax=0",
        "-p",
        "CPUQuota=150%",
        "/usr/bin/env",
        "VJOBS=1",
        f"VMODULES={os.environ.get('VMODULES', str(vmodules_root))}",
        "v",
        "-no-parallel",
        "-prod",
        "-cc",
        "gcc",
        "-cflags",
        "-fno-lto",
        "-o",
        str(bench_bin),
        "vsciml/benchmarks/vsciml_bench.v",
    ]
    subprocess.run(cmd_build, cwd=vmodules_root, check=True)
    try:
        env = os.environ.copy()
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["OMP_NUM_THREADS"] = "1"
        out = subprocess.check_output(
            ["taskset", "-c", "0", str(bench_bin)],
            text=True,
            env=env,
        )
    finally:
        bench_bin.unlink(missing_ok=True)

    py_res = bench_python_numpy()
    print("=== VSciML (-prod, taskset -c 0) ===")
    print(out.strip())
    print("=== Python 3.14 + NumPy 2.5.5 Reference (single-thread) ===")
    for k, v in py_res.items():
        print(f"{k}={v:.4f} ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
