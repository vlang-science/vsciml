module main

import math
import os
import time
import vsl.ode
import vtl
import vsciml.neural_ode
import vsciml.operators
import vsciml.pinn
import vsciml.sindy
import vsciml.uq

fn poisson_rhs(x f64) f64 {
	return math.pi * math.pi * math.sin(math.pi * x)
}

fn classical_oscillator(_ f64, state []f64, _ []f64) []f64 {
	return [state[1], -state[0]]
}

fn lorenz_rhs(_ f64, state []f64, _ []f64) []f64 {
	return [
		10.0 * (state[1] - state[0]),
		state[0] * (28.0 - state[2]) - state[1],
		state[0] * state[1] - (8.0 / 3.0) * state[2],
	]
}

fn main() {
	smoke := '--smoke' in os.args
	pinn_epochs := if smoke { 50 } else { 200 }
	ode_iters := if smoke { 5 } else { 40 }
	fno_iters := if smoke { 10 } else { 100 }
	sindy_iters := if smoke { 3 } else { 20 }

	// 1. PINN 1D Poisson benchmark (warm-up + timed run)
	_, _ = pinn.solve_poisson_1d(poisson_rhs, 0.0, 1.0, 0.0, 0.0, pinn.PinnConfig{
		hidden_dims:   [16, 16]
		n_collocation: 25
		epochs:        10
		seed:          42
	}) or { panic(err) }

	t0 := time.now()
	pinn_model, _ := pinn.solve_poisson_1d(poisson_rhs, 0.0, 1.0, 0.0, 0.0, pinn.PinnConfig{
		hidden_dims:   [16, 16]
		n_collocation: 25
		learning_rate: 0.02
		epochs:        pinn_epochs
		seed:          42
	}) or { panic(err) }
	pinn_ms := f64(time.since(t0).microseconds()) / 1000.0
	mut xs := []f64{len: 51}
	mut exact := []f64{len: 51}
	for i in 0 .. 51 {
		x := f64(i) / 50.0
		xs[i] = x
		exact[i] = math.sin(math.pi * x)
	}
	pinn_pred := pinn_model.predict_1d(xs) or { panic(err) }
	pinn_l2 := pinn.relative_l2_error(pinn_pred, exact) or { panic(err) }
	println('BENCH pinn_poisson_1d epochs=${pinn_epochs} elapsed_ms=${pinn_ms:.3f} rel_l2=${pinn_l2:.6f}')

	// 2. Neural ODE RK45 vs Classical VSL RK45
	node := neural_ode.new_neural_ode(state_dim: 2, hidden_dim: 8, abs_tol: 1e-7, rel_tol: 1e-5) or {
		panic(err)
	}
	_ = node.forward([1.0, 0.0], 0.0, 5.0, []f64{}) or { panic(err) }
	t1 := time.now()
	for _ in 0 .. ode_iters {
		_ = node.forward([1.0, 0.0], 0.0, 5.0, []f64{}) or { panic(err) }
	}
	node_ms := f64(time.since(t1).microseconds()) / 1000.0 / f64(ode_iters)

	_ = ode.solve_rk45(classical_oscillator, ode.RK45Params{
		t_start:       0.0
		t_end:         5.0
		initial_state: [1.0, 0.0]
		abs_tol:       1e-7
		rel_tol:       1e-5
	}) or { panic(err) }
	t2 := time.now()
	for _ in 0 .. ode_iters {
		_ = ode.solve_rk45(classical_oscillator, ode.RK45Params{
			t_start:       0.0
			t_end:         5.0
			initial_state: [1.0, 0.0]
			abs_tol:       1e-7
			rel_tol:       1e-5
		}) or { panic(err) }
	}
	vsl_rk45_ms := f64(time.since(t2).microseconds()) / 1000.0 / f64(ode_iters)
	println('BENCH neural_ode_rk45 iters=${ode_iters} neural_ms=${node_ms:.4f} classical_vsl_ms=${vsl_rk45_ms:.4f}')

	// 3. FNO-1D spectral conv forward (grid=64, modes=16, width=16)
	fno := operators.new_fno1d(
		in_channels:  1
		out_channels: 1
		width:        16
		modes:        16
		n_layers:     2
		grid_size:    64
	) or { panic(err) }
	mut fno_in_arr := []f64{len: 64}
	for i in 0 .. 64 {
		fno_in_arr[i] = math.sin(2.0 * math.pi * f64(i) / 64.0)
	}
	fno_in := vtl.from_array(fno_in_arr, [1, 64]) or { panic(err) }
	_ = fno.forward(fno_in) or { panic(err) }
	t3 := time.now()
	for _ in 0 .. fno_iters {
		_ = fno.forward(fno_in) or { panic(err) }
	}
	fno_ms := f64(time.since(t3).microseconds()) / 1000.0 / f64(fno_iters)
	println('BENCH fno1d_forward grid=64 modes=16 width=16 iters=${fno_iters} ms_per_eval=${fno_ms:.4f}')

	// 4. SINDy STLSQ on 400-point Lorenz trajectory
	n_pts := 400
	mut times := []f64{len: n_pts}
	for i in 0 .. n_pts {
		times[i] = f64(i) * 0.005
	}
	lorenz_traj := ode.solve_rk45(lorenz_rhs, ode.RK45Params{
		t_start:       0.0
		t_end:         times.last()
		initial_state: [-8.0, 8.0, 27.0]
		output_times:  times
		abs_tol:       1e-10
		rel_tol:       1e-9
	}) or { panic(err) }
	dx := sindy.estimate_derivatives(lorenz_traj.sampled_times, lorenz_traj.sampled_states) or {
		panic(err)
	}
	_ = sindy.fit_stlsq(lorenz_traj.sampled_states, dx, sindy.LibraryConfig{
		poly_order:   2
		include_bias: false
	}, sindy.SindyConfig{
		threshold: 0.5
	}) or { panic(err) }
	t4 := time.now()
	mut active_terms := 0
	for _ in 0 .. sindy_iters {
		m := sindy.fit_stlsq(lorenz_traj.sampled_states, dx, sindy.LibraryConfig{
			poly_order:   2
			include_bias: false
		}, sindy.SindyConfig{
			threshold: 0.5
		}) or { panic(err) }
		active_terms = m.active_count()
	}
	sindy_ms := f64(time.since(t4).microseconds()) / 1000.0 / f64(sindy_iters)
	println('BENCH sindy_lorenz_stlsq samples=${n_pts} iters=${sindy_iters} ms_per_fit=${sindy_ms:.4f} active_terms=${active_terms}')

	// 5. Laplace UQ fit + predict
	mut ux := []f64{len: 100}
	mut uy := []f64{len: 100}
	for i in 0 .. 100 {
		x := -1.0 + 2.0 * f64(i) / 99.0
		ux[i] = x
		uy[i] = 0.5 - 1.2 * x + 0.8 * x * x
	}
	_ = uq.fit_laplace_1d(ux, uy, basis_degree: 3, noise_std: 0.1) or { panic(err) }
	t5 := time.now()
	for _ in 0 .. sindy_iters {
		post := uq.fit_laplace_1d(ux, uy, basis_degree: 3, noise_std: 0.1) or { panic(err) }
		_ = post.predict(ux) or { panic(err) }
	}
	uq_ms := f64(time.since(t5).microseconds()) / 1000.0 / f64(sindy_iters)
	println('BENCH uq_laplace_1d samples=100 iters=${sindy_iters} ms_per_fit=${uq_ms:.4f}')
}
