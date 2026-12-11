module sindy

import math
import vsl.dist
import vsl.ode

fn lotka_volterra_rhs(_ f64, state []f64, _ []f64) []f64 {
	// dx/dt = 1.5*x - 1.0*x*y
	// dy/dt = -3.0*y + 1.0*x*y
	return [1.5 * state[0] - state[0] * state[1], -3.0 * state[1] + state[0] * state[1]]
}

fn lorenz_rhs(_ f64, state []f64, _ []f64) []f64 {
	sigma := 10.0
	rho := 28.0
	beta := 8.0 / 3.0
	return [
		sigma * (state[1] - state[0]),
		state[0] * (rho - state[2]) - state[1],
		state[0] * state[1] - beta * state[2],
	]
}

fn test_sindy_recovers_lotka_volterra_sparse_equations() ! {
	n_pts := 250
	mut times := []f64{len: n_pts}
	for i in 0 .. n_pts {
		times[i] = f64(i) * 0.02
	}
	traj := ode.solve_rk45(lotka_volterra_rhs, ode.RK45Params{
		t_start:       0.0
		t_end:         times.last()
		initial_state: [10.0, 5.0]
		output_times:  times
		abs_tol:       1e-11
		rel_tol:       1e-9
	})!

	dx := estimate_derivatives(traj.sampled_times, traj.sampled_states)!
	model := fit_stlsq(traj.sampled_states, dx, LibraryConfig{
		poly_order:   2
		include_bias: true
		state_names:  ['prey', 'pred']
	}, SindyConfig{
		threshold: 0.2
		max_iter:  10
	})!

	// Terms for 2 vars up to order 2 with bias: [1, prey, pred, prey^2, prey*pred, pred^2] (6 terms)
	assert model.terms.len == 6
	assert model.active_count() == 4
	assert math.abs(model.coefficients[1][0] - 1.5) < 0.01
	assert math.abs(model.coefficients[4][0] - (-1.0)) < 0.01
	assert math.abs(model.coefficients[2][1] - (-3.0)) < 0.01
	assert math.abs(model.coefficients[4][1] - 1.0) < 0.01

	sim := model.simulate([10.0, 5.0], 0.0, 2.0, [2.0])!
	assert sim.status == .converged
	assert math.abs(sim.state[0] - traj.sampled_states[100][0]) < 0.05
	assert math.abs(sim.state[1] - traj.sampled_states[100][1]) < 0.05
}

fn test_sindy_recovers_lorenz_system_with_noise() ! {
	n_pts := 600
	mut times := []f64{len: n_pts}
	for i in 0 .. n_pts {
		times[i] = f64(i) * 0.005
	}
	traj := ode.solve_rk45(lorenz_rhs, ode.RK45Params{
		t_start:       0.0
		t_end:         times.last()
		initial_state: [-8.0, 8.0, 27.0]
		output_times:  times
		abs_tol:       1e-10
		rel_tol:       1e-9
	})!

	// Add mild observation noise and check exact support recovery with exact/noisy derivatives.
	mut rng := dist.RNG.new(99)
	mut noisy_x := [][]f64{len: n_pts}
	for i in 0 .. n_pts {
		noisy_x[i] = [
			traj.sampled_states[i][0] + 1e-4 * rng.normal(),
			traj.sampled_states[i][1] + 1e-4 * rng.normal(),
			traj.sampled_states[i][2] + 1e-4 * rng.normal(),
		]
	}
	dx := estimate_derivatives(times, noisy_x)!
	model := fit_stlsq(noisy_x, dx, LibraryConfig{
		poly_order:   2
		include_bias: false
		state_names:  ['x', 'y', 'z']
	}, SindyConfig{
		threshold:   0.5
		ridge_alpha: 1e-4
		max_iter:    12
	})!

	// Lorenz has exactly 7 active terms across 3 equations:
	// dx/dt = -10x + 10y; dy/dt = 28x - y - xz; dz/dt = -(8/3)z + xy
	assert model.active_count() == 7
	eqs := model.equations()
	assert eqs.len == 3
	// Terms without bias: [x(0), y(1), z(2), x^2(3), x*y(4), x*z(5), y^2(6), y*z(7), z^2(8)]
	assert math.abs(model.coefficients[0][0] - (-10.0)) < 0.2
	assert math.abs(model.coefficients[1][0] - 10.0) < 0.2
	assert math.abs(model.coefficients[0][1] - 28.0) < 0.3
	assert math.abs(model.coefficients[1][1] - (-1.0)) < 0.2
	assert math.abs(model.coefficients[5][1] - (-1.0)) < 0.1
	assert math.abs(model.coefficients[2][2] - (-8.0 / 3.0)) < 0.1
	assert math.abs(model.coefficients[4][2] - 1.0) < 0.1
}

fn test_sindy_rejects_invalid_inputs() ! {
	if _ := build_library([][]f64{}, LibraryConfig{}) {
		assert false, 'expected empty matrix to fail'
	}
	if _ := estimate_derivatives([0.0, 0.0, 0.2], [[1.0], [2.0], [3.0]]) {
		assert false, 'expected non-increasing timestamps to fail'
	}
	if _ := fit_stlsq([[1.0, 2.0]], [[1.0, 2.0]], LibraryConfig{
		poly_order: 2
	}, SindyConfig{}) {
		assert false, 'expected underdetermined system to fail'
	}
}
