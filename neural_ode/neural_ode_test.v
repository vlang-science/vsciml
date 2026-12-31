module neural_ode

import math

fn test_adjoint_gradients_match_finite_differences_exp_decay() ! {
	mut node := new_neural_ode(
		state_dim:  1
		hidden_dim: 4
		abs_tol:    1e-10
		rel_tol:    1e-9
		seed:       13
	)!
	y0 := [1.2]
	t0 := 0.0
	t1 := 1.0
	target := 0.5

	fwd := node.forward(y0, t0, t1, []f64{})!
	dloss_dy1 := [2.0 * (fwd.y_final[0] - target)]
	adj := node.adjoint_gradients(y0, t0, t1, dloss_dy1)!

	// Finite-difference check on initial condition y0.
	eps := 1e-6
	fp := node.forward([y0[0] + eps], t0, t1, []f64{})!
	fm := node.forward([y0[0] - eps], t0, t1, []f64{})!
	lp := (fp.y_final[0] - target) * (fp.y_final[0] - target)
	lm := (fm.y_final[0] - target) * (fm.y_final[0] - target)
	fd_y0 := (lp - lm) / (2.0 * eps)
	assert math.abs(adj.grad_y0[0] - fd_y0) < 1e-5

	// Finite-difference check across all network parameters.
	base_theta := node.flatten_params()
	mut max_err := 0.0
	for idx in 0 .. base_theta.len {
		mut tp := base_theta.clone()
		tp[idx] += eps
		node.set_params(tp)!
		yp := node.forward(y0, t0, t1, []f64{})!.y_final[0]

		mut tm := base_theta.clone()
		tm[idx] -= eps
		node.set_params(tm)!
		ym := node.forward(y0, t0, t1, []f64{})!.y_final[0]

		fd_g := ((yp - target) * (yp - target) - (ym - target) * (ym - target)) / (2.0 * eps)
		err := math.abs(adj.grad_theta[idx] - fd_g)
		if err > max_err {
			max_err = err
		}
	}
	node.set_params(base_theta)!
	assert max_err < 1e-5, 'max adjoint vs FD gradient error too large: ${max_err}'
}

fn test_adjoint_gradients_harmonic_oscillator_time_dependent() ! {
	mut node := new_neural_ode(
		state_dim:      2
		hidden_dim:     5
		time_dependent: true
		abs_tol:        1e-10
		rel_tol:        1e-9
		seed:           29
	)!
	y0 := [1.0, 0.0]
	t0 := 0.0
	t1 := 0.8
	fwd := node.forward(y0, t0, t1, [0.4, 0.8])!
	assert fwd.sampled_states.len == 2

	dloss_dy1 := [2.0 * fwd.y_final[0], 2.0 * (fwd.y_final[1] - 0.5)]
	adj := node.adjoint_gradients(y0, t0, t1, dloss_dy1)!

	eps := 1e-6
	base_theta := node.flatten_params()
	for idx in 0 .. base_theta.len {
		mut tp := base_theta.clone()
		tp[idx] += eps
		node.set_params(tp)!
		fp := node.forward(y0, t0, t1, []f64{})!.y_final
		lp := fp[0] * fp[0] + (fp[1] - 0.5) * (fp[1] - 0.5)

		mut tm := base_theta.clone()
		tm[idx] -= eps
		node.set_params(tm)!
		fm := node.forward(y0, t0, t1, []f64{})!.y_final
		lm := fm[0] * fm[0] + (fm[1] - 0.5) * (fm[1] - 0.5)

		fd_g := (lp - lm) / (2.0 * eps)
		assert math.abs(adj.grad_theta[idx] - fd_g) < 1e-5, 'idx=${idx} adj=${adj.grad_theta[idx]} fd=${fd_g}'
	}
	node.set_params(base_theta)!
}

fn test_forward_rk4_matches_rk45() ! {
	node := new_neural_ode(
		state_dim:      2
		hidden_dim:     6
		time_dependent: true
		abs_tol:        1e-11
		rel_tol:        1e-10
		seed:           17
	)!
	y0 := [0.8, -0.4]
	rk45 := node.forward(y0, 0.0, 1.0, []f64{})!.y_final
	rk4 := node.forward_rk4(y0, 0.0, 1.0, 100)!
	assert rk4.len == 2
	assert math.abs(rk4[0] - rk45[0]) < 1e-8
	assert math.abs(rk4[1] - rk45[1]) < 1e-8
}

fn test_neural_ode_learns_exponential_decay_dynamics() ! {
	mut node := new_neural_ode(
		state_dim:  1
		hidden_dim: 8
		abs_tol:    1e-7
		rel_tol:    1e-5
		seed:       5
	)!
	decay_rate := 0.8
	t0 := 0.0
	t1 := 0.5
	mut y0_batch := [][]f64{}
	mut target_batch := [][]f64{}
	for y_init in [-1.0, -0.5, 0.5, 1.0, 1.5] {
		y0_batch << [y_init]
		target_batch << [y_init * math.exp(-decay_rate * (t1 - t0))]
	}
	history := node.fit(y0_batch, t0, t1, target_batch, learning_rate: 0.04, epochs: 80)!
	assert history.last() < history[0] * 0.05
	assert history.last() < 1e-3

	pred := node.forward([0.75], t0, t1, []f64{})!.y_final[0]
	exact := 0.75 * math.exp(-decay_rate * (t1 - t0))
	assert math.abs(pred - exact) < 0.03
}

fn test_neural_ode_validation_rejects_bad_inputs() ! {
	if _ := new_neural_ode(state_dim: 0) {
		assert false, 'expected state_dim=0 to fail'
	}
	node := new_neural_ode(state_dim: 2, hidden_dim: 4)!
	if _ := node.forward([1.0], 0.0, 1.0, []f64{}) {
		assert false, 'expected mismatched y0 state_dim to fail'
	}
	if _ := node.adjoint_gradients([1.0, 0.0], 0.0, 1.0, [1.0]) {
		assert false, 'expected mismatched dloss_dy1 state_dim to fail'
	}
}
