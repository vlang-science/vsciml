module pinn

import math

fn poisson_sine_rhs(x f64) f64 {
	return math.pi * math.pi * math.sin(math.pi * x)
}

fn heat_sine_ic(x f64) f64 {
	return math.sin(math.pi * x)
}

fn test_poisson_1d_adam_analytical_accuracy() ! {
	model, res := solve_poisson_1d(poisson_sine_rhs, 0.0, 1.0, 0.0, 0.0, PinnConfig{
		hidden_dims:   [16, 16]
		activation:    .tanh
		n_collocation: 25
		bc_weight:     30.0
		learning_rate: 0.02
		epochs:        300
		optimizer:     .adam
		seed:          42
	})!
	assert res.epochs_run == 300
	assert res.final_loss < res.loss_history[0] * 0.05

	mut xs := []f64{len: 51}
	mut exact := []f64{len: 51}
	for i in 0 .. 51 {
		x := f64(i) / 50.0
		xs[i] = x
		exact[i] = math.sin(math.pi * x)
	}
	pred := model.predict_1d(xs)!
	rel_l2 := relative_l2_error(pred, exact)!
	assert rel_l2 < 0.02, 'Poisson 1D Adam relative L2 error too high: ${rel_l2}'
}

fn test_poisson_1d_lbfgs_converges_tightly() ! {
	model, res := solve_poisson_1d(poisson_sine_rhs, 0.0, 1.0, 0.0, 0.0, PinnConfig{
		hidden_dims:   [12, 12]
		activation:    .sin
		n_collocation: 25
		bc_weight:     40.0
		learning_rate: 0.02
		epochs:        120
		optimizer:     .lbfgs
		lbfgs_history: 8
		seed:          11
	})!
	assert res.final_loss < 0.05
	mut xs := []f64{len: 41}
	mut exact := []f64{len: 41}
	for i in 0 .. 41 {
		x := f64(i) / 40.0
		xs[i] = x
		exact[i] = math.sin(math.pi * x)
	}
	pred := model.predict_1d(xs)!
	rel_l2 := relative_l2_error(pred, exact)!
	assert rel_l2 < 0.015, 'Poisson 1D L-BFGS relative L2 error too high: ${rel_l2}'
}

fn test_heat_1d_analytical_solution() ! {
	alpha := 0.1
	t_end := 0.5
	model, res := solve_heat_1d(alpha, t_end, heat_sine_ic, 0.0, 0.0, PinnConfig{
		hidden_dims:   [16, 16]
		activation:    .tanh
		n_collocation: 36
		n_boundary:    10
		bc_weight:     25.0
		ic_weight:     25.0
		learning_rate: 0.02
		epochs:        350
		optimizer:     .adam
		seed:          7
	})!
	assert res.final_loss < res.loss_history[0] * 0.1

	mut coords := [][]f64{}
	mut exact := []f64{}
	for ix in 0 .. 11 {
		x := f64(ix) / 10.0
		for it in 0 .. 6 {
			t := f64(it) / 5.0 * t_end
			coords << [x, t]
			exact << math.exp(-alpha * math.pi * math.pi * t) * math.sin(math.pi * x)
		}
	}
	pred := model.predict(coords)!
	rel_l2 := relative_l2_error(pred, exact)!
	assert rel_l2 < 0.05, 'Heat 1D relative L2 error too high: ${rel_l2}'
}

fn test_pinn_rejects_invalid_config_and_domain() ! {
	if _, _ := solve_poisson_1d(poisson_sine_rhs, 1.0, 0.0, 0.0, 0.0, PinnConfig{}) {
		assert false, 'expected reversed domain to fail'
	}
	if _, _ := solve_poisson_1d(poisson_sine_rhs, 0.0, 1.0, 0.0, 0.0, PinnConfig{
		n_collocation: 2
	}) {
		assert false, 'expected n_collocation < 3 to fail'
	}
	if _, _ := solve_heat_1d(-0.1, 0.5, heat_sine_ic, 0.0, 0.0, PinnConfig{}) {
		assert false, 'expected negative diffusivity alpha to fail'
	}
}

fn test_pinn_simd_kernels_match_scalar_across_tail_lengths() ! {
	for n in [1, 3, 4, 5, 7, 8, 13, 19] {
		mut a := []f64{len: n}
		mut b := []f64{len: n}
		mut dst := []f64{len: n}
		mut dst_ref := []f64{len: n}
		mut scalar_dot := 0.0
		for i in 0 .. n {
			a[i] = f64(i + 1) * 0.3 - 1.2
			b[i] = f64(i % 5) * 0.4 - 0.5
			dst[i] = f64(i) * 0.1
			dst_ref[i] = dst[i] + 0.75 * b[i]
			scalar_dot += a[i] * b[i]
		}
		assert math.abs(dot_f64(a, b) - scalar_dot) < 1e-12
		axpy_f64(mut dst, 0.75, b)
		for i in 0 .. n {
			assert math.abs(dst[i] - dst_ref[i]) < 1e-13
		}
		rel := relative_l2_error(a, b)!
		mut num := 0.0
		mut den := 0.0
		for i in 0 .. n {
			d := a[i] - b[i]
			num += d * d
			den += b[i] * b[i]
		}
		assert math.abs(rel - math.sqrt(num / den)) < 1e-13
	}
}
