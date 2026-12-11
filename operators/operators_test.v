module operators

import math
import vtl

fn test_fno1d_gradients_match_finite_differences() ! {
	mut fno := new_fno1d(
		in_channels:  1
		out_channels: 1
		width:        3
		modes:        3
		n_layers:     2
		grid_size:    16
		seed:         3
	)!
	mut x_data := []f64{len: 16}
	mut y_data := []f64{len: 16}
	for i in 0 .. 16 {
		x := 2.0 * math.pi * f64(i) / 16.0
		x_data[i] = math.sin(x) + 0.3 * math.cos(2.0 * x)
		y_data[i] = -math.cos(x) + 0.15 * math.sin(2.0 * x)
	}
	x_t := vtl.from_array(x_data, [1, 16])!
	y_t := vtl.from_array(y_data, [1, 16])!

	_, grad := fno.gradients(x_t, y_t)!
	base := fno.flatten_params()
	eps := 1e-6

	// Check lift, spectral re/im, skip, and proj indices.
	sample_indices := [0, 2, 7, 14, 25, base.len - 2, base.len - 1]
	for idx in sample_indices {
		mut tp := base.clone()
		tp[idx] += eps
		fno.set_params(tp)!
		lp, _ := fno.gradients(x_t, y_t)!

		mut tm := base.clone()
		tm[idx] -= eps
		fno.set_params(tm)!
		lm, _ := fno.gradients(x_t, y_t)!

		fd := (lp - lm) / (2.0 * eps)
		assert math.abs(grad[idx] - fd) < 1e-5, 'FNO1d grad mismatch at ${idx}: ${grad[idx]} vs ${fd}'
	}
	fno.set_params(base)!
}

fn test_fno1d_trains_on_parametric_antiderivative_operator() ! {
	grid := 16
	mut fno := new_fno1d(
		in_channels:  1
		out_channels: 1
		width:        6
		modes:        4
		n_layers:     2
		grid_size:    grid
		seed:         42
	)!
	mut inputs := []&vtl.Tensor[f64]{}
	mut targets := []&vtl.Tensor[f64]{}
	for k in 1 .. 6 {
		amp := 0.2 * f64(k)
		mut u_arr := []f64{len: grid}
		mut v_arr := []f64{len: grid}
		for i in 0 .. grid {
			x := 2.0 * math.pi * f64(i) / f64(grid)
			u_arr[i] = amp * math.cos(x)
			v_arr[i] = amp * math.sin(x)
		}
		inputs << vtl.from_array(u_arr, [1, grid])!
		targets << vtl.from_array(v_arr, [1, grid])!
	}

	history := fno.fit(inputs, targets, learning_rate: 0.03, epochs: 80)!
	assert history.last() < history[0] * 0.05
	assert history.last() < 1e-3
}

fn test_deeponet_learns_antiderivative_operator() ! {
	n_sensors := 12
	mut don := new_deeponet(
		n_sensors:     n_sensors
		coord_dim:     1
		branch_hidden: 16
		trunk_hidden:  16
		basis_dim:     8
	)!

	// Family u(s) = a + b*s => G(u)(y) = int_0^y u(s) ds = a*y + 0.5*b*y^2.
	mut s_data := []f64{}
	mut y_data := []f64{}
	mut g_data := []f64{}
	coeffs := [
		[0.5, 0.0],
		[0.0, 1.0],
		[1.0, -0.5],
		[-0.5, 0.8],
		[0.8, 0.4],
	]
	for ab in coeffs {
		a := ab[0]
		b := ab[1]
		for iy in 0 .. 5 {
			y := 0.2 * f64(iy + 1)
			for isens in 0 .. n_sensors {
				s := f64(isens) / f64(n_sensors - 1)
				s_data << (a + b * s)
			}
			y_data << y
			g_data << (a * y + 0.5 * b * y * y)
		}
	}
	n_samples := y_data.len
	sensors_t := vtl.from_array(s_data, [n_samples, n_sensors])!
	coords_t := vtl.from_array(y_data, [n_samples, 1])!
	targets_t := vtl.from_array(g_data, [n_samples, 1])!

	history := don.fit(sensors_t, coords_t, targets_t, learning_rate: 0.02, epochs: 140)!
	assert history.last() < history[0] * 0.05
	assert history.last() < 2e-3
}

fn test_operators_reject_invalid_shapes_and_modes() ! {
	if _ := new_fno1d(grid_size: 8, modes: 5) {
		assert false, 'expected modes > grid_size/2 to fail'
	}
	fno := new_fno1d(grid_size: 16, modes: 4)!
	if _ := fno.forward(vtl.zeros[f64]([1, 8])) {
		assert false, 'expected mismatched grid_size to fail'
	}
	if _ := new_deeponet(n_sensors: 0) {
		assert false, 'expected n_sensors <= 0 to fail'
	}
}
