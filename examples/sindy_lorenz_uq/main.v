module main

import math
import vsl.dist
import vsl.ode
import vsciml.sindy
import vsciml.uq

fn lotka_volterra(_ f64, y []f64, _ []f64) []f64 {
	return [1.5 * y[0] - y[0] * y[1], -3.0 * y[1] + y[0] * y[1]]
}

fn main() {
	mut times := []f64{len: 200}
	for i in 0 .. 200 {
		times[i] = f64(i) * 0.02
	}
	traj := ode.solve_rk45(lotka_volterra, ode.RK45Params{
		t_start:       0.0
		t_end:         times.last()
		initial_state: [10.0, 5.0]
		output_times:  times
		abs_tol:       1e-10
		rel_tol:       1e-9
	}) or { panic(err) }
	dx := sindy.estimate_derivatives(traj.sampled_times, traj.sampled_states) or { panic(err) }
	model := sindy.fit_stlsq(traj.sampled_states, dx, sindy.LibraryConfig{
		poly_order:   2
		include_bias: true
		state_names:  ['u', 'v']
	}, sindy.SindyConfig{
		threshold: 0.2
	}) or { panic(err) }
	for eq in model.equations() {
		println(eq)
	}

	mut rng := dist.RNG.new(7)
	mut xs := []f64{len: 60}
	mut ys := []f64{len: 60}
	for i in 0 .. 60 {
		x := -1.0 + 2.0 * f64(i) / 59.0
		xs[i] = x
		ys[i] = 0.5 - 1.2 * x + 0.8 * x * x + 0.1 * rng.normal()
	}
	post := uq.fit_laplace_1d(xs, ys, basis_degree: 2, noise_std: 0.1) or { panic(err) }
	pred := post.predict(xs) or { panic(err) }
	cal := uq.evaluate_calibration(ys, pred) or { panic(err) }
	println('Laplace UQ: rmse=${cal.rmse:.4f} cov_2sigma=${cal.coverage_2sigma:.3f}')
	_ = math.abs(cal.rmse)
}
