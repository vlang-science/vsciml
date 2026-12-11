module main

import math
import vsciml.neural_ode

fn main() {
	mut node := neural_ode.new_neural_ode(
		state_dim:  1
		hidden_dim: 8
		abs_tol:    1e-7
		rel_tol:    1e-5
		seed:       5
	) or { panic(err) }

	rate := 0.8
	t0 := 0.0
	t1 := 0.5
	mut y0_batch := [][]f64{}
	mut tgt_batch := [][]f64{}
	for y0 in [-1.0, -0.5, 0.5, 1.0, 1.5] {
		y0_batch << [y0]
		tgt_batch << [y0 * math.exp(-rate * (t1 - t0))]
	}
	history := node.fit(y0_batch, t0, t1, tgt_batch, learning_rate: 0.04, epochs: 60) or {
		panic(err)
	}
	pred := node.forward([0.75], t0, t1, []f64{}) or { panic(err) }
	exact := 0.75 * math.exp(-rate * (t1 - t0))
	println('Neural ODE decay: init_loss=${history[0]:.6f} final_loss=${history.last():.6f} pred=${pred.y_final[0]:.5f} exact=${exact:.5f}')
}
