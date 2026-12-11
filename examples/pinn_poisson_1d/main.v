module main

import math
import vsciml.pinn

fn rhs(x f64) f64 {
	return math.pi * math.pi * math.sin(math.pi * x)
}

fn main() {
	model, res := pinn.solve_poisson_1d(rhs, 0.0, 1.0, 0.0, 0.0, pinn.PinnConfig{
		hidden_dims:   [16, 16]
		activation:    .tanh
		n_collocation: 25
		bc_weight:     30.0
		learning_rate: 0.02
		epochs:        300
		optimizer:     .adam
		seed:          42
	}) or { panic(err) }

	mut xs := []f64{len: 51}
	mut exact := []f64{len: 51}
	for i in 0 .. 51 {
		x := f64(i) / 50.0
		xs[i] = x
		exact[i] = math.sin(math.pi * x)
	}
	pred := model.predict_1d(xs) or { panic(err) }
	rel_l2 := pinn.relative_l2_error(pred, exact) or { panic(err) }
	println('Poisson 1D PINN final_loss=${res.final_loss:.6f} relative_l2=${rel_l2:.6f}')
}
