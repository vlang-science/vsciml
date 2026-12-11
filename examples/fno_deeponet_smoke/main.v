module main

import math
import vtl
import vsciml.operators

fn main() {
	grid := 16
	mut fno := operators.new_fno1d(
		in_channels:  1
		out_channels: 1
		width:        6
		modes:        4
		n_layers:     2
		grid_size:    grid
		seed:         42
	) or { panic(err) }

	mut inputs := []&vtl.Tensor[f64]{}
	mut targets := []&vtl.Tensor[f64]{}
	for k in 1 .. 5 {
		amp := 0.25 * f64(k)
		mut u := []f64{len: grid}
		mut v := []f64{len: grid}
		for i in 0 .. grid {
			x := 2.0 * math.pi * f64(i) / f64(grid)
			u[i] = amp * math.cos(x)
			v[i] = amp * math.sin(x)
		}
		inputs << vtl.from_array(u, [1, grid]) or { panic(err) }
		targets << vtl.from_array(v, [1, grid]) or { panic(err) }
	}
	hist := fno.fit(inputs, targets, learning_rate: 0.03, epochs: 60) or { panic(err) }
	println('FNO-1D antiderivative: init_loss=${hist[0]:.6f} final_loss=${hist.last():.6f}')

	mut don := operators.new_deeponet(n_sensors: 8, coord_dim: 1, basis_dim: 6) or { panic(err) }
	out := don.forward(vtl.ones[f64]([2, 8]), vtl.from_array([0.25, 0.75], [2, 1]) or {
		panic(err)
	}) or { panic(err) }
	println('DeepONet output shape=${out.shape}')
}
