module operators

import math
import vtl
import vtl.autograd
import vtl.nn.layers
import vtl.nn.optimizers
import vtl.nn.types

// DeepONetConfig configures a Branch-Trunk Deep Operator Network (`DeepONet`).
@[params]
pub struct DeepONetConfig {
pub:
	n_sensors     int = 16
	coord_dim     int = 1
	branch_hidden int = 16
	trunk_hidden  int = 16
	basis_dim     int = 12
	learning_rate f64 = 0.02
	epochs        int = 150
}

// DeepONet implements a Branch + Trunk neural operator using `vtl.nn` layers and `vtl.autograd`:
//   G(u)(y) = sum_{k=1..p} b_k(u) * t_k(y) + b_0
pub struct DeepONet {
pub:
	n_sensors int
	coord_dim int
	basis_dim int
pub mut:
	ctx           &autograd.Context[f64]
	branch_layers []types.Layer[f64]
	trunk_layers  []types.Layer[f64]
	bias          &autograd.Variable[f64]
}

// new_deeponet constructs a `DeepONet` backed by `vtl.nn.layers.LinearLayer` and `TanhLayer`.
pub fn new_deeponet(cfg DeepONetConfig) !DeepONet {
	if cfg.n_sensors <= 0 || cfg.coord_dim <= 0 || cfg.branch_hidden <= 0
		|| cfg.trunk_hidden <= 0 || cfg.basis_dim <= 0 {
		return error('operators.new_deeponet: all network dimensions must be positive')
	}
	mut ctx := autograd.ctx[f64]()
	branch_layers := [
		layers.linear_layer[f64](ctx, cfg.n_sensors, cfg.branch_hidden),
		layers.tanh_layer[f64](ctx, [cfg.branch_hidden]),
		layers.linear_layer[f64](ctx, cfg.branch_hidden, cfg.basis_dim),
	]
	trunk_layers := [
		layers.linear_layer[f64](ctx, cfg.coord_dim, cfg.trunk_hidden),
		layers.tanh_layer[f64](ctx, [cfg.trunk_hidden]),
		layers.linear_layer[f64](ctx, cfg.trunk_hidden, cfg.basis_dim),
	]
	bias := ctx.variable(vtl.zeros[f64]([1, 1]), requires_grad: true)
	return DeepONet{
		n_sensors:     cfg.n_sensors
		coord_dim:     cfg.coord_dim
		basis_dim:     cfg.basis_dim
		ctx:           ctx
		branch_layers: branch_layers
		trunk_layers:  trunk_layers
		bias:          bias
	}
}

fn forward_layer_stack(input &autograd.Variable[f64], stack []types.Layer[f64]) !&autograd.Variable[f64] {
	mut cur := unsafe { input }
	for layer in stack {
		cur = layer.forward_with_mode(cur, true)!
	}
	return cur
}

// forward_var evaluates `G(u)(y)` within the `vtl.autograd` graph for `[batch, n_sensors]`
// branch inputs and `[batch, coord_dim]` trunk query coordinates.
pub fn (d &DeepONet) forward_var(branch_in &autograd.Variable[f64], trunk_in &autograd.Variable[f64]) !&autograd.Variable[f64] {
	if branch_in.value.rank() != 2 || branch_in.value.shape[1] != d.n_sensors {
		return error('operators.DeepONet.forward: expected branch shape [batch, ${d.n_sensors}], got ${branch_in.value.shape}')
	}
	if trunk_in.value.rank() != 2 || trunk_in.value.shape[1] != d.coord_dim {
		return error('operators.DeepONet.forward: expected trunk shape [batch, ${d.coord_dim}], got ${trunk_in.value.shape}')
	}
	if branch_in.value.shape[0] != trunk_in.value.shape[0] {
		return error('operators.DeepONet.forward: branch and trunk batch sizes must match')
	}
	b_out := forward_layer_stack(branch_in, d.branch_layers)!
	t_out := forward_layer_stack(trunk_in, d.trunk_layers)!
	dot := b_out.multiply(t_out)!.sum_along_axis(1, true)!
	ones_col := d.ctx.variable(vtl.ones[f64]([branch_in.value.shape[0], 1]), requires_grad: false)
	bias_full := ones_col.matmul(d.bias)!
	return dot.add(bias_full)
}

// forward evaluates `DeepONet` without recording gradients.
pub fn (mut d DeepONet) forward(sensors &vtl.Tensor[f64], coords &vtl.Tensor[f64]) !&vtl.Tensor[f64] {
	prev := d.ctx.no_grad
	d.ctx.no_grad = true
	defer {
		d.ctx.no_grad = prev
	}
	b_var := d.ctx.variable(sensors, requires_grad: false)
	t_var := d.ctx.variable(coords, requires_grad: false)
	out := d.forward_var(b_var, t_var)!
	return out.value
}

// fit trains the `DeepONet` using `vtl.nn.optimizers.AdamOptimizer` on sensor-coordinate-target triples.
pub fn (mut d DeepONet) fit(sensors &vtl.Tensor[f64], coords &vtl.Tensor[f64], targets &vtl.Tensor[f64], cfg DeepONetConfig) ![]f64 {
	if sensors.shape.len != 2 || sensors.shape[1] != d.n_sensors {
		return error('operators.DeepONet.fit: sensors shape mismatch')
	}
	if coords.shape.len != 2 || coords.shape[1] != d.coord_dim || coords.shape[0] != sensors.shape[0] {
		return error('operators.DeepONet.fit: coords shape mismatch')
	}
	if targets.shape != [sensors.shape[0], 1] {
		return error('operators.DeepONet.fit: expected targets shape [${sensors.shape[0]}, 1], got ${targets.shape}')
	}
	if !math.is_finite(cfg.learning_rate) || cfg.learning_rate <= 0.0 || cfg.epochs <= 0 {
		return error('operators.DeepONet.fit: learning_rate and epochs must be positive')
	}

	mut opt := optimizers.adam_optimizer[f64](learning_rate: cfg.learning_rate)
	opt.build_params(d.branch_layers)
	opt.build_params(d.trunk_layers)
	opt.params << d.bias
	opt.first_moments << vtl.zeros_like[f64](d.bias.grad)
	opt.second_moments << vtl.zeros_like[f64](d.bias.grad)

	mut history := []f64{cap: cfg.epochs}
	for _ in 0 .. cfg.epochs {
		b_var := d.ctx.variable(sensors, requires_grad: false)
		t_var := d.ctx.variable(coords, requires_grad: false)
		tgt_var := d.ctx.variable(targets, requires_grad: false)
		pred := d.forward_var(b_var, t_var)!
		diff := pred.subtract(tgt_var)!
		mut loss := diff.multiply(diff)!.mean()!
		history << loss.value.get_nth(0)
		loss.backprop()!
		opt.update()!
	}
	return history
}
