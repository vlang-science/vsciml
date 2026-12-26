module pinn

import math
import simd
import vsl.dist
import vtl
import vtl.autograd

// PinnActivation selects the smooth hidden-layer activation for a PINN MLP.
pub enum PinnActivation {
	tanh
	sin
}

// PinnOptimizerKind selects the parameter optimizer for PINN training.
pub enum PinnOptimizerKind {
	adam
	lbfgs
}

// PinnConfig configures architecture, collocation sampling, loss weighting, and training.
@[params]
pub struct PinnConfig {
pub:
	hidden_dims   []int             = [16, 16]
	activation    PinnActivation    = .tanh
	n_collocation int               = 32
	n_boundary    int               = 16
	bc_weight     f64               = 20.0
	ic_weight     f64               = 20.0
	learning_rate f64               = 0.01
	epochs        int               = 400
	optimizer     PinnOptimizerKind = .adam
	lbfgs_history int               = 8
	seed          u64               = 42
}

// PinnTrainResult summarizes training convergence and analytical error diagnostics.
pub struct PinnTrainResult {
pub:
	final_loss   f64
	pde_loss     f64
	bc_loss      f64
	ic_loss      f64
	loss_history []f64
	epochs_run   int
}

// PinnLayer holds trainable weight and bias tensors for a single dense layer.
pub struct PinnLayer {
pub mut:
	weight &vtl.Tensor[f64]
	bias   &vtl.Tensor[f64]
}

// PinnModel represents a Physics-Informed Neural Network over a d-dimensional domain.
pub struct PinnModel {
pub:
	input_dim  int
	activation PinnActivation
pub mut:
	layers []PinnLayer
}

// validate_pinn_config checks all PINN hyperparameters and bounds before allocation.
pub fn validate_pinn_config(cfg PinnConfig) ! {
	if cfg.hidden_dims.len == 0 {
		return error('pinn: hidden_dims must not be empty')
	}
	for d in cfg.hidden_dims {
		if d <= 0 || d > 1024 {
			return error('pinn: hidden dimension ${d} must be in 1..1024')
		}
	}
	if cfg.n_collocation < 3 || cfg.n_collocation > 10000 {
		return error('pinn: n_collocation (${cfg.n_collocation}) must be in 3..10000')
	}
	if cfg.n_boundary < 1 || cfg.n_boundary > 5000 {
		return error('pinn: n_boundary (${cfg.n_boundary}) must be in 1..5000')
	}
	if !math.is_finite(cfg.bc_weight) || cfg.bc_weight <= 0.0 {
		return error('pinn: bc_weight must be positive and finite')
	}
	if !math.is_finite(cfg.ic_weight) || cfg.ic_weight <= 0.0 {
		return error('pinn: ic_weight must be positive and finite')
	}
	if !math.is_finite(cfg.learning_rate) || cfg.learning_rate <= 0.0 {
		return error('pinn: learning_rate must be positive and finite')
	}
	if cfg.epochs <= 0 || cfg.epochs > 100000 {
		return error('pinn: epochs (${cfg.epochs}) must be in 1..100000')
	}
	if cfg.lbfgs_history <= 0 || cfg.lbfgs_history > 50 {
		return error('pinn: lbfgs_history (${cfg.lbfgs_history}) must be in 1..50')
	}
}

// new_pinn_model constructs an MLP with Xavier/Glorot initialization seeded via `vsl.dist.RNG`.
pub fn new_pinn_model(input_dim int, hidden_dims []int, activation PinnActivation, seed u64) !PinnModel {
	if input_dim <= 0 || input_dim > 16 {
		return error('pinn: input_dim (${input_dim}) must be in 1..16')
	}
	if hidden_dims.len == 0 {
		return error('pinn: hidden_dims must not be empty')
	}
	mut rng := dist.RNG.new(seed)
	mut dims := []int{cap: hidden_dims.len + 2}
	dims << input_dim
	for h in hidden_dims {
		if h <= 0 || h > 1024 {
			return error('pinn: hidden dimension ${h} must be in 1..1024')
		}
		dims << h
	}
	dims << 1

	mut layers := []PinnLayer{cap: dims.len - 1}
	for l in 0 .. dims.len - 1 {
		in_d := dims[l]
		out_d := dims[l + 1]
		scale := math.sqrt(2.0 / f64(in_d + out_d))
		mut w_data := []f64{len: in_d * out_d}
		for i in 0 .. w_data.len {
			w_data[i] = rng.normal() * scale
		}
		w := vtl.from_array(w_data, [in_d, out_d])!
		b := vtl.zeros[f64]([1, out_d])
		layers << PinnLayer{
			weight: w
			bias:   b
		}
	}
	return PinnModel{
		input_dim:  input_dim
		activation: activation
		layers:     layers
	}
}

struct PinnVarLayer {
	w &autograd.Variable[f64]
	b &autograd.Variable[f64]
}

fn (m &PinnModel) attach_params(ctx &autograd.Context[f64]) []PinnVarLayer {
	mut out := []PinnVarLayer{cap: m.layers.len}
	for layer in m.layers {
		out << PinnVarLayer{
			w: ctx.variable(layer.weight, requires_grad: true)
			b: ctx.variable(layer.bias, requires_grad: true)
		}
	}
	return out
}

fn broadcast_bias(ctx &autograd.Context[f64], b &autograd.Variable[f64], n_rows int) !&autograd.Variable[f64] {
	ones_col := ctx.variable(vtl.ones[f64]([n_rows, 1]), requires_grad: false)
	return ones_col.matmul(b)
}

fn (m &PinnModel) forward_var(ctx &autograd.Context[f64], x_var &autograd.Variable[f64], params []PinnVarLayer) !&autograd.Variable[f64] {
	n_rows := x_var.value.shape[0]
	mut h := unsafe { x_var }
	for i, layer in params {
		b_full := broadcast_bias(ctx, layer.b, n_rows)!
		z := h.matmul(layer.w)!.add(b_full)!
		if i < params.len - 1 {
			h = match m.activation {
				.tanh { z.tanh_op()! }
				.sin { z.sin()! }
			}
		} else {
			h = z
		}
	}
	return h
}

// forward_with_derivatives computes (u, du/dx_k, d^2u/dx_k^2) inside a differentiable
// `vtl.autograd` graph so PDE residuals can be differentiated analytically w.r.t. theta.
fn (m &PinnModel) forward_with_derivatives(ctx &autograd.Context[f64], x_tensor &vtl.Tensor[f64],
	params []PinnVarLayer, coord_idx int) !(&autograd.Variable[f64], &autograd.Variable[f64], &autograd.Variable[f64]) {
	n_rows := x_tensor.shape[0]
	d_in := x_tensor.shape[1]
	if coord_idx < 0 || coord_idx >= d_in {
		return error('pinn: coord_idx ${coord_idx} out of bounds for input_dim ${d_in}')
	}

	mut seed_d1 := []f64{len: n_rows * d_in}
	for i in 0 .. n_rows {
		seed_d1[i * d_in + coord_idx] = 1.0
	}
	mut h := ctx.variable(x_tensor, requires_grad: false)
	mut h1 := ctx.variable(vtl.from_array(seed_d1, [n_rows, d_in])!, requires_grad: false)
	mut h2 := ctx.variable(vtl.zeros[f64]([n_rows, d_in]), requires_grad: false)

	for i, layer in params {
		b_full := broadcast_bias(ctx, layer.b, n_rows)!
		z := h.matmul(layer.w)!.add(b_full)!
		z1 := h1.matmul(layer.w)!
		z2 := h2.matmul(layer.w)!

		if i < params.len - 1 {
			out_d := layer.w.value.shape[1]
			one_mat := ctx.variable(vtl.ones[f64]([n_rows, out_d]), requires_grad: false)
			neg_two := ctx.variable(vtl.full([n_rows, out_d], -2.0), requires_grad: false)
			match m.activation {
				.tanh {
					a := z.tanh_op()!
					a_sq := a.multiply(a)!
					sig1 := one_mat.subtract(a_sq)!
					sig2 := neg_two.multiply(a)!.multiply(sig1)!
					z1_sq := z1.multiply(z1)!
					h = a
					h1 = sig1.multiply(z1)!
					h2 = sig2.multiply(z1_sq)!.add(sig1.multiply(z2)!)!
				}
				.sin {
					s := z.sin()!
					c := z.cos()!
					neg_s := s.multiply(ctx.variable(vtl.full([n_rows, out_d], -1.0),
						requires_grad: false
					))!
					z1_sq := z1.multiply(z1)!
					h = s
					h1 = c.multiply(z1)!
					h2 = neg_s.multiply(z1_sq)!.add(c.multiply(z2)!)!
				}
			}
		} else {
			h = z
			h1 = z1
			h2 = z2
		}
	}
	return h, h1, h2
}

// predict evaluates the trained PINN at query points of shape [n, input_dim].
pub fn (m &PinnModel) predict(coords [][]f64) ![]f64 {
	if coords.len == 0 {
		return []f64{}
	}
	mut flat := []f64{cap: coords.len * m.input_dim}
	for row in coords {
		if row.len != m.input_dim {
			return error('pinn.predict: expected ${m.input_dim} coordinates, got ${row.len}')
		}
		for v in row {
			if !math.is_finite(v) {
				return error('pinn.predict: coordinate must be finite')
			}
			flat << v
		}
	}
	mut ctx := autograd.ctx[f64]()
	ctx.no_grad = true
	params := m.attach_params(ctx)
	x_var := ctx.variable(vtl.from_array(flat, [coords.len, m.input_dim])!, requires_grad: false)
	out := m.forward_var(ctx, x_var, params)!
	return out.value.to_array()
}

// predict_1d evaluates a 1D PINN at scalar coordinates `xs`.
pub fn (m &PinnModel) predict_1d(xs []f64) ![]f64 {
	if m.input_dim != 1 {
		return error('pinn.predict_1d: model input_dim is ${m.input_dim}, expected 1')
	}
	mut coords := [][]f64{len: xs.len}
	for i, x in xs {
		coords[i] = [x]
	}
	return m.predict(coords)
}

fn (m &PinnModel) param_count() int {
	mut total := 0
	for layer in m.layers {
		total += layer.weight.size + layer.bias.size
	}
	return total
}

fn (m &PinnModel) flatten_params() []f64 {
	mut out := []f64{cap: m.param_count()}
	for layer in m.layers {
		for v in layer.weight.to_array() {
			out << v
		}
		for v in layer.bias.to_array() {
			out << v
		}
	}
	return out
}

fn (mut m PinnModel) set_flat_params(theta []f64) ! {
	mut offset := 0
	for mut layer in m.layers {
		wn := layer.weight.size
		bn := layer.bias.size
		layer.weight = vtl.from_array(theta[offset..offset + wn], layer.weight.shape)!
		offset += wn
		layer.bias = vtl.from_array(theta[offset..offset + bn], layer.bias.shape)!
		offset += bn
	}
}

fn flatten_grads(params []PinnVarLayer) []f64 {
	mut g := []f64{}
	for layer in params {
		for v in layer.w.grad.to_array() {
			g << v
		}
		for v in layer.b.grad.to_array() {
			g << v
		}
	}
	return g
}

struct AdamFlatState {
	lr    f64
	beta1 f64 = 0.9
	beta2 f64 = 0.999
	eps   f64 = 1e-8
mut:
	t  int
	m1 []f64
	m2 []f64
}

fn new_adam_flat_state(n int, lr f64) AdamFlatState {
	return AdamFlatState{
		lr: lr
		m1: []f64{len: n}
		m2: []f64{len: n}
	}
}

@[direct_array_access]
fn adam_update_f64(mut theta []f64, mut m1 []f64, mut m2 []f64, grad []f64, beta1 f64, beta2 f64, inv_b1 f64, inv_b2 f64, lr f64, eps f64) {
	n := theta.len
	b1_v := simd.splat_f64x4(beta1)
	om_b1 := simd.splat_f64x4(1.0 - beta1)
	b2_v := simd.splat_f64x4(beta2)
	om_b2 := simd.splat_f64x4(1.0 - beta2)
	ib1_v := simd.splat_f64x4(inv_b1)
	ib2_v := simd.splat_f64x4(inv_b2)
	lr_v := simd.splat_f64x4(lr)
	eps_v := simd.splat_f64x4(eps)
	mut i := 0
	for ; i + 4 <= n; i += 4 {
		g := simd.load_f64x4_at(grad, i)
		m1_new := simd.load_f64x4_at(m1, i).mul_add(b1_v, om_b1 * g)
		m2_new := simd.load_f64x4_at(m2, i).mul_add(b2_v, om_b2 * (g * g))
		m1_new.store_at(mut m1, i)
		m2_new.store_at(mut m2, i)
		m_hat := m1_new * ib1_v
		v_hat := m2_new * ib2_v
		th := simd.load_f64x4_at(theta, i)
		(th - lr_v * m_hat / (v_hat.sqrt() + eps_v)).store_at(mut theta, i)
	}
	for ; i < n; i++ {
		g := grad[i]
		m1[i] = beta1 * m1[i] + (1.0 - beta1) * g
		m2[i] = beta2 * m2[i] + (1.0 - beta2) * g * g
		m_hat := m1[i] * inv_b1
		v_hat := m2[i] * inv_b2
		theta[i] -= lr * m_hat / (math.sqrt(v_hat) + eps)
	}
}

fn (mut s AdamFlatState) step(mut theta []f64, grad []f64) {
	s.t++
	inv_b1 := 1.0 / (1.0 - math.pow(s.beta1, f64(s.t)))
	inv_b2 := 1.0 / (1.0 - math.pow(s.beta2, f64(s.t)))
	adam_update_f64(mut theta, mut s.m1, mut s.m2, grad, s.beta1, s.beta2, inv_b1, inv_b2,
		s.lr, s.eps)
}

struct LbfgsState {
	m int
mut:
	s_hist   [][]f64
	y_hist   [][]f64
	rho_hist []f64
}

@[direct_array_access]
fn dot_f64(a []f64, b []f64) f64 {
	n := a.len
	mut acc_v := simd.splat_f64x4(0.0)
	mut i := 0
	for ; i + 4 <= n; i += 4 {
		acc_v = simd.load_f64x4_at(a, i).mul_add(simd.load_f64x4_at(b, i), acc_v)
	}
	mut acc := acc_v.sum()
	for ; i < n; i++ {
		acc += a[i] * b[i]
	}
	return acc
}

@[direct_array_access]
fn axpy_f64(mut dst []f64, scale f64, src []f64) {
	n := dst.len
	s_v := simd.splat_f64x4(scale)
	mut i := 0
	for ; i + 4 <= n; i += 4 {
		d := simd.load_f64x4_at(dst, i)
		x := simd.load_f64x4_at(src, i)
		x.mul_add(s_v, d).store_at(mut dst, i)
	}
	for ; i < n; i++ {
		dst[i] += scale * src[i]
	}
}

@[direct_array_access]
fn scale_into_f64(mut dst []f64, scale f64, src []f64) {
	n := dst.len
	s_v := simd.splat_f64x4(scale)
	mut i := 0
	for ; i + 4 <= n; i += 4 {
		(s_v * simd.load_f64x4_at(src, i)).store_at(mut dst, i)
	}
	for ; i < n; i++ {
		dst[i] = scale * src[i]
	}
}

@[direct_array_access]
fn negate_in_place_f64(mut dst []f64) {
	n := dst.len
	mut i := 0
	for ; i + 4 <= n; i += 4 {
		simd.load_f64x4_at(dst, i).neg().store_at(mut dst, i)
	}
	for ; i < n; i++ {
		dst[i] = -dst[i]
	}
}

fn (l &LbfgsState) direction(grad []f64) []f64 {
	mut q := grad.clone()
	k := l.s_hist.len
	if k == 0 {
		negate_in_place_f64(mut q)
		return q
	}
	mut alpha := []f64{len: k}
	for i := k - 1; i >= 0; i-- {
		alpha[i] = l.rho_hist[i] * dot_f64(l.s_hist[i], q)
		axpy_f64(mut q, -alpha[i], l.y_hist[i])
	}
	last_s := l.s_hist[k - 1]
	last_y := l.y_hist[k - 1]
	yy := dot_f64(last_y, last_y)
	gamma := if yy > 1e-20 { dot_f64(last_s, last_y) / yy } else { 1.0 }
	mut r := []f64{len: q.len}
	scale_into_f64(mut r, gamma, q)
	for i in 0 .. k {
		beta := l.rho_hist[i] * dot_f64(l.y_hist[i], r)
		coeff := alpha[i] - beta
		axpy_f64(mut r, coeff, l.s_hist[i])
	}
	negate_in_place_f64(mut r)
	return r
}

fn (mut l LbfgsState) push(s_vec []f64, y_vec []f64) {
	sy := dot_f64(s_vec, y_vec)
	if sy <= 1e-16 {
		return
	}
	if l.s_hist.len >= l.m {
		l.s_hist.delete(0)
		l.y_hist.delete(0)
		l.rho_hist.delete(0)
	}
	l.s_hist << s_vec
	l.y_hist << y_vec
	l.rho_hist << 1.0 / sy
}

// solve_poisson_1d solves `-u''(x) = rhs_fn(x)` on `[x_min, x_max]` with Dirichlet
// boundary conditions `u(x_min) = bc_left`, `u(x_max) = bc_right`.
pub fn solve_poisson_1d(rhs_fn fn (f64) f64, x_min f64, x_max f64, bc_left f64, bc_right f64, cfg PinnConfig) !(PinnModel, PinnTrainResult) {
	validate_pinn_config(cfg)!
	if !math.is_finite(x_min) || !math.is_finite(x_max) || x_max <= x_min {
		return error('pinn.solve_poisson_1d: require finite x_min < x_max')
	}
	if !math.is_finite(bc_left) || !math.is_finite(bc_right) {
		return error('pinn.solve_poisson_1d: boundary values must be finite')
	}

	mut model := new_pinn_model(1, cfg.hidden_dims, cfg.activation, cfg.seed)!
	n_col := cfg.n_collocation
	mut col_x := []f64{len: n_col}
	mut rhs_vals := []f64{len: n_col}
	for i in 0 .. n_col {
		frac := f64(i + 1) / f64(n_col + 1)
		x := x_min + frac * (x_max - x_min)
		col_x[i] = x
		fx := rhs_fn(x)
		if !math.is_finite(fx) {
			return error('pinn.solve_poisson_1d: non-finite RHS value at x=${x}')
		}
		rhs_vals[i] = fx
	}
	x_col_tensor := vtl.from_array(col_x, [n_col, 1])!
	rhs_tensor := vtl.from_array(rhs_vals, [n_col, 1])!
	x_bc_tensor := vtl.from_array([x_min, x_max], [2, 1])!
	u_bc_tensor := vtl.from_array([bc_left, bc_right], [2, 1])!

	eval_poisson := fn [x_col_tensor, rhs_tensor, x_bc_tensor, u_bc_tensor, cfg] (mut m PinnModel, with_grad bool) !(f64, f64, f64, []f64) {
		mut ctx := autograd.ctx[f64]()
		ctx.no_grad = !with_grad
		params := m.attach_params(ctx)
		_, _, u_xx := m.forward_with_derivatives(ctx, x_col_tensor, params, 0)!
		rhs_var := ctx.variable(rhs_tensor, requires_grad: false)
		res_pde := u_xx.add(rhs_var)!
		loss_pde := res_pde.multiply(res_pde)!.mean()!

		x_bc_var := ctx.variable(x_bc_tensor, requires_grad: false)
		u_bc_pred := m.forward_var(ctx, x_bc_var, params)!
		u_bc_tgt := ctx.variable(u_bc_tensor, requires_grad: false)
		diff_bc := u_bc_pred.subtract(u_bc_tgt)!
		loss_bc := diff_bc.multiply(diff_bc)!.mean()!

		bc_w := ctx.variable(vtl.from_1d([cfg.bc_weight])!, requires_grad: false)
		mut total := loss_pde.add(bc_w.multiply(loss_bc)!)!
		lp := loss_pde.value.get_nth(0)
		lb := loss_bc.value.get_nth(0)
		lt := total.value.get_nth(0)
		if with_grad {
			total.backprop()!
			return lt, lp, lb, flatten_grads(params)
		}
		return lt, lp, lb, []f64{}
	}

	return train_pinn_loop(mut model, cfg, eval_poisson)
}

// solve_heat_1d solves `u_t - alpha * u_xx = 0` on `[0, 1] x [0, t_end]`
// with Dirichlet boundary conditions `bc_left`, `bc_right` and initial condition `ic_fn`.
pub fn solve_heat_1d(alpha f64, t_end f64, ic_fn fn (f64) f64, bc_left f64, bc_right f64, cfg PinnConfig) !(PinnModel, PinnTrainResult) {
	validate_pinn_config(cfg)!
	if !math.is_finite(alpha) || alpha <= 0.0 {
		return error('pinn.solve_heat_1d: alpha must be positive and finite')
	}
	if !math.is_finite(t_end) || t_end <= 0.0 {
		return error('pinn.solve_heat_1d: t_end must be positive and finite')
	}
	if !math.is_finite(bc_left) || !math.is_finite(bc_right) {
		return error('pinn.solve_heat_1d: boundary values must be finite')
	}

	mut model := new_pinn_model(2, cfg.hidden_dims, cfg.activation, cfg.seed)!
	mut rng := dist.RNG.new(cfg.seed ^ u64(0x9e3779b97f4a7c15))

	// Stratified interior collocation grid in [0, 1] x [0, t_end].
	n_x := int(math.max(4, math.sqrt(f64(cfg.n_collocation))))
	n_t := int(math.max(4, (cfg.n_collocation + n_x - 1) / n_x))
	mut col_xt := []f64{cap: n_x * n_t * 2}
	for ix in 0 .. n_x {
		for it in 0 .. n_t {
			x := (f64(ix) + 0.25 + 0.5 * rng.uniform()) / f64(n_x)
			t := (f64(it) + 0.25 + 0.5 * rng.uniform()) / f64(n_t) * t_end
			col_xt << x
			col_xt << t
		}
	}
	n_col_actual := col_xt.len / 2
	col_tensor := vtl.from_array(col_xt, [n_col_actual, 2])!

	// Boundary points at x = 0 and x = 1 across t in [0, t_end].
	n_b := cfg.n_boundary
	mut bc_xt := []f64{cap: n_b * 2 * 2}
	mut bc_vals := []f64{cap: n_b * 2}
	for i in 0 .. n_b {
		t := f64(i) / f64(if n_b > 1 { n_b - 1 } else { 1 }) * t_end
		bc_xt << 0.0
		bc_xt << t
		bc_vals << bc_left
		bc_xt << 1.0
		bc_xt << t
		bc_vals << bc_right
	}
	bc_xt_tensor := vtl.from_array(bc_xt, [n_b * 2, 2])!
	bc_u_tensor := vtl.from_array(bc_vals, [n_b * 2, 1])!

	// Initial condition points at t = 0 across x in [0, 1].
	mut ic_xt := []f64{cap: n_b * 2}
	mut ic_vals := []f64{cap: n_b}
	for i in 0 .. n_b {
		x := f64(i) / f64(if n_b > 1 { n_b - 1 } else { 1 })
		val := ic_fn(x)
		if !math.is_finite(val) {
			return error('pinn.solve_heat_1d: non-finite initial condition at x=${x}')
		}
		ic_xt << x
		ic_xt << 0.0
		ic_vals << val
	}
	ic_xt_tensor := vtl.from_array(ic_xt, [n_b, 2])!
	ic_u_tensor := vtl.from_array(ic_vals, [n_b, 1])!

	eval_heat := fn [col_tensor, bc_xt_tensor, bc_u_tensor, ic_xt_tensor, ic_u_tensor, alpha, cfg] (mut m PinnModel, with_grad bool) !(f64, f64, f64, []f64) {
		mut ctx := autograd.ctx[f64]()
		ctx.no_grad = !with_grad
		params := m.attach_params(ctx)

		_, _, u_xx := m.forward_with_derivatives(ctx, col_tensor, params, 0)!
		_, u_t, _ := m.forward_with_derivatives(ctx, col_tensor, params, 1)!
		alpha_var := ctx.variable(vtl.full(u_xx.value.shape, alpha), requires_grad: false)
		res_pde := u_t.subtract(alpha_var.multiply(u_xx)!)!
		loss_pde := res_pde.multiply(res_pde)!.mean()!

		u_bc_pred := m.forward_var(ctx, ctx.variable(bc_xt_tensor, requires_grad: false),
			params)!
		diff_bc := u_bc_pred.subtract(ctx.variable(bc_u_tensor, requires_grad: false))!
		loss_bc := diff_bc.multiply(diff_bc)!.mean()!

		u_ic_pred := m.forward_var(ctx, ctx.variable(ic_xt_tensor, requires_grad: false),
			params)!
		diff_ic := u_ic_pred.subtract(ctx.variable(ic_u_tensor, requires_grad: false))!
		loss_ic := diff_ic.multiply(diff_ic)!.mean()!

		bc_w := ctx.variable(vtl.from_1d([cfg.bc_weight])!, requires_grad: false)
		ic_w := ctx.variable(vtl.from_1d([cfg.ic_weight])!, requires_grad: false)
		mut total := loss_pde.add(bc_w.multiply(loss_bc)!)!.add(ic_w.multiply(loss_ic)!)!
		lp := loss_pde.value.get_nth(0)
		lb := loss_bc.value.get_nth(0) + loss_ic.value.get_nth(0)
		lt := total.value.get_nth(0)
		if with_grad {
			total.backprop()!
			return lt, lp, lb, flatten_grads(params)
		}
		return lt, lp, lb, []f64{}
	}

	return train_pinn_loop(mut model, cfg, eval_heat)
}

type PinnEvalFn = fn (mut m PinnModel, with_grad bool) !(f64, f64, f64, []f64)

fn train_pinn_loop(mut model PinnModel, cfg PinnConfig, eval_fn PinnEvalFn) !(PinnModel, PinnTrainResult) {
	mut theta := model.flatten_params()
	mut history := []f64{cap: cfg.epochs}
	mut last_total := 0.0
	mut last_pde := 0.0
	mut last_bc := 0.0

	match cfg.optimizer {
		.adam {
			mut adam := new_adam_flat_state(theta.len, cfg.learning_rate)
			for _ in 0 .. cfg.epochs {
				lt, lp, lb, grad := eval_fn(mut model, true)!
				last_total = lt
				last_pde = lp
				last_bc = lb
				history << lt
				adam.step(mut theta, grad)
				model.set_flat_params(theta)!
			}
		}
		.lbfgs {
			// Short Adam warm-start (20% of epochs, capped at 40) stabilizes L-BFGS curvature.
			warmup := int(math.min(40, cfg.epochs / 5))
			mut adam := new_adam_flat_state(theta.len, cfg.learning_rate)
			for _ in 0 .. warmup {
				lt, lp, lb, grad := eval_fn(mut model, true)!
				last_total = lt
				last_pde = lp
				last_bc = lb
				history << lt
				adam.step(mut theta, grad)
				model.set_flat_params(theta)!
			}
			mut lbfgs := LbfgsState{
				m: cfg.lbfgs_history
			}
			mut lt, mut lp, mut lb, mut grad := eval_fn(mut model, true)!
			for _ in warmup .. cfg.epochs {
				last_total = lt
				last_pde = lp
				last_bc = lb
				history << lt
				dir := lbfgs.direction(grad)
				slope := dot_f64(grad, dir)
				mut step := 1.0
				mut accepted := false
				mut next_theta := theta.clone()
				for _ in 0 .. 15 {
					for i in 0 .. theta.len {
						next_theta[i] = theta[i] + step * dir[i]
					}
					model.set_flat_params(next_theta)!
					cand_lt, _, _, _ := eval_fn(mut model, false)!
					if math.is_finite(cand_lt) && cand_lt <= lt + 1e-4 * step * slope {
						accepted = true
						break
					}
					step *= 0.5
				}
				if !accepted {
					// Fallback small gradient step if curvature stalled.
					for i in 0 .. theta.len {
						next_theta[i] = theta[i] - 1e-3 * grad[i]
					}
					model.set_flat_params(next_theta)!
				}
				next_lt, next_lp, next_lb, next_grad := eval_fn(mut model, true)!
				mut s_vec := []f64{len: theta.len}
				mut y_vec := []f64{len: theta.len}
				for i in 0 .. theta.len {
					s_vec[i] = next_theta[i] - theta[i]
					y_vec[i] = next_grad[i] - grad[i]
				}
				lbfgs.push(s_vec, y_vec)
				theta = next_theta.clone()
				lt = next_lt
				lp = next_lp
				lb = next_lb
				grad = next_grad.clone()
				last_total = lt
				last_pde = lp
				last_bc = lb
			}
		}
	}

	return model, PinnTrainResult{
		final_loss:   last_total
		pde_loss:     last_pde
		bc_loss:      last_bc
		ic_loss:      0.0
		loss_history: history
		epochs_run:   history.len
	}
}

// relative_l2_error computes `||pred - exact||_2 / ||exact||_2` on discrete samples.
pub fn relative_l2_error(pred []f64, exact []f64) !f64 {
	if pred.len == 0 || pred.len != exact.len {
		return error('pinn.relative_l2_error: arrays must be non-empty and of equal length')
	}
	for i in 0 .. pred.len {
		if !math.is_finite(pred[i]) || !math.is_finite(exact[i]) {
			return error('pinn.relative_l2_error: inputs must be finite')
		}
	}
	num, den := l2_error_sums_f64(pred, exact)
	if den == 0.0 {
		return math.sqrt(num / f64(pred.len))
	}
	return math.sqrt(num / den)
}

@[direct_array_access]
fn l2_error_sums_f64(pred []f64, exact []f64) (f64, f64) {
	n := pred.len
	mut num_v := simd.splat_f64x4(0.0)
	mut den_v := simd.splat_f64x4(0.0)
	mut i := 0
	for ; i + 4 <= n; i += 4 {
		p := simd.load_f64x4_at(pred, i)
		e := simd.load_f64x4_at(exact, i)
		d := p - e
		num_v = d.mul_add(d, num_v)
		den_v = e.mul_add(e, den_v)
	}
	mut num := num_v.sum()
	mut den := den_v.sum()
	for ; i < n; i++ {
		d := pred[i] - exact[i]
		num += d * d
		den += exact[i] * exact[i]
	}
	return num, den
}
