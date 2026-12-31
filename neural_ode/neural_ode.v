module neural_ode

import math
import simd
import vsl.dist
import vsl.ode
import vtl

// NeuralOdeConfig configures the continuous-depth vector field and `vsl.ode.solve_rk45` solver.
@[params]
pub struct NeuralOdeConfig {
pub:
	state_dim      int = 1
	hidden_dim     int = 8
	time_dependent bool
	abs_tol        f64 = 1e-8
	rel_tol        f64 = 1e-6
	max_steps      int = 20000
	seed           u64 = 7
}

// NeuralOdeTrainConfig configures Adam trajectory training via continuous adjoint sensitivity.
@[params]
pub struct NeuralOdeTrainConfig {
pub:
	learning_rate f64 = 0.02
	epochs        int = 150
}

// NeuralOdeTrajectory holds the integrated state trajectory returned by `vsl.ode.solve_rk45`.
pub struct NeuralOdeTrajectory {
pub:
	t_final        f64
	y_final        []f64
	sampled_times  []f64
	sampled_states [][]f64
	n_calls        int
	n_steps        int
}

// AdjointSensitivity holds gradients of a terminal scalar loss w.r.t. initial state and weights.
pub struct AdjointSensitivity {
pub:
	y_final    []f64
	grad_y0    []f64
	grad_theta []f64
	n_calls    int
}

// NeuralOde pairs a `vtl.Tensor`-backed vector field `f_theta(t, y)` with `vsl.ode.solve_rk45`.
pub struct NeuralOde {
pub:
	state_dim      int
	hidden_dim     int
	time_dependent bool
	abs_tol        f64
	rel_tol        f64
	max_steps      int
pub mut:
	w1 &vtl.Tensor[f64]
	b1 &vtl.Tensor[f64]
	w2 &vtl.Tensor[f64]
	b2 &vtl.Tensor[f64]
}

// new_neural_ode constructs a `NeuralOde` with Xavier-scaled weights seeded by `vsl.dist.RNG`.
pub fn new_neural_ode(cfg NeuralOdeConfig) !NeuralOde {
	if cfg.state_dim <= 0 || cfg.state_dim > 64 {
		return error('neural_ode: state_dim (${cfg.state_dim}) must be in 1..64')
	}
	if cfg.hidden_dim <= 0 || cfg.hidden_dim > 512 {
		return error('neural_ode: hidden_dim (${cfg.hidden_dim}) must be in 1..512')
	}
	if !math.is_finite(cfg.abs_tol) || cfg.abs_tol <= 0.0 || !math.is_finite(cfg.rel_tol)
		|| cfg.rel_tol <= 0.0 {
		return error('neural_ode: tolerances must be positive and finite')
	}
	if cfg.max_steps <= 0 {
		return error('neural_ode: max_steps must be positive')
	}
	in_dim := if cfg.time_dependent { cfg.state_dim + 1 } else { cfg.state_dim }
	mut rng := dist.RNG.new(cfg.seed)
	scale1 := math.sqrt(2.0 / f64(in_dim + cfg.hidden_dim)) * 0.5
	scale2 := math.sqrt(2.0 / f64(cfg.hidden_dim + cfg.state_dim)) * 0.5

	mut w1_arr := []f64{len: in_dim * cfg.hidden_dim}
	for i in 0 .. w1_arr.len {
		w1_arr[i] = rng.normal() * scale1
	}
	mut w2_arr := []f64{len: cfg.hidden_dim * cfg.state_dim}
	for i in 0 .. w2_arr.len {
		w2_arr[i] = rng.normal() * scale2
	}
	return NeuralOde{
		state_dim:      cfg.state_dim
		hidden_dim:     cfg.hidden_dim
		time_dependent: cfg.time_dependent
		abs_tol:        cfg.abs_tol
		rel_tol:        cfg.rel_tol
		max_steps:      cfg.max_steps
		w1:             vtl.from_array(w1_arr, [in_dim, cfg.hidden_dim])!
		b1:             vtl.zeros[f64]([1, cfg.hidden_dim])
		w2:             vtl.from_array(w2_arr, [cfg.hidden_dim, cfg.state_dim])!
		b2:             vtl.zeros[f64]([1, cfg.state_dim])
	}
}

// param_count returns the total number of trainable scalar parameters in the vector field.
pub fn (n &NeuralOde) param_count() int {
	return n.w1.size + n.b1.size + n.w2.size + n.b2.size
}

// flatten_params returns all vector-field parameters in canonical order `[w1, b1, w2, b2]`.
pub fn (n &NeuralOde) flatten_params() []f64 {
	mut out := []f64{cap: n.param_count()}
	for v in n.w1.to_array() {
		out << v
	}
	for v in n.b1.to_array() {
		out << v
	}
	for v in n.w2.to_array() {
		out << v
	}
	for v in n.b2.to_array() {
		out << v
	}
	return out
}

// set_params updates vector-field weights from a flat parameter slice.
pub fn (mut n NeuralOde) set_params(theta []f64) ! {
	expected := n.param_count()
	if theta.len != expected {
		return error('neural_ode.set_params: expected ${expected} parameters, got ${theta.len}')
	}
	for v in theta {
		if !math.is_finite(v) {
			return error('neural_ode.set_params: parameters must be finite')
		}
	}
	mut off := 0
	n.w1 = vtl.from_array(theta[off..off + n.w1.size], n.w1.shape)!
	off += n.w1.size
	n.b1 = vtl.from_array(theta[off..off + n.b1.size], n.b1.shape)!
	off += n.b1.size
	n.w2 = vtl.from_array(theta[off..off + n.w2.size], n.w2.shape)!
	off += n.w2.size
	n.b2 = vtl.from_array(theta[off..off + n.b2.size], n.b2.shape)!
}

fn (n &NeuralOde) pack_function_params() []f64 {
	weights := n.flatten_params()
	mut packed := []f64{cap: 3 + weights.len}
	packed << f64(n.state_dim)
	packed << f64(n.hidden_dim)
	packed << if n.time_dependent { 1.0 } else { 0.0 }
	for v in weights {
		packed << v
	}
	return packed
}

// neural_ode_rhs_into evaluates f_theta(t, y) = W2^T tanh(W1^T [y(,t)] + b1) + b2
// into caller-provided `hidden` and `dy` buffers with zero heap allocations.
@[direct_array_access]
fn neural_ode_rhs_into(t f64, state []f64, params []f64, mut hidden []f64, mut dy []f64) {
	d := int(params[0])
	h := int(params[1])
	time_dep := params[2] > 0.5
	in_dim := if time_dep { d + 1 } else { d }
	mut off := 3
	w1_off := off
	off += in_dim * h
	b1_off := off
	off += h
	w2_off := off
	off += h * d
	b2_off := off

	for j in 0 .. h {
		mut acc := params[b1_off + j]
		for i in 0 .. d {
			acc += state[i] * params[w1_off + i * h + j]
		}
		if time_dep {
			acc += t * params[w1_off + d * h + j]
		}
		hidden[j] = math.tanh(acc)
	}

	for k in 0 .. d {
		mut acc := params[b2_off + k]
		for j in 0 .. h {
			acc += hidden[j] * params[w2_off + j * d + k]
		}
		dy[k] = acc
	}
}

// Pure `vsl.ode.ODEFunction` evaluating f_theta(t, y) = W2^T tanh(W1^T [y(,t)] + b1) + b2.
fn neural_ode_rhs(t f64, state []f64, params []f64) []f64 {
	d := int(params[0])
	h := int(params[1])
	mut hidden := []f64{len: h}
	mut dy := []f64{len: d}
	neural_ode_rhs_into(t, state, params, mut hidden, mut dy)
	return dy
}

// Pure augmented adjoint `vsl.ode.ODEFunction` using exact analytical VJP for
// f_theta(t, y) = W2^T tanh(W1^T [y(,t)] + b1) + b2:
//   dy/dt     =  f_theta(t, y)
//   da/dt     = -a^T (df/dy)
//   dg_th/dt  = -a^T (df/dtheta)
@[direct_array_access]
fn neural_ode_adjoint_rhs(t f64, aug []f64, params []f64) []f64 {
	d := int(params[0])
	h := int(params[1])
	time_dep := params[2] > 0.5
	in_dim := if time_dep { d + 1 } else { d }
	mut off := 3
	w1_len := in_dim * h
	w1_off := off
	off += w1_len
	b1_off := off
	off += h
	w2_len := h * d
	w2_off := off
	off += w2_len
	b2_off := off

	total_theta := w1_len + h + w2_len + d
	rhs_y_off := d
	rhs_w1_off := 2 * d
	rhs_b1_off := rhs_w1_off + w1_len
	rhs_w2_off := rhs_b1_off + h
	rhs_b2_off := rhs_w2_off + w2_len
	mut rhs := []f64{len: 2 * d + total_theta}

	// Forward pass: h1 = tanh(in * W1 + b1)
	mut h1 := []f64{len: h}
	for j in 0 .. h {
		mut acc := params[b1_off + j]
		for i in 0 .. d {
			acc += aug[i] * params[w1_off + i * h + j]
		}
		if time_dep {
			acc += t * params[w1_off + d * h + j]
		}
		h1[j] = math.tanh(acc)
	}

	// Output f = h1 * W2 + b2, stored in rhs[0..d].
	// Also write -dL/db2 = -a and -dL/dW2 = -h1^T * a.
	for k in 0 .. d {
		mut acc := params[b2_off + k]
		for j in 0 .. h {
			acc += h1[j] * params[w2_off + j * d + k]
		}
		rhs[k] = acc
		rhs[rhs_b2_off + k] = -aug[d + k]
	}

	// Backward pass through W2, tanh, W1.
	mut dz1 := []f64{len: h}
	for j in 0 .. h {
		hj := h1[j]
		w2_row := w2_off + j * d
		rw2_row := rhs_w2_off + j * d
		mut dh1 := 0.0
		for k in 0 .. d {
			ak := aug[d + k]
			rhs[rw2_row + k] = -(hj * ak)
			dh1 += params[w2_row + k] * ak
		}
		dz := dh1 * (1.0 - hj * hj)
		dz1[j] = dz
		rhs[rhs_b1_off + j] = -dz
	}

	// -dL/dy and -dL/dW1 (state rows)
	for i in 0 .. d {
		yi := aug[i]
		w1_row := w1_off + i * h
		rw1_row := rhs_w1_off + i * h
		mut gy := 0.0
		for j in 0 .. h {
			dz := dz1[j]
			rhs[rw1_row + j] = -(yi * dz)
			gy += params[w1_row + j] * dz
		}
		rhs[rhs_y_off + i] = -gy
	}

	// -dL/dW1 (time row, if time-dependent)
	if time_dep {
		rw1_row := rhs_w1_off + d * h
		for j in 0 .. h {
			rhs[rw1_row + j] = -(t * dz1[j])
		}
	}

	return rhs
}

// eval_rhs evaluates the vector field `f_theta(t, y)` at a single state `y`.
pub fn (n &NeuralOde) eval_rhs(t f64, y []f64) ![]f64 {
	if y.len != n.state_dim {
		return error('neural_ode.eval_rhs: expected state_dim ${n.state_dim}, got ${y.len}')
	}
	if !math.is_finite(t) {
		return error('neural_ode.eval_rhs: t must be finite')
	}
	for v in y {
		if !math.is_finite(v) {
			return error('neural_ode.eval_rhs: state must be finite')
		}
	}
	return neural_ode_rhs(t, y, n.pack_function_params())
}

// forward integrates the Neural ODE from `t_start` to `t_end` using `vsl.ode.solve_rk45`.
pub fn (n &NeuralOde) forward(y0 []f64, t_start f64, t_end f64, output_times []f64) !NeuralOdeTrajectory {
	if y0.len != n.state_dim {
		return error('neural_ode.forward: expected state_dim ${n.state_dim}, got ${y0.len}')
	}
	if !math.is_finite(t_start) || !math.is_finite(t_end) {
		return error('neural_ode.forward: t_start and t_end must be finite')
	}
	res := ode.solve_rk45(neural_ode_rhs, ode.RK45Params{
		t_start:         t_start
		t_end:           t_end
		initial_state:   y0
		function_params: n.pack_function_params()
		output_times:    output_times
		abs_tol:         n.abs_tol
		rel_tol:         n.rel_tol
		max_steps:       n.max_steps
	})!
	if res.status != .converged {
		return error('neural_ode.forward: RK45 did not converge (status=${res.status})')
	}
	return NeuralOdeTrajectory{
		t_final:        res.t
		y_final:        res.state
		sampled_times:  res.sampled_times
		sampled_states: res.sampled_states
		n_calls:        res.n_calls
		n_steps:        res.n_steps
	}
}

@[direct_array_access]
fn rk4_stage_f64(mut tmp []f64, y []f64, k []f64, scale f64) {
	n := y.len
	s_v := simd.splat_f64x4(scale)
	mut i := 0
	for ; i + 4 <= n; i += 4 {
		yv := simd.load_f64x4_at(y, i)
		kv := simd.load_f64x4_at(k, i)
		kv.mul_add(s_v, yv).store_at(mut tmp, i)
	}
	for ; i < n; i++ {
		tmp[i] = y[i] + scale * k[i]
	}
}

@[direct_array_access]
fn rk4_update_f64(mut y []f64, k1 []f64, k2 []f64, k3 []f64, k4 []f64, h6 f64) {
	n := y.len
	two := simd.splat_f64x4(2.0)
	h6_v := simd.splat_f64x4(h6)
	mut i := 0
	for ; i + 4 <= n; i += 4 {
		yv := simd.load_f64x4_at(y, i)
		v1 := simd.load_f64x4_at(k1, i)
		v2 := simd.load_f64x4_at(k2, i)
		v3 := simd.load_f64x4_at(k3, i)
		v4 := simd.load_f64x4_at(k4, i)
		(v1 + (v2 + v3) * two + v4).mul_add(h6_v, yv).store_at(mut y, i)
	}
	for ; i < n; i++ {
		y[i] += h6 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i])
	}
}

@[direct_array_access]
fn add_inplace_f64(mut dst []f64, src []f64) {
	n := dst.len
	mut i := 0
	for ; i + 4 <= n; i += 4 {
		(simd.load_f64x4_at(dst, i) + simd.load_f64x4_at(src, i)).store_at(mut dst, i)
	}
	for ; i < n; i++ {
		dst[i] += src[i]
	}
}

@[direct_array_access]
fn adam_step_f64(mut theta []f64, mut m1 []f64, mut m2 []f64, grad []f64, beta1 f64, beta2 f64, inv_b1 f64, inv_b2 f64, lr f64, eps f64) {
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
		th := simd.load_f64x4_at(theta, i)
		(th - lr_v * (m1_new * ib1_v) / ((m2_new * ib2_v).sqrt() + eps_v)).store_at(mut theta,
			i)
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

// forward_rk4 integrates the Neural ODE using fixed-step classical 4th-order Runge-Kutta.
pub fn (n &NeuralOde) forward_rk4(y0 []f64, t_start f64, t_end f64, n_steps int) ![]f64 {
	if y0.len != n.state_dim {
		return error('neural_ode.forward_rk4: expected state_dim ${n.state_dim}, got ${y0.len}')
	}
	if n_steps <= 0 {
		return error('neural_ode.forward_rk4: n_steps must be positive')
	}
	if !math.is_finite(t_start) || !math.is_finite(t_end) {
		return error('neural_ode.forward_rk4: t_start and t_end must be finite')
	}
	params := n.pack_function_params()
	h := (t_end - t_start) / f64(n_steps)
	mut y := y0.clone()
	mut t := t_start
	mut tmp := []f64{len: n.state_dim}
	mut hidden := []f64{len: n.hidden_dim}
	mut k1 := []f64{len: n.state_dim}
	mut k2 := []f64{len: n.state_dim}
	mut k3 := []f64{len: n.state_dim}
	mut k4 := []f64{len: n.state_dim}
	for _ in 0 .. n_steps {
		neural_ode_rhs_into(t, y, params, mut hidden, mut k1)
		rk4_stage_f64(mut tmp, y, k1, 0.5 * h)
		neural_ode_rhs_into(t + 0.5 * h, tmp, params, mut hidden, mut k2)
		rk4_stage_f64(mut tmp, y, k2, 0.5 * h)
		neural_ode_rhs_into(t + 0.5 * h, tmp, params, mut hidden, mut k3)
		rk4_stage_f64(mut tmp, y, k3, h)
		neural_ode_rhs_into(t + h, tmp, params, mut hidden, mut k4)
		rk4_update_f64(mut y, k1, k2, k3, k4, h / 6.0)
		t += h
	}
	return y
}

fn (n &NeuralOde) adjoint_gradients_from_forward(fwd NeuralOdeTrajectory, t_start f64, t_end f64, dloss_dy1 []f64, params []f64) !AdjointSensitivity {
	n_params := n.param_count()
	if t_start == t_end {
		return AdjointSensitivity{
			y_final:    fwd.y_final
			grad_y0:    dloss_dy1.clone()
			grad_theta: []f64{len: n_params}
			n_calls:    fwd.n_calls
		}
	}

	mut aug0 := []f64{len: 2 * n.state_dim + n_params}
	for i, v in fwd.y_final {
		aug0[i] = v
	}
	for i, v in dloss_dy1 {
		aug0[n.state_dim + i] = v
	}

	bwd := ode.solve_rk45(neural_ode_adjoint_rhs, ode.RK45Params{
		t_start:         t_end
		t_end:           t_start
		initial_state:   aug0
		function_params: params
		abs_tol:         n.abs_tol
		rel_tol:         n.rel_tol
		max_steps:       n.max_steps
	})!
	if bwd.status != .converged {
		return error('neural_ode.adjoint_gradients: backward RK45 did not converge (status=${bwd.status})')
	}
	return AdjointSensitivity{
		y_final:    fwd.y_final
		grad_y0:    bwd.state[n.state_dim..2 * n.state_dim].clone()
		grad_theta: bwd.state[2 * n.state_dim..2 * n.state_dim + n_params].clone()
		n_calls:    fwd.n_calls + bwd.n_calls
	}
}

// adjoint_gradients computes exact continuous-time gradients `(dL/dy0, dL/dtheta)`
// by solving the augmented adjoint ODE backward via `vsl.ode.solve_rk45` with an exact analytical VJP.
pub fn (n &NeuralOde) adjoint_gradients(y0 []f64, t_start f64, t_end f64, dloss_dy1 []f64) !AdjointSensitivity {
	if y0.len != n.state_dim || dloss_dy1.len != n.state_dim {
		return error('neural_ode.adjoint_gradients: state_dim mismatch')
	}
	for v in dloss_dy1 {
		if !math.is_finite(v) {
			return error('neural_ode.adjoint_gradients: dloss_dy1 must be finite')
		}
	}
	fwd := n.forward(y0, t_start, t_end, []f64{})!
	return n.adjoint_gradients_from_forward(fwd, t_start, t_end, dloss_dy1, n.pack_function_params())
}

// fit trains the Neural ODE on `(y0_batch[i], t_start -> t_end) -> target_batch[i]`
// pairs using Adam updates over continuous-time adjoint gradients.
pub fn (mut n NeuralOde) fit(y0_batch [][]f64, t_start f64, t_end f64, target_batch [][]f64, cfg NeuralOdeTrainConfig) ![]f64 {
	if y0_batch.len == 0 || y0_batch.len != target_batch.len {
		return error('neural_ode.fit: batches must be non-empty and of equal length')
	}
	if !math.is_finite(cfg.learning_rate) || cfg.learning_rate <= 0.0 || cfg.epochs <= 0 {
		return error('neural_ode.fit: learning_rate and epochs must be positive')
	}
	for i in 0 .. y0_batch.len {
		if y0_batch[i].len != n.state_dim || target_batch[i].len != n.state_dim {
			return error('neural_ode.fit: sample ${i} has mismatched state_dim')
		}
	}

	mut theta := n.flatten_params()
	mut m1 := []f64{len: theta.len}
	mut m2 := []f64{len: theta.len}
	beta1 := 0.9
	beta2 := 0.999
	eps := 1e-8
	mut history := []f64{cap: cfg.epochs}
	scale := 2.0 / f64(y0_batch.len * n.state_dim)

	for epoch in 1 .. cfg.epochs + 1 {
		mut total_loss := 0.0
		mut grad_accum := []f64{len: theta.len}
		packed := n.pack_function_params()
		for b in 0 .. y0_batch.len {
			res := ode.solve_rk45(neural_ode_rhs, ode.RK45Params{
				t_start:         t_start
				t_end:           t_end
				initial_state:   y0_batch[b]
				function_params: packed
				abs_tol:         n.abs_tol
				rel_tol:         n.rel_tol
				max_steps:       n.max_steps
			})!
			if res.status != .converged {
				return error('neural_ode.forward: RK45 did not converge (status=${res.status})')
			}
			fwd := NeuralOdeTrajectory{
				t_final:        res.t
				y_final:        res.state
				sampled_times:  res.sampled_times
				sampled_states: res.sampled_states
				n_calls:        res.n_calls
				n_steps:        res.n_steps
			}
			mut dloss_dy1 := []f64{len: n.state_dim}
			for k in 0 .. n.state_dim {
				diff := fwd.y_final[k] - target_batch[b][k]
				total_loss += diff * diff
				dloss_dy1[k] = scale * diff
			}
			adj := n.adjoint_gradients_from_forward(fwd, t_start, t_end, dloss_dy1, packed)!
			add_inplace_f64(mut grad_accum, adj.grad_theta)
		}
		history << total_loss / f64(y0_batch.len * n.state_dim)

		inv_b1 := 1.0 / (1.0 - math.pow(beta1, f64(epoch)))
		inv_b2 := 1.0 / (1.0 - math.pow(beta2, f64(epoch)))
		adam_step_f64(mut theta, mut m1, mut m2, grad_accum, beta1, beta2, inv_b1, inv_b2,
			cfg.learning_rate, eps)
		n.set_params(theta)!
	}
	return history
}
