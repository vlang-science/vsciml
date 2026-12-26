module uq

import math
import simd
import sync
import vsl.dist
import vsl.la
import vtl
import vtl.autograd
import vtl.stats as vtl_stats

// LaplaceConfig configures Bayesian Gauss-Newton Laplace approximation over a feature/MLP model.
@[params]
pub struct LaplaceConfig {
pub:
	basis_degree    int = 3
	prior_precision f64 = 1e-2
	noise_std       f64 = 0.1
}

// EnsembleConfig configures a Deep Ensemble of independent `vtl.autograd` MLPs
// with optional randomized prior functions for non-collapsing OOD epistemic uncertainty.
@[params]
pub struct EnsembleConfig {
pub:
	n_models      int   = 5
	hidden_dims   []int = [16, 16]
	learning_rate f64   = 0.02
	epochs        int   = 200
	noise_std     f64   = 0.05
	prior_scale   f64   = 0.3
	seed          u64   = 101
}

// PredictionSummary holds predictive means and 1-sigma uncertainties for a query batch.
pub struct PredictionSummary {
pub:
	mean          []f64
	std           []f64
	epistemic_std []f64
}

// CalibrationReport quantifies uncertainty calibration and point accuracy on held-out targets.
pub struct CalibrationReport {
pub:
	rmse            f64
	coverage_1sigma f64
	coverage_2sigma f64
	mean_std        f64
	mean_nll        f64
}

// LaplacePosterior stores MAP parameters and Gauss-Newton inverse-Hessian covariance `Sigma`.
pub struct LaplacePosterior {
pub:
	basis_degree    int
	prior_precision f64
	noise_std       f64
	theta_map       []f64
	covariance      &la.Matrix[f64]
}

fn eval_poly_features(x f64, degree int) []f64 {
	mut feats := []f64{len: degree + 1}
	feats[0] = 1.0
	for d in 1 .. degree + 1 {
		feats[d] = feats[d - 1] * x
	}
	return feats
}

// fit_laplace_1d fits a Bayesian polynomial basis model via regularized least squares
// and computes the exact Laplace posterior covariance `Sigma = (J^T J / sigma^2 + lambda I)^(-1)`
// using `vsl.la.lstsq`.
pub fn fit_laplace_1d(xs []f64, ys []f64, cfg LaplaceConfig) !LaplacePosterior {
	if xs.len == 0 || xs.len != ys.len {
		return error('uq.fit_laplace_1d: xs and ys must be non-empty and equal length')
	}
	if cfg.basis_degree < 0 || cfg.basis_degree > 12 {
		return error('uq.fit_laplace_1d: basis_degree (${cfg.basis_degree}) must be in 0..12')
	}
	if !math.is_finite(cfg.prior_precision) || cfg.prior_precision <= 0.0 {
		return error('uq.fit_laplace_1d: prior_precision must be positive and finite')
	}
	if !math.is_finite(cfg.noise_std) || cfg.noise_std <= 0.0 {
		return error('uq.fit_laplace_1d: noise_std must be positive and finite')
	}
	for i in 0 .. xs.len {
		if !math.is_finite(xs[i]) || !math.is_finite(ys[i]) {
			return error('uq.fit_laplace_1d: inputs must be finite')
		}
	}

	n := xs.len
	p := cfg.basis_degree + 1
	inv_noise2 := 1.0 / (cfg.noise_std * cfg.noise_std)
	mut phi := la.Matrix.new[f64](n, p)
	for i, x in xs {
		feats := eval_poly_features(x, cfg.basis_degree)
		for j in 0 .. p {
			phi.set(i, j, feats[j])
		}
	}

	// Build Hessian H = (1/sigma^2) Phi^T Phi + lambda * I.
	mut hess := la.Matrix.new[f64](p, p)
	for r in 0 .. p {
		for c in 0 .. p {
			mut acc := 0.0
			for i in 0 .. n {
				acc += phi.get(i, r) * phi.get(i, c)
			}
			val := acc * inv_noise2 + if r == c { cfg.prior_precision } else { 0.0 }
			hess.set(r, c, val)
		}
	}

	// RHS = (1/sigma^2) Phi^T y, and identity matrix for Sigma = H^(-1).
	mut rhs := la.Matrix.new[f64](p, 1 + p)
	for r in 0 .. p {
		mut py := 0.0
		for i in 0 .. n {
			py += phi.get(i, r) * ys[i]
		}
		rhs.set(r, 0, py * inv_noise2)
		rhs.set(r, 1 + r, 1.0)
	}

	sol, _, _, _ := la.lstsq(hess, rhs)
	mut theta := []f64{len: p}
	mut cov := la.Matrix.new[f64](p, p)
	for r in 0 .. p {
		theta[r] = sol[r][0]
		for c in 0 .. p {
			cov.set(r, c, sol[r][1 + c])
		}
	}

	return LaplacePosterior{
		basis_degree:    cfg.basis_degree
		prior_precision: cfg.prior_precision
		noise_std:       cfg.noise_std
		theta_map:       theta
		covariance:      cov
	}
}

@[direct_array_access]
fn uq_dot_f64(a []f64, b []f64) f64 {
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

// predict evaluates predictive mean and standard deviation `sqrt(noise^2 + j^T Sigma j)`.
pub fn (lp &LaplacePosterior) predict(xs []f64) !PredictionSummary {
	if xs.len == 0 {
		return error('uq.LaplacePosterior.predict: xs must not be empty')
	}
	p := lp.basis_degree + 1
	mut means := []f64{len: xs.len}
	mut stds := []f64{len: xs.len}
	mut epi := []f64{len: xs.len}
	noise_var := lp.noise_std * lp.noise_std

	for idx, x in xs {
		if !math.is_finite(x) {
			return error('uq.LaplacePosterior.predict: query points must be finite')
		}
		feats := eval_poly_features(x, lp.basis_degree)
		mu := uq_dot_f64(feats, lp.theta_map)
		mut quad := 0.0
		for r in 0 .. p {
			mut row_sum := 0.0
			for c in 0 .. p {
				row_sum += lp.covariance.get(r, c) * feats[c]
			}
			quad += feats[r] * row_sum
		}
		if quad < 0.0 {
			quad = 0.0
		}
		means[idx] = mu
		epi[idx] = math.sqrt(quad)
		stds[idx] = math.sqrt(noise_var + quad)
	}
	return PredictionSummary{
		mean:          means
		std:           stds
		epistemic_std: epi
	}
}

struct UqMlpMember {
	prior_scale   f64
	prior_weights []&vtl.Tensor[f64]
	prior_biases  []&vtl.Tensor[f64]
mut:
	weights []&vtl.Tensor[f64]
	biases  []&vtl.Tensor[f64]
}

// DeepEnsemble aggregates `M` independently initialized `vtl.autograd` MLPs for epistemic UQ.
pub struct DeepEnsemble {
pub:
	input_dim int
	noise_std f64
mut:
	members []UqMlpMember
}

fn new_uq_member(input_dim int, hidden_dims []int, prior_scale f64, seed u64) !UqMlpMember {
	mut rng := dist.RNG.new(seed)
	mut dims := []int{cap: hidden_dims.len + 2}
	dims << input_dim
	for h in hidden_dims {
		dims << h
	}
	dims << 1
	mut weights := []&vtl.Tensor[f64]{cap: dims.len - 1}
	mut biases := []&vtl.Tensor[f64]{cap: dims.len - 1}
	mut prior_weights := []&vtl.Tensor[f64]{cap: dims.len - 1}
	mut prior_biases := []&vtl.Tensor[f64]{cap: dims.len - 1}
	for l in 0 .. dims.len - 1 {
		in_d := dims[l]
		out_d := dims[l + 1]
		scale := math.sqrt(2.0 / f64(in_d + out_d))
		mut w_arr := []f64{len: in_d * out_d}
		mut pw_arr := []f64{len: in_d * out_d}
		for i in 0 .. w_arr.len {
			w_arr[i] = rng.normal() * scale
			pw_arr[i] = rng.normal() * scale
		}
		mut pb_arr := []f64{len: out_d}
		for i in 0 .. out_d {
			pb_arr[i] = rng.normal() * 0.25
		}
		weights << vtl.from_array(w_arr, [in_d, out_d])!
		biases << vtl.zeros[f64]([1, out_d])
		prior_weights << vtl.from_array(pw_arr, [in_d, out_d])!
		prior_biases << vtl.from_array(pb_arr, [1, out_d])!
	}
	return UqMlpMember{
		prior_scale:   prior_scale
		prior_weights: prior_weights
		prior_biases:  prior_biases
		weights:       weights
		biases:        biases
	}
}

fn (m &UqMlpMember) eval_prior(x_t &vtl.Tensor[f64]) !&vtl.Tensor[f64] {
	if m.prior_scale == 0.0 {
		return vtl.zeros[f64]([x_t.shape[0], 1])
	}
	mut ctx := autograd.ctx[f64]()
	ctx.no_grad = true
	mut pw_vars := []&autograd.Variable[f64]{cap: m.prior_weights.len}
	mut pb_vars := []&autograd.Variable[f64]{cap: m.prior_biases.len}
	for l in 0 .. m.prior_weights.len {
		pw_vars << ctx.variable(m.prior_weights[l], requires_grad: false)
		pb_vars << ctx.variable(m.prior_biases[l], requires_grad: false)
	}
	x_var := ctx.variable(x_t, requires_grad: false)
	out := m.forward_var(ctx, x_var, pw_vars, pb_vars)!
	return out.value.multiply_scalar(m.prior_scale)
}

fn (m &UqMlpMember) forward_var(ctx &autograd.Context[f64], x &autograd.Variable[f64], w_vars []&autograd.Variable[f64], b_vars []&autograd.Variable[f64]) !&autograd.Variable[f64] {
	n_rows := x.value.shape[0]
	ones_col := ctx.variable(vtl.ones[f64]([n_rows, 1]), requires_grad: false)
	mut h := unsafe { x }
	for l in 0 .. w_vars.len {
		b_full := ones_col.matmul(b_vars[l])!
		z := h.matmul(w_vars[l])!.add(b_full)!
		h = if l < w_vars.len - 1 { z.tanh_op()! } else { z }
	}
	return h
}

fn train_uq_member(mut member UqMlpMember, x_t &vtl.Tensor[f64], y_t &vtl.Tensor[f64], lr f64, epochs int) ! {
	prior_out := member.eval_prior(x_t)!
	adj_y := y_t.subtract(prior_out)!
	mut flat_len := 0
	for l in 0 .. member.weights.len {
		flat_len += member.weights[l].size + member.biases[l].size
	}
	mut m1 := []f64{len: flat_len}
	mut m2 := []f64{len: flat_len}
	beta1 := 0.9
	beta2 := 0.999
	eps := 1e-8

	for epoch in 1 .. epochs + 1 {
		mut ctx := autograd.ctx[f64]()
		mut w_vars := []&autograd.Variable[f64]{cap: member.weights.len}
		mut b_vars := []&autograd.Variable[f64]{cap: member.biases.len}
		for l in 0 .. member.weights.len {
			w_vars << ctx.variable(member.weights[l], requires_grad: true)
			b_vars << ctx.variable(member.biases[l], requires_grad: true)
		}
		x_var := ctx.variable(x_t, requires_grad: false)
		y_var := ctx.variable(adj_y, requires_grad: false)
		pred := member.forward_var(ctx, x_var, w_vars, b_vars)!
		diff := pred.subtract(y_var)!
		mut loss := diff.multiply(diff)!.mean()!
		loss.backprop()!

		b1_c := 1.0 - math.pow(beta1, f64(epoch))
		b2_c := 1.0 - math.pow(beta2, f64(epoch))
		mut off := 0
		for l in 0 .. member.weights.len {
			mut w_arr := member.weights[l].to_array()
			gw := w_vars[l].grad.to_array()
			for i in 0 .. w_arr.len {
				m1[off + i] = beta1 * m1[off + i] + (1.0 - beta1) * gw[i]
				m2[off + i] = beta2 * m2[off + i] + (1.0 - beta2) * gw[i] * gw[i]
				w_arr[i] -= lr * (m1[off + i] / b1_c) / (math.sqrt(m2[off + i] / b2_c) + eps)
			}
			member.weights[l] = vtl.from_array(w_arr, member.weights[l].shape)!
			off += w_arr.len

			mut b_arr := member.biases[l].to_array()
			gb := b_vars[l].grad.to_array()
			for i in 0 .. b_arr.len {
				m1[off + i] = beta1 * m1[off + i] + (1.0 - beta1) * gb[i]
				m2[off + i] = beta2 * m2[off + i] + (1.0 - beta2) * gb[i] * gb[i]
				b_arr[i] -= lr * (m1[off + i] / b1_c) / (math.sqrt(m2[off + i] / b2_c) + eps)
			}
			member.biases[l] = vtl.from_array(b_arr, member.biases[l].shape)!
			off += b_arr.len
		}
	}
}

// fit_deep_ensemble trains an ensemble of `n_models` independent MLPs on `(x_data, y_data)`.
pub fn fit_deep_ensemble(x_data [][]f64, y_data []f64, cfg EnsembleConfig) !DeepEnsemble {
	if x_data.len == 0 || x_data.len != y_data.len {
		return error('uq.fit_deep_ensemble: x_data and y_data must be non-empty and equal length')
	}
	if cfg.n_models < 2 || cfg.n_models > 64 {
		return error('uq.fit_deep_ensemble: n_models (${cfg.n_models}) must be in 2..64')
	}
	if cfg.hidden_dims.len == 0 {
		return error('uq.fit_deep_ensemble: hidden_dims must not be empty')
	}
	for h in cfg.hidden_dims {
		if h <= 0 {
			return error('uq.fit_deep_ensemble: hidden_dims entries must be positive')
		}
	}
	if !math.is_finite(cfg.learning_rate) || cfg.learning_rate <= 0.0 || cfg.epochs <= 0 {
		return error('uq.fit_deep_ensemble: learning_rate and epochs must be positive')
	}
	if !math.is_finite(cfg.noise_std) || cfg.noise_std < 0.0 {
		return error('uq.fit_deep_ensemble: noise_std must be non-negative and finite')
	}
	if !math.is_finite(cfg.prior_scale) || cfg.prior_scale < 0.0 {
		return error('uq.fit_deep_ensemble: prior_scale must be non-negative and finite')
	}
	input_dim := x_data[0].len
	if input_dim == 0 {
		return error('uq.fit_deep_ensemble: input_dim must be positive')
	}
	mut flat_x := []f64{cap: x_data.len * input_dim}
	for i, row in x_data {
		if row.len != input_dim {
			return error('uq.fit_deep_ensemble: row ${i} has ${row.len} features, expected ${input_dim}')
		}
		for v in row {
			if !math.is_finite(v) {
				return error('uq.fit_deep_ensemble: inputs must be finite')
			}
			flat_x << v
		}
		if !math.is_finite(y_data[i]) {
			return error('uq.fit_deep_ensemble: targets must be finite')
		}
	}
	x_t := vtl.from_array(flat_x, [x_data.len, input_dim])!
	y_t := vtl.from_array(y_data, [y_data.len, 1])!

	mut members := []UqMlpMember{len: cfg.n_models}
	mut err_msgs := []string{len: cfg.n_models}
	mut members_ref := &members
	mut errs_ref := &err_msgs
	hidden_dims := cfg.hidden_dims.clone()
	prior_scale := cfg.prior_scale
	lr := cfg.learning_rate
	epochs := cfg.epochs
	base_seed := cfg.seed

	sync.parallel_for(0, cfg.n_models, fn [input_dim, hidden_dims, prior_scale, lr, epochs, base_seed, x_t, y_t, mut members_ref, mut errs_ref] (m_idx int) {
		seed := base_seed + u64(m_idx + 1) * u64(0x9e3779b97f4a7c15)
		mut member := new_uq_member(input_dim, hidden_dims, prior_scale, seed) or {
			unsafe {
				errs_ref[m_idx] = err.msg()
			}
			return
		}
		train_uq_member(mut member, x_t, y_t, lr, epochs) or {
			unsafe {
				errs_ref[m_idx] = err.msg()
			}
			return
		}
		unsafe {
			members_ref[m_idx] = member
		}
	})
	for msg in err_msgs {
		if msg.len > 0 {
			return error(msg)
		}
	}
	return DeepEnsemble{
		input_dim: input_dim
		noise_std: cfg.noise_std
		members:   members
	}
}

// predict evaluates predictive mean and epistemic/total uncertainty across ensemble members
// using `vtl.stats.mean` and `vtl.stats.std`.
pub fn (e &DeepEnsemble) predict(x_query [][]f64) !PredictionSummary {
	if x_query.len == 0 {
		return error('uq.DeepEnsemble.predict: x_query must not be empty')
	}
	mut flat_q := []f64{cap: x_query.len * e.input_dim}
	for row in x_query {
		if row.len != e.input_dim {
			return error('uq.DeepEnsemble.predict: expected input_dim ${e.input_dim}, got ${row.len}')
		}
		for v in row {
			if !math.is_finite(v) {
				return error('uq.DeepEnsemble.predict: query points must be finite')
			}
			flat_q << v
		}
	}
	q_t := vtl.from_array(flat_q, [x_query.len, e.input_dim])!
	mut member_preds := [][]f64{len: e.members.len}
	mut pred_errs := []string{len: e.members.len}
	mut preds_ref := &member_preds
	mut errs_ref := &pred_errs
	members := e.members
	sync.parallel_for(0, members.len, fn [members, q_t, mut preds_ref, mut errs_ref] (m_idx int) {
		member := members[m_idx]
		mut ctx := autograd.ctx[f64]()
		ctx.no_grad = true
		mut w_vars := []&autograd.Variable[f64]{cap: member.weights.len}
		mut b_vars := []&autograd.Variable[f64]{cap: member.biases.len}
		for l in 0 .. member.weights.len {
			w_vars << ctx.variable(member.weights[l], requires_grad: false)
			b_vars << ctx.variable(member.biases[l], requires_grad: false)
		}
		q_var := ctx.variable(q_t, requires_grad: false)
		out := member.forward_var(ctx, q_var, w_vars, b_vars) or {
			unsafe {
				errs_ref[m_idx] = err.msg()
			}
			return
		}
		prior_q := member.eval_prior(q_t) or {
			unsafe {
				errs_ref[m_idx] = err.msg()
			}
			return
		}
		total_q := out.value.add(prior_q) or {
			unsafe {
				errs_ref[m_idx] = err.msg()
			}
			return
		}
		unsafe {
			preds_ref[m_idx] = total_q.to_array()
		}
	})
	for msg in pred_errs {
		if msg.len > 0 {
			return error(msg)
		}
	}

	mut means := []f64{len: x_query.len}
	mut stds := []f64{len: x_query.len}
	mut epi := []f64{len: x_query.len}
	noise_var := e.noise_std * e.noise_std
	for i in 0 .. x_query.len {
		mut col := []f64{len: e.members.len}
		for m_idx in 0 .. e.members.len {
			col[m_idx] = member_preds[m_idx][i]
		}
		col_t := vtl.from_1d(col)!
		mu := vtl_stats.mean[f64](col_t)
		sd := vtl_stats.std[f64](col_t, ddof: 1)!
		means[i] = mu
		epi[i] = sd
		stds[i] = math.sqrt(sd * sd + noise_var)
	}
	return PredictionSummary{
		mean:          means
		std:           stds
		epistemic_std: epi
	}
}

// evaluate_calibration computes RMSE, 1-sigma/2-sigma empirical coverage, and Gaussian NLL.
pub fn evaluate_calibration(y_true []f64, pred PredictionSummary) !CalibrationReport {
	if y_true.len == 0 || y_true.len != pred.mean.len || y_true.len != pred.std.len {
		return error('uq.evaluate_calibration: y_true, mean, and std must be non-empty and equal length')
	}
	n := y_true.len
	mut sq_err := 0.0
	mut c1 := 0
	mut c2 := 0
	mut sum_std := 0.0
	mut sum_nll := 0.0
	log_2pi := math.log(2.0 * math.pi)
	for i in 0 .. n {
		if pred.std[i] <= 0.0 || !math.is_finite(pred.std[i]) {
			return error('uq.evaluate_calibration: std must be positive and finite')
		}
		err := math.abs(y_true[i] - pred.mean[i])
		sq_err += err * err
		sum_std += pred.std[i]
		if err <= pred.std[i] {
			c1++
		}
		if err <= 2.0 * pred.std[i] {
			c2++
		}
		v := pred.std[i] * pred.std[i]
		sum_nll += 0.5 * (log_2pi + math.log(v) + (err * err) / v)
	}
	fn_ := f64(n)
	return CalibrationReport{
		rmse:            math.sqrt(sq_err / fn_)
		coverage_1sigma: f64(c1) / fn_
		coverage_2sigma: f64(c2) / fn_
		mean_std:        sum_std / fn_
		mean_nll:        sum_nll / fn_
	}
}
