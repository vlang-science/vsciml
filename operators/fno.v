module operators

import math
import simd
import vsl.dist
import vsl.fft
import vtl
import vtl.la as vtl_la

// Fno1dConfig configures a 1D Fourier Neural Operator (`Fno1d`).
@[params]
pub struct Fno1dConfig {
pub:
	in_channels  int = 1
	out_channels int = 1
	width        int = 8
	modes        int = 4
	n_layers     int = 2
	grid_size    int = 32
	seed         u64 = 17
}

// FnoTrainConfig configures Adam training for `Fno1d`.
@[params]
pub struct FnoTrainConfig {
pub:
	learning_rate f64 = 0.01
	epochs        int = 100
}

// SpectralConv1d holds learnable complex Fourier-mode weights `R` of shape `[out_c, in_c, modes]`.
pub struct SpectralConv1d {
pub:
	in_channels  int
	out_channels int
	modes        int
pub mut:
	weight_re []f64
	weight_im []f64
}

// Fno1dBlock pairs a `SpectralConv1d` layer with a pointwise `vtl.Tensor` linear skip connection.
pub struct Fno1dBlock {
pub mut:
	spectral SpectralConv1d
	skip_w   &vtl.Tensor[f64]
	skip_b   &vtl.Tensor[f64]
}

// Fno1d implements a 1D Fourier Neural Operator using `vsl.fft` spectral convolutions
// and `vtl.Tensor` pointwise linear transforms.
pub struct Fno1d {
pub:
	in_channels  int
	out_channels int
	width        int
	modes        int
	grid_size    int
pub mut:
	lift_w &vtl.Tensor[f64]
	lift_b &vtl.Tensor[f64]
	blocks []Fno1dBlock
	proj_w &vtl.Tensor[f64]
	proj_b &vtl.Tensor[f64]
}

// new_fno1d constructs an `Fno1d` model with Glorot-scaled weights seeded by `vsl.dist.RNG`.
pub fn new_fno1d(cfg Fno1dConfig) !Fno1d {
	if cfg.in_channels <= 0 || cfg.out_channels <= 0 || cfg.width <= 0 || cfg.n_layers <= 0 {
		return error('operators.new_fno1d: channels, width, and n_layers must be positive')
	}
	if cfg.grid_size < 4 || cfg.modes <= 0 || cfg.modes > cfg.grid_size / 2 {
		return error('operators.new_fno1d: require grid_size >= 4 and 1 <= modes <= grid_size/2')
	}
	mut rng := dist.RNG.new(cfg.seed)

	lift_w := init_normal_tensor(mut rng, [cfg.in_channels, cfg.width], math.sqrt(2.0 / f64(cfg.in_channels +
		cfg.width)))!
	lift_b := vtl.zeros[f64]([1, cfg.width])

	mut blocks := []Fno1dBlock{cap: cfg.n_layers}
	for _ in 0 .. cfg.n_layers {
		spec_scale := 1.0 / math.sqrt(f64(2 * cfg.width * cfg.width))
		n_spec := cfg.width * cfg.width * cfg.modes
		mut wre := []f64{len: n_spec}
		mut wim := []f64{len: n_spec}
		for i in 0 .. n_spec {
			wre[i] = rng.normal() * spec_scale
			wim[i] = rng.normal() * spec_scale
		}
		skip_w := init_normal_tensor(mut rng, [cfg.width, cfg.width], math.sqrt(1.0 / f64(cfg.width)))!
		skip_b := vtl.zeros[f64]([1, cfg.width])
		blocks << Fno1dBlock{
			spectral: SpectralConv1d{
				in_channels:  cfg.width
				out_channels: cfg.width
				modes:        cfg.modes
				weight_re:    wre
				weight_im:    wim
			}
			skip_w:   skip_w
			skip_b:   skip_b
		}
	}

	proj_w := init_normal_tensor(mut rng, [cfg.width, cfg.out_channels], math.sqrt(2.0 / f64(cfg.width +
		cfg.out_channels)))!
	proj_b := vtl.zeros[f64]([1, cfg.out_channels])

	return Fno1d{
		in_channels:  cfg.in_channels
		out_channels: cfg.out_channels
		width:        cfg.width
		modes:        cfg.modes
		grid_size:    cfg.grid_size
		lift_w:       lift_w
		lift_b:       lift_b
		blocks:       blocks
		proj_w:       proj_w
		proj_b:       proj_b
	}
}

fn init_normal_tensor(mut rng dist.RNG, shape []int, scale f64) !&vtl.Tensor[f64] {
	mut total := 1
	for d in shape {
		total *= d
	}
	mut data := []f64{len: total}
	for i in 0 .. total {
		data[i] = rng.normal() * scale
	}
	return vtl.from_array(data, shape)
}

// forward executes 1D spectral convolution on `[in_channels, n_grid]`
// using `vsl.fft` complex forward and inverse transforms.
pub fn (s &SpectralConv1d) forward(x &vtl.Tensor[f64]) !&vtl.Tensor[f64] {
	if x.rank() != 2 || x.shape[0] != s.in_channels {
		return error('operators.SpectralConv1d.forward: expected shape [${s.in_channels}, n_grid], got ${x.shape}')
	}
	n := x.shape[1]
	if n < 2 || s.modes > n / 2 {
		return error('operators.SpectralConv1d.forward: n_grid (${n}) too small for modes (${s.modes})')
	}
	plan := fft.create_complex_plan_f64(n)!
	defer {
		fft.destroy_plan(plan)
	}

	x_arr := x.to_array()
	mut x_hat := [][]f64{len: s.in_channels, init: []f64{len: 2 * n}}
	for c in 0 .. s.in_channels {
		for j in 0 .. n {
			x_hat[c][2 * j] = x_arr[c * n + j]
			x_hat[c][2 * j + 1] = 0.0
		}
		if fft.forward_complex_f64(plan, mut x_hat[c]) != 0 {
			return error('operators.SpectralConv1d.forward: vsl.fft forward failed')
		}
	}

	mut out_arr := []f64{len: s.out_channels * n}
	mut out_hat := []f64{len: 2 * n}
	inv_n := 1.0 / f64(n)
	for o in 0 .. s.out_channels {
		for j in 0 .. 2 * n {
			out_hat[j] = 0.0
		}
		for c in 0 .. s.in_channels {
			w_base := (o * s.in_channels + c) * s.modes
			for k in 0 .. s.modes {
				xr := x_hat[c][2 * k]
				xi := x_hat[c][2 * k + 1]
				wr := s.weight_re[w_base + k]
				wi := s.weight_im[w_base + k]
				yr := xr * wr - xi * wi
				yi := xr * wi + xi * wr
				out_hat[2 * k] += yr
				out_hat[2 * k + 1] += yi
				if k > 0 {
					// Maintain Hermitian symmetry for real-valued inverse FFT output.
					nk := n - k
					if nk != k {
						out_hat[2 * nk] += yr
						out_hat[2 * nk + 1] -= yi
					}
				}
			}
		}
		if fft.backward_complex_f64(plan, mut out_hat) != 0 {
			return error('operators.SpectralConv1d.forward: vsl.fft backward failed')
		}
		for j in 0 .. n {
			out_arr[o * n + j] = out_hat[2 * j] * inv_n
		}
	}
	return vtl.from_array(out_arr, [s.out_channels, n])
}

// Pointwise linear over channels: x is [c_in, n], w is [c_in, c_out], b is [1, c_out] -> [c_out, n].
fn channel_linear(x &vtl.Tensor[f64], w &vtl.Tensor[f64], b &vtl.Tensor[f64]) !&vtl.Tensor[f64] {
	n := x.shape[1]
	c_out := w.shape[1]
	xt := x.t()! // [n, c_in]
	prod := vtl_la.matmul[f64](xt, w)! // [n, c_out]
	prod_arr := prod.to_array()
	b_arr := b.to_array()
	mut out := []f64{len: c_out * n}
	for j in 0 .. n {
		for o in 0 .. c_out {
			out[o * n + j] = prod_arr[j * c_out + o] + b_arr[o]
		}
	}
	return vtl.from_array(out, [c_out, n])
}

// forward evaluates `Fno1d` on a field tensor of shape `[in_channels, grid_size]`.
pub fn (f &Fno1d) forward(x &vtl.Tensor[f64]) !&vtl.Tensor[f64] {
	if x.rank() != 2 || x.shape[0] != f.in_channels || x.shape[1] != f.grid_size {
		return error('operators.Fno1d.forward: expected shape [${f.in_channels}, ${f.grid_size}], got ${x.shape}')
	}
	mut h := channel_linear(x, f.lift_w, f.lift_b)!
	for idx, block in f.blocks {
		spec_out := block.spectral.forward(h)!
		skip_out := channel_linear(h, block.skip_w, block.skip_b)!
		sum_arr := spec_out.add(skip_out)!.to_array()
		if idx < f.blocks.len - 1 {
			mut act := []f64{len: sum_arr.len}
			for i, v in sum_arr {
				act[i] = math.tanh(v)
			}
			h = vtl.from_array(act, spec_out.shape)!
		} else {
			h = vtl.from_array(sum_arr, spec_out.shape)!
		}
	}
	return channel_linear(h, f.proj_w, f.proj_b)
}

struct FnoBlockCache {
	h_in     []f64
	x_hat    [][]f64
	pre_act  []f64
	has_tanh bool
}

@[direct_array_access]
fn add_slices_f64(mut dst []f64, a []f64, b []f64) {
	n := dst.len
	mut i := 0
	for ; i + 4 <= n; i += 4 {
		(simd.load_f64x4_at(a, i) + simd.load_f64x4_at(b, i)).store_at(mut dst, i)
	}
	for ; i < n; i++ {
		dst[i] = a[i] + b[i]
	}
}

@[direct_array_access]
fn mse_loss_grad_f64(pred []f64, tgt []f64, mut d_pred []f64) f64 {
	n := pred.len
	scale := 2.0 / f64(n)
	scale_v := simd.splat_f64x4(scale)
	mut loss_v := simd.splat_f64x4(0.0)
	mut i := 0
	for ; i + 4 <= n; i += 4 {
		diff := simd.load_f64x4_at(pred, i) - simd.load_f64x4_at(tgt, i)
		loss_v = diff.mul_add(diff, loss_v)
		(scale_v * diff).store_at(mut d_pred, i)
	}
	mut loss := loss_v.sum()
	for ; i < n; i++ {
		diff := pred[i] - tgt[i]
		loss += diff * diff
		d_pred[i] = scale * diff
	}
	return loss / f64(n)
}

@[direct_array_access]
fn fno_axpy_f64(mut dst []f64, scale f64, src []f64) {
	n := dst.len
	s_v := simd.splat_f64x4(scale)
	mut i := 0
	for ; i + 4 <= n; i += 4 {
		simd.load_f64x4_at(src, i).mul_add(s_v, simd.load_f64x4_at(dst, i)).store_at(mut dst,
			i)
	}
	for ; i < n; i++ {
		dst[i] += scale * src[i]
	}
}

@[direct_array_access]
fn fno_adam_step_f64(mut theta []f64, mut m1 []f64, mut m2 []f64, grad []f64, beta1 f64, beta2 f64, inv_b1 f64, inv_b2 f64, lr f64, eps f64) {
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
		theta[i] -= lr * (m1[i] * inv_b1) / (math.sqrt(m2[i] * inv_b2) + eps)
	}
}

fn channel_linear_backward(x []f64, c_in int, n int, w []f64, c_out int, dy []f64) ([]f64, []f64, []f64) {
	mut dx := []f64{len: c_in * n}
	mut dw := []f64{len: c_in * c_out}
	mut db := []f64{len: c_out}
	for o in 0 .. c_out {
		mut b_sum := 0.0
		for j in 0 .. n {
			g := dy[o * n + j]
			b_sum += g
			for c in 0 .. c_in {
				dw[c * c_out + o] += x[c * n + j] * g
				dx[c * n + j] += w[c * c_out + o] * g
			}
		}
		db[o] = b_sum
	}
	return dx, dw, db
}

// param_count returns the total number of scalar parameters in the `Fno1d`.
pub fn (f &Fno1d) param_count() int {
	mut total := f.lift_w.size + f.lift_b.size + f.proj_w.size + f.proj_b.size
	for b in f.blocks {
		total += b.spectral.weight_re.len + b.spectral.weight_im.len + b.skip_w.size + b.skip_b.size
	}
	return total
}

// flatten_params returns all `Fno1d` parameters as a flat `[]f64` vector.
pub fn (f &Fno1d) flatten_params() []f64 {
	mut out := []f64{cap: f.param_count()}
	for v in f.lift_w.to_array() {
		out << v
	}
	for v in f.lift_b.to_array() {
		out << v
	}
	for b in f.blocks {
		for v in b.spectral.weight_re {
			out << v
		}
		for v in b.spectral.weight_im {
			out << v
		}
		for v in b.skip_w.to_array() {
			out << v
		}
		for v in b.skip_b.to_array() {
			out << v
		}
	}
	for v in f.proj_w.to_array() {
		out << v
	}
	for v in f.proj_b.to_array() {
		out << v
	}
	return out
}

// set_params restores `Fno1d` parameters from a flat `[]f64` vector.
pub fn (mut f Fno1d) set_params(theta []f64) ! {
	if theta.len != f.param_count() {
		return error('operators.Fno1d.set_params: expected ${f.param_count()} params, got ${theta.len}')
	}
	mut off := 0
	f.lift_w = vtl.from_array(theta[off..off + f.lift_w.size], f.lift_w.shape)!
	off += f.lift_w.size
	f.lift_b = vtl.from_array(theta[off..off + f.lift_b.size], f.lift_b.shape)!
	off += f.lift_b.size
	for mut b in f.blocks {
		n_re := b.spectral.weight_re.len
		b.spectral.weight_re = theta[off..off + n_re].clone()
		off += n_re
		b.spectral.weight_im = theta[off..off + n_re].clone()
		off += n_re
		b.skip_w = vtl.from_array(theta[off..off + b.skip_w.size], b.skip_w.shape)!
		off += b.skip_w.size
		b.skip_b = vtl.from_array(theta[off..off + b.skip_b.size], b.skip_b.shape)!
		off += b.skip_b.size
	}
	f.proj_w = vtl.from_array(theta[off..off + f.proj_w.size], f.proj_w.shape)!
	off += f.proj_w.size
	f.proj_b = vtl.from_array(theta[off..off + f.proj_b.size], f.proj_b.shape)!
}

// gradients computes MSE loss and exact analytical gradients w.r.t. all `Fno1d` parameters
// (including `SpectralConv1d` complex weights via Parseval's identity and `vsl.fft`).
pub fn (f &Fno1d) gradients(x &vtl.Tensor[f64], target &vtl.Tensor[f64]) !(f64, []f64) {
	if x.shape != [f.in_channels, f.grid_size] {
		return error('operators.Fno1d.gradients: input shape mismatch')
	}
	if target.shape != [f.out_channels, f.grid_size] {
		return error('operators.Fno1d.gradients: target shape mismatch')
	}
	n := f.grid_size
	plan := fft.create_complex_plan_f64(n)!
	defer {
		fft.destroy_plan(plan)
	}

	h0 := channel_linear(x, f.lift_w, f.lift_b)!
	mut h_cur := h0.to_array()
	mut caches := []FnoBlockCache{cap: f.blocks.len}

	inv_n := 1.0 / f64(n)
	for idx, block in f.blocks {
		h_in := h_cur.clone()
		mut x_hat := [][]f64{len: f.width, init: []f64{len: 2 * n}}
		for c in 0 .. f.width {
			for j in 0 .. n {
				x_hat[c][2 * j] = h_in[c * n + j]
				x_hat[c][2 * j + 1] = 0.0
			}
			if fft.forward_complex_f64(plan, mut x_hat[c]) != 0 {
				return error('operators.Fno1d.gradients: vsl.fft forward failed')
			}
		}

		mut spec_arr := []f64{len: f.width * n}
		mut out_hat := []f64{len: 2 * n}
		for o in 0 .. f.width {
			for j in 0 .. 2 * n {
				out_hat[j] = 0.0
			}
			for c in 0 .. f.width {
				w_base := (o * f.width + c) * f.modes
				for k in 0 .. f.modes {
					xr := x_hat[c][2 * k]
					xi := x_hat[c][2 * k + 1]
					wr := block.spectral.weight_re[w_base + k]
					wi := block.spectral.weight_im[w_base + k]
					yr := xr * wr - xi * wi
					yi := xr * wi + xi * wr
					out_hat[2 * k] += yr
					out_hat[2 * k + 1] += yi
					if k > 0 {
						nk := n - k
						if nk != k {
							out_hat[2 * nk] += yr
							out_hat[2 * nk + 1] -= yi
						}
					}
				}
			}
			if fft.backward_complex_f64(plan, mut out_hat) != 0 {
				return error('operators.Fno1d.gradients: vsl.fft backward failed')
			}
			for j in 0 .. n {
				spec_arr[o * n + j] = out_hat[2 * j] * inv_n
			}
		}

		skip_t := channel_linear(vtl.from_array(h_in, [f.width, n])!, block.skip_w,
			block.skip_b)!
		skip_arr := skip_t.to_array()
		mut pre_act := []f64{len: f.width * n}
		add_slices_f64(mut pre_act, spec_arr, skip_arr)
		has_tanh := idx < f.blocks.len - 1
		if has_tanh {
			for i, v in pre_act {
				h_cur[i] = math.tanh(v)
			}
		} else {
			h_cur = pre_act.clone()
		}
		caches << FnoBlockCache{
			h_in:     h_in
			x_hat:    x_hat
			pre_act:  pre_act
			has_tanh: has_tanh
		}
	}

	h_last_t := vtl.from_array(h_cur, [f.width, n])!
	pred_t := channel_linear(h_last_t, f.proj_w, f.proj_b)!
	pred_arr := pred_t.to_array()
	tgt_arr := target.to_array()

	mut d_pred := []f64{len: pred_arr.len}
	loss := mse_loss_grad_f64(pred_arr, tgt_arr, mut d_pred)

	mut d_h, d_proj_w, d_proj_b := channel_linear_backward(h_cur, f.width, n, f.proj_w.to_array(),
		f.out_channels, d_pred)

	mut block_grads := [][]f64{len: f.blocks.len}
	for idx := f.blocks.len - 1; idx >= 0; idx-- {
		cache := caches[idx]
		block := f.blocks[idx]
		mut d_pre := d_h.clone()
		if cache.has_tanh {
			for i in 0 .. d_pre.len {
				th := math.tanh(cache.pre_act[i])
				d_pre[i] *= (1.0 - th * th)
			}
		}

		// Skip branch gradient.
		d_h_skip, d_skip_w, d_skip_b := channel_linear_backward(cache.h_in, f.width, n,
			block.skip_w.to_array(), f.width, d_pre)

		// Spectral branch gradient via forward DFT of d_pre (since backward_complex/N adjoint is forward_complex/N).
		mut g_hat := [][]f64{len: f.width, init: []f64{len: 2 * n}}
		for o in 0 .. f.width {
			for j in 0 .. n {
				g_hat[o][2 * j] = d_pre[o * n + j]
				g_hat[o][2 * j + 1] = 0.0
			}
			if fft.forward_complex_f64(plan, mut g_hat[o]) != 0 {
				return error('operators.Fno1d.gradients: vsl.fft adjoint forward failed')
			}
		}

		n_spec := f.width * f.width * f.modes
		mut d_wre := []f64{len: n_spec}
		mut d_wim := []f64{len: n_spec}
		mut d_x_hat := [][]f64{len: f.width, init: []f64{len: 2 * n}}

		for o in 0 .. f.width {
			for c in 0 .. f.width {
				w_base := (o * f.width + c) * f.modes
				for k in 0 .. f.modes {
					mult := if k == 0 || (k == n / 2 && n % 2 == 0) { 1.0 } else { 2.0 }
					xr := cache.x_hat[c][2 * k]
					xi := cache.x_hat[c][2 * k + 1]
					gr := g_hat[o][2 * k]
					gi := g_hat[o][2 * k + 1]
					// L_k = (mult / N) * Re(conj(g_hat) * (W * x_hat))
					//     = (mult / N) * [ gr*(wr*xr - wi*xi) + gi*(wr*xi + wi*xr) ]
					d_wre[w_base + k] += mult * inv_n * (gr * xr + gi * xi)
					d_wim[w_base + k] += mult * inv_n * (gi * xr - gr * xi)

					wr := block.spectral.weight_re[w_base + k]
					wi := block.spectral.weight_im[w_base + k]
					dxr := (gr * wr + gi * wi)
					dxi := (-gr * wi + gi * wr)
					d_x_hat[c][2 * k] += dxr
					d_x_hat[c][2 * k + 1] += dxi
					if k > 0 && n - k != k {
						d_x_hat[c][2 * (n - k)] += dxr
						d_x_hat[c][2 * (n - k) + 1] -= dxi
					}
				}
			}
		}

		mut d_h_next := d_h_skip.clone()
		for c in 0 .. f.width {
			if fft.backward_complex_f64(plan, mut d_x_hat[c]) != 0 {
				return error('operators.Fno1d.gradients: vsl.fft adjoint backward failed')
			}
			for j in 0 .. n {
				d_h_next[c * n + j] += d_x_hat[c][2 * j] * inv_n
			}
		}
		d_h = d_h_next.clone()

		mut bg := []f64{cap: 2 * n_spec + d_skip_w.len + d_skip_b.len}
		for v in d_wre {
			bg << v
		}
		for v in d_wim {
			bg << v
		}
		for v in d_skip_w {
			bg << v
		}
		for v in d_skip_b {
			bg << v
		}
		block_grads[idx] = bg
	}

	_, d_lift_w, d_lift_b := channel_linear_backward(x.to_array(), f.in_channels, n,
		f.lift_w.to_array(), f.width, d_h)

	mut total_grad := []f64{cap: f.param_count()}
	for v in d_lift_w {
		total_grad << v
	}
	for v in d_lift_b {
		total_grad << v
	}
	for bg in block_grads {
		for v in bg {
			total_grad << v
		}
	}
	for v in d_proj_w {
		total_grad << v
	}
	for v in d_proj_b {
		total_grad << v
	}
	return loss, total_grad
}

// fit trains the `Fno1d` operator over `(inputs[i], targets[i])` function pairs using Adam.
pub fn (mut f Fno1d) fit(inputs []&vtl.Tensor[f64], targets []&vtl.Tensor[f64], cfg FnoTrainConfig) ![]f64 {
	if inputs.len == 0 || inputs.len != targets.len {
		return error('operators.Fno1d.fit: inputs and targets must be non-empty and equal length')
	}
	if !math.is_finite(cfg.learning_rate) || cfg.learning_rate <= 0.0 || cfg.epochs <= 0 {
		return error('operators.Fno1d.fit: learning_rate and epochs must be positive')
	}
	mut theta := f.flatten_params()
	mut m1 := []f64{len: theta.len}
	mut m2 := []f64{len: theta.len}
	beta1 := 0.9
	beta2 := 0.999
	eps := 1e-8
	mut history := []f64{cap: cfg.epochs}

	for epoch in 1 .. cfg.epochs + 1 {
		mut loss_sum := 0.0
		mut g_sum := []f64{len: theta.len}
		inv_inputs := 1.0 / f64(inputs.len)
		for i in 0 .. inputs.len {
			l, g := f.gradients(inputs[i], targets[i])!
			loss_sum += l
			fno_axpy_f64(mut g_sum, inv_inputs, g)
		}
		history << loss_sum * inv_inputs
		inv_b1 := 1.0 / (1.0 - math.pow(beta1, f64(epoch)))
		inv_b2 := 1.0 / (1.0 - math.pow(beta2, f64(epoch)))
		fno_adam_step_f64(mut theta, mut m1, mut m2, g_sum, beta1, beta2, inv_b1, inv_b2,
			cfg.learning_rate, eps)
		f.set_params(theta)!
	}
	return history
}
