module sindy

import math
import simd
import vsl.la
import vsl.ode

// LibraryConfig configures candidate basis functions for SINDy regression.
@[params]
pub struct LibraryConfig {
pub:
	poly_order   int  = 2
	include_bias bool = true
	include_trig bool
	state_names  []string
}

// SindyConfig configures Sequentially Thresholded Least Squares (STLSQ).
@[params]
pub struct SindyConfig {
pub:
	threshold   f64 = 0.05
	ridge_alpha f64
	max_iter    int = 15
}

// BasisTerm describes a single candidate feature column in the SINDy library.
pub struct BasisTerm {
pub:
	name      string
	exponents []int
	trig_kind int // 0=polynomial, 1=sin(x_idx), 2=cos(x_idx)
	trig_var  int
}

// LibraryResult contains the evaluated design matrix `Theta(X)` and term metadata.
pub struct LibraryResult {
pub:
	theta &la.Matrix[f64]
	terms []BasisTerm
}

// SindyModel holds the discovered sparse coefficient matrix and candidate library terms.
pub struct SindyModel {
pub:
	state_dim    int
	poly_order   int
	include_bias bool
	include_trig bool
	terms        []BasisTerm
	// coefficients[feature_idx][state_idx]
	coefficients [][]f64
	state_names  []string
}

fn resolve_state_names(state_dim int, custom []string) ![]string {
	if custom.len == 0 {
		mut names := []string{cap: state_dim}
		for i in 0 .. state_dim {
			names << 'x${i}'
		}
		return names
	}
	if custom.len != state_dim {
		return error('sindy: state_names length (${custom.len}) != state_dim (${state_dim})')
	}
	return custom.clone()
}

fn generate_monomials_rec(state_dim int, target_deg int, start_var int, mut cur []int, mut out [][]int) {
	if target_deg == 0 {
		out << cur.clone()
		return
	}
	for v in start_var .. state_dim {
		cur[v]++
		generate_monomials_rec(state_dim, target_deg - 1, v, mut cur, mut out)
		cur[v]--
	}
}

fn format_monomial_name(exponents []int, names []string) string {
	mut parts := []string{}
	for i, e in exponents {
		if e == 0 {
			continue
		} else if e == 1 {
			parts << names[i]
		} else {
			parts << '${names[i]}^${e}'
		}
	}
	if parts.len == 0 {
		return '1'
	}
	return parts.join('*')
}

fn build_basis_terms(state_dim int, cfg LibraryConfig) ![]BasisTerm {
	if cfg.poly_order < 1 || cfg.poly_order > 6 {
		return error('sindy: poly_order (${cfg.poly_order}) must be in 1..6')
	}
	names := resolve_state_names(state_dim, cfg.state_names)!
	mut terms := []BasisTerm{}
	if cfg.include_bias {
		terms << BasisTerm{
			name:      '1'
			exponents: []int{len: state_dim}
		}
	}
	for deg in 1 .. cfg.poly_order + 1 {
		mut cur := []int{len: state_dim}
		mut exps := [][]int{}
		generate_monomials_rec(state_dim, deg, 0, mut cur, mut exps)
		for exp in exps {
			terms << BasisTerm{
				name:      format_monomial_name(exp, names)
				exponents: exp
			}
		}
	}
	if cfg.include_trig {
		for i in 0 .. state_dim {
			terms << BasisTerm{
				name:      'sin(${names[i]})'
				exponents: []int{len: state_dim}
				trig_kind: 1
				trig_var:  i
			}
			terms << BasisTerm{
				name:      'cos(${names[i]})'
				exponents: []int{len: state_dim}
				trig_kind: 2
				trig_var:  i
			}
		}
	}
	return terms
}

@[direct_array_access; noalloc]
fn eval_term(term BasisTerm, row []f64) f64 {
	if term.trig_kind == 1 {
		return math.sin(row[term.trig_var])
	}
	if term.trig_kind == 2 {
		return math.cos(row[term.trig_var])
	}
	mut val := 1.0
	for i, e in term.exponents {
		for _ in 0 .. e {
			val *= row[i]
		}
	}
	return val
}

// build_library evaluates candidate basis functions on trajectory states `x` (`n_samples x state_dim`)
// and returns a `vsl.la.Matrix[f64]` design matrix alongside term descriptors.
pub fn build_library(x [][]f64, cfg LibraryConfig) !LibraryResult {
	if x.len == 0 || x[0].len == 0 {
		return error('sindy.build_library: state matrix x must be non-empty')
	}
	n_samples := x.len
	state_dim := x[0].len
	for i, row in x {
		if row.len != state_dim {
			return error('sindy.build_library: row ${i} has ${row.len} columns, expected ${state_dim}')
		}
		for v in row {
			if !math.is_finite(v) {
				return error('sindy.build_library: state values must be finite')
			}
		}
	}
	terms := build_basis_terms(state_dim, cfg)!
	mut theta := la.Matrix.new[f64](n_samples, terms.len)
	for r in 0 .. n_samples {
		for c, term in terms {
			theta.set(r, c, eval_term(term, x[r]))
		}
	}
	return LibraryResult{
		theta: theta
		terms: terms
	}
}

// estimate_derivatives computes `dX/dt` from sampled trajectory `(t, x)` using 2nd-order
// central differences in the interior and 2nd-order one-sided differences at endpoints.
pub fn estimate_derivatives(t []f64, x [][]f64) ![][]f64 {
	if t.len < 3 || t.len != x.len {
		return error('sindy.estimate_derivatives: need t.len == x.len >= 3')
	}
	state_dim := x[0].len
	if state_dim == 0 {
		return error('sindy.estimate_derivatives: state_dim must be positive')
	}
	for i in 0 .. t.len {
		if !math.is_finite(t[i]) {
			return error('sindy.estimate_derivatives: timestamps must be finite')
		}
		if i > 0 && t[i] <= t[i - 1] {
			return error('sindy.estimate_derivatives: timestamps must be strictly increasing')
		}
		if x[i].len != state_dim {
			return error('sindy.estimate_derivatives: inconsistent row width at ${i}')
		}
	}
	n := t.len
	mut dx := [][]f64{len: n, init: []f64{len: state_dim}}
	for j in 0 .. state_dim {
		// Left 2nd-order one-sided difference on potentially non-uniform grid.
		h0 := t[1] - t[0]
		h1 := t[2] - t[1]
		dx[0][j] = (-(2.0 * h0 + h1) / (h0 * (h0 + h1))) * x[0][j] +
			((h0 + h1) / (h0 * h1)) * x[1][j] - (h0 / (h1 * (h0 + h1))) * x[2][j]

		for i in 1 .. n - 1 {
			hl := t[i] - t[i - 1]
			hr := t[i + 1] - t[i]
			dx[i][j] = (-hr / (hl * (hl + hr))) * x[i - 1][j] +
				((hr - hl) / (hl * hr)) * x[i][j] + (hl / (hr * (hl + hr))) * x[i + 1][j]
		}

		// Right 2nd-order one-sided difference.
		hm1 := t[n - 1] - t[n - 2]
		hm2 := t[n - 2] - t[n - 3]
		dx[n - 1][j] = (hm1 / (hm2 * (hm1 + hm2))) * x[n - 3][j] -
			((hm1 + hm2) / (hm1 * hm2)) * x[n - 2][j] +
			((2.0 * hm1 + hm2) / (hm1 * (hm1 + hm2))) * x[n - 1][j]
	}
	return dx
}

fn solve_subset_lstsq(theta &la.Matrix[f64], target_col []f64, active_cols []int, ridge_alpha f64) ![]f64 {
	if active_cols.len == 0 {
		return []f64{}
	}
	m := theta.m
	k := active_cols.len
	aug_rows := if ridge_alpha > 0.0 { m + k } else { m }
	mut a_sub := la.Matrix.new[f64](aug_rows, k)
	mut b_mat := la.Matrix.new[f64](aug_rows, 1)
	for r in 0 .. m {
		b_mat.set(r, 0, target_col[r])
		for c_idx, col in active_cols {
			a_sub.set(r, c_idx, theta.get(r, col))
		}
	}
	if ridge_alpha > 0.0 {
		sqrt_a := math.sqrt(ridge_alpha)
		for c_idx in 0 .. k {
			a_sub.set(m + c_idx, c_idx, sqrt_a)
		}
	}
	sol, _, _, _ := la.lstsq(a_sub, b_mat)
	mut out := []f64{len: k}
	for c_idx in 0 .. k {
		out[c_idx] = sol[c_idx][0]
	}
	return out
}

// fit_stlsq discovers sparse governing equations `dX/dt = Theta(X) * Xi` using
// Sequentially Thresholded Least Squares backed by `vsl.la.lstsq`.
pub fn fit_stlsq(x [][]f64, dx [][]f64, lib_cfg LibraryConfig, cfg SindyConfig) !SindyModel {
	if x.len == 0 || x.len != dx.len {
		return error('sindy.fit_stlsq: x and dx must be non-empty and have the same row count')
	}
	state_dim := x[0].len
	for i, row in dx {
		if row.len != state_dim {
			return error('sindy.fit_stlsq: dx row ${i} has ${row.len} cols, expected ${state_dim}')
		}
		for v in row {
			if !math.is_finite(v) {
				return error('sindy.fit_stlsq: dx values must be finite')
			}
		}
	}
	if !math.is_finite(cfg.threshold) || cfg.threshold < 0.0 {
		return error('sindy.fit_stlsq: threshold must be non-negative and finite')
	}
	if !math.is_finite(cfg.ridge_alpha) || cfg.ridge_alpha < 0.0 {
		return error('sindy.fit_stlsq: ridge_alpha must be non-negative and finite')
	}
	if cfg.max_iter <= 0 {
		return error('sindy.fit_stlsq: max_iter must be positive')
	}

	lib := build_library(x, lib_cfg)!
	n_samples := x.len
	n_features := lib.terms.len
	if n_samples < n_features {
		return error('sindy.fit_stlsq: underdetermined system (${n_samples} samples < ${n_features} features)')
	}

	mut xi := [][]f64{len: n_features, init: []f64{len: state_dim}}
	mut all_cols := []int{len: n_features, init: index}

	for s in 0 .. state_dim {
		mut target_col := []f64{len: n_samples}
		for r in 0 .. n_samples {
			target_col[r] = dx[r][s]
		}
		mut w := solve_subset_lstsq(lib.theta, target_col, all_cols, cfg.ridge_alpha)!
		mut prev_support := []bool{len: n_features, init: true}

		for _ in 0 .. cfg.max_iter {
			mut active_cols := []int{}
			mut next_support := []bool{len: n_features}
			for f in 0 .. n_features {
				if math.abs(w[f]) >= cfg.threshold {
					next_support[f] = true
					active_cols << f
				} else {
					w[f] = 0.0
				}
			}
			if next_support == prev_support || active_cols.len == 0 {
				break
			}
			prev_support = next_support.clone()
			sub_w := solve_subset_lstsq(lib.theta, target_col, active_cols, cfg.ridge_alpha)!
			w = []f64{len: n_features}
			for idx, col in active_cols {
				w[col] = sub_w[idx]
			}
		}

		for f in 0 .. n_features {
			if math.abs(w[f]) >= cfg.threshold {
				xi[f][s] = w[f]
			}
		}
	}

	names := resolve_state_names(state_dim, lib_cfg.state_names)!
	return SindyModel{
		state_dim:    state_dim
		poly_order:   lib_cfg.poly_order
		include_bias: lib_cfg.include_bias
		include_trig: lib_cfg.include_trig
		terms:        lib.terms
		coefficients: xi
		state_names:  names
	}
}

@[direct_array_access]
fn sindy_axpy_f64(mut dst []f64, scale f64, coeff []f64) {
	n := dst.len
	s_v := simd.splat_f64x4(scale)
	mut i := 0
	for ; i + 4 <= n; i += 4 {
		simd.load_f64x4_at(coeff, i).mul_add(s_v, simd.load_f64x4_at(dst, i)).store_at(mut dst,
			i)
	}
	for ; i < n; i++ {
		dst[i] += scale * coeff[i]
	}
}

// predict evaluates the discovered ODE right-hand side `dx/dt = f(x)` at a single state.
pub fn (m &SindyModel) predict(state []f64) ![]f64 {
	if state.len != m.state_dim {
		return error('sindy.SindyModel.predict: expected state_dim ${m.state_dim}, got ${state.len}')
	}
	mut out := []f64{len: m.state_dim}
	for f, term in m.terms {
		val := eval_term(term, state)
		if val != 0.0 {
			sindy_axpy_f64(mut out, val, m.coefficients[f])
		}
	}
	return out
}

// active_count returns the number of non-zero coefficients across all state equations.
pub fn (m &SindyModel) active_count() int {
	mut count := 0
	for row in m.coefficients {
		for v in row {
			if v != 0.0 {
				count++
			}
		}
	}
	return count
}

// equations returns human-readable differential equations `d<name>/dt = ...`.
pub fn (m &SindyModel) equations() []string {
	mut eqs := []string{cap: m.state_dim}
	for s in 0 .. m.state_dim {
		mut rhs := []string{}
		for f, term in m.terms {
			c := m.coefficients[f][s]
			if c == 0.0 {
				continue
			}
			if term.name == '1' {
				rhs << '${c:.4f}'
			} else {
				rhs << '${c:.4f}*${term.name}'
			}
		}
		expr := if rhs.len == 0 { '0.0' } else { rhs.join(' + ') }
		eqs << 'd(${m.state_names[s]})/dt = ${expr}'
	}
	return eqs
}

// Pure `vsl.ode.ODEFunction` evaluating a serialized `SindyModel` packed in `params`.
fn sindy_ode_rhs(_ f64, state []f64, params []f64) []f64 {
	d := int(params[0])
	poly_order := int(params[1])
	include_bias := params[2] > 0.5
	include_trig := params[3] > 0.5
	terms := build_basis_terms(d, LibraryConfig{
		poly_order:   poly_order
		include_bias: include_bias
		include_trig: include_trig
	}) or { panic(err) }
	mut out := []f64{len: d}
	off := 4
	for f, term in terms {
		val := eval_term(term, state)
		for s in 0 .. d {
			c := params[off + f * d + s]
			if c != 0.0 {
				out[s] += val * c
			}
		}
	}
	return out
}

// simulate forward-integrates the discovered SINDy ODE from `y0` via `vsl.ode.solve_rk45`.
pub fn (m &SindyModel) simulate(y0 []f64, t_start f64, t_end f64, output_times []f64) !ode.RK45Result {
	if y0.len != m.state_dim {
		return error('sindy.SindyModel.simulate: expected state_dim ${m.state_dim}, got ${y0.len}')
	}
	mut packed := []f64{cap: 4 + m.terms.len * m.state_dim}
	packed << f64(m.state_dim)
	packed << f64(m.poly_order)
	packed << if m.include_bias { 1.0 } else { 0.0 }
	packed << if m.include_trig { 1.0 } else { 0.0 }
	for row in m.coefficients {
		for c in row {
			packed << c
		}
	}
	return ode.solve_rk45(sindy_ode_rhs, ode.RK45Params{
		t_start:         t_start
		t_end:           t_end
		initial_state:   y0
		function_params: packed
		output_times:    output_times
		abs_tol:         1e-9
		rel_tol:         1e-7
	})
}
