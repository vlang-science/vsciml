module uq

import math
import vsl.dist

fn test_laplace_posterior_calibrated_two_sigma_coverage() ! {
	noise_std := 0.12
	mut rng := dist.RNG.new(2026)

	// Generate training data from y = 0.5 - 1.2*x + 0.8*x^2 + noise.
	mut x_train := []f64{len: 80}
	mut y_train := []f64{len: 80}
	for i in 0 .. 80 {
		x := -1.0 + 2.0 * f64(i) / 79.0
		x_train[i] = x
		y_train[i] = 0.5 - 1.2 * x + 0.8 * x * x + noise_std * rng.normal()
	}

	post := fit_laplace_1d(x_train, y_train,
		basis_degree:    2
		prior_precision: 1e-3
		noise_std:       noise_std
	)!
	assert math.abs(post.theta_map[0] - 0.5) < 0.1
	assert math.abs(post.theta_map[1] - (-1.2)) < 0.1
	assert math.abs(post.theta_map[2] - 0.8) < 0.1

	// Held-out noisy observations must achieve ~95% 2-sigma coverage.
	mut x_test := []f64{len: 200}
	mut y_test := []f64{len: 200}
	for i in 0 .. 200 {
		x := -1.0 + 2.0 * f64(i) / 199.0
		x_test[i] = x
		y_test[i] = 0.5 - 1.2 * x + 0.8 * x * x + noise_std * rng.normal()
	}
	pred := post.predict(x_test)!
	report := evaluate_calibration(y_test, pred)!
	assert report.rmse < 0.20
	assert report.coverage_2sigma >= 0.90, '2-sigma coverage too low: ${report.coverage_2sigma}'
	assert report.coverage_1sigma >= 0.55

	// Epistemic uncertainty grows outside the training domain [-1, 1].
	in_dom := post.predict([0.0])!
	ood := post.predict([2.5])!
	assert ood.epistemic_std[0] > in_dom.epistemic_std[0] * 5.0
}

fn test_deep_ensemble_captures_ood_epistemic_gap() ! {
	// Train on two clusters [-1.5, -0.7] and [0.7, 1.5], leaving an OOD gap around x = 0.0.
	mut x_train := [][]f64{}
	mut y_train := []f64{}
	for i in 0 .. 10 {
		xl := -1.5 + 0.8 * f64(i) / 9.0
		x_train << [xl]
		y_train << math.sin(2.0 * xl)
		xr := 0.7 + 0.8 * f64(i) / 9.0
		x_train << [xr]
		y_train << math.sin(2.0 * xr)
	}
	ens := fit_deep_ensemble(x_train, y_train,
		n_models:      5
		hidden_dims:   [16, 16]
		learning_rate: 0.03
		epochs:        200
		noise_std:     0.02
		prior_scale:   0.6
		seed:          77
	)!

	in_pred := ens.predict([[-1.1], [1.1]])!
	ood_pred := ens.predict([[0.0], [2.5]])!
	assert math.abs(in_pred.mean[0] - math.sin(-2.2)) < 0.2
	assert math.abs(in_pred.mean[1] - math.sin(2.2)) < 0.2
	avg_in_epi := 0.5 * (in_pred.epistemic_std[0] + in_pred.epistemic_std[1])
	assert ood_pred.epistemic_std[0] > avg_in_epi * 1.5
	assert ood_pred.epistemic_std[1] > avg_in_epi * 2.0
}

fn test_uq_validation_rejects_invalid_inputs() ! {
	if _ := fit_laplace_1d([1.0], [1.0, 2.0], LaplaceConfig{}) {
		assert false, 'expected mismatched lengths to fail'
	}
	if _ := fit_laplace_1d([1.0], [1.0], noise_std: 0.0) {
		assert false, 'expected zero noise_std to fail'
	}
	if _ := fit_deep_ensemble([[1.0]], [1.0], n_models: 1) {
		assert false, 'expected n_models < 2 to fail'
	}
}

fn test_deep_ensemble_parallel_determinism() ! {
	mut x_train := [][]f64{}
	mut y_train := []f64{}
	for i in 0 .. 8 {
		x := -1.0 + 2.0 * f64(i) / 7.0
		x_train << [x]
		y_train << math.sin(x)
	}
	cfg := EnsembleConfig{
		n_models:      4
		hidden_dims:   [8, 8]
		learning_rate: 0.02
		epochs:        40
		seed:          314
	}
	e1 := fit_deep_ensemble(x_train, y_train, cfg)!
	e2 := fit_deep_ensemble(x_train, y_train, cfg)!
	q := [[-0.5], [0.0], [0.5]]
	p1 := e1.predict(q)!
	p2 := e2.predict(q)!
	for i in 0 .. q.len {
		assert math.abs(p1.mean[i] - p2.mean[i]) < 1e-12
		assert math.abs(p1.epistemic_std[i] - p2.epistemic_std[i]) < 1e-12
	}
}
