#!/usr/bin/env -S v run

// Reproducible single-core benchmark runner for VSciML (-prod).
import os

fn run_process(exe string, args []string, cwd string, extra_env map[string]string, capture bool) !(int, string) {
	mut p := os.new_process(exe)
	p.set_args(args)
	if cwd.len > 0 {
		p.set_work_folder(cwd)
	}
	if extra_env.len > 0 {
		mut env_map := os.environ()
		for k, v in extra_env {
			env_map[k] = v
		}
		p.set_environment(env_map)
	}
	if capture {
		p.set_redirect_stdio()
	}
	p.run()
	mut out := ''
	if capture {
		out = p.stdout_slurp()
		err_out := p.stderr_slurp()
		if err_out.len > 0 {
			eprint(err_out)
		}
	}
	p.wait()
	code := p.code
	p.close()
	return code, out
}

fn main() {
	vsciml_root := os.dir(os.dir(os.real_path(@FILE)))
	vmod_root := os.dir(vsciml_root)
	vmod_env := os.getenv_opt('VMODULES') or { vmod_root }
	bench_src := os.join_path(vsciml_root, 'benchmarks', 'vsciml_bench.v')

	tmp_dir := os.join_path(os.temp_dir(), 'vsciml_bench_${os.getpid()}')
	os.mkdir_all(tmp_dir) or {
		eprintln('error: failed to create temp dir ${tmp_dir}: ${err}')
		exit(1)
	}
	defer {
		os.rmdir_all(tmp_dir) or {}
	}

	bench_bin := os.join_path(tmp_dir, 'vsciml_bench_prod')
	v_args := ['-no-parallel', '-prod', '-cc', 'gcc', '-cflags', '-fno-lto', '-o', bench_bin,
		bench_src]

	is_ci := os.getenv('CI') != ''
	flock_exe := os.find_abs_path_of_executable('flock') or { '' }
	systemd_exe := os.find_abs_path_of_executable('systemd-run') or { '' }
	v_exe := os.find_abs_path_of_executable('v') or {
		eprintln('error: v executable not found in PATH')
		exit(1)
	}

	mut build_code := 0
	if !is_ci && flock_exe.len > 0 && systemd_exe.len > 0 {
		mut cmd_args := [
			'/tmp/vlang_science_v.lock',
			systemd_exe,
			'--user',
			'--scope',
			'--quiet',
			'-p',
			'MemoryMax=2G',
			'-p',
			'MemorySwapMax=0',
			'-p',
			'CPUQuota=150%',
			'/usr/bin/env',
			'VJOBS=1',
			'VMODULES=${vmod_env}',
			v_exe,
		]
		cmd_args << v_args
		build_code, _ = run_process(flock_exe, cmd_args, vmod_root, map[string]string{}, false) or {
			eprintln('error: build failed: ${err}')
			exit(1)
		}
	} else {
		build_code, _ = run_process(v_exe, v_args, vmod_root, {
			'VJOBS':    '1'
			'VMODULES': vmod_env
		}, false) or {
			eprintln('error: build failed: ${err}')
			exit(1)
		}
	}
	if build_code != 0 {
		exit(build_code)
	}

	mut bench_args := os.args[1..].clone()
	if is_ci && '--smoke' !in bench_args {
		bench_args << '--smoke'
	}

	taskset_exe := os.find_abs_path_of_executable('taskset') or { '' }
	mut run_exe := bench_bin
	mut run_args := bench_args.clone()
	if taskset_exe.len > 0 {
		run_exe = taskset_exe
		mut pinned := ['-c', '0', bench_bin]
		pinned << bench_args
		run_args = pinned.clone()
	}
	run_code, out := run_process(run_exe, run_args, '', map[string]string{}, true) or {
		eprintln('error: benchmark execution failed: ${err}')
		exit(1)
	}
	if out.trim_space().len > 0 {
		println('=== VSciML (-prod, taskset -c 0) ===')
		println(out.trim_space())
	}
	if run_code != 0 {
		exit(run_code)
	}
}
