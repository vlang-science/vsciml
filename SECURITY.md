# Security Policy

## Supported Versions

Security fixes are prepared for the latest release and the `main` branch of
`vlang-science/vsciml`. Users should upgrade to the latest release to receive
fixes. Older releases may not receive security updates.

## Scope & Safety Boundaries

`vsciml` provides scientific machine learning solvers (PINNs, Neural ODEs,
neural operators, SINDy equation discovery, and uncertainty quantification)
built strictly atop `vlang-science/vsl` and `vlang-science/vtl`.

- `vsciml` does **not** expose shell execution, network listeners, or arbitrary
  dynamic code generation.
- Every solver validates tensor/array shapes, grid sizes, collocation counts,
  FFT lengths, and finite numerical inputs before allocating buffers or running
  ODE/optimization loops.

## Reporting a Vulnerability

Please report suspected vulnerabilities (including memory-exhaustion / integer-overflow
bugs in solver allocations or numerical input validation) through GitHub's private
vulnerability reporting feature on the
[VSciML Security page](https://github.com/vlang-science/vsciml/security) or privately
to the `vlang-science` maintainers. Do not report security issues in public issues,
discussions, or pull requests.

Include the affected version or commit, reproduction steps, potential impact, and
any known mitigations. Avoid including secrets or personal data in the report.

Maintainers acknowledge private reports within 72 hours, coordinate a fix and
regression test on a private fork, and disclose after a patched release is available.
