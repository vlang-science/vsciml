# Maintainers & Maintenance Model

This document defines the ownership, triage/review SLA, release cadence, and CI cost model for
`vlang-science/vsciml` (`ADR-005`, `ADR-007`).

## Ownership & Governance

- **Organization:** [Vlang Science](https://github.com/vlang-science)
- **Primary Module:** `vsciml` (PINNs, Neural ODEs, FNO/DeepONet, SINDy, Bayesian/Ensemble UQ)
- **Maintainer Team:** `@vlang-science/maintainers` (lead: `@ulises-jeremias`)

## Triage & Review SLA

| Activity | Target SLA | Notes |
|---|---|---|
| Security / input-validation reports | 72 hours initial acknowledgment | Private advisory workflow (`SECURITY.md`) |
| Bug reports & numerical regressions | 5 business days | Must include minimal V reproduction |
| Pull request first review | 7 business days | PRs must link a discussed issue (`Closes`/`Refs #n`) |
| `vsl`/`vtl` dependency bumps | 14 days | Verified against full sequential `bin/test` |

## Release Cadence

- **Versioning:** Independent Semantic Versioning (`v0.1.0`, ...).
- **Dependencies:** `vsciml` pins `vsl@v0.2.0-beta.7` and `vtl@v0.2.0-beta.7` in `v.mod`.
- **CI Runners:** Standard GitHub-hosted `ubuntu-24.04` / `ubuntu-latest` runners running
  sequential single-package `bin/test` in `default` and `--prod` modes.
