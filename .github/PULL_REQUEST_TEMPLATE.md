## Linked Issue
<!--
Required by Danger.js: a closing/reference keyword followed by the issue, on its own line.
Accepted: Closes|Fixes|Resolves|Refs|Part of + #123, owner/repo#123, or a full issue URL.
A bare #123 or a PR number in the title does not count. Text in HTML comments is ignored.
-->
Closes #

## Summary
<!-- Describe what this PR changes and why; reference ROADMAP.md context. -->

## Architecture & Module Placement
- [ ] Changes fit into canonical modules documented in `AGENTS.md` and `docs/ARCHITECTURE.md`.
- [ ] Numerical solvers reuse `vsl` (`vsl.ode`, `vsl.la`, `vsl.fft`, `vsl.dist`, `vsl.stats`) and `vtl` (`vtl`, `vtl.autograd`, `vtl.nn`) without duplicating compute engines.
- [ ] Input shapes, collocation/grid sizes, and tolerances are validated cleanly with V errors (`!`).

## Verification Checklist
- [ ] `v fmt -verify` passes on changed `.v` files
- [ ] `python3 tools/audit_public_docs.py --summary` reports `missing_public_docs=0`
- [ ] Sequential package tests (`./bin/test`) pass locally (default and `--prod`)
- [ ] `v check-md -hide-warnings` passes on modified Markdown files
- [ ] Analytical baseline accuracy and differential checks pass
