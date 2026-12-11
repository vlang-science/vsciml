# ADR-001: Ecosystem DAG and Non-Duplication Boundaries (`vsciml`)

**Status:** Accepted  
**Organization Reference:** `vlang-science` `ADR-001` & `ADR-007`

## Decision

`vsciml` sits strictly above `vsl` (`v0.2.0-beta.6`) and `vtl` (`v0.2.0-beta.6`) in the acyclic
Vlang Science dependency DAG:

```text
vsl (deps: []) ──▶ vtl (deps: ['vsl']) ──▶ vsciml (deps: ['vsl', 'vtl'])
```

- `vsciml` MUST NOT duplicate dense linear algebra, FFT, ODE integrators, or reverse-mode AD
  already owned by `vsl` and `vtl`.
- Neither `vsl`, `vtl`, `vql`, `vpqc`, nor `vdl` may import `vsciml`.
