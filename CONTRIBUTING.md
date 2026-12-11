# Contributing to VSciML

Thank you for contributing to `vlang-science/vsciml`. Please read this guide before writing code
or opening a pull request.

---

## Step 0 — Issue First (Mandatory Policy)

**Every new feature, refactor, API addition, or module change must be discussed in a GitHub issue
BEFORE you open a PR.**

1. Check [`ROADMAP.md`](ROADMAP.md) for an existing scoped issue you can claim, or open a new issue
   using `.github/ISSUE_TEMPLATE/`.
2. **Danger.js enforcement:** the PR description must contain a closing or reference keyword
   followed by an issue, for example `Closes #123`, `Fixes #123`, `Resolves #123`, `Refs #123`,
   or `Part of #123`. A bare `#123`, a number in the title, or text inside HTML comments does not
   count.

---

## Step 1 — Module Placement & Engine Reuse

Before creating any file, read [`AGENTS.md`](AGENTS.md) and
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

- Reuse `vsl` (`vsl.ode`, `vsl.la`, `vsl.fft`, `vsl.dist`, `vsl.stats`) and `vtl` (`vtl`,
  `vtl.autograd`, `vtl.nn`) instead of duplicating numerical engines.
- **Do not create new top-level directories or `v.mod` submodules** unless the linked issue
  explicitly approves them.

---

## Step 2 — Coding, Documentation, and Testing Standards

- Format V files before committing (`v fmt -w <files>`).
- Every `pub fn`, `pub struct`, `pub interface`, `pub enum`, `pub type`, and `pub const` outside
  tests, examples, and benchmarks must have an immediate `//` doc comment (`missing_public_docs=0`).
- **Never chain several `or { return }` blocks inside one `fn test_*`**; an early `return`
  silently skips subsequent assertions. Propagate `!` on test functions or check explicit `err`
  branches cleanly.
- Every numerical solver must include analytical baseline accuracy checks and negative/boundary
  validation tests.
