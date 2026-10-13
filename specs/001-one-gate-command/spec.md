# Sprint 001 — One gate command

Status: done   Updated: 2026-10-13

## Outcome

Anyone working in this repo runs one command, `make check`, and gets the same verdict CI gives on
the pull request and the pre-push hook gives before a push. Until now the repo had no gate at all:
no Makefile, no workflow, and no `.claude/guard.toml`, so nothing ran before a change reached `main`.

## Acceptance criteria

- [x] `make check` runs `ruff format --check`, `ruff check`, `pyright` and `pytest`, and exits 0 on a
      clean checkout
- [x] The `Gate` job in `.github/workflows/ci.yml` runs `make check` and is green on the pull request
- [x] `Gate` is a required status check on `main`, with `enforce_admins` on

## Scope / non-goals

- In: `Makefile`, `.github/workflows/ci.yml`, `.claude/guard.toml` with all four sections,
  `specs/`, the house imports in `CLAUDE.md`.
- Out: any change to `logopt/`, `scripts/` or `trade.py`. Nothing needed fixing to go green.

## Approach

The templates in `~/.claude/skills/ci-standard/templates/`, adjusted in two places: the interpreter
is 3.12 (`requires-python = ">=3.12,<3.13"`, `.python-version`), and `uv sync` takes no `--extra`
because the dev tools are in `[dependency-groups]`.

## Tasks

- [x] Measure the four checks before writing the gate
- [x] Makefile, workflow, guard.toml
- [x] Green run on the PR
- [x] Branch protection

## Verification

`make check` from the repo root; then the `Gate` job on the pull request; then
`gh api repos/BigCandyBunny/log-optimal-portfolio/branches/main/protection`.

## Decisions & learnings (living log)

- 2026-10-13: Measured before writing anything, on bb, from a fresh clone: 31 files already
  formatted, `ruff check` clean, `pyright` 0 errors, 49 tests passed in 3.96 s. So the gate is the
  full `format lint typecheck test` with no named exclusions. That is unusual for a first gate in
  this estate (knowledge-system and ops-pred both went in with counted lint and pyright baselines)
  and it means a new finding in any of the four is the change's own.
- 2026-10-13: `[tdd] source = ["."]`, not `["logopt", "scripts"]`. `trade.py` sits at the root and
  writes the order list; naming the two directories would have left the one file that produces
  orders outside the test-first rule.
- 2026-10-13: The tests need no BigQuery. `test_sp500_bq.py` passes with no
  `LOGOPT_BQ_PROJECT` and no application-default credentials on bb, so the workflow declares no
  secrets and no service containers. Not checked: whether it passes for the right reason (a fake
  client) or skips; the count was 49 passed, 0 skipped.
- 2026-10-13: First run on the pull request was green (`Gate`, PR #1), with nothing changed to get
  there. `Gate` is now required on `main` and `enforce_admins` is on, read back from the API rather
  than from the PUT's response. Not done: pushing an empty commit straight to `main` to watch it be
  refused, which `house/ci.md` asks for.
