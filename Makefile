# Gate targets — log-opt.
#
# `check` is THE gate: ci.yml runs it, and so does the `guard.py ci` pre-push
# hook via [ci] gate in .claude/guard.toml. One list, two callers.
#
# All four parts were clean when the gate was first turned on (2026-10-13, on
# bb): 31 files formatted, ruff clean, pyright 0 errors, 49 tests passed. So
# nothing is excluded, and a new finding in any of them is the change's own.
#
# --frozen everywhere, matching CI's `uv sync --frozen`.
.PHONY: check format lint typecheck test fix

check: format lint typecheck test

format:
	uv run --frozen ruff format --check .

lint:
	uv run --frozen ruff check .

typecheck:
	uv run --frozen pyright

test:
	uv run --frozen pytest -q

# `format` above CHECKS rather than rewrites: the gate must be a question, not
# an action, or CI and the pre-push hook disagree about what they tested.
fix:
	uv run --frozen ruff format .
	uv run --frozen ruff check --fix .
