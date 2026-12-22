# Coding Agent Instructions

## Development

* When writing code comments, keep them short and concise, do not reference other code or previous behavior.
* Prefer keyword arguments over positional arguments, where there are more than 1-2 arguments and the ordering isn't abundantly clear.
* Inside our codebase, the NormalizedBoundingBox should be used, because it removes some ambiguity (regarding channels and axes). Just on user-facing interfaces should the BoundingBox and NDBoundingBox be used.

## Pull Requests

* Changelog entries go into `<package>/unreleased_changes/<PR>.md` of each changed package, named after the PR: `mono-<number>.md` for a monorepo PR, `<number>.md` for a webknossos-libs PR (see `webknossos/unreleased_changes/README.md`). Create it after opening the PR, in the monorepo with `uv run tools/changelog.py new webknossos-libs/<package>`. Don't add the PR link to the entries, the release appends it.
* We are using EffVer. Don't add items under "Breaking changes" unless explicitly instructed. Put them under "Changed" with the "**Breaking:**" prefix.
* Use the PR template at `.github/PULL_REQUEST_TEMPLATE.md`.
* Keep your summaries short and to the point.
* When adding comments or replies to PRs, always mention that Claude wrote them.

## Testing

* Run the tests of the `webknossos` package from `webknossos/` with `uv run test.py` (not `python -m pytest`). This is important so that all env vars and external dependencies (e.g. Webknossos server) are set up. You can also run individual tests with e.g. `uv run test.py tests/test_utils.py::test_call_with_retries_success`.
* However, running all tests takes several minutes and should be done by the CI. Try to pick a small subset of tests to run.

## Format, lint, typecheck

* After code changes, run `./precommit.sh` in the directory of each changed package (`webknossos/`, `cluster_tools/`).

## Documentation

* API documentation is generated from docstrings in the code.
* For CLI commands, the docs are in `docs/src/cli/`.
* New pages need to be registered in `docs/mkdocs.yml`.
