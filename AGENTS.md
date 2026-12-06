# Project instructions

## Verification

- Run `make precommit` for local lint, formatting, and size checks. Run only focused tests locally with `pytest -n0 path/to/test_file.py`.
- Run strict type checking, full test suites, coverage, and live provider tests in GitHub Actions. The CI commands are `make check`, `make test-cov`, and `make test-functional-live-serial`.
- During `/gstack-ship`, use CI evidence for the candidate tree. If the expected evidence is missing, start or wait for CI. Keep the heavy lanes in CI, including when gstack offers `--run-uncarried-here`.
- Keep Git hooks enabled. See [CI and local checks](docs/DEVELOPMENT.md#ci-and-local-checks) for setup.
