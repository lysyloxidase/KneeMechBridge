# Contributing to KneeMechBridge

Contributions are welcome when they preserve the project's scientific scope and
traceability. Please start with a focused issue for changes that alter equations,
reference values, public APIs, benchmark results, or scientific interpretation.
Use the scientific/model issue template for suspected model or provenance errors.

Be respectful and specific in discussions.

## Development setup

Python 3.11 or newer and [uv](https://docs.astral.sh/uv/) are the supported
developer path:

```shell
uv sync
uv run --frozen python scripts/validate_repository.py
```

`uv sync` installs the locked default development group. End users who only need
the package can use `uv sync --no-dev`; the dashboard runtime is available with
`uv sync --extra app --no-dev`.

The master validation command checks formatting, lint, types, tests and coverage,
benchmark regressions, CLI and figure smoke paths, and package builds. Useful
individual commands while developing are:

```shell
uv run ruff format .
uv run ruff check .
uv run mypy src/kneemechbridge
uv run pytest
```

## Scientific changes

Every new scientific equation or cross-scale transfer must include all of the
following:

1. **Source/reference:** a stable primary citation where one exists, with the
   reference's role stated accurately. Mark repository syntheses and heuristics as
   such; a citation is not evidence that the complete software output is validated.
2. **Assumptions:** the mathematical, material, geometric, and statistical
   simplifications needed to interpret the implementation.
3. **Units:** input and output units, including dimensionless quantities and sign or
   coordinate conventions.
4. **Validity domain:** supported ranges, populations, loading conditions, and known
   failure or out-of-domain conditions.
5. **Test case:** numerical unit tests, limit or analytical checks where possible,
   and an explicit regression case for a changed public result.
6. **Registry entry:** a matching entry in the packaged model registry, including
   provenance, code location, validation anchor, and maturity.

Also update affected documentation and programmatic domain warnings. Never turn a
warning off merely to make an example appear successful. If a seeded result changes,
explain why; updates to `benchmarks/reference_results.json` require scientific review
and must not be treated as routine snapshot refreshes.

Do not describe analytical verification, numerical regression, or parent-model
surrogate fidelity as empirical or clinical validation. Do not call the software
patient-specific, a clinical predictor, or a clinically validated digital twin
without evidence satisfying those claims. The software is not clinical decision
support.

## Tests, data, and pull requests

- Add tests that would fail without the proposed change and keep random procedures
  deterministically seeded.
- Keep unrelated formatting or generated files out of the change.
- Do not commit `outputs/`, environments, caches, build products, or `*.egg-info`.
  Publication figures and flagship outputs are regenerated from source. The small
  benchmark inputs and reference results under `benchmarks/` are intentional tracked
  artifacts.
- Confirm that contributed data may be redistributed, record its source and license,
  and do not upload identifiable participant data or copyrighted publication assets.
- Describe compatibility impact, assumptions, validation evidence, and remaining
  limitations in the pull request.
- Run the master validation command before requesting review.

Report security-sensitive defects privately as described in [SECURITY.md](SECURITY.md),
not in a public issue.
