# Release checklist

Use this checklist for a tagged software release. It does not authorize article,
journal, or archive metadata that has not been verified.

## 1. Prepare and review

- [ ] Work from a clean branch and review the complete diff, including data and
      generated reference changes.
- [ ] Confirm the scientific scope, assumptions, units, validity domains, warning
      behavior, validation maturity, and model-registry mappings remain accurate.
- [ ] Audit every changed citation and DOI against a primary or authoritative source.
- [ ] Search for secrets, credentials, identifiable data, absolute local paths, and
      temporary files.
- [ ] Confirm no copied journal/article figures, BioRender assets, or externally
      licensed data have entered the repository without written redistribution terms.
- [ ] Confirm `outputs/`, environments, caches, build products, and `*.egg-info` are
      absent from the release commit. Keep canonical benchmark references under
      `benchmarks/`.

## 2. Version and dependencies

- [ ] Choose the semantic version and update the authoritative package metadata.
- [ ] Confirm the package, `kneemechbridge --version`, reproducibility records,
      documentation, and `CITATION.cff` report the same version.
- [ ] Update `CITATION.cff`'s release date only when the software release exists.
- [ ] Run `uv lock` intentionally after dependency changes, review `uv.lock`, then run:

```shell
uv lock --check
uv sync --locked
```

## 3. Validate and build

- [ ] Run the mandatory repository validation:

```shell
uv run --frozen python scripts/validate_repository.py
```

`make validate` is a convenience alias. Do not regenerate a benchmark reference merely
to silence a regression failure; investigate and document the scientific reason.

- [ ] Build a clean wheel and source distribution:

```shell
uv build
```

- [ ] Inspect both archives. They must include package code, `model_registry.json`, and
      packaged benchmark definitions, and exclude environments, tests caches, build
      junk, local paths, article source files, and generated `outputs/`.
- [ ] Install the wheel in a fresh temporary environment and run the import, version,
      `models`, and `benchmark` smoke commands.
- [ ] Follow the clean-clone procedure in the README and verify the flagship example,
      figure generator, tests, CLI benchmark, and headless Streamlit health check.

## 4. Citation and licensing

- [ ] Confirm `CITATION.cff` describes the software and contains no unverified article
      DOI, journal issue, article number, repository URL, or publication date.
- [ ] Review [licensing.md](licensing.md) for every newly added dataset or asset.
- [ ] Confirm third-party sources are cited without implying their endorsement,
      validation of this software, or transfer of copyright.

## 5. Publish

- [ ] Commit the reviewed release state and create an annotated tag such as `v0.1.0`.
- [ ] Push only after the final human review and CI success.
- [ ] Create the GitHub release from that exact tag and attach only intentional build
      artifacts; record checksums when distributing archives outside GitHub.
- [ ] Enable GitHub private vulnerability reporting and verify the instructions in
      `SECURITY.md` against the public repository settings.
- [ ] Verify the public repository URL, installation instructions, and citation display.
- [ ] If desired, archive the public tagged release with Zenodo and add its real software
      DOI only after the archive exists. Never reserve or invent a DOI in release text.
- [ ] Add an associated article's DOI and final bibliographic metadata only after
      publication can be verified through the publisher or DOI registration record.
- [ ] Verify any repository URL cited by the associated article or a correction; do not
      claim that a non-public or placeholder URL has been archived.
