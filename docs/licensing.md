# Licensing and third-party material

This document records the repository's release policy; it is not legal advice.

## Software and repository-authored material

The source code, tests, scripts, and repository-authored software documentation are
released under the [MIT License](../LICENSE). Preserve the copyright and license notice
when redistributing substantial portions. A scientific citation is appreciated and is
separate from the legal license.

The packaged model registry, benchmark definitions, and benchmark reference results
are small, repository-authored traceability and regression artifacts. They are
distributed with the software under MIT. Their literature citations identify sources
and scientific context; they do not transfer copyright from the cited works or imply
that those authors validated KneeMechBridge.

## Input tables and literature-derived facts

The CSV files under `data/` are repository-authored summaries, not copies of raw study
datasets. In particular, `activity_loads.csv` records a small set of reported cohort
summary values with source and population limitations; `parameter_ranges.csv` is a
curated synthesis whose unresolved provenance is explicitly marked. The repository's
MIT license covers the files as authored here, but does not grant rights in underlying
articles, supplemental data, database rights, or third-party measurement datasets.

When adding data:

1. record the original source, exact license or reuse terms, and any attribution;
2. prefer links and extraction instructions over redistributing third-party files;
3. include only the minimum facts needed for reproducibility;
4. do not infer redistribution permission from public accessibility or a DOI; and
5. never commit identifiable participant data.

## Published article and source literature

The [associated review article](https://doi.org/10.3390/ijms27167462) is related
scholarly work and is not part of the MIT-licensed software merely because this
repository accompanies it. The version of record is open access under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); reuse of its text,
tables, supplementary material, or figures must follow that license's attribution
requirements. Cited source literature and third-party assets retain their own terms.

Do not add publisher PDFs, screenshots, copied journal figures, BioRender components,
or article artwork unless the relevant license explicitly permits repository
redistribution and its required attribution is documented here. Link to the lawful
source instead.

## Generated figures and run outputs

The figure generator draws plots, text, and schematic geometry from repository code and
data; the current generator does not embed article images, BioRender assets, or
copied publication figures. Its source is MIT-licensed. Project-authored figures created
solely by that generator may be reused under MIT with the software notice and citation,
but MIT does not override restrictions on any third-party data a user later supplies.

`outputs/` is intentionally gitignored. Publication figures and flagship run products
should be regenerated from the versioned source, not committed as opaque binaries or
timestamped local results. Figures and seeded numerical tables are reproducible in the
locked environment; flagship metadata timestamps and resolved output paths remain
run-specific. The durable exceptions are the compact benchmark inputs and canonical
numerical regression references under `benchmarks/`; these are reviewed as source-like
scientific artifacts.

Before any figure deposit or reuse, regenerate outputs from the release tag, inspect
every panel and caption, record the software version and seed, and apply the relevant
figure-license terms separately from this repository policy.
