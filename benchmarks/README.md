# KneeMechBridge scientific benchmarks

This directory contains five transparent, versioned software-regression cases:

1. two-leg standing;
2. level walking;
3. stair ascent;
4. stair descent; and
5. deep knee bend.

The activity inputs are the current `ACTIVITY_LOADS` mean peak multipliers. They
come from instrumented total-knee-replacement telemetry summarized by the review:
107%, 261%, 316%, 346%, and 253% body weight, respectively. They describe a
small arthroplasty cohort and are **not** universal native-knee norms,
subject-specific loads, or clinical validation targets.

The exact source is Kutzner et al. (2010), *Loading of the knee joint during
activities of daily living measured in vivo in five subjects*,
[DOI 10.1016/j.jbiomech.2010.03.046](https://doi.org/10.1016/j.jbiomech.2010.03.046).

`cases.json` records every shared model input. Each case produces a nominal
whole-joint force, mean contact pressure, fluid and solid stress partition,
apparent linear strain, Darcy flux, validation ladder, and domain warnings. The
deep-knee-bend case is the sole variant that enables the existing
tissue-to-membrane heuristic. Its cell and mechanosensor outputs are explicitly
uncalibrated/illustrative; the other four cases retain `null` cell outputs.

## Reproduce the reference

From the repository root, run:

```shell
uv run --frozen python benchmarks/generate_reference_results.py
```

The script deliberately omits a generation timestamp, so identical inputs and
software produce byte-for-byte stable JSON. It uses 512 samples and seed
`20260811`. Every activity reuses the same draws (common random numbers), making
cross-activity differences attributable to the activity multiplier rather than
different random samples. The distributions remain independent, uncalibrated
scenario assumptions—not clinical confidence distributions or population priors.

## Regression tolerances

`reference_results.json` embeds metric-specific relative and absolute
tolerances. Relative tolerances are appropriate because force, strain, and flux
span many orders of magnitude; absolute floors make comparisons well-defined
near zero. The bounds are many orders smaller than input uncertainty, allowing
only inconsequential floating-point/library variation. Because the ensemble is
seeded, interval comparisons receive numerical portability tolerance—not a
sampling-error allowance. A change outside tolerance should prompt scientific
review and intentional regeneration of the references.

The typed API is available from `kneemechbridge.benchmarks`, chiefly
`load_benchmark_cases()`, `run_benchmark_case()`, `run_benchmark_suite()`, and
`write_reference_results()`.
