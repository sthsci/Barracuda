# BARRACUDA

`barracuda` is the reusable scientific API for **BARRACUDA: Bayesian Analysis
Resolving Randomness and Alternative Causes Underlying Differential Activity**.
It supports event-count and ordered-trajectory simulation, PyMC inference,
donor-aware hierarchies, marginal-likelihood model comparison, validation,
cumulative Bayes-factor scans, diagnostics, plotting, and reproducible export.

[Web application](https://barracuda.clingenland.science/) · [Tutorials](https://github.com/sthsci/Barracuda/tree/main/notebooks) · [Preprint](https://doi.org/10.64898/2026.09.16.752048) · [PyPI](https://pypi.org/project/cyto-barracuda/)

!!! warning "Alpha research software"

    Version 0.2 is an alpha API. Pin
    exact versions and retain inputs, priors, settings, seeds, raw posterior
    draws, and evidence-direction metadata for every reported analysis.

## Choose a workflow

| Goal | Start here |
|---|---|
| Simulate or fit event counts | [Event-count guide](guides/event-counts.md) |
| Separate donor and cellular variation | [Donor-aware guide](guides/donor-aware.md) |
| Fit ordered contact-kill histories | [Trajectory guide](guides/trajectories.md) |
| Test parameter recovery | [Scientific validation](guides/validation.md) |
| Measure evidence versus sample size | [Bayes-factor scans](guides/bayes-factor-scans.md) |
| Check or visualize results | [Plotting and diagnostics](guides/plotting-diagnostics.md) |
| Look up a function | [API reference](api/index.md) |

## Install

```bash
python -m pip install cyto-barracuda
```

BARRACUDA currently supports Python 3.12. Inference uses PyMC Sequential Monte Carlo
(SMC); runtime and memory can increase steeply with particles, chains, cells,
quadrature nodes, fitted models, scenarios, and replicates.

## Core principles

1. **Validate first.** Public validators return canonical copies and reject
   ambiguous or unsafe inputs before an expensive fit starts.
2. **Keep evidence directed.** A positive `log_BF_A_vs_B` supports `A`, the
   numerator named in the column.
3. **Retain posterior draws.** A plot or rounded table cannot reproduce a fit.
4. **Separate exploration from reporting.** Smoke settings are useful for code
   checks, not scientific conclusions.
5. **Treat privacy as a data-governance responsibility.** Local execution does
   not make sensitive data suitable for publication or CI logs.

## Cite BARRACUDA

Sung E, Hosty C, Hazime KS, Peiser L, Stepan L, Davis DM and Perez-Carrasco R (2026).
[A Bayesian framework reveals heterogeneous and stochastic decision-making in NK cell cytotoxicity](https://doi.org/10.64898/2026.09.16.752048). *bioRxiv*.

Include the version of `cyto-barracuda` used for your analysis. See the
[research repository](https://github.com/sthsci/Barracuda#reproduce-the-paper)
for the figure index and the [Zenodo record](https://doi.org/10.5281/zenodo.22085204)
for the archived research code (0.1.0).
