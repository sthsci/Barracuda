<p align="center">
  <img src="webapp/assets/barracuda-abstract-consistent-posterior-mark.png" width="136" alt="Barracuda over a posterior distribution">
</p>

<h1 align="center">BARRACUDA</h1>

<p align="center"><strong>Bayesian inference of single-cell cytotoxicity</strong></p>

<p align="center">
  <a href="https://doi.org/10.64898/2026.09.16.752048"><img src="https://img.shields.io/badge/bioRxiv-10.64898%2F2026.09.16.752048-565497" alt="bioRxiv preprint DOI 10.64898/2026.09.16.752048"></a>
  <a href="https://doi.org/10.5281/zenodo.22085204"><img src="https://img.shields.io/badge/Zenodo-10.5281%2Fzenodo.22085204-176A97" alt="Zenodo software DOI 10.5281/zenodo.22085204"></a>
  <a href="https://pypi.org/project/cyto-barracuda/"><img src="https://img.shields.io/pypi/v/cyto-barracuda?label=PyPI&amp;color=007A76" alt="PyPI version of cyto-barracuda"></a>
  <a href="https://pypi.org/project/cyto-barracuda/#metadata"><img src="https://img.shields.io/badge/Python-3.12-3776AB" alt="Python 3.12"></a>
  <a href="https://sthsci.github.io/Barracuda/"><img src="https://img.shields.io/badge/docs-API-376C84" alt="API documentation"></a>
  <a href="https://github.com/sthsci/Barracuda/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-467053" alt="MIT license"></a>
</p>

<p align="center">
  <a href="https://barracuda.clingenland.science/"><strong>Open the web app</strong></a> ·
  <a href="https://sthsci.github.io/Barracuda/">Documentation</a> ·
  <a href="notebooks/README.md">Tutorials</a> ·
  <a href="https://doi.org/10.64898/2026.09.16.752048">Preprint</a> ·
  <a href="https://pypi.org/project/cyto-barracuda/">PyPI</a>
</p>

**Two natural killer (NK) cells each kill two targets in four contacts. Does it matter which contacts were lethal?**

BARRACUDA uses single-cell observations to estimate how much killing activity varies between cells and donors, how much variation chance alone could explain, and whether earlier encounters help predict the outcome of the next contact.

![Two NK cells each kill twice. Cell A kills on its first two contacts and cell B on its last two. The count model sees identical totals, while the trajectory model retains the order.](docs/assets/workflow.svg)

## Try BARRACUDA

[Open the event-count demo](https://barracuda.clingenland.science/event-counts/donor-ignorant#donor-ignorant-workflow) and choose **Synthetic data**. Generate counts, fit all four models and check whether the model that generated the data has the strongest evidence. You can run the analysis without an account.

[![Animation of a fit to 120 simulated cells. The Gamma–Poisson model ranks first and its 95% interval for the mean rate includes the simulated value of 4.](docs/assets/barracuda-demo.gif)](https://barracuda.clingenland.science/event-counts/donor-ignorant#donor-ignorant-workflow)

*This 26-second animation illustrates a fit to 120 simulated cells. The [Python example](#quick-start-in-python) uses the same data and settings. Inference time depends on the data and sampling settings.*

Prefer a notebook? [Open the count tutorial in Colab](https://colab.research.google.com/github/sthsci/Barracuda/blob/main/notebooks/02_event_count_model_tutorial.ipynb) and set `RUN_INFERENCE = True` to fit the models. The [notebook collection](notebooks/README.md) also covers donor effects and ordered contact histories.

## Quick start in Python

Install [`cyto-barracuda`](https://pypi.org/project/cyto-barracuda/) in a Python 3.12 environment. The import name is `barracuda`.

```bash
python3.12 -m pip install cyto-barracuda==0.2.0
```

Run this notebook cell to simulate 120 cells with a population mean rate of 4 events per unit time and a between-cell standard deviation of 2. The example fits four models to the same counts.

```python
import barracuda as bc

counts, _ = bc.simulate_event_counts(
    model_key="dis2p", n_cells=120, obs_time=1.0,
    mu_lambda=4.0, sigma_lambda=2.0, p_zero=0.0, seed=2026,
)
settings = bc.InferenceSettings(draws=1024, chains=1, cores=1, seed=2026)
fits = bc.run_count_models(counts, observation_time=1.0, settings=settings)
print(bc.evidence_table(fits)[["model_key", "log_evidence", "is_best"]])
print(bc.summary_table(fits, hdi_prob=0.95).drop(columns="model").to_string(index=False))
```

In the demo, the Gamma–Poisson model (`dis2p`) generated the counts and had the highest `log_evidence` under the chosen priors. In the second table, look for `mu_lambda` under `dis2p`. Its posterior mean was **4.40** and its 95% highest density interval was **3.75–5.03**, which includes the simulated population mean of 4.

This single-chain example is for exploration. Estimates can vary between runs. For reported results, [check stability across chains and particle counts](https://sthsci.github.io/Barracuda/guides/validation/).

## Choose an analysis

| What did you record? | What can you learn? | Guide |
| --- | --- | --- |
| Contacts or kills per cell over a fixed time | Compare a shared Poisson rate with continuously varying rates, an extra fraction of cells with zero activity, or both. | [Event counts](https://sthsci.github.io/Barracuda/guides/event-counts/) |
| Counts and a donor ID for each cell | Estimate variation among cells within a donor and variation between donors. | [Donor effects](https://sthsci.github.io/Barracuda/guides/donor-aware/) |
| A sequence of lethal and non-lethal contacts for each cell | Test whether prior outcomes predict killing probability after accounting for differences in baseline activity. | [Trajectories](https://sthsci.github.io/Barracuda/guides/trajectories/) |

BARRACUDA uses sequential Monte Carlo in PyMC to estimate posterior distributions and marginal likelihoods. Bayes factors compare models fitted to the same observations. [Bayesian inference 101](https://barracuda.clingenland.science/bayesian-101) explains how to interpret them.

## Reproduce the paper

The figure links open the assembled PDFs. The notebooks generate the underlying analyses and panels. See the [reproduction guide](docs/reproduction.md) for the scripts, execution order and sampling settings.

| Figures | Analysis | Notebooks |
| --- | --- | --- |
| [1](figures/figure_1.pdf) | Recover known rates from simulated counts | [Parameter recovery](section_1/notebook/plot_1.ipynb) |
| [2](figures/figure_2.pdf), [S1](figures/figure_S1.pdf) | Distinguish count models as sample size and generating parameters vary | [Sample size](section_1/notebook/plot_2_bf_vs_samplesize.ipynb) · [Ground truth](section_1/notebook/plot_2_bf_vs_groundtruth.ipynb) |
| [3](figures/figure_3.pdf), [S2](figures/figure_S2.pdf) | Compare contact and kill counts across conditions | [Pooled counts](section_2/notebooks/analysis_1.ipynb) |
| [S3](figures/figure_S3.pdf), [S4](figures/figure_S4.pdf), [S5](figures/figure_S5.pdf) | Separate donor and cell variation | [Hierarchical fit](section_2/notebooks/analysis_1_donor.ipynb) · [Summary](section_2/notebooks/ananlysis_1_donor_summary.ipynb) |
| [4](figures/figure_4.pdf) | Recover history effects from simulated trajectories | [Trajectory validation](section_3/notebooks/plot_1_trajmodel.ipynb) |
| [5](figures/figure_5.pdf), [S6](figures/figure_S6.pdf) | Test for history dependence in experimental contacts | [Contact histories](section_4/notebooks/analysis_2.ipynb) |

**Data availability.** The [data directory](data/) contains derived analysis tables. The repository excludes raw microscopy movies and the complete experimental dataset. Direct data-access enquiries to [Elephes Sung](mailto:eu23@ic.ac.uk). Use synthetic or approved anonymised data in the public app.

## Citation

If you use BARRACUDA, cite the preprint and identify the software version you ran.

> Elephes Sung, Cathal Hosty, Khodor S. Hazime, Leanne Peiser, Lara Stepan, Daniel M. Davis and Ruben Perez-Carrasco (2026). [A Bayesian framework reveals heterogeneous and stochastic decision-making in NK cell cytotoxicity](https://doi.org/10.64898/2026.09.16.752048). *bioRxiv*.

The [Zenodo archive](https://doi.org/10.5281/zenodo.22085204) records research release 0.1.0. The [Python package](https://pypi.org/project/cyto-barracuda/) has its own version history. [CITATION.cff](CITATION.cff) lists the software authors and the preferred paper citation separately.

## Development and licence

See the [local setup guide](docs/local-setup.md) for tests, Dash, CSV examples and Docker. The [standalone package](https://github.com/sthsci/Barracuda/tree/pypackage) contains the Python API. To report a problem, [open an issue](https://github.com/sthsci/Barracuda/issues) with a minimal synthetic example.

BARRACUDA stands for *Bayesian Analysis Resolving Randomness and Alternative Causes Underlying Differential Activity*. The code is available under the [MIT licence](LICENSE).
