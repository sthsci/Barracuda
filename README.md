<p align="center">
  <img src="webapp/assets/barracuda-abstract-consistent-posterior-mark.png" width="136" alt="Barracuda over a posterior distribution">
</p>

<h1 align="center">BARRACUDA</h1>

<p align="center"><strong>Bayesian inference of single-cell cytotoxicity</strong></p>

<p align="center"><em>Bayesian Analysis Resolving Randomness and Alternative Causes Underlying Differential Activity</em></p>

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

**Why do some natural killer (NK) cells kill several targets while others kill none?**

BARRACUDA uses single-cell counts and contact histories to ask how much variation chance can explain and whether earlier encounters help predict the outcome of the next contact.

![Two groups average one kill per NK cell despite different counts. A shared Poisson rate also produces repeated kills. Two lethal or two non-lethal contacts lead to different histories before contact three.](docs/assets/workflow.svg)

**1. What does the average hide?** In both groups above, the mean is one kill per NK cell. Only the individual counts reveal that all five cells killed in group A, whereas just two did in group B.

**2. Do double or serial killers form distinct populations?** Suppose every NK cell has the same killing rate, with one expected kill during the observation period. A Poisson model still predicts that **18.4%** of cells kill exactly twice and **8.0%** kill three or more times. Different counts alone cannot establish intrinsic differences in killing activity.

BARRACUDA tests whether the data support variation in killing rates beyond these chance fluctuations. Even when rates vary, cells may differ in how often they encounter targets. The current models allow a continuous range of rates and an optional zero-rate population. They do not identify distinct double-killer or serial-killer populations.

**3. How much does contact history change the predicted chance of a kill?** BARRACUDA compares models with and without history dependence. It estimates how much each previous lethal or non-lethal contact contributes to the probability of killing at the next encounter, accounting for differences in baseline activity.

<details>
<summary>How does the model use contact history?</summary>

Before contact $j$, let $s_{ij}$ and $f_{ij}$ count the earlier lethal and non-lethal contacts of cell $i$. The history-dependent model gives the probability $p_{ij}$ of a kill at that contact.

$$
\operatorname{logit}(p_{ij}) = \eta_i + \beta_s s_{ij} + \beta_f f_{ij}
$$

The baseline $\eta_i$ can be shared or vary across cells. Each earlier lethal contact multiplies the odds of killing by $e^{\beta_s}$, and each earlier non-lethal contact multiplies them by $e^{\beta_f}$. At the same baseline, the odds after two kills relative to two non-lethal contacts are $e^{2(\beta_s-\beta_f)}$.

The model uses cumulative counts. A kill followed by a non-lethal contact gives the same prediction for contact three as the reverse order. A history association alone cannot establish that an earlier contact caused a change in the cell.

</details>

## Try BARRACUDA

[Open the event-count demo](https://barracuda.clingenland.science/event-counts/donor-ignorant#donor-ignorant-workflow) and choose **Synthetic data**. Generate counts, fit all four models and check whether the model that generated the data has the strongest evidence. You can run the analysis without an account.

[![Animated walkthrough of a fit to 120 simulated NK cells. Gamma–Poisson has the strongest support. A separate illustration compares the chance of a kill after two lethal or two non-lethal contacts.](docs/assets/barracuda-demo.gif)](docs/assets/barracuda-demo.mp4)

[Watch the 30-second demo in HD](docs/assets/barracuda-demo.mp4) · [Try the contact history demo](https://barracuda.clingenland.science/trajectory)

The animation uses the [Python example](#quick-start-in-python) for the count analysis and compresses the sampling time. The final scene uses illustrative history effects. Estimating those effects requires the sequence of contact outcomes for each cell.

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

The Gamma–Poisson model (`dis2p`) generated the counts and had the highest `log_evidence` in this run. The two parameters show why it helps to look beyond the mean.

| Gamma–Poisson parameter | Simulated value | Posterior mean | 95% highest density interval |
| --- | ---: | ---: | ---: |
| Mean killing rate (`mu_lambda`) | 4 | 4.40 | 3.75–5.03 |
| Between-cell standard deviation (`sigma_lambda`) | 2 | 2.90 | 2.22–3.69 |

The interval for the mean includes the simulated value of 4. In this sample, the model overestimated the spread of killing rates. The entire interval for the standard deviation lies above 2.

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

The code is available under the [MIT licence](LICENSE).
