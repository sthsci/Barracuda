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

**Can BARRACUDA recover a 20% zero-rate fraction when 24.3% of NK cells record no kills?** The demo simulates 1,000 cells with the zero-inflated Gamma–Poisson model (ZI Gamma). It fits four competing models using only the kill counts and the observation time.

[![Of 243 simulated NK cells with no kills, 204 had a zero rate and 39 had a positive rate. The zero-inflated Gamma–Poisson model ranked first and all three 95% intervals contained the generating values.](https://raw.githubusercontent.com/sthsci/Barracuda/ce3a078fd43edbd6524ab0773d397f85693dcd17/docs/assets/barracuda-demo.gif)](docs/assets/barracuda-demo.mp4)

[Watch the one-minute demo in HD](docs/assets/barracuda-demo.mp4) · [View the joint posterior](#joint-posterior) · [Open the event-count demo](https://barracuda.clingenland.science/event-counts/donor-ignorant#donor-ignorant-workflow) · [Explore contact histories](https://barracuda.clingenland.science/trajectory)

The simulator assigned a zero rate to 204 cells. Another 39 had positive rates but killed no targets during the observation period. We know which cells belonged to each group because we simulated them. BARRACUDA estimates the fraction with a zero rate from the counts alone.

<details>
<summary>Reproduce the animation in the web app</summary>

1. Choose **Synthetic data** and the **Zero inflated heterogeneous Gamma Poisson** model. Set 1,000 cells, an observation time of 1, a mean rate of 4, a rate standard deviation of 2 and a zero-rate fraction of 0.20.
2. Set the simulation seed to `2026` and select **Generate synthetic data**.
3. Select all four models and choose **Custom**. Use 960 particles per chain, two chains, one CPU core and inference seed `2026`. Leave the priors at their defaults.
4. Run inference and compare the posterior intervals with the values you set. The animation compresses the sampling time.

</details>

Prefer a notebook? [Open the count tutorial in Colab](https://colab.research.google.com/github/sthsci/Barracuda/blob/main/notebooks/02_event_count_model_tutorial.ipynb) and set `RUN_INFERENCE = True` to fit the models. The [notebook collection](notebooks/README.md) also covers donor effects and ordered contact histories.

## Quick start in Python

Install [`cyto-barracuda`](https://pypi.org/project/cyto-barracuda/) in a Python 3.12 environment. The import name is `barracuda`.

```bash
python3.12 -m pip install cyto-barracuda==0.2.0
```

Run the example in a notebook or as a Python script. The mean rate and standard deviation refer to the cells with positive rates. Including the zero-rate group gives an expected population mean of 0.8 × 4 = 3.2 kills per cell over one time unit.

```python
import barracuda as bc

if __name__ == "__main__":
    counts, truth = bc.simulate_event_counts(
        model_key="hetero3", n_cells=1000, obs_time=1.0,
        mu_lambda=4.0, sigma_lambda=2.0, p_zero=0.2, seed=2026,
    )
    settings = bc.InferenceSettings(draws=960, chains=2, cores=1, seed=2026)
    fits = bc.run_count_models(counts, observation_time=1.0, settings=settings)
    print(bc.evidence_table(fits)[["model_key", "log_evidence", "is_best"]])

    summary = bc.summary_table(fits, hdi_prob=0.95)
    recovery = summary.loc[summary["model_key"] == "hetero3"].copy()
    recovery["ground_truth"] = recovery["parameter"].map(truth)
    columns = ["parameter", "ground_truth", "mean", "hdi_2.5%", "hdi_97.5%"]
    print(recovery[columns].to_string(index=False))
```

The zero-inflated Gamma–Poisson model (`hetero3`) had the highest `log_evidence` of the four models. **All three 95% highest density intervals contained their generating values in this run.**

| ZI Gamma parameter | Ground truth | Posterior mean | 95% highest density interval |
| --- | ---: | ---: | ---: |
| Mean of positive rates (`mu_lambda`) | 4.00 | 4.00 | 3.79–4.22 |
| SD of positive rates (`sigma_lambda`) | 2.00 | 2.13 | 1.87–2.38 |
| Zero-rate fraction (`p_zero`) | 20.0% | 18.7% | 15.6–22.0% |

This example uses one simulated dataset. To assess how reliably the model recovers the parameters, repeat the simulation with different seeds and [check stability across chains and particle counts](https://sthsci.github.io/Barracuda/guides/validation/).

### Joint posterior

At **0:39** in the demo, the diagonal shows the posterior for each parameter. The panels below it show which combinations of two parameters the data support. In this fit, a larger zero-rate fraction tends to accompany a higher mean and a smaller standard deviation among the positive rates.

![Joint posterior of the ZI Gamma model. The stars mark the generating values of 4, 2 and 20%. All three pairs fall inside the corresponding 50% contours.](docs/assets/barracuda-joint-posterior.png)

The blue contours enclose 50%, 80% and 95% of each pair’s estimated posterior probability. We used Gaussian kernel density estimates from 1,920 paired draws. The stars mark the ground truth.

[Full-resolution figure](docs/assets/barracuda-joint-posterior.png) · [Vector figure](docs/assets/barracuda-joint-posterior.svg)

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
