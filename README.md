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

An average of one kill per cell can hide large differences between NK cells. BARRACUDA tests how much of that variation chance can explain and whether earlier contacts predict the outcome of the next encounter.

![Two groups average one kill per NK cell. Their individual counts differ. A shared Poisson rate can also produce repeated kills. Two contact histories illustrate how to compare the chance of a kill on the third contact.](docs/assets/workflow.svg)

Suppose all NK cells share the same killing rate and average one kill each. A Poisson model predicts that **18.4%** will kill twice and **8.0%** will kill three or more times. These counts alone cannot identify distinct populations of double or serial killers.

<details>
<summary>What can the models tell us about individual cells?</summary>

**Killing rates.** The count models compare a shared rate with a continuous distribution of rates. Either model can include a group with rate zero. Rates can vary because cells encounter targets at different frequencies, so variation alone does not establish an intrinsic difference in killing activity.

**Contact history.** The trajectory models estimate how earlier lethal and non-lethal contacts predict the next outcome. For cell $i$, let $s_{ij}$ and $f_{ij}$ count those outcomes before contact $j$. The model gives the probability $p_{ij}$ of a kill at contact $j$ as

$$
\operatorname{logit}(p_{ij}) = \eta_i + \beta_s s_{ij} + \beta_f f_{ij}
$$

The baseline $\eta_i$ can be shared or vary across cells. Each previous lethal contact multiplies the odds of a kill by $e^{\beta_s}$ and each non-lethal contact by $e^{\beta_f}$. At the same baseline, the odds ratio after two lethal versus two non-lethal contacts is $e^{2(\beta_s-\beta_f)}$.

Only the cumulative counts enter this prediction. A kill followed by a non-lethal contact gives the same prediction for contact three as the reverse order. An association with history does not establish causation.

</details>

## Try BARRACUDA

Of 1,000 simulated NK cells, **243 recorded no kills**. The simulator assigned a zero rate to 204 of them. The other 39 had positive rates but killed no targets during the observation period.

[![One-minute walkthrough of a zero-inflated Gamma–Poisson fit to 1,000 simulated NK cells.](https://raw.githubusercontent.com/sthsci/Barracuda/ce3a078fd43edbd6524ab0773d397f85693dcd17/docs/assets/barracuda-demo.gif)](docs/assets/barracuda-demo.mp4)

[Watch the demo in HD](docs/assets/barracuda-demo.mp4) · [Open the event-count demo](https://barracuda.clingenland.science/event-counts/donor-ignorant#donor-ignorant-workflow) · [Explore contact histories](https://barracuda.clingenland.science/trajectory)

Using only counts and observation time, BARRACUDA estimated that **18.7%** of cells had a zero rate (95% highest density interval 15.6–22.0%). The input was 20%. The fraction with no observed kills was 24.3%.

<details>
<summary>Repeat the simulation in the web app</summary>

1. Choose **Synthetic data** and **Zero inflated heterogeneous Gamma Poisson**. Set 1,000 cells, observation time 1, mean rate 4, rate standard deviation 2 and zero-rate fraction 0.20.
2. Set the simulation seed to `2026` and select **Generate synthetic data**.
3. Select all four models. Under **Custom**, use 960 particles per chain, two chains, one CPU core and inference seed `2026`. Keep the default priors.
4. Run inference and compare the estimates with the inputs. The video shortens the sampling time.

</details>

## Quick start in Python

Install [`cyto-barracuda`](https://pypi.org/project/cyto-barracuda/) with Python 3.12 or [open the tutorial in Colab](https://colab.research.google.com/github/sthsci/Barracuda/blob/main/notebooks/02_event_count_model_tutorial.ipynb) and set `RUN_INFERENCE = True`.

```bash
python3.12 -m pip install cyto-barracuda==0.2.0
```

<details>
<summary>Run the Python example and check the estimates</summary>

The mean and standard deviation describe cells with positive rates. Across all cells, the expected count is 0.8 × 4 = 3.2 kills per cell in one time unit.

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

The zero-inflated Gamma–Poisson model (`hetero3`) ranked first by marginal likelihood. All three 95% intervals contained the input values in this simulation.

| ZI Gamma parameter | Ground truth | Posterior mean | 95% highest density interval |
| --- | ---: | ---: | ---: |
| Mean of positive rates (`mu_lambda`) | 4.00 | 4.00 | 3.79–4.22 |
| SD of positive rates (`sigma_lambda`) | 2.00 | 2.13 | 1.87–2.38 |
| Zero-rate fraction (`p_zero`) | 20.0% | 18.7% | 15.6–22.0% |

To assess recovery across datasets, vary the simulation seed and [check stability across chains and particle counts](https://sthsci.github.io/Barracuda/guides/validation/).

</details>

## Choose an analysis

| Your data | Question | Guide |
| --- | --- | --- |
| Contacts or kills per cell in a fixed time | Can chance explain the variation in counts? | [Event counts](https://sthsci.github.io/Barracuda/guides/event-counts/) |
| Counts with donor IDs | How much do rates vary within and between donors? | [Donor effects](https://sthsci.github.io/Barracuda/guides/donor-aware/) |
| Ordered contact outcomes | Do previous contacts help predict the next kill at a given baseline activity? | [Trajectories](https://sthsci.github.io/Barracuda/guides/trajectories/) |

BARRACUDA uses sequential Monte Carlo in PyMC to estimate posterior distributions and marginal likelihoods. [Bayes factors](https://barracuda.clingenland.science/bayesian-101) compare models fitted to the same observations.

## Reproduce the paper

The [reproduction guide](docs/reproduction.md) lists the scripts, run order and sampling settings.

<details>
<summary>Find a paper figure and its analysis notebooks</summary>

| Figures | Analysis | Notebooks |
| --- | --- | --- |
| [1](figures/figure_1.pdf) | Recover known rates from simulated counts | [Parameter recovery](section_1/notebook/plot_1.ipynb) |
| [2](figures/figure_2.pdf), [S1](figures/figure_S1.pdf) | Distinguish count models as sample size and generating parameters vary | [Sample size](section_1/notebook/plot_2_bf_vs_samplesize.ipynb) · [Ground truth](section_1/notebook/plot_2_bf_vs_groundtruth.ipynb) |
| [3](figures/figure_3.pdf), [S2](figures/figure_S2.pdf) | Compare contact and kill counts across conditions | [Pooled counts](section_2/notebooks/analysis_1.ipynb) |
| [S3](figures/figure_S3.pdf), [S4](figures/figure_S4.pdf), [S5](figures/figure_S5.pdf) | Separate donor and cell variation | [Hierarchical fit](section_2/notebooks/analysis_1_donor.ipynb) · [Summary](section_2/notebooks/ananlysis_1_donor_summary.ipynb) |
| [4](figures/figure_4.pdf) | Recover history effects from simulated trajectories | [Trajectory validation](section_3/notebooks/plot_1_trajmodel.ipynb) |
| [5](figures/figure_5.pdf), [S6](figures/figure_S6.pdf) | Test for history dependence in experimental contacts | [Contact histories](section_4/notebooks/analysis_2.ipynb) |

</details>

**Data availability.** The [data directory](data/) contains derived tables. The repository excludes raw microscopy movies and the complete experimental dataset. For access enquiries, contact [Elephes Sung](mailto:eu23@ic.ac.uk). Use only synthetic or approved anonymised data in the public app.

## Citation

Please cite the preprint and report the software version you used.

> Elephes Sung, Cathal Hosty, Khodor S. Hazime, Leanne Peiser, Lara Stepan, Daniel M. Davis and Ruben Perez-Carrasco (2026). [A Bayesian framework reveals heterogeneous and stochastic decision-making in NK cell cytotoxicity](https://doi.org/10.64898/2026.09.16.752048). *bioRxiv*.

[Zenodo](https://doi.org/10.5281/zenodo.22085204) archives research release 0.1.0. The [Python package](https://pypi.org/project/cyto-barracuda/) has a separate version history. See [CITATION.cff](CITATION.cff) for authorship and citation details.

## Development and licence

[Local setup and tests](docs/local-setup.md) · [Python package source](https://github.com/sthsci/Barracuda/tree/pypackage) · [Report an issue](https://github.com/sthsci/Barracuda/issues) · [MIT licence](LICENSE)
