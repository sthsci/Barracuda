# Reproduce the analyses in the preprint

The [figure index](../README.md#reproduce-the-paper) links to the assembled PDFs and the notebooks used to generate their panels. The [graphical abstract](../figures/figure_abstract.pdf) summarises the study. The scripts and notebooks below generate numerical results and individual plots. Final layout and annotations are separate.

## Prepare the environment

Use a fresh checkout of `main` and follow the [local setup guide](local-setup.md#dash-and-tests) through the editable install. With that environment active, install the plotting and notebook tools.

```bash
python -m pip install jupyterlab scienceplots seaborn tqdm h5netcdf
python -m jupyter lab
```

Open notebooks from their own directories and select the same Python 3.12 environment. Some plot styles also require a system TeX installation. Run shell commands below from the repository root in a second terminal with the same environment active.

Try the [small validation example](../section_1/notebook/demo_validation_1.ipynb) before scheduling full fits. The repository omits large posterior traces and generated result directories. Check the paths, run labels, processor counts and storage requirements before starting. Use a fresh output directory if you already have results.

## Figures 1, 2 and S1 · Simulated event counts

Run each script before its corresponding plotting notebook. The first workflow uses 10,000 particles per chain and six chains. The model comparison workflows repeat fits over sample sizes or generating parameters.

| Analysis | Run from the repository root | Plot |
| --- | --- | --- |
| Parameter recovery | `(cd section_1/script && bash run_1.sh)` | [Recovery](../section_1/notebook/plot_1.ipynb) |
| Evidence across sample sizes | `(cd section_1/script && bash run_2_bf_trajectory.sh)` | [Sample size](../section_1/notebook/plot_2_bf_vs_samplesize.ipynb) |
| Evidence across generating parameters | `(cd section_1/script && bash run_2_bf_groundtruth.sh)` | [Ground truth](../section_1/notebook/plot_2_bf_vs_groundtruth.ipynb) |

See the [execution scripts](../section_1/script/) for the generating values, priors and seeds. The [combined comparison notebook](../section_1/notebook/plot_2_bf.ipynb) brings the evidence analyses together.

## Figures 3 and S2–S5 · Experimental counts

Start with the [derived contact tables](../data/). Check input paths and any switches that load cached results before running the inference cells.

1. Run the [pooled analysis](../section_2/notebooks/analysis_1.ipynb) to compare contact and kill counts across conditions. The full fit uses 10,000 particles per chain and eight chains.
2. Run the [donor-aware analysis](../section_2/notebooks/analysis_1_donor.ipynb) to estimate variation within and between donors.
3. Open the [donor summary](../section_2/notebooks/ananlysis_1_donor_summary.ipynb) after generating the donor fits.

## Figure 4 · Simulated trajectories

Review [the trajectory run settings](../section_3/script/run_1.sh) first. The script sets `force_rerun=1`. Change the run label to protect existing output and check that `python_bin` selects your environment. The full run uses 8,000 particles per chain and six chains.

```bash
(cd section_3/script && bash run_1.sh)
```

Then open the [trajectory recovery notebook](../section_3/notebooks/plot_1_trajmodel.ipynb).

## Figures 5 and S6 · Experimental trajectories

The [inference script](../section_4/scripts/run_analysis_2_inference.py) and [plotting notebook](../section_4/notebooks/analysis_2.ipynb) use different default result locations. Specify the notebook’s directory explicitly. The full fit uses 10,000 particles per chain and six chains.

```bash
python section_4/scripts/run_analysis_2_inference.py --result-root section_4/results/analysis_2
```

Open the plotting notebook after the fits finish. Retain the exact inputs, code revision, software versions, priors, seeds, posterior draws and evidence estimates. Compare estimates across chains and repeated runs before interpreting small differences in model evidence.
