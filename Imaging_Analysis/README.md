# Fluorescence segmentation and mask review

Start with [PLAN.md](PLAN.md). The selected method is `background_p1`: background
subtraction followed by BigBull unmixing and per-frame normalisation, then
Cellpose-SAM v2 on the three fluorescence channels. NK uses the 1–99.5 percentiles;
tumour uses 0–99.9 and death uses 0.1–99.9. Background subtraction remains fitted
across the video. Empty inputs and zero detections are flagged for human review.
The historical lab batch and its annotations remain in `segmentation_lab_001`;
the updated method writes a separate `segmentation_lab_002` batch.

- **Jobs:** one video **and one fluorescence channel** per task: 35 videos ×
  3 channels = 105 tasks. Each task processes all 101 frames. CPU is the default;
  no brightfield segmentation. [HPC guide](hpc/README.md).
- **Parameters:** [segmentation JSON](configs/segmentation.json) selects
  `task_unit: "channel"` and `cellpose.device: "cpu"`.
  [Parameter-file guide](configs/README.md) maps every scientific/execution profile
  and the immutable JSON snapshots written with each run.
  [Channel resource JSON](configs/hpc_channels.json) requests 4 cores, 8 GB RAM,
  120 minutes, at most 12 concurrent tasks. Requests are provisional until actual
  HPC timings exist; the run records measured time and peak memory for each task.
- **Output organisation:** channel workers write separate NK, tumour and
  death-reporter folders under each group/donor/video. A locked assembler
  publishes the existing three-channel frame format only when all three
  checksum-verified planes are present. Interrupted work resumes by channel.
- **Open the editor:** double-click [Open Mask Editor.command](Open%20Mask%20Editor.command).
  It opens available production results, or the existing pilot until HPC outputs
  are downloaded. NK remains blue, tumour green and death reporter red.
  Choose batches by recorded source, show brightfield, and control images and
  masks independently for each channel. Display settings save automatically;
  human corrections remain separate from predictions. [Editing guide](viewer/README.md).
- **Deployment:** CX3 (`imperial` / `login.cx3.hpc.imperial.ac.uk`), in `~/FUCK_IT`.
  The full array was resubmitted as **`213147[].pbs-8`** on 16 December 2026,
  using the existing verified environment and frozen plan. All 105 tasks were
  queued at submission; see the [deployment status](reports/hpc_deployment.json).
  HX2 migration is paused because ReCAP shows no allocations; its SSH alias and
  [local Slurm preparation](hpc/HX2.md) remain available for future use.
- **Lab GPU execution:** [REMOTE.md](REMOTE.md) describes the independent
  `ssh lab` deployment in `~/Orca/Imaging_Analysis`. `remote_runner.py` uses
  the same channel workers sequentially on the GPU, with separate lab run
  folders, resumable outputs and readable `progress.txt` / `progress.json`.
  Its [execution JSON](configs/remote_lab.json) leaves the HPC profiles unchanged.
- **Verification:** [development checks](reports/DEVELOPMENT_CHECKS.md) and
  [channel-job report](reports/CHANNEL_JOBS.md) record tests and real-image comparisons.

Tracking and kill-event annotation are later milestones. The current editor
corrects masks and records their quality; it does not infer who killed whom.

## Initial local comparison

- [Dataset inventory](reports/inventory.csv): 35 ND2 videos, retaining group/donor/video identities.
- [Method review](reports/METHOD_REVIEW.md): channel order, notebook preprocessing, reference repository, and caveats.
- [Pilot configuration](configs/local_pilot.json): four videos, three timepoints, three fluorescence channels, two preprocessing variants, and two mask thresholds.
- [Visual comparison](results/local_pilot_002/review.html): all 144 mask sets, with source-image overlays.
- [Blue/green review gallery](results/local_pilot_002/colour_review/index.html): browse all four pilot videos at frames 0, 50, and 100; switch between full images, close-ups, and segments only.
- [Pilot findings and validation](reports/PILOT_RESULTS.md): measured outcomes and the decisions that remain open.

## Run locally

Run these commands from this directory. The local environments reuse existing
installed scientific packages without changing the original conda environments.
`.venv` contains the ND2 reader for preparation; `.venv-sam` uses Cellpose 4.2.1
and PyTorch 2.10.0 from the existing imaging setup for SAM inference. Their exact
versions and the model checksum are recorded in the run outputs. These local
environments are not a portable HPC installation.

```bash
.venv/bin/python inspect_dataset.py
.venv/bin/python -m unittest discover -s tests -v

# Prepare a NEW run. Choose a new run_name in the JSON before repeating this.
.venv/bin/python prototype_segmentation.py prepare

# Small smoke run, then resume the remaining comparisons.
.venv-sam/bin/python prototype_segmentation.py segment --limit 4
.venv-sam/bin/python prototype_segmentation.py segment

.venv/bin/python prototype_segmentation.py report
open results/local_pilot_002/review.html
```

`segment` skips completed mask/metadata pairs only within the same configuration,
model checksum, and inference environment. It refuses to continue if a source
video has changed since preparation. `prepare` refuses to overwrite an existing
run. A failed preparation needs a new run name. This is local prototype restart
behaviour, not the final HPC scheduler/retry system.

The default device is the Mac GPU (`mps`). If running on a different machine,
set `cellpose.device` explicitly to `cpu` or `cuda` in a new configuration.
Inference fails clearly if the requested device or model file is unavailable;
it does not silently download or substitute another model.

## What is compared

The baseline reproduces BigBull's unmixing matrix, negative clipping, and
whole-video percentile normalisation after reordering ND2 channels by name.
The selected `background_p1` subtracts a video-level first-percentile estimate
for each detector before the same unmixing, clipping, and normalisation. It is
the chosen development approach; production validation remains pending. The
completed pilot configuration and outputs retain both variants for comparison.

SAM v2 segments NK, tumour, and TO-PRO-3 separately. Brightfield is excluded.
Inputs stay at native resolution; Cellpose's own normalisation is disabled.
The pilot compares cell-probability thresholds 0 and -1, with flow threshold 0.4,
minimum area 15 pixels, and 200 dynamics iterations. One network evaluation is
reused for the threshold comparison. Lowering the threshold can join objects,
so it does not necessarily increase the number of labels.

Neural inference uses MPS locally; mask dynamics consistently use CPU. Small
differences from all-GPU mask dynamics are possible. The integration check compares
the saved masks with Cellpose's standard CPU postprocessing and records the GPU
comparison separately:

```bash
.venv-sam/bin/python tests/check_sam_output.py
```

All 101 frames contribute to normalisation bounds; only frames 0, 50, and 100
are segmented. Sampling spans all groups and donors, but only four of 35 videos.
No ground-truth masks have been supplied, so these comparisons cannot establish
an accuracy ranking without human review.

## Outputs and review

Each run preserves `group/donor/video/` directories. Each video contains:

- `metadata.json`: source identity/stat information, actual timestamps, spatial calibration, channel order, normalisation bounds, and clipping diagnostics.
- `raw_samples.npz`: original detector values at selected frames, including brightfield for inspection only.
- `notebook.npz` and `background_p1.npz`: unmixed values and normalised model inputs.
- Candidate directories containing integer TIFF masks and per-inference metadata.
- Preprocessing and segmentation comparison PNGs.

At the run root, `objects.csv` contains frame-local labels, positions, areas,
shape measurements, edge flags, and raw/unmixed/normalised fluorescence means.
`summary.csv` records counts and timing. Network time is charged to the first
threshold only; `flow_reused` identifies the cheaper subsequent mask extraction.

Use `manual_review.csv` to record missed cells, false positives, merged/split
objects, a decision, and notes. It is deliberately left blank for human review
and never overwritten when a report is regenerated. The HTML gallery provides
the corresponding images; it is not yet a mask-editing or track-annotation app.

Frame labels are not track IDs. TO-PRO-3 masks are not automatically classified
as dead tumours: they can include other dead cells. Associating identities and
inferring killing events requires the later tracking and review stages.

The unmodified baseline produces a zero NK normalisation range in one pilot
video. That failure is retained in the report, not hidden by per-frame rescaling.
The original `local_pilot_001` directory is an initial four-mask smoke run that
preceded the request to segment all three fluorescence channels; use
`local_pilot_002` for review.
