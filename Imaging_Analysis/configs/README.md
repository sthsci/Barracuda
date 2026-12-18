# Parameter files

All selected scientific settings are in JSON; edit the appropriate profile before creating a **new** run.

| File | Controls |
|---|---|
| `segmentation.json` / `segmentation_cpu.json` | HPC CPU inference, model/version/checksum, channel order, unmixing matrix, background percentile, normalisation, mask thresholds and worker threads |
| `segmentation_gpu.json` | Same scientific settings on CUDA; used by the lab |
| `local_smoke.json` | Same preprocessing on the Mac MPS GPU for small checks |
| `remote_lab.json` | New lab batch path, GPU UUID, scientific profile and progress interval |
| `remote_lab_smoke.json` | Isolated validation run under `.cache/`, outside the editor batch list |
| `hpc_channels.json` | PBS CPU cores, memory, walltime, concurrency and retry/resource-tuning limits |
| `hpc_hx2.json` | Alternative Slurm profile; not deployed |
| `local_pilot.json`, `hpc.json`, `hpc_pilot.json` | Historical pilot profiles |

The three production scientific profiles must agree except for `cellpose.device`;
a regression test checks this. When changing a scientific parameter, update all
three together. Execution resource files do not change the scientific method.

Current production normalisation:

```json
"normalization": {
  "scope": "frame",
  "low_percentiles": [1, 0, 0.1],
  "high_percentiles": [99.5, 99.9, 99.9],
  "zero_range_policy": "zero_and_flag"
}
```

Array order is **NK, tumour, death reporter**. Only fluorescence is segmented.
The detector background remains `background_scope: "video"` and
`background_percentile: 1`, followed by the supplied unmixing matrix and negative
clipping. Cellpose's second normalisation stays off. Raw and unmixed intensities
are preserved for measurements; per-frame normalised values are not comparable
as biological fluorescence measurements over time.

An empty percentile range produces a recorded zero mask with
`empty_normalization_range` and `zero_masks` flags; it is never reported as a
confirmed absence of cells. No fallback silently changes the chosen percentiles.

Every `results/<batch>/plan.json` freezes the **full resolved scientific settings**
and source/model/code checksums. `remote_execution.json` or HPC submission receipts
record execution settings. Each video's `preprocessing.json` records background
offsets and all per-frame/channel low/high limits (`TCB`: time, channel, bound).
Per-frame `complete.json` records bounds, positive signal fraction and QC flags.
`pipeline.py qc --run results/<batch>` collects flagged frames into
`quality_control.json`; the lab runner also writes this summary on completion.

Editor-only brightness/contrast, colours and layer settings live in each batch's
`review/display_preferences.json`. Mask corrections and their audit logs remain
in that batch's separate `review/` directory. These local results, preferences,
images, models, environments, logs and generated reports are excluded from Git.
