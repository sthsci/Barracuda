# Time-lapse imaging analysis checklist

Updated: 18 December 2026.

## Current update: per-frame normalisation and lab rerun

- [x] Diagnose late NK losses; record the isolated comparison in `reports/nk_diagnosis_20261218/`.
- [x] Confirm per-frame scaling for all fluorescence channels: NK upper percentile 99.5; tumour/death 99.9. Retain video-wide background correction and the supplied unmixing matrix.
- [x] Update the shared lab/HPC worker, explicit JSON settings, frame-level bounds and empty-signal/zero-mask flags.
- [x] Back up the existing review database and audit logs; keep the original `segmentation_lab_001` batch separate.
- [x] Pass 75 Python and 25 JavaScript checks, including normalisation independence, channel identity, corrections, resume, transfer exclusion and scheduler compatibility.
- [x] Match the new preprocessing against diagnosed real NK inputs at frames 0, 97 and 100.
- [x] Check real CPU inference: frame 100 of CC/Donor_1/04_CC1 produces 50 NK masks, using 4.11 GiB peak RAM and 8.66 seconds inference/mask dynamics.
- [x] Transfer and checksum-verify 57 source/configuration files; pass 75 Python checks on SSH lab and a 36-channel-frame CUDA pilot across four videos. Confirm editor/BF/source compatibility.
- [x] Launch `segmentation_lab_002` in tmux `imaging-segmentation-002` at 15:13 UTC on 18 December; verify the first three committed channel frames. One Quadro RTX 5000 and four CPU threads; pilot peaks 2.28 GiB GPU / 2.70 GiB RAM. `LAB_PROGRESS.txt` points to the new run.
- [x] Push 57 source/configuration/test/documentation files to `sthsci/Barracuda` main as `0cc6ef35`; exclude imaging data, weights, masks, annotations, environments, logs and generated reports.
- [ ] Complete the new 35-video run, inspect QC flags, download it as a separate editor batch and assess mask accuracy.

Historical records below describe their original settings. Updating local HPC
scripts does not change the existing frozen CX3 deployment or its jobs.

Goal: extract NK and tumour cell identities, interactions, event timing, and
evidence for individual or collaborative killing, with human review. Dataset
inspection, reference review, and the initial local comparison are complete.
The user selected `background_p1` on 14 December 2026, then authorised completion
of the HPC submission scripts and local mask editor. Further late-NK investigation
and biological mask validation are deferred at the user's request. They are not
a gate for this development step. The pipeline, weights and all 35 videos are
transferred to CX3 was checksum-verified. On 16 December the user requested
migration to HX2; CX3 array `206889[].pbs-8` was cancelled, with all 105 tasks
terminal. ReCAP showed no allocations, so the user then requested a return to
CX3. The full array is resubmitted as `213147[].pbs-8`, with all 105 tasks queued
at 10:13 UTC. HX2's SSH alias and tested local scripts are retained but unused.
Tracking and kill-event annotation remain later stages.

## 1. Inspect and preserve the dataset

- [x] Work inside `Imaging_Analysis/`; preserve `Rtx`, `CC`, `NT` and `Donor_0`–`Donor_3`.
- [x] Count the source files without changing the images: 35 ND2 videos across 12 group/donor combinations.
- [x] Extract channel names, dimensions, frame timing, and spatial calibration; retain Donor_2's inconsistent position-loop metadata as a warning.
- [x] Write `reports/inventory.csv` and `reports/inventory.json`, identifying each video by group, donor, and filename.
- [x] Confirm whether the two videos in `Rtx/Donor_0` are intentional: the user confirmed that both should be used.

## 2. Review the methods and reference material

- [x] Read and apply the Ponytail skill: keep this prototype small, reproducible, and checked.
- [x] Read `/Users/marsian/Downloads/Imaging_BigBull_2.ipynb` as reference material.
- [x] Identify the notebook preprocessing: spectral unmixing by pseudoinverse, negative-value clipping, then per-channel video-level percentile normalisation.
- [x] Identify the notebook limitation: it loads existing `ioi_masks_Les.pkl`; it does not contain segmentation inference or a model definition.
- [x] Review https://github.com/sthsci/CytotoxicVision at commit `e0433dd5b4446cfa157257f13ba64391cb68d23b`, without executing its setup or notebook commands.
- [x] Confirm channel roles from `CH_data/Imaging_Check.ipynb` and stain identities from the user: raw order is TO-PRO-3, NK calcein red-orange, tumour calcein green AM, brightfield.
- [x] Record the user's preferred BigBull matrix as the primary baseline; test it before deciding production settings. Independent coefficient calibration is not supplied.
- [x] Agree on the model: the user selected Cellpose-SAM v2, with fluorescence channels only and no brightfield segmentation.

## 3. Prototype segmentation locally and review it

- [x] Create a small JSON-controlled prototype with explicit channel and preprocessing settings.
- [x] Select four videos spanning all three groups and four donors, with frames 0, 50, and 100; fit normalisation using all 101 frames.
- [x] Check unmixing and normalisation visually; preserve raw intensities. The exact baseline has a zero NK normalisation range in `CC/Donor_0/04_CC1`; retain this failure for review.
- [x] Run Cellpose-SAM v2 on NK, tumour, and TO-PRO-3: four videos × three timepoints × three fluorescence channels × two preprocessing variants × two thresholds = 144 mask sets. Brightfield excluded.
- [x] Save masks, 29,789 object-measurement rows across candidates, parameter snapshots, and comparison overlays under `results/local_pilot_002/group/donor/video/`.
- [x] Verify unmixing, whole-video normalisation, blank-channel handling, channel reordering, and stale position-loop detection with six focused numerical/layout checks.
- [x] Check all 144 masks, summary totals, report links, and fluorescence-only channel selection. Confirm both threshold masks match standard Cellpose CPU postprocessing; record the small GPU/CPU difference in `reports/verification.json`.
- [x] Present the [comparison gallery](results/local_pilot_002/review.html), [pilot findings](reports/PILOT_RESULTS.md), and [blank human-review table](results/local_pilot_002/manual_review.csv).
- [x] Add blue NK / green tumour views, with the fluorescence image beside segmentation outlines: [CC/Donor_0 close-up](results/local_pilot_002/colour_review/CC_Donor_0_04_CC1_zoom.png) and [Rtx/Donor_2 close-up](results/local_pilot_002/colour_review/Rtx_Donor_2_07_RTX1_zoom.png). Full images and segments-only views are saved alongside them; masks are not recomputed.
- [x] Extend the [blue/green gallery](results/local_pilot_002/colour_review/index.html) to all four pilot videos and all three sampled timepoints, including NT/Donor_1 and CC/Donor_3. Check all 36 image links; retain fixed close-up locations across time.
- [x] Record the user's method choice: use `background_p1`, retaining the BigBull unmixing matrix and Cellpose-SAM v2 on fluorescence only. This selects the development approach; it does not establish segmentation accuracy.
- [ ] **Deferred by the user:** investigate missing late NK detections and assess biological mask accuracy, including consecutive-frame review and a manually reviewed reference set.
- [x] Freeze the selected working method in `configs/segmentation.json`: background_p1, the user's matrix, original percentile normalisation, SAM v2, probability threshold 0, flow threshold 0.4 and minimum size 15 pixels. Keep the historical comparison configuration and outputs unchanged.
- [x] Run the production worker locally on six sampled frames from CC/Donor_0 and Rtx/Donor_2. All 18 fluorescence mask planes exactly match the previous background_p1/threshold-0 pilot. Resume preserves an already completed frame.

## 4. HPC scripts and execution

- [x] Review the zebrafish HPC workflow and CBX1 segmentation/editor code; record source paths and hashes in `reports/development_references.json`. Apply Ponytail throughout.
- [x] Implement the initial video worker with whole-video preprocessing, atomic frame commits, checksums and restart checks. Retain support for historical video plans.
- [x] Provide the PBS-compatible `hpc/bsub.bsub` interface, matching the zebrafish convention. Imperial documentation confirms PBS; verify the actual login host before execution.
- [x] Add dry-run submission, limited concurrency, submission receipts, unknown-job reconciliation, status, bounded retries, and resource sizing from completed CUDA pilots.
- [x] Add an explicit CPU-only configuration without changing SAM v2, preprocessing or thresholds. CPU plans request no GPU; sizing uses complete CPU batch jobs, excluding the local Mac test. CPU is now the deployment default; the CUDA profile is retained separately.
- [x] Test CPU inference locally on one complete three-channel frame. All three masks exactly match the earlier MPS output; CPU inference/mask extraction took 27.04 seconds versus 9.03 seconds on MPS. This is not an HPC runtime estimate. See `reports/cpu_smoke.json`.
- [x] Prepare version-pinned Linux/CUDA setup, preflight checks, a code archive, explicit transfer manifest and push/pull commands targeting `eu23@login-ai:~/FUCK_IT/`.
- [x] Plan all 35 videos locally: 3,535 frames and 10,605 channel masks. This is a manifest, not a completed full segmentation.
- [x] Authenticate through the Mac's `imperial` SSH alias as `eu23`; confirm the destination is `/rds/general/user/eu23/home/FUCK_IT` on `login-ai`.
- [x] Transfer code, configuration, SAM v2 weights and all 35 videos on 15 December 2026. All 80 manifest files (8.10 GiB) pass remote SHA-256 verification. The receipt is `dist/transfer_verification.json` on both machines.
- [x] Transfer the CPU-mode update and frozen run plans. All 85 files in that upload pass remote SHA-256 verification. SSH now requests up to 12 idle hours of connection reuse.
- [x] Confirm PBS tools and shared-storage quota; install the isolated Linux CPU environment. Preflight and `pip check` pass; home usage was 702 GB of 1 TB on 15 December 2026.
- [x] Submit the two-video, six-frame CPU pilot as `203536[].pbs-8`, requesting four cores, 16 GB and 30 minutes per task. It initially queued for suitable nodes.
- [x] Add and test automatic continuation: only a verified successful pilot may generate bounded full-video resource estimates and submit production. Local checks reject missing outputs, local/resumed measurements, changed settings and estimates above the caps.
- [x] Supersede the queued HPC pilot gate at the user’s request on 15 December 2026; the replacement uses local checks followed by direct full-array submission.
- [x] Queue automatic pilot verification, bounded resource sizing and production submission as `204228.pbs-8`, dependent on successful completion of `203536[].pbs-8`. Its estimates use 2× sampled-time headroom and 1.5× memory headroom; maximum production concurrency is eight. Actual measurements are pending queue availability.
- [x] Cancel the old pilot `203536[].pbs-8` and automatic launcher `204228.pbs-8`; PBS confirms both terminated without starting production.
- [x] Add explicit JSON channel-task mode, separate channel outputs/telemetry, fixed-order atomic frame assembly and channel-level retries.
- [x] Pass 42 Python checks, including concurrent writers, interrupted assembly, corrupted outputs, stable channel identities and editor/export compatibility.
- [x] Complete real CPU comparisons and restart checks for six channel workers on two videos, three sampled frames each.
- [x] Check the assembled outputs through the actual editor, including save/reload and export.
- [x] Freeze a new 35-video / 105-channel-task plan with the tested code and model checksums.
- [x] Upload and verify the replacement code, configs and plan in `~/FUCK_IT/`.
- [x] Submit the full CPU array with bounded concurrency and record the accepted PBS job ID/resources.
- [x] Pass all 42 Python checks on the actual Linux HPC installation; `pip check`, model/source checksums and preflight also pass. PBS confirms the replacement request is 105 tasks, four cores, 8 GB, two hours, no GPU and concurrency 12.
- [ ] Segment all 35 videos and verify expected frame/channel coverage, output integrity, source identities, and flagged failures before starting tracking.

### HX2 preparation and return to CX3, 16 December 2026

- [x] Cancel CX3 array `206889[].pbs-8`; confirm all 105 tasks are terminal and save the cancellation report.
- [x] Add `imperial_hx2` in SSH config with the official hostname, verified host key, keepalives and twelve-hour connection reuse.
- [x] Add Slurm support to the existing worker/submission workflow; keep one video-channel per task and the existing mask layout.
- [x] Add `configs/hpc_hx2.json`: CPU only, `small`, four cores, 8 GB, two hours, concurrency 12.
- [x] Pass 48 local Python tests covering PBS compatibility, Slurm IDs/resources, accounting lag, duplicate prevention, task mapping and mask/editor integrity.
- [x] Freeze a separate 35-video / 105-task HX2 plan locally. It remains unused; no HX2 transfer or submission occurred.
- [x] Record failed HX2 access and the user's report that ReCAP shows no allocations; pause migration at the user's request.
- [x] Return to CX3, verify the original frozen worker hashes, environment, model checksum, 35 input videos and terminal predecessor receipt.
- [x] Resubmit all 105 incomplete channels as `213147[].pbs-8` using the existing remote plan and code. PBS confirms four cores, 8 GB, two hours, no GPU, concurrency 12; all tasks initially queued.
- [ ] **Paused:** HX2 allocation/access, live resource checks, environment installation, transfer and submission. Do not deploy the local Slurm changes over the active CX3 run.

### Parallel lab workstation execution, 17 December 2026

- [x] Inspect `ssh lab` (`elephes@ruben.bc.ic.ac.uk`) and target `~/Orca/Imaging_Analysis`; confirm an idle 16 GB Quadro RTX 5000, available RAM/storage and tmux.
- [x] Inspect the existing `imaging` Conda environment; reuse its Python 3.11 interpreter for an isolated `.venv-lab`, retaining Cellpose 4.2.1 and PyTorch 2.10.0 with CUDA 12.6.
- [x] Verify pinned imports and a real CUDA tensor operation. Reuse the lab's checksum-identical SAM v2 weights.
- [x] Add a standalone sequential GPU launcher using the existing channel worker, run/GPU locks, bounded progress updates, separate logs, resume and final integrity verification. No changes to the HPC worker or scheduler code.
- [x] Pass 54 local Python checks, including six workstation execution/progress/resume/isolation checks.
- [x] Freeze separate full and sampled lab plans with the same scientific preprocessing and channel identities.
- [x] Transfer all 35 ND2 videos, weights and code to the lab. All 113 manifest files pass size and SHA-256 verification; see `reports/lab_transfer_verification.json`.
- [x] Pass all 54 tests on the lab and segment nine sampled channel masks on the GPU. All outputs verify; restart performs no new inference, and the editor API loads/exports the assembled frames. Peak GPU memory was 2.71 GiB.
- [x] Launch the full run in tmux `imaging-segmentation` at 16:39 UTC. Confirm live GPU use and verify the first three production masks. `~/Orca/Imaging_Analysis/LAB_PROGRESS.txt` refreshes every 15 seconds; see `reports/lab_deployment.json` and `REMOTE.md`. The CX3 submission remains independent.
- [x] Finish all 105 lab channel tasks and pass automatic final integrity verification for 10,605 channel masks and 3,535 assembled frames. The lab run finished at 22:13 UTC on 17 December, after approximately 5 hours 34 minutes.
- [x] Download the complete 14.74 GB run to local `results/segmentation_lab_001/`; all 57,266 files match the lab SHA-256 inventory. Local integrity checks pass for all 105 channel tasks and 3,535 assembled frames; the editor loads raw images and masks from CC, NT and Rtx. See `reports/lab_download_verification.json`.
- [x] Open the local mask editor on `segmentation_lab_001`; confirm all 35 videos are listed, with 101 frames each, and the first image and masks load. Corrections are saved separately under the run's `review/` directory.

## 5. Local mask editor

- [x] Reuse CBX1's tested integer-mask editing engine; support all three fluorescence channels independently.
- [x] Add blue NK / green tumour / red TO-PRO-3 display, video/frame browsing, raw/input comparison, zoom and original-mask comparison.
- [x] Support painting, erasing, contours, deletion, splitting, merging, undo/redo, per-cell quality labels and frame/channel notes.
- [x] Preserve original predictions. Save named, versioned corrections with duplicate-save and concurrent-tab protection.
- [x] Export complete replacement masks, source-frame indices, timestamps, spatial calibration and edit history; verify every exported plane, including intentional deletions.
- [x] Check actual browser drawing/splitting/merging, all-channel saving, reload/history, navigation and export using a separate test correction folder.
- [x] Provide a double-click launcher and user guide. The initial pilot is usable now; downloaded production runs are selected when available.
- [x] Improve timeline browsing using zebrafish's latest-request navigation and bounded cache, lossless response compression, adjacent-frame prefetch and conditional refresh of saved edits. Keep original mask pixels unchanged.
- [x] Label the actual prediction origin in the editor and exports: original Cellpose-SAM v2 from SSH lab (`ruben`) for `segmentation_lab_001`; use matching scheduler receipts for HPC runs.
- [x] Add direct editing buttons, original-mask difference highlighting, and automatic CSV/JSON correction logs with reviewer, video/frame/channel, action history, undo/redo, original/corrected hashes and measured differences from Cellpose.
- [x] Pass 59 Python and 14 JavaScript checks; verify rapid frame changes, contour drawing, unsaved-edit protection, save/revisit and full-video export in a separate test review folder. Record benchmarks and reference code in `reports/editor_update_20261218.json`.
- [x] Move the timeline below the image and place editing tools in a separate panel with icons, labels and tooltips.
- [x] Add independent NK/tumour/death brightness, contrast, low/high intensity limits and contour colours. Preserve native 16-bit raw fluorescence and float32 segmentation inputs for display adjustments.
- [x] Add pointer-centred scroll/pinch zoom, zoom buttons/percentage, Fit image and hand/Space-drag panning, following zebrafish and CBX1 patterns.
- [x] Pass 61 Python and 21 JavaScript checks; verify channel isolation, display validation, navigation and saved edits after zoom/pan in an isolated review. Confirm the exact 400-pixel test edit, unchanged original masks and untouched user review database. See `reports/editor_display_20261218.json`.
- [x] Persist per-batch/video/channel display preferences in the review folder: raw/input intensity windows, brightness, contrast, mask colours, style, opacity and visibility.
- [x] Load the named brightfield channel as a grayscale reference on the same image grid; retain three fluorescence mask channels and forbid BF mask editing.
- [x] Add an explicit source/batch chooser with unavailable local batches disabled. Keep edits, logs, exports and preferences isolated between batches and tabs.
- [x] Separate displayed layers from the active editing channel. Support image + masks, image only, masks only or hidden; contours, fill or both with independent opacity.
- [x] Pass 68 Python and 23 JavaScript checks. Verify actual ND2/BF pixels, settings after closing/reopening, batch-specific preferences, hidden-mask protection and a saved 324-pixel tumour-only edit in an isolated review. See `reports/editor_layers_20261218.json`.

## 6. Tracking and kill-event annotation — later

- [ ] Track NK and tumour cells separately with stable identities and reviewable links.
- [ ] Keep group/donor/video/frame/object provenance and measured timestamps.
- [ ] Add corrections to tracks, contacts and death events, building on the completed mask editor.
- [ ] Record all participating NK/tumour identities, timing, uncertainty, evidence, and reviewer decisions.
- [ ] Represent multi-NK interactions without assuming contact proves who caused a death.
- [ ] Export analysis tables for single-cell, donor-level, and collaborative-killing analysis.

## Decisions and open questions

- Reorder raw ND2 channels `[Cy5, Cy3, GFP]` to `[Cy3, GFP, Cy5]` before using the notebook matrix. Segment all three unmixed fluorescence channels independently; exclude brightfield.
- Selected preprocessing: subtract each detector's whole-video first-percentile background estimate, apply the user's matrix pseudoinverse, clip negative unmixed values, then apply the notebook's whole-video percentile normalisation. Cellpose's additional normalisation stays disabled. Background correction includes the unmixing step.
- The historical `configs/local_pilot.json` and completed comparison run retain both variants. `configs/segmentation.json` carries the selected background correction and existing threshold-0 settings for the new pipeline.
- Its `time_interval = 120` is a frame-count limit, not an acquisition interval. Read actual timestamps from the files.
- Its spatial calibration and 3×3 mixing matrix must not be assumed valid for every new acquisition.
- The metadata confirms spatial calibration; the user confirms prior successful use of the matrix. Retain it in the selected background-corrected approach and review any proposed changes with the user.
- The late NK observation remains recorded in `reports/PILOT_RESULTS.md`; its investigation is deferred by the user. It must be revisited before treating longitudinal NK identities as validated.
- Source image files and the original notebook remain unchanged.
- CPU remains selected for HPC, with one video-channel per job. CX3 array `213147[].pbs-8` replaces the cancelled array; HX2 migration is paused. See `reports/hpc_deployment.json` for the accepted request and observed queue state. The independent lab run uses the Quadro RTX 5000 GPU and separate `results/segmentation_lab_001` outputs.
