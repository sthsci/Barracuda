# Imperial HPC: one video-channel per job

**Current target: CX3 / PBS.** Array `213147[].pbs-8` was accepted on
16 December 2026 after the user paused HX2 migration. It reuses the verified
remote code and frozen plan in `results/segmentation_channels_001`; all 105
tasks were queued at submission. The cancelled predecessor is `206889[].pbs-8`.
The local [HX2 preparation](HX2.md) is unused. Do not upload changed worker code
over the active CX3 run: frozen plans reject changed code. Its original code
archive is preserved locally as `dist/Imaging_Analysis-cx3-code-20261215.tar.gz`.

The production configuration uses **Cellpose-SAM v2 on CPU**, with one fluorescence
channel from one video per job. All 101 frames stay together: 35 videos × 3
channels = **105 tasks**, producing 3,535 assembled frames / 10,605 channel masks.
The previous pilot `203536[]` and launcher `204228` were cancelled on 15 December
2026 at the user's request. The replacement submits the complete array directly.
See [deployment status](../reports/hpc_deployment.json) for the migration state.

## Parameters and resources

Local scripts updated on 18 December support per-frame normalisation: NK 1–99.5,
tumour 0–99.9, death 0.1–99.9. Detector background subtraction and unmixing are
unchanged. [Parameter guide](../configs/README.md) lists all JSON profiles and
saved per-frame limits. This update has not been deployed over the existing CX3
array. A future HPC run needs a fresh plan and run folder (for example
`segmentation_channels_002`); do not reuse the historical frozen plan below.

- `configs/segmentation.json` and `segmentation_cpu.json`: `task_unit: "channel"`,
  `cellpose.device: "cpu"`; the same SAM v2 weights and scientific parameters.
- `configs/hpc_channels.json`: **4 CPU cores, 8 GB RAM, 120 minutes per task**,
  at most **12 simultaneous tasks** (48 cores / 96 GB across this array).
- `configs/segmentation_gpu.json` retains explicit CUDA support. It is not used
  by the CPU deployment. No GPU or GPU type is requested for CPU jobs.
- `configs/hpc.json`, `hpc_pilot.json` and `hpc/after_pilot.py` preserve the old
  video workflow. The old pilot launcher explicitly rejects channel plans.

The resource request is conservative local-test evidence, not an HPC benchmark.
Each channel still loads the three fluorescence signals to apply the same
whole-video background correction, matrix unmixing and per-frame normalisation; only its
assigned channel goes through Cellpose. This repeats a small preprocessing cost
without adding a shared image cache or extra preprocessing jobs. Brightfield is
excluded. The shared preprocessing metadata must agree byte-for-byte across jobs.

Imperial **CX3 uses PBS (`qsub`)**; HX2 uses Slurm. `hpc/bsub.bsub` is our Python
compatibility entry point. Leave `queue` null: Imperial explicitly asks users not
to select queues manually. CPU jobs route automatically. Current limits include
500 running CPUs per user and 10,000 tasks per array; other projects count toward
the user limit. Queue availability still controls when tasks start.
[Official sizing guide](https://icl-rcs-user-guide.readthedocs.io/en/latest/hpc/queues/job-sizing-guidance/),
[official array guide](https://icl-rcs-user-guide.readthedocs.io/en/latest/hpc/queues/array-jobs/).

## Connect and transfer

Double-click `hpc/Connect to HPC.command`. It reuses the authenticated SSH socket
when available, requests `ControlPersist=12h`, and uses keepalives. Institutional
limits can end a connection earlier; no password or passcode is stored. Submitted
PBS jobs continue after the Mac disconnects.

From the local `Imaging_Analysis` directory:

```bash
.venv/bin/python hpc/transfer.py prepare
.venv/bin/python hpc/transfer.py push --host eu23@imperial --remote FUCK_IT --control-path "$(cat .cache/hpc_control_path)" --execute
```

Transfer uses rsync checksums and no deletion. The manifest includes code,
configuration, model weights and the 35 input ND2 files. Virtual environments,
results, raw notebooks and human corrections are excluded. A locally frozen run's
`plan.json` must be transferred separately to the same relative run path, or
created on HPC with the commands below. Do not overwrite an existing frozen plan.

The destination is `/rds/general/user/eu23/home/FUCK_IT`. The isolated CPU
installation at `hpc/.venv` is already set up. For a fresh installation only:

```bash
cd ~/FUCK_IT
bash hpc/setup_environment.sh cpu
```

Check the installation on the login node; inference belongs in PBS jobs:

```bash
cd ~/FUCK_IT
hpc/.venv/bin/python -m pip check
hpc/.venv/bin/python hpc/preflight.py --config configs/segmentation_cpu.json --resources configs/hpc_channels.json
```

## Freeze and submit

Use a **new** run directory. The frozen plan records source/model/code checksums,
actual frame timestamps, channel mapping and all settings. It refuses changes or
execution against different worker code. The deployment uses
`results/segmentation_channels_001`; do not recreate it once it exists.

```bash
# Only if this run has not already been created/transferred:
hpc/.venv/bin/python pipeline.py plan --config configs/segmentation_cpu.json --run results/segmentation_channels_001

# Preview; does not contact the scheduler:
hpc/.venv/bin/python hpc/bsub.bsub submit --run results/segmentation_channels_001 --resources configs/hpc_channels.json

# Submit the full array once:
hpc/.venv/bin/python hpc/bsub.bsub submit --run results/segmentation_channels_001 --resources configs/hpc_channels.json --execute
```

The generated PBS request is `select=1:ncpus=4:mem=8gb`, `walltime=02:00:00`,
`-J 1-105%12`. Each array slot has an explicit video index, channel index and name
in `submissions/<batch>/tasks.json`. Scheduler logs and receipts stay in that
batch. A known or uncertain prior submission blocks accidental duplicates.

## Output layout and recovery

```text
results/segmentation_channels_001/
  plan.json
  submissions/<batch>/{tasks.json,job.sh,receipt.json,logs/}
  videos/<group>/<donor>/<video>/
    environment.json
    preprocessing.json
    channels/NK/frames/t00000/{masks.tif,normalized.tif,objects.csv,complete.json}
    channels/tumour/frames/t00000/...
    channels/death_reporter/frames/t00000/...
    channels/<channel>/{telemetry.json,attempts/,complete.json}
    frames/t00000/{masks.tif,normalized.tif,objects.csv,complete.json}
    complete.json
```

Each channel owns its output files and worker lock. Atomic directory commits and
checksums prevent partial masks from being used. A short blocking assembly lock
protects the combined frame. It is written only when all three channels match the
plan, source frame, environment and preprocessing identity. Channel order is always
**NK, tumour, death reporter**. No missing channel is filled with a blank image;
a genuinely empty but completed segmentation remains valid.

The combined masks remain `uint32` CYX TIFFs, as expected by the editor. Object
rows retain frame-local labels, group/donor/video/time and all three raw/unmixed/
normalised intensity measurements. These labels are not tracked identities.
Channel planes are retained for independent retries and provenance. Human edits
remain in the editor's separate correction database and are never overwritten.
Per-frame records also retain normalisation bounds and QC flags. After a run,
`pipeline.py qc --run results/<new-batch>` writes `quality_control.json` with
empty-signal/zero-mask frames identified by treatment, donor, video and channel.

```bash
hpc/.venv/bin/python hpc/bsub.bsub status --run results/segmentation_channels_001 --query
hpc/.venv/bin/python pipeline.py verify --run results/segmentation_channels_001
```

`status` reports both per-channel tasks and complete assembled videos. After a
terminal submission, retry only incomplete channels (maximum three attempts):

```bash
hpc/.venv/bin/python hpc/bsub.bsub retry --run results/segmentation_channels_001 --resources configs/hpc_channels.json --execute
```

Completed channel frames are reused. A crash after channel commits but before
assembly is recoverable without new inference. Corrupt/incompatible committed
files cause an error, not a silent overwrite. Inspect them before running the
specific worker with `--repair` inside an appropriately sized PBS job. Repair
archives invalid files and invalidates the affected combined frame; it does not
edit the other channels or human corrections. Worker arguments use a zero-based
video index and `--channel 0`, `1`, or `2`.

For runtime/memory adjustments, `tune` uses only completed, uninterrupted,
full-length HPC tasks from the same plan/device. It excludes local and sampled
runs and caps increases. It does not automatically resubmit failures:

```bash
hpc/.venv/bin/python hpc/bsub.bsub tune --run results/segmentation_channels_001 --resources configs/hpc_channels.json --output configs/hpc_channels_measured.json
```

Use that new resource file for a later retry if appropriate. A scheduler timeout
or ambiguous reply marks the receipt uncertain and blocks another submission;
inspect PBS and use `hpc/bsub.bsub resolve --help` to reconcile it.

## Download and annotate

```bash
.venv/bin/python hpc/transfer.py pull --host eu23@imperial --remote FUCK_IT --run segmentation_channels_001 --control-path "$(cat .cache/hpc_control_path)" --execute
```

Pull excludes local `review/` corrections. Double-click `Open Mask Editor.command`
after download. The editor uses the assembled frame format, so channel jobs do
not change its blue NK / green tumour / red death-reporter controls. See the
[editing guide](../viewer/README.md). Late NK detection and biological accuracy
remain deferred; tracking and kill-event attribution are separate later stages.
