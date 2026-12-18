# Segmentation on the lab workstation

The lab target is `ssh lab` (`elephes@ruben.bc.ic.ac.uk`), in
`/ruben/home/elephes/Orca/Imaging_Analysis`. This is independent of the CX3
submission: no HPC jobs, worker code or resource requests are changed by this
launcher. The updated lab run uses `results/segmentation_lab_002`; the original
`segmentation_lab_001` and its human corrections are preserved. The HPC run uses
`results/segmentation_channels_001`. Keep these run directories separate.

The workstation has one Quadro RTX 5000 with 16 GB of GPU memory, 24 logical
CPUs and approximately 125 GiB of RAM. Its existing `imaging` Conda environment
provides Python 3.11 but different Cellpose/PyTorch versions. `setup_remote.py`
uses that interpreter to create `.venv-lab`, without modifying the existing
environment. Cellpose 4.2.1 and PyTorch 2.10.0 are retained, with CUDA 12.6 for
the GPU and the existing pinned scientific requirements.

## Configuration and outputs

`configs/remote_lab.json` selects the run folder, scientific configuration,
GPU UUID and progress interval. `configs/segmentation_gpu.json` preserves
the selected SAM v2 weights, background subtraction, BigBull unmixing,
per-frame normalisation and CPU mask dynamics. NK uses upper percentile 99.5;
tumour and death use 99.9. Detector backgrounds remain video-wide. Brightfield is
excluded. See [all parameter files](configs/README.md).

The workstation executes one video-channel worker at a time on its single GPU,
using four CPU threads. Each worker handles all 101 frames. It invokes the same
`pipeline.py worker` used by HPC; masks retain the group/donor/video/channel
layout and fixed NK/tumour/death-reporter assembly. No mask files are shared
between the lab and HPC runs.

Duplicate launches are blocked by run and GPU locks. On restart, existing
outputs are checksum-verified and complete tasks are skipped. Partial channel
workers reuse committed frames. Failures stop the launcher with the task and
log recorded in progress files; they do not silently substitute a CPU model or
overwrite corrupt data. Full completion requires verification of every channel
and assembled frame. Biological review remains deferred.

## Transfer and installation

From the local `Imaging_Analysis` directory:

```bash
.venv/bin/python hpc/transfer.py prepare
ssh -T -o RemoteCommand=none lab 'mkdir -p Orca/Imaging_Analysis'
rsync -az --partial --checksum -e 'ssh -T -o RemoteCommand=none' --files-from=dist/transfer_files.txt ./ lab:Orca/Imaging_Analysis/
```

The alias has an automatic interactive login command. `RemoteCommand=none`
only bypasses it for these automation commands; your SSH config is unchanged.
The manifest includes the scripts, model and all 35 ND2 files, with no deletion
of remote files. Results and environments are excluded. A locally frozen plan
must be copied separately to its matching relative run directory, or created
on the workstation with `pipeline.py plan`. Never overwrite an existing plan.

For a code update on the already provisioned lab machine, use
`hpc/transfer.py prepare --code-only` before the same rsync command. This excludes
all imaging data, model weights, results, logs and reports. Inspect the existing
run and finish/stop its workers before replacing their code.

On the lab workstation:

```bash
cd ~/Orca/Imaging_Analysis
~/miniforge3/envs/imaging/bin/python setup_remote.py --torch-variant cu126
.venv-lab/bin/python -m pip check
.venv-lab/bin/python -m unittest discover -s tests -v
.venv-lab/bin/python hpc/transfer.py verify
```

The `.venv-lab` environment is private to this project. Updating the installer
while a run is active is unsupported; finish or stop that run first.

## Start and monitor

Use a new tmux session; if `imaging-segmentation` already exists, inspect it
instead of launching a duplicate:

```bash
cd ~/Orca/Imaging_Analysis
mkdir -p logs
tmux new-session -s imaging-segmentation-002
.venv-lab/bin/python -u remote_runner.py run --config configs/remote_lab.json 2>&1 | tee -a logs/segmentation_lab_002.log
```

Detach with **Ctrl-B, then D**. The process continues after SSH disconnects.
Reattach with `tmux attach -t imaging-segmentation-002`.

```bash
cat ~/Orca/Imaging_Analysis/results/segmentation_lab_002/progress.txt
tail -n 30 ~/Orca/Imaging_Analysis/logs/segmentation_lab_002.log
```

The deployed full run also has a shortcut at
`~/Orca/Imaging_Analysis/LAB_PROGRESS.txt`, pointing to the same progress file.

`progress.txt` and `progress.json` refresh every 15 seconds during inference.
They show the timestamp, current video/channel, completed channel frames,
assembled frames/videos, state and errors. Counts reflect committed frame
records; `COMPLETE` is written only after final checksum verification. Check
the timestamp if a terminal or machine crashes. `verification.json` records
the final checks, and `remote_logs/task_NNN.log` keeps each channel's output.

To stop, attach and press Ctrl-C. Completed frame files remain resumable.
Restart with the same command and configuration after resolving any reported
error. Retrying a failed configuration is explicit, with no automatic loop.

## Retrieve for the mask editor

On the Mac:

```bash
mkdir -p results/segmentation_lab_002
rsync -az --partial --checksum --exclude=review/ -e 'ssh -T -o RemoteCommand=none' lab:Orca/Imaging_Analysis/results/segmentation_lab_002/ results/segmentation_lab_002/
```

Open `Open Mask Editor.command` after completed frames are downloaded. The
editor's original predictions, correction database and blue/green/red channel
controls work with the unchanged assembled TIFF format. GPU and CPU runs may
have small numerical differences; they are retained as separate runs.
