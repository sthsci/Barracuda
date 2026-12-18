# HX2 segmentation preparation — paused

On 16 December 2026 the user found no allocations in ReCAP and chose to return
to CX3. The complete array is resubmitted there as `213147[].pbs-8`. No HX2
transfer, environment installation or job submission took place. The instructions
below are for a future migration after access is granted, not the current run.

Target: `eu23@login.hx2.hpc.ic.ac.uk:~/FUCK_IT`, using the local SSH alias
`imperial_hx2`. The new run is `results/segmentation_hx2_001`. CX3 array
`206889[].pbs-8` was cancelled at 10:05 UTC on 16 December 2026; all 105 tasks
are terminal. HX2 login closed after the password prompt; the user confirmed
ReCAP displayed no allocations.

HX2 requires a separate research-group compute allocation through ReCAP.
Check **Groups → Allocations** in [ReCAP](https://recap.rcs.ic.ac.uk/); your
group lead/manager can arrange access. If HX2 is already enabled and login still
closes, report that symptom to Imperial RCS. The SSH alias uses the hostname and
verified ED25519 fingerprint published in the [access guide](https://icl-rcs-user-guide.readthedocs.io/en/latest/hpc/hx2/access/).

## Resource profile

`configs/hpc_hx2.json` selects Slurm's `small` partition, one process with four
CPU threads, 8 GB total RAM, two hours, and at most 12 concurrent tasks. The 105
tasks each segment one channel through all 101 frames of one video. At the
concurrency cap this reserves 48 CPU cores and 96 GB RAM. No GPUs are requested.
An account is not hard-coded: confirm the account association on HX2 and set
`account` in this JSON if required by the allocation.

These are provisional requests based on the previous local channel tests
(roughly 3.7–4.0 GiB peak memory), with headroom. They are within Imperial's
documented `small` limits but have not been benchmarked on HX2.
[Slurm sizing guide](https://icl-rcs-user-guide.readthedocs.io/en/latest/hpc/hx2/slurm/).

SAM v2, CPU inference, background correction, BigBull unmixing, whole-video
normalisation and thresholds are unchanged. Existing per-channel locks, atomic
commits, checksums and fixed NK/tumour/death-reporter assembly are reused. Output
paths and the mask editor format remain the same as described in [README.md](README.md#output-layout-and-recovery).

## Connect and upload after access works

Double-click `hpc/Connect to HX2.command`. This requests twelve hours of connection
reuse, subject to server limits, without storing credentials. Both alias and
host key are installed locally. The helper saves the socket in `.cache/hx2_control_path`.

From the local project directory:

```bash
.venv/bin/python hpc/transfer.py prepare
.venv/bin/python hpc/transfer.py push --host eu23@imperial_hx2 --remote FUCK_IT --control-path "$(cat .cache/hx2_control_path)" --execute
```

HX2 has separate storage from CX3. Transfer the manifest's code, weights and all
35 ND2 files, then verify their checksums on HX2 with `hpc/transfer.py verify`.
The transfer does not delete remote files. Transfer the locally frozen
`results/segmentation_hx2_001/plan.json` separately to the same relative path;
do not copy `dry_runs/` because their preview commands contain local Mac paths.

On HX2, confirm the actual home path, quota, account and partition first:

```bash
hostname
sacctmgr -n -P show association where user=eu23 format=Cluster,Account,User,Partition,QOS,DefaultQOS
scontrol show partition small
```

Install a fresh Linux environment using the existing recipe; Mac environments
and CX3 absolute environment paths are not portable:

```bash
cd ~/FUCK_IT
# Load the HX2-provided Conda module, or use a user Miniforge installation.
bash hpc/setup_environment.sh cpu
hpc/.venv/bin/python -m pip check
hpc/.venv/bin/python -m unittest discover -s tests -v
hpc/.venv/bin/python hpc/transfer.py verify
hpc/.venv/bin/python hpc/preflight.py --config configs/segmentation_cpu.json --resources configs/hpc_hx2.json
```

The environment/module availability and allocation would need checking after
login. Inference belongs in a batch job, not on the login node. The worker reads
ND2 data into RAM and writes outputs to the project directory, so it does not
stage videos into HX2's default 1 GB per-job scratch space.
[Storage guide](https://icl-rcs-user-guide.readthedocs.io/en/latest/hpc/hx2/storage/).

## Submit, inspect and retrieve

After installation and verification, preview and submit the transferred plan:

```bash
hpc/.venv/bin/python hpc/workflow.py submit --run results/segmentation_hx2_001 --resources configs/hpc_hx2.json
hpc/.venv/bin/python hpc/workflow.py submit --run results/segmentation_hx2_001 --resources configs/hpc_hx2.json --execute
hpc/.venv/bin/python hpc/workflow.py status --run results/segmentation_hx2_001 --query
```

The generated request includes `--partition=small --nodes=1 --ntasks=1
--cpus-per-task=4 --mem=8G --time=02:00:00 --array=1-105%12`. Every array slot is
mapped to an explicit video/channel in `submissions/<batch>/tasks.json`, and
logs use `%A_%a` to keep jobs separate. Receipts retain the Slurm ID and resource
request. Automatic Slurm requeue is disabled; the workflow controls retries.
Active or uncertain submissions block another batch, and terminal accounting
must cover every array slot before retrying incomplete outputs.

```bash
# Only after the previous array is terminal; completed channels are skipped:
hpc/.venv/bin/python hpc/workflow.py retry --run results/segmentation_hx2_001 --resources configs/hpc_hx2.json --execute
# Inspect measurements from completed full-length HX2 tasks:
hpc/.venv/bin/python hpc/workflow.py tune --run results/segmentation_hx2_001 --resources configs/hpc_hx2.json
```

On the Mac, retrieve this run without overwriting local human corrections:

```bash
.venv/bin/python hpc/transfer.py pull --host eu23@imperial_hx2 --remote FUCK_IT --run segmentation_hx2_001 --control-path "$(cat .cache/hx2_control_path)" --execute
```

Then open `Open Mask Editor.command`. Tracking and kill-event annotation remain
later stages; biological segmentation review remains deferred by the user.
