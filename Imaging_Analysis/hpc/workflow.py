"""PBS/Slurm video/channel arrays, conservative submission receipts, and bounded sizing."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pipeline import (atomic_json, load_plan, lock, now, read_json, verify_run,
                      task_folder, task_specs, verify_tasks, video_folder, within, worker)


def resources(path):
    r = read_json(path)
    if r["scheduler"] not in ("pbs", "slurm"):
        raise ValueError("Choose pbs for CX3 or slurm for HX2")
    python_path(r)
    for key in ("cpus", "memory_gb", "walltime_minutes", "max_concurrent", "max_attempts"):
        if type(r[key]) is not int or r[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    tuning = r["tuning"]
    if not 1 <= tuning["headroom"] <= 4:
        raise ValueError("Resource headroom must be between 1 and 4")
    for lo, hi in (("min_memory_gb", "max_memory_gb"), ("min_minutes", "max_minutes")):
        if not 0 < tuning[lo] <= tuning[hi]:
            raise ValueError("Invalid resource limits")
    if r["memory_gb"] > tuning["max_memory_gb"] or r["walltime_minutes"] > tuning["max_minutes"]:
        raise ValueError("Requests exceed the configured tuning limits")
    for key in ("queue", "partition", "account", "gpu_type"):
        if r.get(key) is not None and not re.fullmatch(r"[A-Za-z0-9_.-]+", r[key]):
            raise ValueError(f"Invalid {key}")
    if r["scheduler"] == "slurm" and (not r.get("partition") or r.get("queue")):
        raise ValueError("Slurm requires an explicit partition and no PBS queue")
    return r


def python_path(r):
    value = r["python"]
    if not isinstance(value, str) or not value or any(c in value for c in ("\0", "\n", "\r")):
        raise ValueError("Configure a Python executable path")
    path = Path(value).expanduser()
    # Keep the venv's executable path: resolving its symlink can select the base environment.
    return path if path.is_absolute() else ROOT / path


def parse_job_id(output, scheduler="pbs"):
    if scheduler == "slurm":
        if not re.fullmatch(r"[1-9]\d*(?:;[A-Za-z0-9_.-]+)?", output.strip()):
            raise ValueError("Scheduler reply has no unambiguous Slurm job ID")
        return output.strip().split(";")[0]
    ids = [s.strip() for s in output.splitlines() if re.fullmatch(r"\d+(?:\[\])?(?:\.[A-Za-z0-9_.-]+)?", s.strip())]
    if len(ids) != 1:
        raise ValueError("Scheduler reply has no unambiguous PBS job ID")
    return ids[0]


def query_slurm_job(job_id, expected_count):
    parse_job_id(job_id, "slurm")
    terminal_states = {"COMPLETED", "FAILED", "CANCELLED", "TIMEOUT", "OUT_OF_MEMORY",
                       "NODE_FAIL", "PREEMPTED", "BOOT_FAIL", "DEADLINE", "REVOKED"}
    queue = subprocess.run(["squeue", "--noheader", "--array", "--jobs", job_id,
                            "--states=all", "--format=%i|%T"], capture_output=True, text=True, timeout=30)
    if queue.returncode:
        return "unknown", {"detail": queue.stderr.strip()}
    for line in queue.stdout.splitlines():
        identity, state = line.strip().split("|", 1)
        if re.fullmatch(re.escape(job_id) + r"(?:_\d+)?", identity) and state not in terminal_states:
            return "active", {"queue": queue.stdout.strip()}
    result = subprocess.run(["sacct", "--array", "--allocations", "--noheader", "--parsable2",
                             "--jobs", job_id, "--format=JobID%80,State%40,ExitCode"],
                            capture_output=True, text=True, timeout=30)
    if result.returncode:
        return "unknown", {"detail": result.stderr.strip()}
    jobs = {}
    for line in result.stdout.splitlines():
        identity, state, exit_code = line.strip().split("|")
        if re.fullmatch(re.escape(job_id) + r"(?:_\d+)?", identity):
            if not state.strip():
                raise ValueError("Slurm accounting returned an empty job state")
            jobs[identity] = {"state": state.split()[0].rstrip("+"), "exit_code": exit_code}
    if any(j["state"] not in terminal_states for j in jobs.values()):
        return "active", jobs
    # Accounting may lag behind the queue; every submitted array slot must be present.
    expected = {f"{job_id}_{i}" for i in range(1, expected_count + 1)} if expected_count else set()
    if not jobs or not expected.issubset(jobs):
        return "unknown", {"detail": "Incomplete Slurm history; absence is not proof of completion", "jobs": jobs}
    return "terminal", jobs


def query_job(job_id, scheduler="pbs", expected_count=None):
    try:
        if scheduler == "slurm":
            return query_slurm_job(job_id, expected_count)
        result = subprocess.run(["qstat", "-x", "-t", "-f", "-F", "json", job_id], capture_output=True, text=True, timeout=30)
        if result.returncode:
            return "unknown", {"detail": result.stderr.strip()}
        jobs = json.loads(result.stdout).get("Jobs", {})
        root_id = job_id.split(".")[0].split("[")[0]
        matching = {k: v for k, v in jobs.items() if k.split(".")[0].split("[")[0] == root_id}
        if not matching:
            return "unknown", {"detail": "Job absent from scheduler history; absence is not proof of completion"}
        terminal = all(j.get("job_state") in ("F", "C", "X") for j in matching.values())
        return ("terminal" if terminal else "active"), matching
    except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
        return "unknown", {"detail": str(exc)}


def receipt_paths(run):
    return sorted((Path(run) / "submissions").glob("*/receipt.json"))


def refresh_receipts(run):
    records = []
    for path in receipt_paths(run):
        receipt = read_json(path)
        if receipt["state"] in ("submitting", "submitted", "active", "unknown"):
            if receipt.get("job_id"):
                state, detail = query_job(receipt["job_id"], receipt["resources"].get("scheduler", "pbs"), len(receipt["indices"]))
                receipt.update(state=state, scheduler_detail=detail, checked_utc=now())
            else:
                receipt["state"] = "unknown"
            atomic_json(path, receipt)
        records.append(receipt)
    return records


def choose_indices(rows, records, retry, limit, max_attempts):
    if any(r["state"] in ("submitting", "submitted", "active", "unknown") for r in records):
        raise RuntimeError("A previous submission is active or uncertain. Check status/resolve it before submitting another batch.")
    attempts = {}
    for receipt in records:
        if receipt["state"] not in ("rejected", "not_submitted"):
            for index in receipt["indices"]:
                attempts[index] = attempts.get(index, 0) + 1
    indices = [row["index"] for row in rows if not row["complete"]
               and bool(attempts.get(row["index"], 0)) == retry
               and attempts.get(row["index"], 0) < max_attempts]
    return indices[:limit] if limit else indices


def submission_argv(r, count, script, log_folder, device="cuda"):
    if device not in ("cuda", "cpu"):
        raise ValueError("HPC inference must use cuda or cpu")
    if device == "cpu" and r["gpu_type"] is not None:
        raise ValueError("CPU jobs must not request a gpu_type")
    hours, minutes = divmod(r["walltime_minutes"], 60)
    if r["scheduler"] == "slurm":
        argv = ["sbatch", "--parsable", "--job-name=nk_segment", "--nodes=1", "--ntasks=1",
                f"--cpus-per-task={r['cpus']}", f"--mem={r['memory_gb']}G", f"--time={hours:02d}:{minutes:02d}:00",
                f"--partition={r['partition']}", f"--array=1-{count}%{min(count, r['max_concurrent'])}", "--no-requeue",
                f"--output={log_folder}/%A_%a.out", f"--error={log_folder}/%A_%a.err"]
        if r["account"]:
            argv += [f"--account={r['account']}"]
        if device == "cuda":
            argv += ["--gpus=" + (f"{r['gpu_type']}:1" if r["gpu_type"] else "1")]
        return argv + [str(script)]
    select = f"select=1:ncpus={r['cpus']}:mem={r['memory_gb']}gb"
    if device == "cuda":
        select += ":ngpus=1"
        if r["gpu_type"]:
            select += f":gpu_type={r['gpu_type']}"
    argv = ["qsub", "-N", "nk_segment", "-l", select, "-l", f"walltime={hours:02d}:{minutes:02d}:00",
            "-o", str(log_folder), "-e", str(log_folder)]
    if count > 1:
        argv += ["-J", f"1-{count}%{min(count, r['max_concurrent'])}"]
    for key, flag in (("queue", "-q"), ("account", "-A")):
        if r[key]:
            argv += [flag, r[key]]
    return argv + [str(script)]


def recommend_resources(run, current):
    """Use uninterrupted full-length tasks; CPU timings need a batch-job ID."""
    r = json.loads(json.dumps(current))
    plan = load_plan(run)
    device = plan["config"]["cellpose"]["device"]
    samples = []
    for spec in task_specs(plan):
        video = plan["videos"][spec["video_index"]]
        folder = task_folder(video_folder(run, video), spec["channel"])
        for path in (folder / "attempts").glob("*.json"):
            t = read_json(path)
            if (t.get("plan_id") == plan["plan_id"] and t.get("status") == "complete"
                    and device in ("cuda", "cpu") and t.get("device") == device
                    and (device == "cuda" or t.get("job_id"))
                    and t.get("channel") == spec["channel"]
                    and t.get("new_frames") == video["stored_frame_count"]):
                samples.append(t)
    if not samples:
        return r, {"used_videos": [], "reason": f"No complete, uninterrupted {device} HPC task measurements yet; retain configured requests"}
    bounds = r["tuning"]
    memory = max(bounds["min_memory_gb"], math.ceil(max(t["peak_rss_gb"] for t in samples) * bounds["headroom"]))
    minutes = max(bounds["min_minutes"], 5 * math.ceil(max(t["elapsed_seconds"] for t in samples) * bounds["headroom"] / 300))
    if memory > bounds["max_memory_gb"] or minutes > bounds["max_minutes"]:
        raise ValueError("Measured requirements exceed configured resource caps; inspect the pilot before increasing limits")
    r.update(memory_gb=memory, walltime_minutes=minutes)
    return r, {"used_videos": sorted({t["video_id"] for t in samples}), "task_unit": plan["config"].get("task_unit", "video"),
               "reason": "Measured peak RSS and full-length task runtime with headroom", "gpu_memory_gb": max(t.get("peak_gpu_reserved_gb", 0) for t in samples)}


def submit(run, config_path, limit=None, retry=False, execute=False, auto_size=False):
    run = Path(run).resolve()
    plan = load_plan(run, check_code=True)
    r = resources(config_path)
    device = plan["config"]["cellpose"]["device"]
    if device not in ("cuda", "cpu"):
        raise ValueError("The HPC plan must request cuda or cpu; mps is for local Mac runs")
    if device == "cpu" and r["gpu_type"] is not None:
        raise ValueError("CPU jobs must not request a gpu_type")
    if r["cpus"] < plan["config"]["cellpose"]["cpu_threads"]:
        raise ValueError("Requested CPUs are below configured worker threads")
    if auto_size:
        r, sizing = recommend_resources(run, r)
    else:
        sizing = {"reason": "Configured requests"}
    with lock(run / ".submission.lock"):
        records = refresh_receipts(run) if execute else [read_json(p) for p in receipt_paths(run)]
        rows = verify_tasks(run)
        indices = choose_indices(rows, records, retry, limit, r["max_attempts"])
        if not indices:
            print("No eligible tasks. Completed channels/videos are skipped; use retry for previously submitted failures.")
            return None
        batch = run / ("submissions" if execute else "dry_runs") / uuid.uuid4().hex[:12]
        batch.mkdir(parents=True)
        (batch / "logs").mkdir()
        task_file, script = batch / "tasks.json", batch / "job.sh"
        specs = task_specs(plan)
        atomic_json(task_file, {"plan_id": plan["plan_id"], "task_unit": plan["config"].get("task_unit", "video"),
                               "scheduler": r["scheduler"], "indices": indices, "tasks": [specs[i] for i in indices]})
        command = [str(python_path(r)), str(ROOT / "hpc/workflow.py"), "task", "--run", str(run), "--tasks", str(task_file)]
        script.write_text("#!/bin/bash\nset -euo pipefail\ncd -- " + shlex.quote(str(ROOT)) + "\n"
                          + f"export OMP_NUM_THREADS={r['cpus']}\nexport MKL_NUM_THREADS={r['cpus']}\n"
                          + f"export OPENBLAS_NUM_THREADS={r['cpus']}\nexport NUMEXPR_NUM_THREADS={r['cpus']}\n"
                          + f"export NUMBA_NUM_THREADS={r['cpus']}\n"
                          + "exec " + shlex.join(command) + "\n")
        script.chmod(0o755)
        argv = submission_argv(r, len(indices), script, batch / "logs", device=device)
        receipt = {"created_utc": now(), "plan_id": plan["plan_id"], "state": "submitting" if execute else "dry_run",
                   "indices": indices, "task_unit": plan["config"].get("task_unit", "video"),
                   "resources": r, "sizing": sizing, "argv": argv, "job_id": None}
        atomic_json(batch / "receipt.json", receipt)
        if not execute:
            print(shlex.join(argv))
            print(f"Preview only: {len(indices)} {receipt['task_unit']} jobs; no scheduler contacted. Add --execute to submit.")
            return receipt
        if not shutil.which(argv[0]) or not python_path(r).is_file():
            receipt["state"] = "not_submitted"
            atomic_json(batch / "receipt.json", receipt)
            raise RuntimeError(f"{argv[0]} or the configured HPC Python is unavailable; run the environment setup and preflight on HPC")
        try:
            result = subprocess.run(argv, capture_output=True, text=True, timeout=120)
            receipt.update(stdout=result.stdout, stderr=result.stderr)
            if result.returncode:
                # A wrapper can fail after acceptance; an uncertain request must not be duplicated.
                raise RuntimeError(f"{argv[0]} returned {result.returncode}; inspect its reply before retrying")
            receipt.update(job_id=parse_job_id(result.stdout, r["scheduler"]), state="submitted")
        except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
            receipt.update(state="unknown", error=str(exc))
            atomic_json(batch / "receipt.json", receipt)
            raise
        atomic_json(batch / "receipt.json", receipt)
        print(json.dumps(receipt, indent=2))
        return receipt


def status(run, query=False):
    if query:
        with lock(Path(run) / ".submission.lock"):
            records = refresh_receipts(run)
    else:
        records = [read_json(p) for p in receipt_paths(run)]
    return {"videos": verify_run(run), "tasks": verify_tasks(run), "submissions": records}


def run_task(run, tasks, slot):
    plan = load_plan(run)
    if tasks["plan_id"] != plan["plan_id"] or tasks.get("task_unit", "video") != plan["config"].get("task_unit", "video"):
        raise ValueError("Array task file belongs to another plan or task unit")
    if type(slot) is not int or not 0 <= slot < len(tasks["indices"]):
        raise ValueError("Invalid scheduler array index")
    index = tasks["indices"][slot]
    specs = task_specs(plan)
    if type(index) is not int or not 0 <= index < len(specs):
        raise ValueError("Task index is outside the plan")
    spec = specs[index]
    if "tasks" in tasks and tasks["tasks"][slot] != spec:
        raise ValueError("Array task mapping changed after submission")
    worker(run, spec["video_index"], channel=spec["channel"])


def array_slot(tasks):
    if tasks.get("scheduler", "pbs") == "slurm":
        value = os.environ.get("SLURM_ARRAY_TASK_ID")
        if value is None:
            raise ValueError("SLURM_ARRAY_TASK_ID is missing; launch through the generated array")
    else:
        value = os.environ.get("PBS_ARRAY_INDEX", "1")
    return int(value) - 1


def resolve(run, receipt_name, job_id=None, not_submitted=False, terminal=False):
    path = within(Path(run) / "submissions", receipt_name)
    if path.name != "receipt.json":
        raise ValueError("Select a submission receipt.json")
    with lock(Path(run) / ".submission.lock"):
        receipt = read_json(path)
        scheduler = receipt["resources"].get("scheduler", "pbs")
        count = len(receipt["indices"])
        if receipt["state"] not in ("unknown", "submitting", "submitted", "active"):
            raise ValueError("Only an uncertain or active receipt needs reconciliation")
        if job_id:
            parse_job_id(job_id, scheduler)
            state, detail = query_job(job_id, scheduler, count)
            if state == "unknown":
                raise ValueError("Cannot verify the supplied job ID in the scheduler")
            receipt.update(job_id=job_id, state=state, scheduler_detail=detail)
        elif not_submitted:
            if receipt.get("job_id"):
                raise ValueError("A known job was accepted; use --confirmed-terminal after checking the queue")
            receipt["state"] = "not_submitted"
        elif terminal:
            if receipt.get("job_id") and query_job(receipt["job_id"], scheduler, count)[0] == "active":
                raise ValueError("The scheduler still reports an active job")
            receipt["state"] = "terminal"
        receipt.update(resolved_utc=now(), resolution="Explicit operator reconciliation")
        atomic_json(path, receipt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("submit", "retry"):
        p = sub.add_parser(name)
        p.add_argument("--run", type=Path, required=True)
        p.add_argument("--resources", type=Path, default=ROOT / "configs/hpc_channels.json")
        p.add_argument("--limit", type=int)
        p.add_argument("--execute", action="store_true")
        p.add_argument("--auto-size", action="store_true")
    p = sub.add_parser("status")
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--query", action="store_true")
    p = sub.add_parser("tune")
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--resources", type=Path, default=ROOT / "configs/hpc_channels.json")
    p.add_argument("--output", type=Path)
    p = sub.add_parser("task")
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--tasks", type=Path, required=True)
    p = sub.add_parser("resolve")
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--receipt", required=True, help="Batch-id/receipt.json relative to submissions/")
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--job-id")
    group.add_argument("--not-submitted", action="store_true")
    group.add_argument("--confirmed-terminal", action="store_true")
    args = parser.parse_args()
    try:
        if args.command in ("submit", "retry"):
            if args.limit is not None and args.limit < 1:
                parser.error("--limit must be positive")
            submit(args.run, args.resources, args.limit, args.command == "retry", args.execute, args.auto_size)
        elif args.command == "status":
            print(json.dumps(status(args.run, args.query), indent=2))
        elif args.command == "tune":
            recommendation, evidence = recommend_resources(args.run, resources(args.resources))
            if args.output:
                if args.output.exists():
                    raise ValueError("Choose a new output filename for the resource recommendation")
                atomic_json(args.output, recommendation)
            print(json.dumps({"resources": recommendation, "evidence": evidence}, indent=2))
        elif args.command == "resolve":
            resolve(args.run, args.receipt, args.job_id, args.not_submitted, args.confirmed_terminal)
        else:
            tasks = read_json(args.tasks)
            run_task(args.run, tasks, array_slot(tasks))
    except (ValueError, RuntimeError, OSError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
