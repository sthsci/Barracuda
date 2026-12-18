"""Run the existing channel workers sequentially on a workstation, with resumable progress."""
from __future__ import annotations

import argparse
import contextlib
import os
from pathlib import Path
import re
import shlex
import signal
import socket
import subprocess
import sys
import time

import pipeline as p

ROOT = Path(__file__).resolve().parent


def settings(path):
    value = p.read_json(path)
    run = p.within(ROOT, value["run"])
    config = p.load_config(p.within(ROOT, value["segmentation_config"]))
    if config.get("task_unit") != "channel" or config["cellpose"]["device"] not in ("cuda", "cpu"):
        raise ValueError("Use a channel plan with explicit cuda or cpu inference")
    gpu = value["gpu"]
    if config["cellpose"]["device"] == "cuda":
        if not isinstance(gpu, str) or not re.fullmatch(r"GPU-[0-9a-fA-F-]+", gpu):
            raise ValueError("Select the GPU's nvidia-smi UUID explicitly")
    elif gpu is not None:
        raise ValueError("CPU inference requires gpu: null")
    interval = value["progress_interval_seconds"]
    if type(interval) is not int or not 1 <= interval <= 60:
        raise ValueError("Progress interval must be 1–60 seconds")
    return value, config, run


def worker_environment(config, gpu):
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = gpu or ""
    env["PYTHONUNBUFFERED"] = "1"
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
        env[key] = str(config["cellpose"]["cpu_threads"])
    # Workstation measurements must not inherit an unrelated batch-job identity.
    for key in ("PBS_JOBID", "LSB_JOBID", "SLURM_JOB_ID", "SLURM_ARRAY_TASK_ID", "PBS_ARRAY_INDEX"):
        env.pop(key, None)
    return env


def count_frames(folder, plan, video, channel):
    count = 0
    expected = set(video["frames"])
    for path in folder.glob("t[0-9]*/complete.json"):
        try:
            meta = p.read_json(path)
            if (meta.get("plan_id") == plan["plan_id"] and meta.get("video_id") == video["video_id"]
                    and meta.get("channel") == channel and meta.get("frame") in expected
                    and path.parent.name == f"t{meta['frame']:05d}"):
                count += 1
        except (OSError, ValueError):
            pass
    return count


def progress(run, plan, state, active=None, error=None, started=None):
    channels = frames = completed_tasks = completed_videos = 0
    for video in plan["videos"]:
        folder = p.video_folder(run, video)
        for channel in range(3):
            count = count_frames(p.task_folder(folder, channel) / "frames", plan, video, channel)
            channels += count
            completed_tasks += count == len(video["frames"])
        count = count_frames(folder / "frames", plan, video, None)
        frames += count
        completed_videos += count == len(video["frames"])
    total_frames = sum(len(v["frames"]) for v in plan["videos"])
    return {"updated_utc": p.now(), "state": state, "host": socket.gethostname(), "pid": os.getpid(),
            "plan_id": plan["plan_id"], "device": plan["config"]["cellpose"]["device"],
            "started_utc": started, "active_task": active, "error": error,
            "completed_channel_frames": channels, "total_channel_frames": 3 * total_frames,
            "assembled_frames": frames, "total_frames": total_frames,
            "completed_channel_tasks": completed_tasks, "total_channel_tasks": 3 * len(plan["videos"]),
            "completed_videos": completed_videos, "total_videos": len(plan["videos"]),
            "percent": round(100 * channels / (3 * total_frames), 2),
            "counts_basis": "Committed frame records; all file checksums are verified before state=complete"}


def save_progress(run, report):
    p.atomic_json(run / "progress.json", report)
    active = report.get("active_task")
    lines = [f"Segmentation: {report['state'].upper()}", f"Updated: {report['updated_utc']}",
             f"Host: {report['host']} | Device: {report['device']}",
             f"Channel frames: {report['completed_channel_frames']}/{report['total_channel_frames']} ({report['percent']}%)",
             f"Channel tasks: {report['completed_channel_tasks']}/{report['total_channel_tasks']}",
             f"Assembled frames: {report['assembled_frames']}/{report['total_frames']}",
             f"Videos assembled: {report['completed_videos']}/{report['total_videos']}"]
    if active:
        lines += [f"Current: {active['video_id']} / {active['cell_type']}", f"Worker log: {active['log']}"]
    if report.get("error"):
        lines.append("Error: " + report["error"])
    lines.append("Refresh: every 15 seconds by default; check the Updated timestamp.")
    temporary = run / "progress.txt.partial"
    temporary.write_text("\n".join(lines) + "\n")
    temporary.replace(run / "progress.txt")


def stop_child(child):
    if child is not None and child.poll() is None:
        try:
            os.killpg(child.pid, signal.SIGTERM)
        except ProcessLookupError:
            child.wait()
            return
        try:
            child.wait(timeout=30)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            child.wait()


def run(config_path):
    execution, config, folder = settings(config_path)
    if not (folder / "plan.json").exists():
        p.create_plan(p.within(ROOT, execution["segmentation_config"]), folder)
    plan = p.load_plan(folder, check_code=True)
    if plan["config"] != config:
        raise ValueError("Scientific configuration differs from the frozen plan; create a new run")
    if (folder / "submissions").exists():
        raise ValueError("Use a separate workstation run; this folder contains HPC submission records")
    with contextlib.ExitStack() as locks:
        locks.enter_context(p.lock(folder / ".remote.lock"))
        if execution["gpu"]:
            locks.enter_context(p.lock(ROOT / ".cache" / (execution["gpu"] + ".lock")))
        child = None
        active = None
        started = p.now()
        env = worker_environment(config, execution["gpu"])
        p.atomic_json(folder / "remote_execution.json", {"started_utc": started, "plan_id": plan["plan_id"],
            "host": socket.gethostname(), "python": sys.executable, "settings": execution,
            "launcher_sha256": p.sha256(Path(__file__))})
        try:
            save_progress(folder, progress(folder, plan, "checking", started=started))
            rows = p.verify_tasks(folder)
            for spec, row in zip(p.task_specs(plan), rows, strict=True):
                if row["complete"]:
                    continue
                log = folder / "remote_logs" / f"task_{spec['index']:03d}.log"
                log.parent.mkdir(exist_ok=True)
                active = {**spec, "log": str(log.relative_to(folder))}
                command = [sys.executable, str(ROOT / "pipeline.py"), "worker", "--run", str(folder),
                           "--index", str(spec["video_index"]), "--channel", str(spec["channel"])]
                print(f"{p.now()} Starting {spec['video_id']} / {spec['cell_type']}", flush=True)
                with log.open("a") as handle:
                    handle.write(f"\n{p.now()} {shlex.join(command)}\n")
                    handle.flush()
                    child = subprocess.Popen(command, cwd=ROOT, env=env, stdout=handle, stderr=subprocess.STDOUT,
                                             start_new_session=True)
                    while True:
                        save_progress(folder, progress(folder, plan, "running", active, started=started))
                        try:
                            code = child.wait(timeout=execution["progress_interval_seconds"])
                            break
                        except subprocess.TimeoutExpired:
                            continue
                child = None
                if code:
                    raise RuntimeError(f"Worker exited {code}: {active['video_id']} / {active['cell_type']}; see {log}")
            active = None
            save_progress(folder, progress(folder, plan, "verifying", started=started))
            checked = {"checked_utc": p.now(), "tasks": p.verify_tasks(folder), "videos": p.verify_run(folder)}
            p.atomic_json(folder / "verification.json", checked)
            if not all(row["complete"] for row in checked["tasks"] + checked["videos"]):
                raise RuntimeError("Final output verification found missing or invalid frames")
            quality = p.quality_report(folder)
            print(f"QC: {quality['flagged_channel_frames']} flagged channel frames; see quality_control.json", flush=True)
            save_progress(folder, progress(folder, plan, "complete", started=started))
            print(f"{p.now()} All channel tasks and assembled videos verified.", flush=True)
        except BaseException as exc:
            stop_child(child)
            state = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
            save_progress(folder, progress(folder, plan, state, active, f"{type(exc).__name__}: {exc}", started))
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("run", "status"))
    parser.add_argument("--config", type=Path, default=ROOT / "configs/remote_lab.json")
    args = parser.parse_args()
    try:
        if args.command == "run":
            def interrupted(signum, frame):
                raise KeyboardInterrupt(f"Signal {signum}")
            signal.signal(signal.SIGTERM, interrupted)
            run(args.config)
        else:
            _, _, folder = settings(args.config)
            print((folder / "progress.txt").read_text(), end="")
    except (ValueError, RuntimeError, OSError, KeyboardInterrupt) as exc:
        parser.exit(1, f"{type(exc).__name__}: {exc}\n")


if __name__ == "__main__":
    main()
