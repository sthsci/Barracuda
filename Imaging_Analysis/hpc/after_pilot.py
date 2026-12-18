"""Verify a CPU pilot, conservatively size full videos, then submit their array."""
from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pipeline import atomic_json, load_plan, read_json, verify_run, video_folder
from hpc.workflow import resources, submit


def size_from_pilot(pilot_run, run, current):
    pilot, production = load_plan(pilot_run, check_code=True), load_plan(run, check_code=True)
    if any(p["config"].get("task_unit", "video") != "video" for p in (pilot, production)):
        raise ValueError("This legacy pilot launcher sizes video tasks only; submit channel plans with hpc/workflow.py")
    if pilot["config"] != production["config"] or pilot["code_sha256"] != production["code_sha256"]:
        raise ValueError("Pilot and production must use identical settings and worker code")
    cp = production["config"]["cellpose"]
    if cp["device"] != "cpu" or current["cpus"] != cp["cpu_threads"]:
        raise ValueError("CPU pilot sizing requires the same requested core count and worker threads")
    if not all(row["complete"] for row in verify_run(pilot_run)):
        raise ValueError("All pilot outputs must pass integrity verification before submission")
    targets = {v["video_id"]: v for v in production["videos"]}
    pilot_shapes = {(v["sizes"]["Y"], v["sizes"]["X"]) for v in pilot["videos"]}
    if any((v["sizes"]["Y"], v["sizes"]["X"]) not in pilot_shapes for v in targets.values()):
        raise ValueError("Production image dimensions were not represented in the pilot")
    if any(v["frames"] != list(range(v["stored_frame_count"])) for v in targets.values()):
        raise ValueError("The production plan must include every frame")
    samples = []
    for video in pilot["videos"]:
        target = targets.get(video["video_id"])
        if target is None or target["source_sha256"] != video["source_sha256"]:
            raise ValueError("Pilot sources must belong to the production dataset")
        frames = video["frames"]
        if len(frames) < 2 or frames[0] != 0 or frames[-1] != video["stored_frame_count"] - 1:
            raise ValueError("Pilot samples must cover the first and last frame")
        t = read_json(video_folder(pilot_run, video) / "telemetry.json")
        if (t.get("plan_id") != pilot["plan_id"] or t.get("status") != "complete"
                or t.get("device") != "cpu" or not t.get("job_id")
                or t.get("new_frames") != len(frames) or t.get("requested_frames") != len(frames)):
            raise ValueError("Require completed, uninterrupted CPU batch-job pilot measurements")
        if not all(math.isfinite(t[k]) and t[k] > 0 for k in ("elapsed_seconds", "peak_rss_gb")):
            raise ValueError("Pilot measurements must be finite and positive")
        samples.append({"video_id": video["video_id"], "sampled_frames": len(frames),
                        "job_id": t["job_id"], "elapsed_seconds": t["elapsed_seconds"],
                        "seconds_per_sampled_frame": t["elapsed_seconds"] / len(frames),
                        "peak_rss_gb": t["peak_rss_gb"]})
    if not samples:
        raise ValueError("No pilot measurements")
    r = copy.deepcopy(current)
    bounds = r["tuning"]
    # Short samples need more margin than the full-video tuner; setup and IO are included.
    time_headroom = max(2.0, bounds["headroom"])
    longest = max(v["stored_frame_count"] for v in targets.values())
    estimate = max(s["seconds_per_sampled_frame"] for s in samples) * longest
    r["walltime_minutes"] = max(bounds["min_minutes"], 5 * math.ceil(estimate * time_headroom / 300))
    r["memory_gb"] = max(bounds["min_memory_gb"], math.ceil(max(s["peak_rss_gb"] for s in samples) * bounds["headroom"]))
    if r["walltime_minutes"] > bounds["max_minutes"] or r["memory_gb"] > bounds["max_memory_gb"]:
        raise ValueError("Pilot estimate exceeds resource caps; full submission stopped for inspection")
    return r, {"basis": "Extrapolation from verified sampled-frame CPU batch jobs; not a measured full-video runtime",
               "pilot_plan_id": pilot["plan_id"], "production_plan_id": production["plan_id"],
               "samples": samples, "longest_video_frames": longest,
               "estimated_full_video_seconds_before_headroom": estimate,
               "time_headroom": time_headroom, "memory_headroom": bounds["headroom"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--resources", type=Path, default=ROOT / "configs/hpc.json")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    requested, evidence = size_from_pilot(args.pilot, args.run, resources(args.resources))
    output = args.run / "resources_from_pilot.json"
    atomic_json(output, requested)
    atomic_json(args.run / "pilot_sizing.json", evidence)
    print(json.dumps({"resources": requested, "evidence": evidence}, indent=2), flush=True)
    submit(args.run, output, execute=args.execute)


if __name__ == "__main__":
    main()
