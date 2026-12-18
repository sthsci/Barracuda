"""Video/channel workers with recorded preprocessing and atomic, ordered outputs."""
from __future__ import annotations

import argparse
import contextlib
import csv
from datetime import datetime, timezone
import fcntl
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import re
import resource
import shutil
import sys
import time
import uuid

import numpy as np
import tifffile
from skimage.measure import regionprops

from inspect_dataset import inspect_video
from prototype_segmentation import normalize_video, unmix_video, sha256

ROOT = Path(__file__).resolve().parent
CHANNELS = ["NK", "tumour", "death_reporter"]
CODE_FILES = ["pipeline.py", "prototype_segmentation.py", "inspect_dataset.py", "hpc/workflow.py"]


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".partial-" + uuid.uuid4().hex)
    try:
        with temp.open("x") as handle:
            json.dump(value, handle, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


@contextlib.contextmanager
def lock(path, blocking=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        except BlockingIOError:
            raise RuntimeError(f"Another process is using {path.parent}") from None
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def within(root, relative):
    root = Path(root).resolve()
    path = (root / relative).resolve()
    if Path(relative).is_absolute() or not path.is_relative_to(root) or path == root:
        raise ValueError(f"Expected a path within {root}: {relative}")
    return path


def load_config(path):
    config = read_json(path)
    if config.get("schema_version") != 1:
        raise ValueError("Unsupported configuration schema")
    if config.get("task_unit", "video") not in ("video", "channel"):
        raise ValueError("task_unit must be video or channel")
    within(ROOT, config["data_root"])
    within(ROOT, config["cellpose"]["weights"])
    matrix = np.asarray(config["mixing_matrix"], float)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all() or np.linalg.matrix_rank(matrix) != 3:
        raise ValueError("mixing_matrix must be finite and full rank (3 x 3)")
    if config["input_channel_names"] != ["Camera Cy3", "Camera GFP", "Camera Cy5"] or config["output_channel_labels"] != CHANNELS:
        raise ValueError("Require the confirmed Cy3/NK, GFP/tumour, Cy5/death-reporter order")
    low, high = (np.asarray(config["normalization"][key], float) for key in ("low_percentiles", "high_percentiles"))
    if low.shape != (3,) or high.shape != (3,) or not np.all((0 <= low) & (low < high) & (high <= 100)):
        raise ValueError("Invalid normalisation percentiles")
    if config["normalization"].get("scope", "video") not in ("video", "frame"):
        raise ValueError("normalization.scope must be video or frame")
    if config["normalization"].get("zero_range_policy", "zero_and_flag") != "zero_and_flag":
        raise ValueError("normalization.zero_range_policy must be zero_and_flag")
    if config.get("background_scope", "video") != "video":
        raise ValueError("background_scope must be video; only intensity normalisation changes per frame")
    if not 0 <= config["background_percentile"] < 100:
        raise ValueError("Invalid background percentile")
    cp = config["cellpose"]
    if cp["normalize"] is not False or cp["segment_channels"] != [0, 1, 2]:
        raise ValueError("Use three fluorescence channels and no second normalisation")
    if cp["device"] not in ("cuda", "mps", "cpu") or cp["dynamics_device"] != "cpu":
        raise ValueError("Use cuda/mps/cpu inference and the pilot's CPU mask dynamics")
    for key in ("cpu_threads", "batch_size", "min_size", "niter"):
        if type(cp[key]) is not int or cp[key] < 1:
            raise ValueError(f"cellpose.{key} must be a positive integer")
    if not np.isfinite([cp["cellprob_threshold"], cp["flow_threshold"]]).all() or cp["flow_threshold"] <= 0:
        raise ValueError("Invalid Cellpose thresholds")
    if not re.fullmatch(r"[0-9a-f]{64}", cp["weights_sha256"]):
        raise ValueError("Supply the checked SAM v2 weights checksum")
    return config


def create_plan(config_path, run, sources=None, frames=None):
    config = load_config(config_path)
    data = within(ROOT, config["data_root"])
    sources = sources or [p.relative_to(data).as_posix() for p in sorted(data.glob("*/*/*.nd2"))]
    if not sources or len(set(sources)) != len(sources):
        raise ValueError("Select unique ND2 videos")
    if frames is not None and (not frames or len(set(frames)) != len(frames) or any(type(t) is not int or t < 0 for t in frames)):
        raise ValueError("Frame indices must be unique nonnegative integers")
    weights = within(ROOT, config["cellpose"]["weights"])
    if sha256(weights) != config["cellpose"]["weights_sha256"]:
        raise ValueError("Model checksum does not match the selected SAM v2 weights")
    videos = []
    for source in sources:
        path = within(data, source)
        if path.suffix.lower() != ".nd2":
            raise ValueError("Expected ND2 input")
        row = inspect_video(path, data)
        if row["group"] not in ("Rtx", "CC", "NT") or row["donor"] not in [f"Donor_{n}" for n in range(4)]:
            raise ValueError(f"Unexpected group/donor: {source}")
        row["source_sha256"] = sha256(path)
        row["frames"] = sorted(frames) if frames is not None else list(range(row["stored_frame_count"]))
        if row["frames"][-1] >= row["stored_frame_count"]:
            raise ValueError(f"Frame outside {source}")
        row["canonical_raw_indices"] = [row["channel_names"].index(name) for name in config["input_channel_names"]]
        videos.append(row)
        print("Planned", row["video_id"], len(row["frames"]), "frames", flush=True)
    plan = {"schema_version": 1, "created_utc": now(), "config": config, "videos": videos,
            "code_sha256": {name: sha256(ROOT / name) for name in CODE_FILES}}
    plan["plan_id"] = digest(plan)
    run = Path(run).resolve()
    if run == data or run.is_relative_to(data):
        raise ValueError("Outputs must be separate from source images")
    run.mkdir(parents=True, exist_ok=False)
    atomic_json(run / "plan.json", plan)
    return plan


def load_plan(run, check_code=False):
    plan = read_json(Path(run) / "plan.json")
    if digest({k: v for k, v in plan.items() if k != "plan_id"}) != plan["plan_id"]:
        raise ValueError("Plan changed after creation; create a new run")
    if check_code:
        for name, expected in plan["code_sha256"].items():
            if sha256(ROOT / name) != expected:
                raise ValueError(f"Worker code changed ({name}); create a new run")
    return plan


def video_folder(run, video):
    return within(Path(run) / "videos", video["video_id"])


def frame_folder(folder, frame):
    return Path(folder) / "frames" / f"t{frame:05d}"


def task_specs(plan):
    channels = range(3) if plan["config"].get("task_unit", "video") == "channel" else [None]
    tasks = []
    for v, video in enumerate(plan["videos"]):
        for c in channels:
            tasks.append({"index": len(tasks), "video_index": v, "video_id": video["video_id"],
                          "channel": c, "cell_type": CHANNELS[c] if c is not None else None})
    return tasks


def task_folder(folder, channel):
    return folder if channel is None else folder / "channels" / CHANNELS[channel]


def shared_metadata(folder, name, value):
    with lock(folder / ".metadata.lock", blocking=True):
        path = folder / name
        if path.exists() and read_json(path) != value:
            raise ValueError(f"Incompatible {name} within a video; use the original settings/environment or a new run")
        if not path.exists():
            atomic_json(path, value)


def verify_frame(folder, plan_id, video, frame, environment_id=None, channel=None, preprocessing_id=None):
    try:
        meta = read_json(Path(folder) / "complete.json")
        if (meta["plan_id"], meta["video_id"], meta["frame"]) != (plan_id, video["video_id"], frame):
            return False
        if environment_id is not None and meta["environment_id"] != environment_id:
            return False
        if meta.get("channel") != channel:
            return False
        if channel is not None and meta.get("cell_type") != CHANNELS[channel]:
            return False
        if preprocessing_id is not None and meta.get("preprocessing_id") != preprocessing_id:
            return False
        if set(meta["files"]) != {"masks.tif", "normalized.tif", "objects.csv"}:
            return False
        for name, expected in meta["files"].items():
            if sha256(Path(folder) / name) != expected:
                return False
        masks = tifffile.imread(Path(folder) / "masks.tif")
        image = tifffile.imread(Path(folder) / "normalized.tif")
        shape = (video["sizes"]["Y"], video["sizes"]["X"])
        if channel is None:
            shape = (3, *shape)
        return bool(masks.shape == image.shape == shape and masks.dtype == np.uint32
                    and image.dtype == np.float32 and np.isfinite(image).all()
                    and image.min() >= 0 and image.max() <= 1)
    except (OSError, ValueError, KeyError):
        return False


def measurement_rows(masks, raw, unmixed, normalized, video, frame, channels=(0, 1, 2)):
    fields = ["video_id", "group", "donor", "frame", "elapsed_s", "acquisition_time_s", "channel", "cell_type",
              "frame_label", "area_px", "area_um2", "centroid_y_px", "centroid_x_px", "eccentricity", "solidity", "touches_border"]
    fields += [f"{kind}_mean_ch{c}" for kind in ("raw", "unmixed", "normalized") for c in range(3)]
    rows = []
    for channel, mask in zip(channels, masks, strict=True):
        for cell in regionprops(mask):
            y, x = cell.coords.T
            row = {"video_id": video["video_id"], "group": video["group"], "donor": video["donor"],
                   "frame": frame, "elapsed_s": video["elapsed_s"][frame], "acquisition_time_s": video["timestamps_s"][frame],
                   "channel": channel, "cell_type": CHANNELS[channel], "frame_label": cell.label,
                   "area_px": cell.area, "area_um2": cell.area * video["pixel_size_um"]["x"] * video["pixel_size_um"]["y"],
                   "centroid_y_px": cell.centroid[0], "centroid_x_px": cell.centroid[1],
                   "eccentricity": cell.eccentricity, "solidity": cell.solidity,
                   "touches_border": bool((y == 0).any() or (x == 0).any() or (y == masks.shape[1]-1).any() or (x == masks.shape[2]-1).any())}
            for kind, array in (("raw", raw), ("unmixed", unmixed), ("normalized", normalized)):
                for c in range(3):
                    row[f"{kind}_mean_ch{c}"] = float(array[y, x, c].mean())
            rows.append(row)
    return fields, rows


def save_frame(folder, plan, video, frame, masks, raw, unmixed, normalized, environment_id, seconds, quality=None):
    fields, rows = measurement_rows(masks, raw, unmixed, normalized, video, frame)
    save_output(folder, plan, video, frame, masks, np.moveaxis(normalized, -1, 0), fields, rows, environment_id, seconds,
                extra={"quality_control": quality} if quality is not None else None)


def save_channel_frame(folder, plan, video, frame, channel, mask, raw, unmixed, normalized, environment_id, seconds, preprocessing_id, quality=None):
    fields, rows = measurement_rows(mask[None], raw, unmixed, normalized, video, frame, (channel,))
    save_output(folder, plan, video, frame, mask, normalized[..., channel], fields, rows, environment_id, seconds,
                channel=channel, extra={"preprocessing_id": preprocessing_id, "cell_type": CHANNELS[channel],
                                       **({"quality_control": quality} if quality is not None else {})})


def save_output(folder, plan, video, frame, masks, normalized, fields, rows, environment_id, seconds, channel=None, extra=None):
    folder.parent.mkdir(parents=True, exist_ok=True)
    stage = folder.with_name(folder.name + ".partial-" + uuid.uuid4().hex)
    stage.mkdir()
    try:
        for name, array in (("masks", masks.astype(np.uint32)), ("normalized", normalized.astype(np.float32))):
            tifffile.imwrite(stage / f"{name}.tif", array, photometric="minisblack", compression="zlib",
                             metadata={"axes": "CYX" if channel is None else "YX"})
        with (stage / "objects.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fields)
            writer.writeheader()
            writer.writerows(rows)
        meta = {"plan_id": plan["plan_id"], "video_id": video["video_id"], "frame": frame,
                "elapsed_s": video["elapsed_s"][frame], "environment_id": environment_id,
                "created_utc": now(), "inference_seconds": seconds,
                "objects": [int(np.count_nonzero(np.unique(m))) for m in (masks if channel is None else masks[None])],
                "files": {name: sha256(stage / name) for name in ("masks.tif", "normalized.tif", "objects.csv")}}
        if channel is not None:
            meta["channel"] = channel
        meta.update(extra or {})
        atomic_json(stage / "complete.json", meta)
        if not verify_frame(stage, plan["plan_id"], video, frame, environment_id, channel):
            raise RuntimeError("Output verification failed before commit")
        os.replace(stage, folder)
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def assemble_frame(folder, plan, video, frame, repair=False):
    """Publish the existing editor format only after all three independent planes agree."""
    with lock(folder / ".assembly.lock", blocking=True):
        parts = [frame_folder(task_folder(folder, c), frame) for c in range(3)]
        if not all((part / "complete.json").is_file() for part in parts):
            return False
        metas = [read_json(part / "complete.json") for part in parts]
        environment_id = digest(read_json(folder / "environment.json"))
        preprocessing_id = digest(read_json(folder / "preprocessing.json"))
        for c, part in enumerate(parts):
            if not verify_frame(part, plan["plan_id"], video, frame, environment_id, c, preprocessing_id):
                raise ValueError(f"Cannot assemble invalid {CHANNELS[c]} frame {frame}")
        target = frame_folder(folder, frame)
        manifests = [digest(meta) for meta in metas]
        if target.exists():
            if (verify_frame(target, plan["plan_id"], video, frame, environment_id, preprocessing_id=preprocessing_id)
                    and read_json(target / "complete.json").get("channel_manifests") == manifests):
                return True
            if not repair:
                raise ValueError(f"Invalid assembled frame {frame}; use worker --repair after inspection")
            os.replace(target, target.with_name(target.name + ".invalid-" + uuid.uuid4().hex))
            (folder / "complete.json").unlink(missing_ok=True)
        rows, fields = [], None
        for c, part in enumerate(parts):
            with (part / "objects.csv").open(newline="") as handle:
                reader = csv.DictReader(handle)
                if fields is not None and reader.fieldnames != fields:
                    raise ValueError("Channel measurement columns differ")
                fields = reader.fieldnames
                for row in reader:
                    if (row["video_id"], int(row["frame"]), int(row["channel"]), row["cell_type"]) != (video["video_id"], frame, c, CHANNELS[c]):
                        raise ValueError("Channel measurement identity differs from its masks")
                    rows.append(row)
        save_output(target, plan, video, frame, np.stack([tifffile.imread(p / "masks.tif") for p in parts]),
                    np.stack([tifffile.imread(p / "normalized.tif") for p in parts]), fields, rows,
                    environment_id, sum(m["inference_seconds"] for m in metas),
                    extra={"preprocessing_id": preprocessing_id, "channel_order": CHANNELS, "channel_manifests": manifests,
                           **({"quality_control": [m["quality_control"] for m in metas]} if all("quality_control" in m for m in metas) else {})})
        return True


def finish_task(folder, plan, video, channel):
    task = task_folder(folder, channel)
    atomic_json(task / "complete.json", {"plan_id": plan["plan_id"], "video_id": video["video_id"],
                                        "channel": channel, "frames": video["frames"]})
    if channel is not None:
        with lock(folder / ".assembly.lock", blocking=True):
            if all((task_folder(folder, c) / "complete.json").exists() for c in range(3)):
                if all(verify_frame(frame_folder(folder, t), plan["plan_id"], video, t) for t in video["frames"]):
                    atomic_json(folder / "complete.json", {"plan_id": plan["plan_id"], "video_id": video["video_id"],
                                                          "frames": video["frames"], "channel_order": CHANNELS})


def worker(run, index, limit_frames=None, repair=False, channel=None):
    run = Path(run).resolve()
    plan = load_plan(run, check_code=True)
    if type(index) is not int or not 0 <= index < len(plan["videos"]):
        raise ValueError("Video index is outside the plan (indices start at zero)")
    video, config = plan["videos"][index], plan["config"]
    if config.get("task_unit", "video") == "channel":
        if type(channel) is not int or channel not in range(3):
            raise ValueError("A channel plan requires --channel 0 (NK), 1 (tumour), or 2 (death_reporter)")
    elif channel is not None:
        raise ValueError("A video plan cannot run as a channel task; create a new channel plan")
    folder = video_folder(run, video)
    folder.mkdir(parents=True, exist_ok=True)
    task = task_folder(folder, channel)
    with lock(task / ".worker.lock"):
        started = time.monotonic()
        telemetry = {"plan_id": plan["plan_id"], "video_id": video["video_id"], "started_utc": now(),
                     "status": "running", "new_frames": 0, "requested_frames": len(video["frames"]),
                     "job_id": os.environ.get("SLURM_JOB_ID") or os.environ.get("PBS_JOBID") or os.environ.get("LSB_JOBID"),
                     "device": config["cellpose"]["device"], "channel": channel,
                     "cell_type": CHANNELS[channel] if channel is not None else None}
        atomic_json(task / "telemetry.json", telemetry)
        try:
            _worker(plan, video, folder, telemetry, limit_frames, repair, channel)
        except BaseException as exc:
            telemetry.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            raise
        finally:
            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            telemetry.update(finished_utc=now(), elapsed_seconds=time.monotonic() - started,
                             peak_rss_gb=rss / (1024**3 if sys.platform == "darwin" else 1024**2))
            torch = sys.modules.get("torch")
            if torch and telemetry["device"] == "cuda" and torch.cuda.is_available():
                telemetry.update(peak_gpu_allocated_gb=torch.cuda.max_memory_allocated() / 1024**3,
                                 peak_gpu_reserved_gb=torch.cuda.max_memory_reserved() / 1024**3)
            atomic_json(task / "telemetry.json", telemetry)
            atomic_json(task / "attempts" / f"{uuid.uuid4().hex}.json", telemetry)


def preprocess(raw, config, plan_id):
    unmixed, offsets, negative = unmix_video(raw, config["mixing_matrix"], config["background_percentile"])
    scope = config["normalization"].get("scope", "video")
    normalized, bounds = normalize_video(unmixed, config["normalization"]["low_percentiles"],
                                         config["normalization"]["high_percentiles"], scope)
    frame_bounds = bounds if scope == "frame" else [bounds] * len(raw)
    metadata = {"plan_id": plan_id, "background_offsets": offsets, "background_scope": "video",
        "negative_fraction_before_clip": negative, "normalization_scope": scope,
        "normalization_bounds": bounds, "normalization_bounds_axes": "TCB" if scope == "frame" else "CB",
        "normalization_fit_frames": 1 if scope == "frame" else len(raw),
        "raw_display_bounds": [np.percentile(raw[..., c], [1, 99.9]).tolist() for c in range(3)],
        "unmixed_positive_fractions": (unmixed > 0).mean(axis=(1, 2)).tolist(),
        "constant_frame_channels": [[t, c] for t, limits in enumerate(frame_bounds)
                                    for c, (lo, hi) in enumerate(limits) if hi <= lo],
        "constant_channels": [c for c in range(3) if all(b[c][1] <= b[c][0] for b in frame_bounds)],
        "fit_frames": len(raw)}
    return unmixed, normalized, metadata


def frame_quality(preprocessing, frame, channel, mask):
    scope = preprocessing["normalization_scope"]
    bounds = preprocessing["normalization_bounds"]
    low, high = (bounds[frame] if scope == "frame" else bounds)[channel]
    count = int(np.count_nonzero(np.unique(mask)))
    flags = (["empty_normalization_range"] if high <= low else []) + (["zero_masks"] if count == 0 else [])
    return {"channel": channel, "cell_type": CHANNELS[channel], "normalization_scope": scope,
            "normalization_bounds": [low, high], "unmixed_positive_fraction": preprocessing["unmixed_positive_fractions"][frame][channel],
            "mask_count": count, "inference_skipped": high <= low, "flags": flags}


def quality_report(run):
    """Summarise committed flagged predictions without reading or changing human corrections."""
    run = Path(run)
    plan = load_plan(run)
    rows = []
    for task in task_specs(plan):
        video = plan["videos"][task["video_index"]]
        folder = task_folder(video_folder(run, video), task["channel"])
        for frame in video["frames"]:
            path = frame_folder(folder, frame) / "complete.json"
            if not path.exists():
                continue
            meta = read_json(path)
            if (meta["plan_id"], meta["video_id"], meta["frame"], meta.get("channel")) != (plan["plan_id"], video["video_id"], frame, task["channel"]):
                raise ValueError(f"QC frame identity differs from plan: {path}")
            quality = meta.get("quality_control", [])
            for item in ([quality] if isinstance(quality, dict) else quality):
                if item["flags"]:
                    rows.append({"video_id": video["video_id"], "group": video["group"], "donor": video["donor"],
                                 "frame": frame, "elapsed_s": video["elapsed_s"][frame], **item})
    report = {"plan_id": plan["plan_id"], "updated_utc": now(), "flagged_channel_frames": len(rows), "records": rows}
    atomic_json(run / "quality_control.json", report)
    return report


def _worker(plan, video, folder, telemetry, limit_frames, repair, channel):
    import nd2
    import torch
    from cellpose import models, dynamics

    config, cp = plan["config"], plan["config"]["cellpose"]
    for package, required in (("cellpose", cp["version"]), ("torch", cp["torch_version"])):
        if version(package).split("+")[0] != required:
            raise ValueError(f"Expected {package} {required}; found {version(package)}")
    source = within(within(ROOT, config["data_root"]), video["source"])
    if sha256(source) != video["source_sha256"]:
        raise ValueError("Source video differs from its planned checksum")
    weights = within(ROOT, cp["weights"])
    if sha256(weights) != cp["weights_sha256"]:
        raise ValueError("Model weights changed")
    device = torch.device(cp["device"])
    if device.type == "cuda" and not torch.cuda.is_available() or device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError(f"Requested {device} device is unavailable; no silent CPU fallback")
    torch.set_num_threads(cp["cpu_threads"])
    torch.manual_seed(0)
    environment = {"python": platform.python_version(), "device": str(device), "cuda": torch.version.cuda,
                   "packages": {p: version(p) for p in ("numpy", "scipy", "scikit-image", "tifffile", "nd2", "cellpose", "torch")}}
    environment_id = digest(environment)
    shared_metadata(folder, "environment.json", environment)
    task = task_folder(folder, channel)
    prep_path = folder / "preprocessing.json"
    preprocessing_id = digest(read_json(prep_path)) if channel is not None and prep_path.exists() else None
    telemetry["environment"] = environment
    if device.type == "cuda":
        telemetry["gpu_name"] = torch.cuda.get_device_name()
        torch.cuda.reset_peak_memory_stats()
    missing = []
    for t in video["frames"]:
        target = frame_folder(task, t)
        if verify_frame(target, plan["plan_id"], video, t, environment_id, channel, preprocessing_id):
            if channel is not None:
                assemble_frame(folder, plan, video, t, repair)
            continue
        if target.exists():
            if not repair:
                raise ValueError(f"Corrupt/incompatible frame {t}; inspect it, then use worker --repair to archive and recompute")
            with lock(folder / ".assembly.lock", blocking=True):
                os.replace(target, target.with_name(target.name + ".invalid-" + uuid.uuid4().hex))
                if channel is not None and frame_folder(folder, t).exists():
                    assembled = frame_folder(folder, t)
                    os.replace(assembled, assembled.with_name(assembled.name + ".invalid-" + uuid.uuid4().hex))
                (folder / "complete.json").unlink(missing_ok=True)
        missing.append(t)
    if not missing:
        telemetry["status"] = "complete"
        finish_task(folder, plan, video, channel)
        return
    (task / "complete.json").unlink(missing_ok=True)
    prep_started = time.monotonic()
    with nd2.ND2File(source) as reader:
        raw = np.stack([np.moveaxis(reader.read_frame(t)[video["canonical_raw_indices"]], 0, -1)
                        for t in range(video["stored_frame_count"])])
    unmixed, normalized, preprocessing = preprocess(raw, config, plan["plan_id"])
    shared_metadata(folder, "preprocessing.json", preprocessing)
    preprocessing_id = digest(preprocessing)
    telemetry["preprocessing_seconds"] = time.monotonic() - prep_started
    model = models.CellposeModel(pretrained_model=str(weights), device=device, gpu=device.type != "cpu", use_bfloat16=False)
    selected = missing[:limit_frames] if limit_frames is not None else missing
    for frame in selected:
        started = time.monotonic()
        masks = []
        for c in (range(3) if channel is None else [channel]):
            image = normalized[frame, ..., c]
            if [frame, c] in preprocessing["constant_frame_channels"]:
                masks.append(np.zeros(image.shape, np.uint32))
                continue
            sam_input = np.stack([image, np.zeros_like(image), np.zeros_like(image)], axis=-1)
            _, flows, _ = model.eval(sam_input, channel_axis=-1, normalize=False, diameter=None,
                                     batch_size=cp["batch_size"], do_3D=False, augment=False, compute_masks=False)
            mask = dynamics.compute_masks(flows[1], flows[2], niter=cp["niter"],
                cellprob_threshold=cp["cellprob_threshold"], flow_threshold=cp["flow_threshold"],
                min_size=cp["min_size"], device=torch.device("cpu"))
            if np.asarray(mask).shape != image.shape:
                raise ValueError("Mask shape differs from input")
            masks.append(np.asarray(mask, np.uint32))
        seconds = time.monotonic() - started
        quality = [frame_quality(preprocessing, frame, c, m)
                   for c, m in zip(range(3) if channel is None else [channel], masks, strict=True)]
        if channel is None:
            save_frame(frame_folder(task, frame), plan, video, frame, np.stack(masks), raw[frame],
                       unmixed[frame], normalized[frame], environment_id, seconds, quality)
        else:
            save_channel_frame(frame_folder(task, frame), plan, video, frame, channel, masks[0], raw[frame],
                               unmixed[frame], normalized[frame], environment_id, seconds, preprocessing_id, quality[0])
            assemble_frame(folder, plan, video, frame, repair)
        telemetry["new_frames"] += 1
        atomic_json(task / "telemetry.json", telemetry)
        print(f"{video['video_id']} channel={channel} frame={frame} objects={[int(m.max()) for m in masks]}", flush=True)
        for item in quality:
            if item["flags"]:
                print(f"QC {video['video_id']} frame={frame} {item['cell_type']}: {','.join(item['flags'])}", flush=True)
    telemetry["status"] = "complete" if len(selected) == len(missing) else "partial"
    if telemetry["status"] == "complete":
        finish_task(folder, plan, video, channel)


def verify_run(run):
    plan = load_plan(run)
    rows = []
    for index, video in enumerate(plan["videos"]):
        folder = video_folder(run, video)
        bad = [t for t in video["frames"] if not verify_frame(frame_folder(folder, t), plan["plan_id"], video, t)]
        rows.append({"index": index, "video_id": video["video_id"], "complete": not bad,
                     "expected_frames": len(video["frames"]), "missing_or_invalid_frames": bad})
    return rows


def verify_tasks(run):
    plan = load_plan(run)
    if plan["config"].get("task_unit", "video") == "video":
        return verify_run(run)
    rows = []
    for spec in task_specs(plan):
        video = plan["videos"][spec["video_index"]]
        folder = video_folder(run, video)
        task = task_folder(folder, spec["channel"])
        try:
            environment_id = digest(read_json(folder / "environment.json"))
            preprocessing_id = digest(read_json(folder / "preprocessing.json"))
        except (OSError, ValueError):
            environment_id = preprocessing_id = None
        bad = [t for t in video["frames"] if environment_id is None or preprocessing_id is None
               or not verify_frame(frame_folder(task, t), plan["plan_id"], video, t, environment_id, spec["channel"], preprocessing_id)]
        # The final channel also owns recovery of an interrupted assembly, without re-inference.
        assembly = []
        if spec["channel"] == 2:
            assembly = [t for t in video["frames"] if not verify_frame(frame_folder(folder, t), plan["plan_id"], video, t)
                        and environment_id is not None and preprocessing_id is not None
                        and all(verify_frame(frame_folder(task_folder(folder, c), t), plan["plan_id"], video, t, environment_id, c, preprocessing_id) for c in range(3))]
        rows.append({**spec, "complete": not bad and not assembly, "expected_frames": len(video["frames"]),
                     "missing_or_invalid_frames": bad, "assembly_pending_frames": assembly})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    p = subs.add_parser("plan")
    p.add_argument("--config", type=Path, default=ROOT / "configs/segmentation.json")
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--videos", nargs="+")
    p.add_argument("--frames", help="Optional comma-separated zero-based frame indices; default all")
    p = subs.add_parser("worker")
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--index", type=int, required=True)
    p.add_argument("--channel", type=int, choices=range(3), help="0=NK, 1=tumour, 2=death_reporter; required by channel plans")
    p.add_argument("--limit-frames", type=int)
    p.add_argument("--repair", action="store_true")
    p = subs.add_parser("verify")
    p.add_argument("--run", type=Path, required=True)
    p = subs.add_parser("qc")
    p.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "plan":
        frames = [int(t) for t in args.frames.split(",")] if args.frames is not None else None
        create_plan(args.config, args.run, args.videos, frames)
    elif args.command == "worker":
        if args.limit_frames is not None and args.limit_frames < 1:
            parser.error("--limit-frames must be positive")
        worker(args.run, args.index, args.limit_frames, args.repair, args.channel)
    elif args.command == "qc":
        report = quality_report(args.run)
        print(f"Flagged channel frames: {report['flagged_channel_frames']}; see {args.run / 'quality_control.json'}")
    else:
        rows = verify_run(args.run)
        print(json.dumps(rows, indent=2))
        sys.exit(0 if all(row["complete"] for row in rows) else 1)


if __name__ == "__main__":
    main()
