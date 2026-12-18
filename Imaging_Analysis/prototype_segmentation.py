"""Small, JSON-controlled ND2 segmentation comparison; no tracking or HPC jobs."""

import argparse
import csv
import hashlib
import html
import json
import os
import platform
import re
import time
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache" / "matplotlib"))
os.environ.setdefault("NUMBA_CACHE_DIR", str(ROOT / ".cache" / "numba"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tifffile
from skimage.measure import regionprops
from skimage.segmentation import find_boundaries

from inspect_dataset import DATA, inspect_video


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def write_csv(path, rows, fields=None):
    fields = fields or list(rows[0])
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_config(path):
    config = json.loads(path.read_text())
    if not re.fullmatch(r"[A-Za-z0-9_-]+", config["run_name"]):
        raise ValueError("run_name must be a simple directory name")
    matrix = np.asarray(config["mixing_matrix"], dtype=float)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all() or np.linalg.matrix_rank(matrix) != 3:
        raise ValueError("mixing_matrix must be a finite, full-rank 3 x 3 matrix")
    for key in ("input_channel_names", "output_channel_labels"):
        if len(config[key]) != 3 or len(set(config[key])) != 3:
            raise ValueError(f"{key} must contain three unique names")
    low = np.asarray(config["normalization"]["low_percentiles"])
    high = np.asarray(config["normalization"]["high_percentiles"])
    if low.shape != (3,) or high.shape != (3,) or not np.all((0 <= low) & (low < high) & (high <= 100)):
        raise ValueError("Require 0 <= low percentile < high percentile <= 100 for each channel")
    if config["normalization"].get("scope", "video") not in ("video", "frame"):
        raise ValueError("normalization.scope must be video or frame")
    if not config["samples"] or len(set(config["samples"])) != len(config["samples"]):
        raise ValueError("Select at least one video, without duplicates")
    for source in config["samples"]:
        path = (DATA / source).resolve()
        if not path.is_relative_to(DATA.resolve()) or not path.is_file() or path.suffix != ".nd2":
            raise ValueError(f"Source must be an existing ND2 within the dataset: {source}")
    fractions = np.asarray(config["frame_fractions"], dtype=float)
    if fractions.ndim != 1 or not fractions.size or not np.all((fractions >= 0) & (fractions <= 1)):
        raise ValueError("frame_fractions must be a nonempty list in [0, 1]")
    names = [p["name"] for p in config["preprocessing"]]
    if not names or len(set(names)) != len(names) or any(not re.fullmatch(r"[A-Za-z0-9_-]+", n) for n in names):
        raise ValueError("Preprocessing names must be unique simple names")
    for prep in config["preprocessing"]:
        p = prep["background_percentile"]
        if p is not None and not 0 <= p < 100:
            raise ValueError("Invalid background percentile")
    cp = config["cellpose"]
    if cp["normalize"] is not False:
        raise ValueError("Cellpose normalize must be false: preprocessing already normalizes the input")
    thresholds = cp["cellprob_thresholds"]
    if not thresholds or len(set(thresholds)) != len(thresholds) or not np.isfinite(thresholds).all():
        raise ValueError("Cell probability thresholds must be nonempty, unique, and finite")
    if cp["segment_channels"] != [0, 1, 2]:
        raise ValueError("Segment the three fluorescence channels [0, 1, 2]; brightfield is excluded")
    if cp["device"] not in ("cpu", "mps", "cuda"):
        raise ValueError("device must be cpu, mps, or cuda")
    for key in ("cpu_threads", "batch_size", "min_size"):
        if not isinstance(cp[key], int) or cp[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if not np.isfinite(cp["flow_threshold"]) or cp["flow_threshold"] <= 0:
        raise ValueError("Invalid Cellpose thresholds")
    return config


def normalize_video(stack, lows, highs, scope="video"):
    if scope not in ("video", "frame"):
        raise ValueError("normalization scope must be video or frame")
    if scope == "frame":
        normalized = np.empty(stack.shape, dtype=np.float32)
        bounds = []
        for t in range(len(stack)):
            normalized[t:t+1], limits = normalize_video(stack[t:t+1], lows, highs)
            bounds.append(limits)
        return normalized, bounds
    normalized = np.empty(stack.shape, dtype=np.float32)
    bounds = []
    for c in range(stack.shape[-1]):
        low, high = np.percentile(stack[..., c], [lows[c], highs[c]])
        bounds.append([float(low), float(high)])
        if high <= low:
            normalized[..., c] = 0
        else:
            normalized[..., c] = np.clip((stack[..., c].astype(np.float32) - low) / (high - low), 0, 1)
    return normalized, bounds


def unmix_video(raw, matrix, background_percentile=None):
    inverse = np.linalg.pinv(np.asarray(matrix, dtype=float))
    offsets = np.zeros(3)
    if background_percentile is not None:
        offsets = np.array([np.percentile(raw[..., c], background_percentile) for c in range(3)])
    unmixed = np.empty(raw.shape, dtype=np.float32)
    negative_counts = np.zeros(3, dtype=np.int64)
    for t, frame in enumerate(raw):
        # Subtract offsets before mixing; clipping each detector first would bias the inverse.
        values = (frame.astype(float) - offsets) @ inverse.T
        negative_counts += (values < 0).sum(axis=(0, 1))
        unmixed[t] = np.maximum(values, 0)
    return unmixed, offsets.tolist(), (negative_counts / np.prod(raw.shape[:-1])).tolist()


def overlay(image, masks):
    rgb = np.repeat(np.clip(image, 0, 1)[..., None], 3, axis=-1)
    rgb[find_boundaries(masks, mode="inner")] = [1, 0.35, 0]
    return rgb


def prepare(config, run):
    import nd2
    run.mkdir(parents=True, exist_ok=False)
    write_json(run / "config.json", config)
    write_json(run / "preparation_environment.json", {
        "python": platform.python_version(),
        "packages": {p: version(p) for p in ("numpy", "nd2", "scipy", "scikit-image", "matplotlib", "tifffile")},
        "script_sha256": sha256(Path(__file__)),
    })
    for source in config["samples"]:
        record = inspect_video(DATA / source)
        directory = run / record["video_id"]
        directory.mkdir(parents=True)
        with nd2.ND2File(DATA / source) as video:
            # Read physical stored frames: exported Donor_2 files retain an inconsistent P loop.
            raw = np.stack([video.read_frame(t) for t in range(record["stored_frame_count"])])
        indices = [record["channel_names"].index(name) for name in config["input_channel_names"]]
        canonical = np.moveaxis(raw[:, indices], 1, -1)
        frames = sorted(set(round(f * (len(raw) - 1)) for f in config["frame_fractions"]))
        raw_display, _ = normalize_video(canonical, config["normalization"]["low_percentiles"], config["normalization"]["high_percentiles"])
        display = {"raw": raw_display[frames].copy()}
        np.savez_compressed(directory / "raw_samples.npz", raw=raw[frames], frames=frames,
                            display=display["raw"])
        del raw_display, raw
        record["sample_frames"] = frames
        record["canonical_raw_indices"] = indices
        record["preprocessing"] = {}
        for prep in config["preprocessing"]:
            unmixed, offsets, negative = unmix_video(canonical, config["mixing_matrix"], prep["background_percentile"])
            scope = config["normalization"].get("scope", "video")
            normalized, bounds = normalize_video(unmixed, config["normalization"]["low_percentiles"], config["normalization"]["high_percentiles"], scope)
            display[prep["name"]] = normalized[frames].copy()
            np.savez_compressed(directory / f'{prep["name"]}.npz',
                                unmixed=unmixed[frames], normalized=normalized[frames], frames=frames)
            record["preprocessing"][prep["name"]] = {
                "background_offsets_detector_units": offsets,
                "fraction_negative_before_clip": negative,
                "normalization_scope": scope,
                "normalization_bounds": bounds,
                "constant_frame_channels": [[t, c] for t, limits in enumerate(bounds if scope == "frame" else [bounds] * len(canonical))
                                            for c, (a, b) in enumerate(limits) if b <= a],
            }
            if scope == "video":
                record["preprocessing"][prep["name"]]["normalization_bounds_full_video"] = bounds
            del unmixed, normalized
        del canonical
        write_json(directory / "metadata.json", record)
        for c, label in enumerate(config["output_channel_labels"]):
            fig, axes = plt.subplots(len(frames), len(display), figsize=(4 * len(display), 4 * len(frames)), squeeze=False)
            for i, t in enumerate(frames):
                for j, (name, stack) in enumerate(display.items()):
                    axes[i, j].imshow(stack[i, ..., c], cmap="gray", vmin=0, vmax=1)
                    axes[i, j].set_title(f'{name} | frame {t} | {record["elapsed_s"][t] / 60:.1f} min', fontsize=10)
                    axes[i, j].axis("off")
            fig.suptitle(f'{record["video_id"]} — {label} (provisional)', fontsize=13)
            fig.tight_layout()
            fig.savefig(directory / f"preprocessing_ch{c}.png", dpi=125)
            plt.close(fig)
        print("Prepared", record["video_id"], frames, flush=True)
    (run / "PREPARED").write_text(f"Normalization scope: {config['normalization'].get('scope', 'video')}; only selected frames retained.\n")


def method_name(threshold):
    return f"sam_prob{threshold:g}"


def segment(config, run, limit):
    if not (run / "PREPARED").exists() or json.loads((run / "config.json").read_text()) != config:
        raise ValueError("Prepare this exact configuration first; use a new run_name after changing it")
    cp = config["cellpose"]
    weight_path = Path(cp["weights"]).expanduser()
    if not weight_path.is_absolute():
        weight_path = ROOT / weight_path
    if not weight_path.is_file():
        raise FileNotFoundError(f"Provide existing model weights; no implicit download: {weight_path}")
    import torch
    from cellpose import models, dynamics
    if version("cellpose").split(".")[0] != "4":
        raise RuntimeError("Use Cellpose 4 for the requested SAM model")
    torch.set_num_threads(cp["cpu_threads"])
    device = torch.device(cp["device"])
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("Configured MPS device is unavailable")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Configured CUDA device is unavailable")
    provenance = {"python": platform.python_version(), "cellpose": version("cellpose"),
                  "torch": torch.__version__, "device": str(device),
                  "weights_sha256": sha256(weight_path), "script_sha256": sha256(Path(__file__))}
    environment_path = run / "segmentation_environment.json"
    if environment_path.exists() and json.loads(environment_path.read_text()) != provenance:
        raise ValueError("Segmentation environment or code changed; create a fresh run")
    write_json(environment_path, provenance)
    model = models.CellposeModel(pretrained_model=str(weight_path), device=device,
                                 gpu=device.type != "cpu", use_bfloat16=False)
    completed = 0
    for source in config["samples"]:
        directory = run / Path(source).with_suffix("")
        record = json.loads((directory / "metadata.json").read_text())
        stat = (DATA / source).stat()
        if (stat.st_size, stat.st_mtime_ns) != (record["size_bytes"], record["mtime_ns"]):
            raise ValueError(f"Source changed after preparation: {source}")
        for prep in config["preprocessing"]:
            with np.load(directory / f'{prep["name"]}.npz') as prepared:
                normalized = prepared["normalized"]
            for i, frame in enumerate(record["sample_frames"]):
                for channel in cp["segment_channels"]:
                    image = normalized[i, ..., channel]
                    flows = None
                    for threshold in cp["cellprob_thresholds"]:
                        name = method_name(threshold)
                        target = directory / prep["name"] / name
                        target.mkdir(parents=True, exist_ok=True)
                        mask_path = target / f"frame_{frame:04d}_ch{channel}.tif"
                        metadata_path = mask_path.with_suffix(".json")
                        if metadata_path.exists() and mask_path.exists():
                            continue
                        started = time.perf_counter()
                        network_seconds = 0.0
                        if flows is None:
                            # Separate cell populations; zero-pad the other SAM input channels.
                            sam_input = np.stack([image, np.zeros_like(image), np.zeros_like(image)], axis=-1)
                            _, flows, _ = model.eval(sam_input, channel_axis=-1,
                                normalize=False, diameter=None, batch_size=cp["batch_size"],
                                do_3D=False, augment=False, compute_masks=False)
                            network_seconds = time.perf_counter() - started
                        # Threshold sweeps reuse one neural-network evaluation at native resolution.
                        masks = dynamics.compute_masks(flows[1], flows[2], niter=200,
                            cellprob_threshold=threshold, flow_threshold=cp["flow_threshold"],
                            min_size=cp["min_size"], device=torch.device("cpu"))
                        masks = np.asarray(masks, dtype=np.uint32)
                        seconds = time.perf_counter() - started
                        if masks.shape != image.shape:
                            raise ValueError("Segmentation shape differs from source frame")
                        tifffile.imwrite(mask_path, masks, photometric="minisblack", metadata={"axes": "YX"})
                        write_json(metadata_path, {"video_id": record["video_id"], "preprocessing": prep["name"],
                            "method": name, "frame": frame, "channel": channel, "runtime_s": seconds,
                            "network_runtime_s": network_seconds,
                            "flow_reused": network_seconds == 0,
                            "objects": int(len(np.unique(masks)) - (0 in masks)),
                            "mask_sha256": sha256(mask_path)})
                        print(record["video_id"], prep["name"], name, frame, channel,
                              f"objects={int(masks.max())} time={seconds:.2f}s", flush=True)
                        completed += 1
                        if limit is not None and completed >= limit:
                            return


def report(config, run):
    summary, objects, review = [], [], []
    sections = ["<!doctype html><html lang='en'><meta charset='utf-8'><title>Local segmentation review</title>",
                "<style>body{font-family:system-ui;margin:32px;max-width:1500px}img{width:100%}table{border-collapse:collapse}td,th{padding:6px;border:1px solid #ddd}</style>",
                "<h1>Local segmentation comparison</h1><p>Cellpose-SAM v2 on NK, tumour, and TO-PRO-3 fluorescence only. The primary baseline is the user-supplied BigBull filter; background_p1 is an experimental comparison. Counts are diagnostics, not accuracy scores. Orange lines mark proposed boundaries. Frame labels are not track identities.</p>"]
    methods = [method_name(t) for t in config["cellpose"]["cellprob_thresholds"]]
    for source in config["samples"]:
        directory = run / Path(source).with_suffix("")
        record = json.loads((directory / "metadata.json").read_text())
        with np.load(directory / "raw_samples.npz") as data:
            raw, raw_display = data["raw"], data["display"]
        sections.append(f'<h2>{html.escape(record["video_id"])}</h2>')
        prepared = {}
        for prep in config["preprocessing"]:
            with np.load(directory / f'{prep["name"]}.npz') as data:
                prepared[prep["name"]] = {key: data[key] for key in ("unmixed", "normalized")}
        for channel in config["cellpose"]["segment_channels"]:
            label = config["output_channel_labels"][channel]
            sections.append(f'<h3>{html.escape(label)}</h3><details><summary>Unmixing / normalization comparison</summary><img src="{(directory / f"preprocessing_ch{channel}.png").relative_to(run).as_posix()}"></details>')
            for i, frame in enumerate(record["sample_frames"]):
                fig, axes = plt.subplots(len(prepared), len(methods) + 1,
                                         figsize=(4 * (len(methods) + 1), 4 * len(prepared)), squeeze=False)
                for row, (name, data) in enumerate(prepared.items()):
                    image = data["normalized"][i, ..., channel]
                    axes[row, 0].imshow(image, cmap="gray", vmin=0, vmax=1)
                    axes[row, 0].set_title(f"{name}\nmodel input", fontsize=10)
                    for col, method in enumerate(methods, 1):
                        mask_path = directory / name / method / f"frame_{frame:04d}_ch{channel}.tif"
                        if not mask_path.with_suffix(".json").exists():
                            axes[row, col].text(0.5, 0.5, "Not run", ha="center")
                            continue
                        masks = tifffile.imread(mask_path)
                        inference = json.loads(mask_path.with_suffix(".json").read_text())
                        if sha256(mask_path) != inference["mask_sha256"]:
                            raise ValueError(f"Mask changed after inference: {mask_path}")
                        regions = regionprops(masks)
                        # Use the same raw-channel display for every method so removed cells stay visible.
                        axes[row, col].imshow(overlay(raw_display[i, ..., channel], masks))
                        axes[row, col].set_title(f"{method}\n{len(regions)} objects | {inference['runtime_s']:.2f}s", fontsize=10)
                        common = {"video_id": record["video_id"], "group": record["group"], "donor": record["donor"],
                            "preprocessing": name, "method": method, "frame": frame,
                            "elapsed_s": record["elapsed_s"][frame], "acquisition_time_s": record["timestamps_s"][frame],
                            "channel": channel, "candidate_label": label}
                        summary.append({**common, "objects": len(regions), "foreground_fraction": float(np.mean(masks > 0)),
                            "median_area_px": float(np.median([r.area for r in regions])) if regions else 0,
                            "runtime_s": inference["runtime_s"], "network_runtime_s": inference["network_runtime_s"],
                            "flow_reused": inference["flow_reused"]})
                        review.append({**common, "reviewer": "", "missed_cells": "", "false_positives": "",
                                       "merged_cells": "", "split_cells": "", "decision": "", "notes": ""})
                        for region in regions:
                            y, x = region.coords.T
                            obj = {**common, "frame_label": region.label, "area_px": region.area,
                                "area_um2": region.area * record["pixel_size_um"]["x"] * record["pixel_size_um"]["y"],
                                "centroid_y_px": region.centroid[0], "centroid_x_px": region.centroid[1],
                                "eccentricity": region.eccentricity, "solidity": region.solidity,
                                "touches_border": bool((y == 0).any() or (x == 0).any() or (y == masks.shape[0]-1).any() or (x == masks.shape[1]-1).any())}
                            for c, detector in enumerate(record["canonical_raw_indices"]):
                                obj[f"raw_mean_canonical_ch{c}"] = float(raw[i, detector, y, x].mean())
                                obj[f"unmixed_mean_ch{c}"] = float(data["unmixed"][i, y, x, c].mean())
                                obj[f"normalized_mean_ch{c}"] = float(data["normalized"][i, y, x, c].mean())
                            objects.append(obj)
                for axis in axes.flat:
                    axis.axis("off")
                fig.suptitle(f'{record["video_id"]} | {label} | frame {frame} | {record["elapsed_s"][frame]/60:.1f} min', fontsize=14)
                fig.tight_layout()
                png = directory / f"comparison_frame_{frame:04d}_ch{channel}.png"
                fig.savefig(png, dpi=125)
                plt.close(fig)
                sections.append(f'<details><summary>Frame {frame} — {record["elapsed_s"][frame]/60:.1f} minutes</summary><a href="{png.relative_to(run).as_posix()}"><img src="{png.relative_to(run).as_posix()}" loading="lazy"></a></details>')
    if not summary:
        raise ValueError("No segmentation outputs found")
    write_csv(run / "summary.csv", summary)
    write_csv(run / "objects.csv", objects, fields=list(objects[0]) if objects else ["video_id", "frame", "channel", "frame_label"])
    # Preserve human entries if this report is regenerated after more inference.
    if not (run / "manual_review.csv").exists():
        write_csv(run / "manual_review.csv", review)
    expected = len(config["samples"]) * len(config["frame_fractions"]) * len(config["cellpose"]["segment_channels"]) * len(prepared) * len(methods)
    sections.insert(4, f"<p>Completed {len(summary)} / {expected} planned frame/channel/method comparisons.</p>")
    sections.append("</html>")
    (run / "review.html").write_text("\n".join(sections))
    print(f"Wrote {len(summary)} comparisons, {len(objects)} object measurements, and review.html", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "segment", "report"))
    parser.add_argument("--config", type=Path, default=ROOT / "configs/local_pilot.json")
    parser.add_argument("--limit", type=int, help="Maximum new frame/channel/method segmentations for a smoke run")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    config = load_config(args.config)
    run = ROOT / "results" / config["run_name"]
    if args.command == "prepare":
        prepare(config, run)
    elif args.command == "segment":
        segment(config, run, args.limit)
    else:
        if json.loads((run / "config.json").read_text()) != config:
            raise ValueError("Report configuration differs from the prepared run")
        report(config, run)


if __name__ == "__main__":
    main()
