"""Read ND2 metadata without modifying source videos."""

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "time-lapse-imaging_data"


def validate_layout(sizes, sequence_count):
    if set(sizes) - {"T", "P", "C", "Y", "X"} or not {"T", "C", "Y", "X"} <= set(sizes):
        raise ValueError(f"Unsupported axes: {sizes}")
    if sequence_count != sizes["T"]:
        raise ValueError("Expected one stored image per timepoint; genuine multi-position data needs explicit position selection")
    if sizes.get("P", 1) > 1:
        return "Stored frame count equals T; retained position-loop metadata is inconsistent. Read stored frames sequentially and validate timestamps."
    return None


def inspect_video(path, data_root=DATA):
    import nd2
    relative = path.relative_to(data_root)
    if len(relative.parts) != 3:
        raise ValueError(f"Expected group/donor/video.nd2: {relative}")
    group, donor, _ = relative.parts
    with nd2.ND2File(path) as video:
        layout_warning = validate_layout(video.sizes, video.attributes.sequenceCount)
        channels = [c.channel.name.strip() for c in video.metadata.channels]
        if len(set(channels)) != len(channels):
            raise ValueError(f"Duplicate channel names: {relative}")
        seconds = [video.frame_metadata(t).channels[0].time.relativeTimeMs / 1000
                   for t in range(video.sizes["T"])]
        if not np.isfinite(seconds).all() or np.any(np.diff(seconds) <= 0):
            raise ValueError(f"Missing or non-increasing timestamps: {relative}")
        voxel = video.voxel_size()
        first = video.read_frame(0)
        if first.shape != (video.sizes["C"], video.sizes["Y"], video.sizes["X"]):
            raise ValueError(f"Unexpected frame layout: {relative}")
        return {
            "video_id": relative.with_suffix("").as_posix(),
            "source": relative.as_posix(), "group": group, "donor": donor,
            "filename": path.name, "size_bytes": path.stat().st_size,
            "mtime_ns": path.stat().st_mtime_ns,
            "sizes": {k: video.sizes[k] for k in ("T", "C", "Y", "X")},
            "reported_sizes": dict(video.sizes), "layout_warning": layout_warning,
            "stored_frame_count": video.attributes.sequenceCount,
            "dtype": str(video.dtype),
            "channel_names": channels,
            "emission_nm": [c.channel.emissionLambdaNm for c in video.metadata.channels],
            "pixel_size_um": {"x": voxel.x, "y": voxel.y},
            "timestamps_s": seconds,
            "elapsed_s": [s - seconds[0] for s in seconds],
            "median_interval_s": float(np.median(np.diff(seconds))),
            "first_frame_sha256": hashlib.sha256(first.tobytes()).hexdigest(),
        }


def main():
    paths = sorted(DATA.glob("*/*/*.nd2"))
    if not paths:
        raise FileNotFoundError(f"No ND2 videos under {DATA}")
    videos = []
    for path in paths:
        record = inspect_video(path)
        videos.append(record)
        print(record["video_id"], record["sizes"], flush=True)
    out = ROOT / "reports"
    out.mkdir(exist_ok=True)
    (out / "inventory.json").write_text(json.dumps(videos, indent=2) + "\n")
    fields = ["video_id", "group", "donor", "filename", "size_bytes", "frames",
              "height", "width", "channel_names", "pixel_size_x_um",
              "pixel_size_y_um", "median_interval_s", "duration_s"]
    with (out / "inventory.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for v in videos:
            writer.writerow({**{k: v[k] for k in fields if k in v},
                             "frames": v["sizes"]["T"], "height": v["sizes"]["Y"],
                             "width": v["sizes"]["X"],
                             "channel_names": "; ".join(v["channel_names"]),
                             "pixel_size_x_um": v["pixel_size_um"]["x"],
                             "pixel_size_y_um": v["pixel_size_um"]["y"],
                             "duration_s": v["elapsed_s"][-1]})
    counts = Counter((v["group"], v["donor"]) for v in videos)
    duplicates = Counter(v["first_frame_sha256"] for v in videos)
    print("COUNTS:", dict(counts))
    print("Repeated first-frame fingerprints:", sum(n > 1 for n in duplicates.values()))
    print("Wrote reports/inventory.json and reports/inventory.csv")


if __name__ == "__main__":
    main()
