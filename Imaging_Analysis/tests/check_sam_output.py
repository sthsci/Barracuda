"""Integration check: saved masks versus Cellpose's public end-to-end API."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prototype_segmentation import ROOT, load_config, method_name, sha256, write_json
import numpy as np
import tifffile
import torch
from cellpose import models, dynamics


def main():
    config = load_config(ROOT / "configs/local_pilot.json")
    cp = config["cellpose"]
    run = ROOT / "results" / config["run_name"]
    checked = 0
    for source in config["samples"]:
        directory = run / Path(source).with_suffix("")
        record = json.loads((directory / "metadata.json").read_text())
        for prep in config["preprocessing"]:
            with np.load(directory / f'{prep["name"]}.npz') as data:
                assert np.isfinite(data["unmixed"]).all()
                assert np.isfinite(data["normalized"]).all()
                assert data["normalized"].min() >= 0 and data["normalized"].max() <= 1
                assert data["frames"].tolist() == record["sample_frames"]
            for threshold in cp["cellprob_thresholds"]:
                for frame in record["sample_frames"]:
                    for channel in cp["segment_channels"]:
                        path = directory / prep["name"] / method_name(threshold) / f"frame_{frame:04d}_ch{channel}.tif"
                        masks = tifffile.imread(path)
                        metadata = json.loads(path.with_suffix(".json").read_text())
                        assert masks.dtype == np.uint32
                        assert masks.shape == (record["sizes"]["Y"], record["sizes"]["X"])
                        assert metadata["frame"] == frame and metadata["channel"] == channel
                        assert metadata["mask_sha256"] == sha256(path)
                        assert metadata["objects"] == len(np.unique(masks)) - (0 in masks)
                        _, areas = np.unique(masks[masks > 0], return_counts=True)
                        assert np.all(areas >= cp["min_size"])
                        checked += 1

    directory = run / Path(config["samples"][0]).with_suffix("")
    prep = config["preprocessing"][0]["name"]
    with np.load(directory / f"{prep}.npz") as data:
        image = data["normalized"][0, ..., 1]
        frame = int(data["frames"][0])
    weights = Path(cp["weights"]).expanduser()
    if not weights.is_absolute():
        weights = ROOT / weights
    torch.set_num_threads(cp["cpu_threads"])
    model = models.CellposeModel(pretrained_model=str(weights), device=torch.device(cp["device"]),
                                 gpu=cp["device"] != "cpu", use_bfloat16=False)
    sam_input = np.stack([image, np.zeros_like(image), np.zeros_like(image)], axis=-1)
    matches, device_differences = {}, {}
    for threshold in cp["cellprob_thresholds"]:
        direct, flows, _ = model.eval(sam_input, channel_axis=-1, normalize=False, diameter=None,
            batch_size=cp["batch_size"], min_size=cp["min_size"], flow_threshold=cp["flow_threshold"],
            cellprob_threshold=threshold, niter=200, do_3D=False, augment=False)
        saved = tifffile.imread(directory / prep / method_name(threshold) / f"frame_{frame:04d}_ch1.tif")
        # The prototype uses CPU dynamics; compare with the standard wrapper on that same device.
        reference = dynamics.resize_and_compute_masks(flows[1], flows[2], niter=200,
            cellprob_threshold=threshold, flow_threshold=cp["flow_threshold"],
            min_size=cp["min_size"], device=torch.device("cpu"))
        equal = bool(np.array_equal(reference, saved))
        matches[str(threshold)] = equal
        assert equal, f"Cached-flow masks differ from standard CPU postprocessing at threshold {threshold}"
        device_differences[str(threshold)] = {
            "label_pixels_different": int(np.count_nonzero(direct != saved)),
            "foreground_pixels_different": int(np.count_nonzero((direct > 0) != (saved > 0))),
            "gpu_postprocessing_count": int(direct.max()),
            "cpu_postprocessing_count": int(saved.max()),
        }
    result = {"mask_files_checked": checked, "brightfield_segmented": False,
              "standard_cpu_postprocessing_matches_at_each_threshold": matches,
              "gpu_vs_cpu_postprocessing_differences": device_differences,
              "direct_api_test_image": str(directory.relative_to(run)), "frame": frame, "channel": 1}
    write_json(ROOT / "reports" / "verification.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
