"""Render saved fluorescence and masks in blue/green for visual confirmation."""

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache" / "matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
import numpy as np
import tifffile
from skimage.segmentation import find_boundaries

BLUE = np.array([0.12, 0.38, 1.0])
GREEN = np.array([0.04, 1.0, 0.12])
RUN = ROOT / "results" / "local_pilot_002"


def composite(nk, tumour):
    return np.clip(nk[..., None] * BLUE + tumour[..., None] * GREEN, 0, 1)


def outlines(image, nk, tumour):
    edges_nk = find_boundaries(nk, mode="inner")
    edges_tumour = find_boundaries(tumour, mode="inner")
    result = image * 0.4
    edges = edges_nk | edges_tumour
    result[edges] = composite(edges_nk, edges_tumour)[edges]
    return result


def render(source, frame=0):
    directory = RUN / source
    meta = json.loads((directory / "metadata.json").read_text())
    index = meta["sample_frames"].index(frame)
    assert [meta["channel_names"][c] for c in meta["canonical_raw_indices"]] == ["Camera Cy3", "Camera GFP", "Camera Cy5"]
    with np.load(directory / "raw_samples.npz") as arrays:
        display = arrays["display"][index]
    assert display.shape == (512, 512, 3) and np.isfinite(display).all()
    image = composite(display[..., 0], display[..., 1])
    masks = {}
    for method in ("notebook", "background_p1"):
        masks[method] = [tifffile.imread(directory / method / "sam_prob0" / f"frame_{frame:04d}_ch{c}.tif") for c in (0, 1)]
        assert all(m.shape == image.shape[:2] for m in masks[method])

    # Keep the first-frame NK close-up fixed when browsing subsequent timepoints.
    width = 192
    first_nk = tifffile.imread(directory / "background_p1" / "sam_prob0" / "frame_0000_ch0.tif")
    choices = [(np.count_nonzero(np.unique(first_nk[y:y+width, x:x+width])), y, x)
               for y in range(0, 512-width+1, 32) for x in range(0, 512-width+1, 32)]
    _, y, x = max(choices)
    bounds = (x, y, width, width)
    output = RUN / "colour_review"
    output.mkdir(exist_ok=True)
    stem = source.replace("/", "_")
    if frame != 0:
        stem += f"_frame{frame:04d}"
    titles = ["Fluorescence image", "Your unmixing filter\n+ segmentation outlines", "Background-corrected filter\n+ segmentation outlines"]
    panels = [image] + [outlines(image, *masks[name]) for name in ("notebook", "background_p1")]
    for view in ("full", "zoom", "masks"):
        selected = panels
        headings = titles
        if view == "masks":
            selected = [image] + [composite(masks[name][0] > 0, masks[name][1] > 0) for name in ("notebook", "background_p1")]
            headings = ["Fluorescence image", "Your filter: segments only", "Background correction: segments only"]
        fig, axes = plt.subplots(1, 3, figsize=(13.5, 5.0), facecolor="white")
        for ax, panel, title in zip(axes, selected, headings):
            shown = panel[y:y+width, x:x+width] if view == "zoom" else panel
            ax.imshow(shown, interpolation="nearest")
            ax.set_title(title, fontsize=13, pad=12)
            ax.axis("off")
            scale_um = 50 if view == "zoom" else 100
            bar = scale_um / meta["pixel_size_um"]["x"]
            h, w = shown.shape[:2]
            ax.plot([w-12-bar, w-12], [h-16, h-16], color="white", lw=3)
            ax.text(w-12-bar/2, h-20, f"{scale_um} µm", color="white", ha="center", va="bottom", fontsize=9)
        if view == "full":
            axes[0].add_patch(Rectangle((x, y), width, width, fill=False, edgecolor="white", linewidth=1.3, linestyle="--"))
        label = "Close-up" if view == "zoom" else "Full image"
        elapsed_min = meta["elapsed_s"][frame] / 60
        fig.suptitle(f'{source}  |  frame {frame} ({elapsed_min:.1f} min)  |  {label}', fontsize=14, y=0.99)
        fig.legend(handles=[Patch(color=BLUE, label="NK cells"), Patch(color=GREEN, label="Tumour cells")],
                   loc="lower center", ncol=2, frameon=False, fontsize=12, bbox_to_anchor=(0.5, 0.045))
        fig.text(0.5, 0.015, "Same fluorescence image in every comparison; outline panels are dimmed for visibility.",
                 ha="center", fontsize=9, color="#555555")
        fig.subplots_adjust(left=0.015, right=0.985, top=0.81, bottom=0.15, wspace=0.09)
        fig.savefig(output / f"{stem}_{view}.png", dpi=150)
        plt.close(fig)
    (output / f"{stem}.json").write_text(json.dumps({
        "source": source, "frame": frame, "zoom_xywh": bounds,
        "image": "Raw Cy3 and GFP detector channels, using saved whole-video display normalization",
        "nk_rgb": BLUE.tolist(), "tumour_rgb": GREEN.tolist(),
        "overlay_image_brightness": 0.4, "cellprob_threshold": 0,
        "masks_recomputed": False,
    }, indent=2) + "\n")
    print(source, "frame", frame, "->", output, flush=True)
    return {"source": source, "frame": frame, "elapsed_min": elapsed_min, "stem": stem}


def gallery(records):
    output = RUN / "colour_review"
    for record in records:
        for view in ("full", "zoom", "masks"):
            assert (output / f'{record["stem"]}_{view}.png').is_file()
    data = json.dumps(records).replace("<", "\\u003c")
    page = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Blue / green segmentation review</title>
<style>
body{font-family:system-ui,sans-serif;max-width:1800px;margin:24px auto;padding:0 20px;color:#17202a;background:#fafafa}
h1{font-size:25px;margin-bottom:8px}p{line-height:1.5}label{display:inline-flex;flex-direction:column;gap:6px;font-weight:600}
.controls{display:flex;flex-wrap:wrap;gap:20px;margin:24px 0 12px}select{font:inherit;padding:9px;border:1px solid #aaa;border-radius:5px;background:white}
img{display:block;width:100%;height:auto;background:white}.blue{color:#1f61ff}.green{color:#087b23}.note{color:#555;font-size:14px}
a{color:#164fb5}#caption{font-weight:600}
</style></head><body>
<h1>Browse the four pilot videos</h1>
<p><b class="blue">NK channel: blue</b> &nbsp; <b class="green">Tumour channel: green</b>.<br>
Left: fluorescence image. Middle: segments from your unmixing filter. Right: segments after background correction.</p>
<div class="controls">
<label>Video<select id="video"></select></label>
<label>Timepoint<select id="frame"></select></label>
<label>View<select id="view"><option value="full">Full image</option><option value="zoom">Close-up</option><option value="masks">Segments only</option></select></label>
</div><p id="caption"></p>
<a id="original" target="_blank" rel="noopener"><img id="comparison" alt="Fluorescence and segmentation comparison"></a>
<p><a id="download" download>Save the displayed image</a></p>
<p class="note">These are three sampled frames per video, approximately 0, 150 and 300 minutes; this is not continuous playback.
Four of the 35 source videos have pilot masks. Cellpose probability threshold 0 is shown. The same close-up location is used at each timepoint.
Outline panels are dimmed for visibility. No new segmentation was run to create these views.</p>
<script id="records" type="application/json">__RECORDS__</script>
<script>
const records=JSON.parse(document.getElementById('records').textContent);
const videos=document.getElementById('video'), frames=document.getElementById('frame'), views=document.getElementById('view');
const sources=[...new Set(records.map(r=>r.source))];
for(const source of sources) videos.add(new Option(source,source));
videos.value=sources.find(s=>s.startsWith('NT/'))||sources[0];
function updateImage(){
 const row=records.find(r=>r.source===videos.value&&r.frame===Number(frames.value));
 const path=row.stem+'_'+views.value+'.png';
 document.getElementById('comparison').src=path;
 document.getElementById('comparison').alt=row.source+', frame '+row.frame+': NK blue, tumour green';
 document.getElementById('original').href=path;
 document.getElementById('download').href=path;
 document.getElementById('caption').textContent=row.source+' · frame '+row.frame+' · '+row.elapsed_min.toFixed(1)+' minutes';
}
function updateVideo(){
 const previous=frames.value; frames.replaceChildren();
 for(const row of records.filter(r=>r.source===videos.value)) frames.add(new Option('Frame '+row.frame+' — '+row.elapsed_min.toFixed(1)+' min',String(row.frame)));
 if([...frames.options].some(o=>o.value===previous)) frames.value=previous;
 updateImage();
}
videos.addEventListener('change',updateVideo);frames.addEventListener('change',updateImage);views.addEventListener('change',updateImage);updateVideo();
</script></body></html>"""
    (output / "index.html").write_text(page.replace("__RECORDS__", data))
    print("Gallery:", output / "index.html", flush=True)


if __name__ == "__main__":
    np.testing.assert_allclose(composite(np.ones((1, 1)), np.zeros((1, 1)))[0, 0], BLUE)
    np.testing.assert_allclose(composite(np.zeros((1, 1)), np.ones((1, 1)))[0, 0], GREEN)
    records = []
    config = json.loads((RUN / "config.json").read_text())
    for source in config["samples"]:
        video = Path(source).with_suffix("").as_posix()
        metadata = json.loads((RUN / video / "metadata.json").read_text())
        records.extend(render(video, frame) for frame in metadata["sample_frames"])
    assert len({(r["source"], r["frame"]) for r in records}) == len(records)
    gallery(records)
