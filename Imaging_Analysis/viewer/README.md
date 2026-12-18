# Local mask editor

Double-click **Open Mask Editor.command** in `Imaging_Analysis`. Keep its Terminal
window open while editing. The app opens in your browser at `http://127.0.0.1:8776`.
It runs locally and does not upload images or corrections.

It opens the newest downloaded `results/segmentation_*` run containing masks.
The complete lab run is `results/segmentation_lab_001`: 35 videos with 101 frames
each. The header labels the original model, execution source and device, for
example **Original Cellpose-SAM v2 · SSH lab (ruben) · GPU**. This comes from the
run's execution record, not its folder name. HPC runs use matching submission
receipts; missing provenance is explicitly labelled **Origin not recorded**.
If no completed production run exists, the editor opens the sampled local pilot.

**Segmentation batch** lists the local batches with their recorded source machine.
Choose a batch before choosing the video. The header always names the selected
batch and original model/source. Batches without local masks are disabled;
**Refresh batches** finds newly downloaded results. The chooser does not connect
to the HPC or lab. Corrections, exports and preferences stay in each batch's own
`review/` directory, even when different tabs show different batches. Unsaved mask
edits and unfinished drawing block batch changes.

The timeline sits directly below the image. It accepts input while a frame loads and always displays the latest
requested position. Up to eight decoded frames (64 MiB of pixel buffers) are
cached, with one adjacent frame prefetched. Cached frames are revalidated against
the saved revision and source-file signatures, so another tab's saves or changed
original files do not silently leave stale masks on screen. Responses use lossless
compression. **Go to frame** also lets you enter a frame number directly.

1. Choose a batch, video and frame. Fluorescence is NK blue, tumour green and TO-PRO-3 red.
2. Choose the **Active editing channel** in the right tool panel. The banner above
   the image repeats this target. Choosing a display channel on the left does not
   change which masks you edit. Hidden or completely transparent masks cannot be edited.
3. Click a mask to select its cell. Mark it correct, incorrect or uncertain.
4. Use Paint/Erase, Draw new contour, Replace contour, Split, Merge or Delete.
   Paint creates a new mask when no cell is selected; otherwise it extends the
   selected mask. Use **New cell** for another cell, or Select then click empty
   background to deselect. Existing neighbouring masks are preserved.
   Contour previews use small points and a thin dashed line, with no interior
   fill. The points stay the same on-screen size while zooming.
   Contours finish with Enter or **Finish contour / merge**. Split requires a cut
   through the selected cell. Undo/Redo also work with Cmd/Ctrl+Z and Shift+Z.
   Editing a cell clears its earlier quality label; its previous review remains
   in the saved history, and you can reassess the changed mask.
5. Enter your name and click **Save changes**. This saves changed channels in the
   current frame. Cmd/Ctrl+S also saves. Navigation blocks until you save or use
   **Discard unsaved changes**; unfinished contours must be finished or cancelled.
6. Click **Export corrected masks** after saving. TIFF, timing/provenance and edit
   history are saved locally and offered as downloads.

Raw fluorescence and the actual segmentation input can be displayed separately.
Choose **NK**, **Tumour**, **Death** or **BF** in the left panel to adjust that channel's
**Low/High intensity**, **Brightness** and **Contrast**. Raw limits use the original
16-bit detector values (0–65535); segmentation input uses the saved float values
(0–1). No extra clipping or 8-bit conversion is applied before these controls.
**Auto limits** uses the current frame's first and 99.9th percentiles.
**Reset channel** restores its initial limits, brightness, contrast, visibility,
mask style and colour. Display changes save automatically to
`RUN/review/display_preferences.json`, independently of **Save changes**, which
saves mask corrections. Each batch/video/channel has its own preferences; raw and
normalised intensities are stored separately. They survive page reloads, closing
the browser and restarting the editor, including when using a different browser.
The status beneath the controls confirms saving; a failed save shows **Retry**.
The page warns before leaving if preferences or mask edits are still unsaved.

Each fluorescence row has **Image + masks**, **Image only**, **Masks only**, and
**Hidden**. Its mask style can be **Contours**, **Filled masks**, or **Contours + fill**.
Contour and fill opacity are independent; the unused slider is disabled for the
current style. These settings are independent for all three channels and are saved.

**Mask colour** offers presets and a custom colour picker, independently
for each channel. Fluorescence retains NK blue, tumour green and death reporter
red; selected masks appear white and edited-pixel highlighting remains yellow.
The side panels scroll independently, leaving the image and timeline in place.

**BF** loads the named Brightfield channel from the same production ND2 frame,
at the same pixel grid as the masks. It appears in grayscale behind fluorescence
and masks, with its own intensity limits, brightness, contrast and image opacity.
BF can be hidden; it is a viewing reference with no mask layer and is never
segmented or edited. The sampled local pilot did not save BF. Production runs
without their original ND2 show an explicit unavailable message.

Use **+ / −**, the percentage box, **100%**, or scroll/pinch over the image to zoom.
Zoom stays centred on the pointer when scrolling. **Move image** or **Space + drag**
pans the view; **Fit image** (keyboard **0**) brings the whole image back.
The separate **Mask tools** panel has icons, names, tooltips and instructions.
Outside input fields, **Left / Up** goes to the previous available frame and
**Right / Down** goes to the next available frame, one step per key press.
Navigation stays within the current video and stops at its first/last frame.
Unsaved masks, annotations, pending saves and unfinished drawings block frame
navigation until saved or explicitly discarded/cancelled. Arrow keys in fields
retain their normal cursor/number-control behaviour.
Number shortcuts follow the tool panel: **1 Select, 2 Move image, 3 Paint,
4 Erase, 5 Draw contour, 6 Replace contour, 7 Split, 8 Merge, 9 New cell**.
Letter alternatives remain available: V, H, B, E, P, R, X, M, and N respectively.
**Enter** finishes a contour/merge; **Escape** cancels an unfinished drawing.
**Delete** removes the selected cell (Fn+Backspace on Mac). **Cmd/Ctrl+Z** undoes,
**Cmd/Ctrl+Shift+Z** redoes, and **Cmd/Ctrl+S** saves.
Tool shortcuts do not run while typing in name, notes, numeric or other fields.
Finish or explicitly cancel a pending drawing before switching tools, creating
another cell, deleting, undoing, redoing or saving; it is never silently discarded
by a tool shortcut. The browser also warns before leaving an unfinished drawing.
Display settings and camera movement do not change masks, segmentation parameters
or the correction journal. Edits still use the original pixel grid at every zoom.
**Show original predictions** lets you
compare before/after; switch it off to edit. The built-in help explains each tool.
**Highlight edited pixels in yellow** shows differences in the selected channel
relative to the original Cellpose output. The pixel count includes saved and
currently unsaved corrections. The direct tool buttons expose contour, painting,
erasing, splitting and merging without opening the Tool menu.

## Files and preservation

- Original predicted masks are read-only to the editor.
- `RUN/review/display_preferences.json` stores view settings only, with the batch's
  plan identity. Back it up with the correction database. Display adjustments do
  not create mask-edit revisions or enter the correction logs.
- `RUN/review/corrections.sqlite3` stores full corrected planes, reviewer names,
  per-cell review labels, notes, action history and immutable save revisions.
- `RUN/review/exports/ID/` contains `masks_corrected.tif`, `manifest.json` and
  `edit_history.json`, plus `correction_log.csv` and `correction_log.json`.
  Each export gets a new directory and records the original prediction source.
- `RUN/review/correction_log.csv` and `.json` update after every save and recover
  from the SQLite journal when the editor reopens. **Show correction log** shows
  the latest 100 saved actions for the selected video; the CSV/JSON links download
  every saved action across the run. Exports include the selected video's log.
- Logs include video, frame, channel, reviewer, action and save timestamps, tool,
  cell labels, changed-pixel count, bounds, tool details, undo/redo references,
  notes, quality labels, source host/model/run and original/corrected mask hashes.
  The server measures the final difference from original Cellpose at each save;
  each action also retains its own changed-pixel count. Hashes describe
  little-endian uint32 label pixels, not TIFF container bytes. Discarded or
  unfinished previews are not saved actions. Earlier incomplete logs remain
  identifiable without inventing missing action metadata.
- TIFF axes are **T,C,Y,X**, with uint32 labels and channel order NK, tumour,
  death reporter. Each frame/channel uses its own label IDs; these are not tracks.
- The export is a **full replacement**: zeros include deliberate deletions. Never
  merge its nonzero pixels back into the original masks, which would undo erasure.
- Unsaved previews are not exported. Unedited planes retain original predictions.
- A pilot/partial export lists the actual source frame indices and sets
  `all_source_frames=false`. It must not be mistaken for a continuous movie.
- Saved edits use revision checks: a second browser tab cannot silently overwrite
  newer changes. A network retry reuses its save identifier without duplicating it.

Back up the `review` directory after stopping the editor. Corrected exports are
ready for subsequent tracking; existing prediction `objects.csv` files describe
the original masks, so measurements must be regenerated after corrections.

## Choose another run or port

From `Imaging_Analysis`:

```bash
.venv/bin/python mask_review.py --run results/segmentation_001 --port 8776 --open
```

Keep the original ND2 videos under `time-lapse-imaging_data` for raw-image review.
If they are unavailable, production results can still display the saved model
input; the app explicitly reports that raw fluorescence is unavailable.

The existing local `.venv` already contains the viewer's dependencies. On another
computer, create a Python 3.11 environment and install NumPy, SciPy, scikit-image,
matplotlib, tifffile and nd2. The viewer does not import Cellpose or require a GPU.
The Linux inference recipe pins the corresponding scientific packages in
`hpc/requirements.txt`; Cellpose and numba are not needed for viewing alone.

## Reference and checks

`editor.js` reuses the user's CBX1
`src/rerio/segmentation/viewer/editor.js`, with lossless 8-bit image decoding added.
Its editing checks were reused with the import path updated. The application is specific to these three
fluorescence channels. Revision checking, separate corrections and verified
exports follow CBX1; SQLite save transactions and frame-at-a-time reads follow
zebrafish. Source paths/checksums are in `reports/development_references.json`.
The December 18 update also references zebrafish's bounded cache, latest-request
navigation and durable audit files, and CBX1's action-log display and CSV export.
See `reports/editor_update_20261218.json` for references, measurements and checks.
The channel-control update reuses zebrafish's intensity-window calculation and
CBX1's pointer-anchored zoom. `reports/editor_display_20261218.json` records native
image checks, timings and a zoomed/panned drawing verified against exact mask pixels.
`reports/editor_layers_20261218.json` covers persistent settings, BF alignment,
per-channel layer rendering, named batch selection and correction isolation.

The browser check must use a separate `--output` directory. It intentionally
draws and deletes test objects; never run it against a person's review database.
