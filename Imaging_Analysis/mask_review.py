"""Local, three-channel mask review with immutable predictions and versioned edits."""
from __future__ import annotations

import argparse
import base64
import csv
from contextlib import contextmanager
from functools import lru_cache
import hashlib
import gzip
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from io import StringIO
from pathlib import Path
import secrets
import re
import sqlite3
import threading
from urllib.parse import parse_qs, urlsplit
import uuid
import webbrowser
import zlib

import numpy as np
import tifffile

from pipeline import (ROOT, CHANNELS, atomic_json, digest, frame_folder, load_plan, lock,
                      now, read_json, sha256, verify_frame, video_folder, within)


class Conflict(ValueError):
    pass


def encoded(array, dtype="<u4"):
    return base64.b64encode(np.asarray(array, dtype=dtype).tobytes()).decode("ascii")


def audit_csv(payload):
    fields = ["sequence", "revision", "video_id", "frame", "channel", "cell_type", "prediction_run", "prediction_origin",
              "prediction_host", "model", "plan_id", "original_mask_sha256", "saved_mask_sha256",
              "previous_mask_sha256", "reviewer", "timestamp_utc", "saved_at", "action", "description",
              "labels_before", "labels_after", "bbox_yx", "changed_pixels", "changed_pixels_since_previous_save",
              "changed_pixels_from_original", "undo_of", "redo_of", "status", "notes", "details", "objects"]
    output = StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=fields)
    writer.writeheader()
    for action in payload["actions"]:
        row = {}
        for key in fields:
            value = action.get(key, "")
            if isinstance(value, (list, dict)):
                value = json.dumps(value, ensure_ascii=False)
            if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
                value = "'" + value
            row[key] = value
        writer.writerow(row)
    return output.getvalue()


class Dataset:
    def __init__(self, run, require_frames=True):
        self.run = Path(run).resolve()
        self.production = (self.run / "plan.json").exists()
        self.checked_sources = {}
        if self.production:
            self.plan = load_plan(self.run)
            self.config = self.plan["config"]
            self.videos = self.plan["videos"]
            self.identity = self.plan["plan_id"]
        else:
            self.config = read_json(self.run / "config.json")
            if "background_p1" not in {p["name"] for p in self.config["preprocessing"]}:
                raise ValueError("Select the existing background_p1 pilot or a production run")
            self.videos = [read_json(within(self.run, str(Path(s).with_suffix(""))) / "metadata.json") for s in self.config["samples"]]
            self.identity = digest({"config": self.config, "videos": self.videos, "candidate": "background_p1/sam_prob0"})
        self.by_id = {v["video_id"]: v for v in self.videos}
        self.frames = {v["video_id"]: self.available(v) for v in self.videos}
        if require_frames and not any(self.frames.values()):
            raise ValueError("No completed segmentation frames are available yet")
        self.provenance = self.prediction_source()

    def prediction_source(self):
        model = self.config.get("cellpose", {})
        weights = Path(model.get("weights", "unknown")).name
        source = {"kind": "unrecorded", "label": "Origin not recorded", "host": None,
                  "run": self.run.name, "plan_id": self.identity,
                  "model": "Cellpose-SAM v2" if weights == "cpsam_v2" else weights,
                  "weights_sha256": model.get("weights_sha256"), "device": model.get("device"),
                  "baseline": "Original Cellpose predictions", "channels": CHANNELS}
        execution = self.run / "remote_execution.json"
        if self.production and execution.exists():
            record = read_json(execution)
            if record.get("plan_id") != self.identity:
                raise Conflict("Execution provenance belongs to another segmentation plan")
            host = record.get("host")
            source.update(kind="ssh_lab" if host == "ruben" else "workstation", host=host,
                          label="SSH lab" if host == "ruben" else "Remote workstation",
                          execution_sha256=sha256(execution))
        elif self.production:
            receipts = [read_json(path) for path in sorted((self.run / "submissions").rglob("*.json"))]
            receipts = [r for r in receipts if r.get("plan_id") == self.identity and r.get("job_id")]
            if receipts:
                source.update(kind="hpc", label="HPC", job_ids=sorted({r["job_id"] for r in receipts}))
        else:
            source.update(kind="local_pilot", label="Local pilot")
        return source

    def frame_signature(self, video_id, frame):
        video = self.check(video_id, frame)
        if self.production:
            folder = frame_folder(video_folder(self.run, video), frame)
            paths = [folder / name for name in ("complete.json", "masks.tif", "normalized.tif", "objects.csv")]
            paths += [video_folder(self.run, video) / "preprocessing.json",
                      within(within(ROOT, self.config["data_root"]), video["source"])]
        else:
            folder = within(self.run, video_id)
            paths = [folder / "raw_samples.npz", folder / "background_p1.npz"]
            paths += [folder / "background_p1/sam_prob0" / f"frame_{frame:04d}_ch{c}{suffix}"
                      for c in range(3) for suffix in (".tif", ".json")]
        signature = []
        for path in paths:
            if path.exists():
                stat = path.stat()
                signature.append((str(path), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))
            else:
                signature.append((str(path), None))
        return signature

    def available(self, video):
        if self.production:
            folder = video_folder(self.run, video)
            return [t for t in video["frames"] if (frame_folder(folder, t) / "complete.json").is_file()]
        folder = within(self.run, video["video_id"]) / "background_p1/sam_prob0"
        return [t for t in video["sample_frames"] if all((folder / f"frame_{t:04d}_ch{c}.tif").is_file() for c in range(3))]

    def check(self, video_id, frame, channel=None):
        if video_id not in self.by_id or type(frame) is not int or frame not in self.frames[video_id]:
            raise ValueError("Unknown video or unavailable frame")
        if channel is not None and (type(channel) is not int or channel not in (0, 1, 2)):
            raise ValueError("Select NK, tumour or death reporter")
        return self.by_id[video_id]

    def catalog(self):
        return {"channels": CHANNELS, "dataset_id": self.identity, "run_name": self.run.name,
                "prediction_source": self.provenance,
                "videos": [{"id": v["video_id"], "frames": self.frames[v["video_id"]],
                            "total_frames": v["stored_frame_count"], "elapsed_s": v["elapsed_s"],
                            "pixel_size_um": v["pixel_size_um"]} for v in self.videos if self.frames[v["video_id"]]],
                "sampled_pilot": not self.production}

    @lru_cache(maxsize=1)
    def pilot_images(self, video_id):
        folder = within(self.run, video_id)
        with np.load(folder / "raw_samples.npz") as raw, np.load(folder / "background_p1.npz") as norm:
            return raw["display"].copy(), norm["normalized"].copy()

    def predictions(self, video_id, frame):
        video = self.check(video_id, frame)
        if self.production:
            folder = frame_folder(video_folder(self.run, video), frame)
            if not verify_frame(folder, self.identity, video, frame):
                raise Conflict("Prediction files changed or are incomplete")
            return tifffile.imread(folder / "masks.tif")
        folder = within(self.run, video_id) / "background_p1/sam_prob0"
        masks = []
        for c in range(3):
            path = folder / f"frame_{frame:04d}_ch{c}.tif"
            if sha256(path) != read_json(path.with_suffix(".json"))["mask_sha256"]:
                raise Conflict("Pilot prediction changed after inference")
            masks.append(tifffile.imread(path).astype(np.uint32))
        return np.stack(masks)

    def source_frame(self, video_id, frame):
        video = self.check(video_id, frame)
        if not self.production:
            return None
        source = within(within(ROOT, self.config["data_root"]), video["source"])
        if not source.exists():
            return None
        stat = source.stat()
        stamp = (stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
        if self.checked_sources.get(video_id) != stamp:
            if sha256(source) != video["source_sha256"]:
                raise Conflict("Local ND2 differs from the source used for segmentation")
            self.checked_sources[video_id] = stamp
        return self.read_source(source, frame, stamp)

    @lru_cache(maxsize=2)
    def read_source(self, source, frame, stamp):
        import nd2
        with nd2.ND2File(source) as reader:
            # ND2 may return a view into its memory map, which is invalid after close.
            return reader.read_frame(frame).copy()

    def brightfield(self, video_id, frame):
        video = self.check(video_id, frame)
        names = video.get("channel_names", [])
        indices = [i for i, name in enumerate(names) if name.strip().lower() == "brightfield"]
        if len(indices) != 1 or not self.production:
            return None
        raw = self.source_frame(video_id, frame)
        return None if raw is None else raw[indices[0]]

    def images(self, video_id, frame, native=False):
        video = self.check(video_id, frame)
        if not self.production:
            raw, norm = self.pilot_images(video_id)
            i = video["sample_frames"].index(frame)
            return np.moveaxis(raw[i], -1, 0), np.moveaxis(norm[i], -1, 0), True
        folder = video_folder(self.run, video)
        norm = tifffile.imread(frame_folder(folder, frame) / "normalized.tif")
        raw = self.source_frame(video_id, frame)
        if raw is None:
            return norm, norm, False
        raw = raw[video["canonical_raw_indices"]]
        if native:
            return raw, norm, True
        raw = raw.astype(np.float32)
        bounds = read_json(folder / "preprocessing.json")["raw_display_bounds"]
        for c, (lo, hi) in enumerate(bounds):
            raw[c] = np.clip((raw[c] - lo) / (hi - lo), 0, 1) if hi > lo else 0
        return raw, norm, True


class ReviewStore:
    def __init__(self, dataset, output):
        self.dataset, self.output = dataset, Path(output).resolve()
        self.output.mkdir(parents=True, exist_ok=True)
        self.database = self.output / "corrections.sqlite3"
        self.export_lock = threading.Lock()
        self.audit_lock = threading.Lock()
        self.preference_lock = threading.Lock()
        with self.connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS revisions (
                    id INTEGER PRIMARY KEY, request_id TEXT UNIQUE NOT NULL, request_hash TEXT NOT NULL,
                    video TEXT NOT NULL, frame INTEGER NOT NULL, channel INTEGER NOT NULL,
                    original_hash TEXT NOT NULL, mask BLOB NOT NULL, details TEXT NOT NULL);
                CREATE INDEX IF NOT EXISTS frame_revisions ON revisions(video,frame,channel,id);
            """)
            previous = db.execute("SELECT value FROM metadata WHERE key='dataset'").fetchone()
            if previous and previous[0] != dataset.identity:
                raise Conflict("This corrections folder belongs to a different segmentation run")
            db.execute("INSERT OR IGNORE INTO metadata VALUES ('dataset', ?)", (dataset.identity,))
        self.write_audit()

    def frame_version(self, video, frame, native=False, brightfield=False):
        signature = self.dataset.frame_signature(video, frame)
        with self.connect() as db:
            revision = db.execute("SELECT MAX(id) FROM revisions WHERE video=? AND frame=?", (video, frame)).fetchone()[0]
        return '"' + digest((self.dataset.identity, signature, revision, "native-v1" if native else "display8", brightfield)) + '"'

    def preferences(self):
        path = self.output / "display_preferences.json"
        data = read_json(path) if path.exists() else {"schema_version": 1, "dataset_id": self.dataset.identity, "videos": {}}
        if data.get("schema_version") != 1 or data.get("dataset_id") != self.dataset.identity or not isinstance(data.get("videos"), dict):
            raise Conflict("Display preferences belong to another batch or an unsupported format")
        return data

    def save_preference(self, body):
        video, channel, source, value = body["video"], body["channel"], body["source"], body["value"]
        if video not in self.dataset.by_id or type(channel) is not int or channel not in range(4):
            raise ValueError("Unknown display channel or video")
        if not isinstance(value, dict):
            raise ValueError("Display settings must be an object")
        def number(key, low, high):
            n = value.get(key)
            if type(n) not in (int, float) or not math.isfinite(n) or not low <= n <= high:
                raise ValueError(f"Invalid display setting: {key}")
        if source == "layer":
            if channel == 3:
                if set(value) != {"mode", "imageOpacity"} or value["mode"] not in ("image", "hidden"):
                    raise ValueError("Brightfield is an image-only reference layer")
                number("imageOpacity", 0, 1)
            else:
                if set(value) != {"mode", "style", "color", "contourOpacity", "fillOpacity"}:
                    raise ValueError("Incomplete mask display settings")
                if value["mode"] not in ("both", "image", "masks", "hidden") or value["style"] not in ("contours", "filled", "both"):
                    raise ValueError("Unknown mask display mode")
                if not isinstance(value["color"], str) or not re.fullmatch(r"#[0-9a-fA-F]{6}", value["color"]):
                    raise ValueError("Invalid mask colour")
                number("contourOpacity", 0, 1)
                number("fillOpacity", 0, 1)
        else:
            if source not in (("brightfield",) if channel == 3 else ("raw", "normalized")):
                raise ValueError("Unknown image source for this display channel")
            if set(value) != {"low", "high", "brightness", "contrast"}:
                raise ValueError("Incomplete intensity settings")
            maximum = 65535 if source == "brightfield" or (source == "raw" and self.dataset.production) else 1
            number("low", 0, maximum); number("high", 0, maximum)
            number("brightness", -.5, .5); number("contrast", .1, 5)
            if value["high"] <= value["low"]:
                raise ValueError("Low intensity must be smaller than high intensity")
        with self.preference_lock, lock(self.output / ".display_preferences.lock", blocking=True):
            data = self.preferences()
            data["videos"].setdefault(video, {}).setdefault(str(channel), {})[source] = value
            data["updated_utc"] = now()
            atomic_json(self.output / "display_preferences.json", data)
        return {"saved": True}

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.database, timeout=15)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def latest(self, db, video, frame, channel):
        return db.execute("SELECT * FROM revisions WHERE video=? AND frame=? AND channel=? ORDER BY id DESC LIMIT 1",
                          (video, frame, channel)).fetchone()

    def plane(self, original, row):
        if row is None:
            return original.copy()
        if row["original_hash"] != hashlib.sha256(original.astype("<u4").tobytes()).hexdigest():
            raise Conflict("Starting masks changed since this correction was saved")
        return np.frombuffer(zlib.decompress(row["mask"]), dtype="<u4").reshape(original.shape).copy()

    def frame(self, video, frame, native=False, brightfield=False):
        original = self.dataset.predictions(video, frame)
        raw, normalized, has_raw = self.dataset.images(video, frame, native=native)
        channels = []
        with self.connect() as db:
            for c in range(3):
                row = self.latest(db, video, frame, c)
                plane = self.plane(original[c], row)
                review = json.loads(row["details"]) if row else {}
                channels.append({"labels": None if native and np.array_equal(plane, original[c]) else encoded(plane),
                                 "original": encoded(original[c]),
                                 "revision": row["id"] if row else 0,
                                 "original_hash": hashlib.sha256(original[c].astype("<u4").tobytes()).hexdigest(),
                                 "review": {"status": review.get("status", "unreviewed"), "objects": review.get("objects", {}),
                                            "notes": review.get("notes", "")}})
        if native:
            raw_integer = raw.dtype.kind == "u" and raw.dtype.itemsize <= 2
            raw_type = "u2" if raw_integer else "f4"
            raw_domain = [0, 65535] if raw_integer else [0, 1]
            bounds = [[0, 1]] * 3
            if self.dataset.production and has_raw:
                folder = video_folder(self.dataset.run, self.dataset.by_id[video])
                bounds = read_json(folder / "preprocessing.json")["raw_display_bounds"]
            result = {"video": video, "frame": frame, "height": original.shape[1], "width": original.shape[2],
                    "channels": channels, "raw": encoded(raw, "<" + raw_type), "normalized": encoded(normalized, "<f4"),
                    "raw_available": has_raw, "image_encoding": {"raw": raw_type, "normalized": "f4"},
                    "display_bounds": {"raw": bounds, "normalized": [[0, 1]] * 3},
                    "intensity_domain": {"raw": raw_domain, "normalized": [0, 1]},
                    "intensity_units": {"raw": "Detector intensity" if raw_integer else "Scaled fluorescence",
                                        "normalized": "Normalised intensity"}}
            if brightfield:
                bf = self.dataset.brightfield(video, frame)
                result["brightfield"] = None
                if bf is not None:
                    if bf.shape != original.shape[1:] or bf.dtype != np.uint16:
                        raise ValueError("Brightfield does not match the recorded uint16 image grid")
                    result["brightfield"] = encoded(bf, "<u2")
                    result["image_encoding"]["brightfield"] = "u2"
                    result["display_bounds"]["brightfield"] = np.percentile(bf, [1, 99.9]).tolist()
                    result["intensity_domain"]["brightfield"] = [0, 65535]
                    result["intensity_units"]["brightfield"] = "Brightfield detector intensity"
            return result
        return {"video": video, "frame": frame, "height": original.shape[1], "width": original.shape[2],
                "channels": channels, "raw": encoded(np.rint(np.clip(raw, 0, 1) * 255), "u1"),
                "normalized": encoded(np.rint(np.clip(normalized, 0, 1) * 255), "u1"), "raw_available": has_raw}

    def save(self, body):
        result = self._save(body)
        try:
            self.write_audit()
        except OSError as exc:
            result = {**result, "log_warning": f"The edit is saved in SQLite, but the CSV/JSON log needs refreshing: {exc}"}
        return result

    def _save(self, body):
        video, frame, channel = body["video"], body["frame"], body["channel"]
        self.dataset.check(video, frame, channel)
        if not isinstance(body.get("reviewer"), str) or not 1 <= len(body["reviewer"].strip()) <= 120:
            raise ValueError("Enter your name before saving")
        if body["status"] not in ("unreviewed", "correct", "needs_correction", "corrected"):
            raise ValueError("Invalid review status")
        if not isinstance(body.get("notes", ""), str) or len(body.get("notes", "")) > 10000:
            raise ValueError("Notes must be text (maximum 10,000 characters)")
        if type(body["base_revision"]) is not int or body["base_revision"] < 0:
            raise ValueError("Invalid base revision")
        request_id = str(uuid.UUID(body["request_id"]))
        if not isinstance(body.get("actions"), list) or len(body["actions"]) > 10000:
            raise ValueError("An action journal is required")
        allowed = {"paint", "brush", "erase", "draw_contour", "replace_contour", "split", "merge",
                   "delete_cell", "reset_frame", "undo", "redo", "restore_backup"}
        if any(not isinstance(a, dict) or a.get("action") not in allowed for a in body["actions"]):
            raise ValueError("Unknown editing action in the journal")
        json.dumps(body["actions"], allow_nan=False)
        original = self.dataset.predictions(video, frame)[channel]
        original_hash = hashlib.sha256(original.astype("<u4").tobytes()).hexdigest()
        if body["original_hash"] != original_hash:
            raise Conflict("The starting segmentation changed; reopen this frame")
        payload = base64.b64decode(body["labels"], validate=True)
        if len(payload) != original.size * 4:
            raise ValueError("Edited mask dimensions do not match the frame")
        labels = np.frombuffer(payload, dtype="<u4").reshape(original.shape)
        objects = body.get("objects", {})
        if not isinstance(objects, dict):
            raise ValueError("Invalid object reviews")
        existing = set(np.unique(labels).tolist()) - {0}
        if any(not k.isdecimal() or int(k) not in existing or v not in ("correct", "incorrect", "uncertain") for k, v in objects.items()):
            raise ValueError("Object reviews must refer to labels present in the saved mask")
        request_hash = digest(body)
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            prior = db.execute("SELECT id,request_hash FROM revisions WHERE request_id=?", (request_id,)).fetchone()
            if prior:
                if prior["request_hash"] != request_hash:
                    raise Conflict("A save identifier was reused for different changes")
                return {"revision": prior["id"], "saved": True}
            latest = self.latest(db, video, frame, channel)
            if body["base_revision"] != (latest["id"] if latest else 0):
                raise Conflict("This frame/channel was saved in another tab. Reload before editing further.")
            previous = self.plane(original, latest)
            changed = int(np.count_nonzero(previous != labels))
            if changed and not body["actions"]:
                raise ValueError("Mask changes require an editing action journal")
            details = {"reviewer": body["reviewer"].strip(), "timestamp_utc": now(), "status": body["status"],
                       "notes": body.get("notes", ""), "objects": objects, "actions": body["actions"],
                       "changed_pixels": changed, "previous_revision": body["base_revision"],
                       "changed_pixels_from_original": int(np.count_nonzero(original != labels)),
                       "saved_mask_sha256": hashlib.sha256(payload).hexdigest(),
                       "previous_mask_sha256": hashlib.sha256(previous.astype("<u4").tobytes()).hexdigest(),
                       "prediction_source": self.dataset.provenance}
            cursor = db.execute("INSERT INTO revisions(request_id,request_hash,video,frame,channel,original_hash,mask,details) VALUES (?,?,?,?,?,?,?,?)",
                (request_id, request_hash, video, frame, channel, original_hash, zlib.compress(payload, 3), json.dumps(details)))
            return {"revision": cursor.lastrowid, "saved": True}

    def history(self, video, frame, channel):
        self.dataset.check(video, frame, channel)
        with self.connect() as db:
            return [{"revision": row["id"], **json.loads(row["details"])} for row in db.execute(
                "SELECT id,details FROM revisions WHERE video=? AND frame=? AND channel=? ORDER BY id DESC", (video, frame, channel))]

    def audit_payload(self, rows):
        actions = []
        for row in rows:
            details = json.loads(row["details"])
            source = details.get("prediction_source", self.dataset.provenance)
            journal = details.get("actions") or [{"action": "review" if not details.get("changed_pixels") else "legacy_save",
                                                  "description": "Saved frame/channel review"}]
            for action in journal:
                actions.append({**action, "sequence": len(actions) + 1, "revision": row["id"],
                    "video_id": row["video"], "frame": row["frame"], "channel": row["channel"],
                    "cell_type": CHANNELS[row["channel"]], "prediction_origin": source["label"],
                    "prediction_host": source.get("host"), "prediction_run": source.get("run", self.dataset.run.name),
                    "model": source["model"], "plan_id": self.dataset.identity,
                    "original_mask_sha256": row["original_hash"], "saved_mask_sha256": details.get("saved_mask_sha256"),
                    "previous_mask_sha256": details.get("previous_mask_sha256"), "reviewer": details.get("reviewer"),
                    "saved_at": details.get("timestamp_utc"), "status": details.get("status"), "notes": details.get("notes", ""),
                    "objects": details.get("objects", {}), "changed_pixels_since_previous_save": details.get("changed_pixels"),
                    "changed_pixels_from_original": details.get("changed_pixels_from_original")})
        return {"prediction_source": self.dataset.provenance, "actions": actions, "saved_revisions": len(rows),
                "mask_hash_encoding": "SHA-256 of little-endian uint32 Y,X label pixels, not TIFF file bytes",
                "semantics": "Saved editing actions only. Pixel differences from original Cellpose are measured at each save; unsaved or discarded previews are excluded."}

    def audit(self, video=None):
        if video is not None and video not in self.dataset.by_id:
            raise ValueError("Unknown video")
        with self.connect() as db:
            query = "SELECT id,video,frame,channel,original_hash,details FROM revisions" + (" WHERE video=?" if video is not None else "") + " ORDER BY id"
            rows = list(db.execute(query, (video,) if video is not None else ()))
            return self.audit_payload(rows)

    def write_audit(self):
        # Logs are derived from the committed SQLite journal and recover on reopening.
        with self.audit_lock, lock(self.output / ".audit.lock", blocking=True):
            payload = self.audit()
            atomic_json(self.output / "correction_log.json", payload)
            temporary = self.output / "correction_log.csv.partial"
            temporary.write_text(audit_csv(payload))
            temporary.replace(self.output / "correction_log.csv")

    def export(self, video_id):
        if video_id not in self.dataset.by_id:
            raise ValueError("Unknown video")
        video = self.dataset.by_id[video_id]
        frames = self.dataset.frames[video_id]
        if not frames:
            raise ValueError("No frames to export")
        with self.export_lock, self.connect() as db:
            db.execute("BEGIN")
            rows = [dict(row) for row in db.execute("SELECT * FROM revisions WHERE video=? ORDER BY id", (video_id,))]
            latest = {(r["frame"], r["channel"]): r for r in rows}
            export_id = uuid.uuid4().hex[:12]
            stage = self.output / "exports" / (export_id + ".partial")
            final = self.output / "exports" / export_id
            stage.mkdir(parents=True)
            expected = []

            def planes():
                for t in frames:
                    masks = self.dataset.predictions(video_id, t)
                    for c in range(3):
                        plane = self.plane(masks[c], latest.get((t, c))).astype(np.uint32)
                        expected.append(hashlib.sha256(plane.astype("<u4").tobytes()).hexdigest())
                        yield plane

            shape = (len(frames), 3, video["sizes"]["Y"], video["sizes"]["X"])
            tifffile.imwrite(stage / "masks_corrected.tif", data=planes(), shape=shape, dtype=np.uint32,
                             photometric="minisblack", compression="zlib", bigtiff=True, metadata={"axes": "TCYX"})
            with tifffile.TiffFile(stage / "masks_corrected.tif") as saved:
                if len(saved.pages) != len(expected):
                    raise RuntimeError("Export has the wrong number of planes")
                for page, checksum in zip(saved.pages, expected):
                    if hashlib.sha256(page.asarray().astype("<u4").tobytes()).hexdigest() != checksum:
                        raise RuntimeError("Export pixel verification failed")
            manifest = {"dataset_id": self.dataset.identity, "video_id": video_id, "created_utc": now(),
                        "prediction_source": self.dataset.provenance,
                        "axes": "TCYX", "shape": list(shape), "dtype": "uint32", "channels": CHANNELS,
                        "source_frame_indices": frames, "elapsed_s": [video["elapsed_s"][t] for t in frames],
                        "pixel_size_um": video["pixel_size_um"], "all_source_frames": frames == list(range(video["stored_frame_count"])),
                        "mask_sha256": sha256(stage / "masks_corrected.tif"),
                        "semantics": "Full replacement masks, including intentional zero-valued deletions; labels are frame-local, not track IDs.",
                        "saved_revisions": [{"frame": t, "channel": c, "revision": row["id"], "original_hash": row["original_hash"]} for (t, c), row in latest.items()]}
            atomic_json(stage / "manifest.json", manifest)
            atomic_json(stage / "edit_history.json", [{k: v for k, v in row.items() if k not in ("mask", "request_hash")} for row in rows])
            audit = self.audit_payload(rows)
            atomic_json(stage / "correction_log.json", audit)
            (stage / "correction_log.csv").write_text(audit_csv(audit))
            stage.rename(final)
            return {"directory": str(final), "mask": str(final / "masks_corrected.tif"), "manifest": str(final / "manifest.json"),
                    "frames": len(frames), "all_source_frames": manifest["all_source_frames"]}


class ReviewRuns:
    """Resolve explicit batch IDs; never change a process-wide active batch."""
    def __init__(self, store, discover=False, output_root=None):
        self.default = digest([str(store.dataset.run), store.dataset.identity])[:20]
        self.datasets = {self.default: store.dataset}
        self.stores = {self.default: store}
        self.root = store.dataset.run.parent if discover else None
        self.output_root = Path(output_root) if output_root else None
        self.guard = threading.Lock()

    def catalog(self):
        errors = []
        with self.guard:
            if self.root:
                for path in sorted(self.root.iterdir()):
                    if path.is_symlink() or not path.is_dir() or not any((path / name).exists() for name in ("plan.json", "config.json")):
                        continue
                    try:
                        dataset = Dataset(path, require_frames=False)
                        key = digest([str(dataset.run), dataset.identity])[:20]
                        if key not in self.stores:
                            self.datasets[key] = dataset
                    except (ValueError, KeyError, OSError) as exc:
                        errors.append({"name": path.name, "reason": str(exc)})
            batches = []
            for key, dataset in self.datasets.items():
                frames = sum(len(t) for t in dataset.frames.values())
                batches.append({"id": key, "name": dataset.run.name, "prediction_source": dataset.provenance,
                                "available": bool(frames), "available_frames": frames,
                                "videos": sum(bool(t) for t in dataset.frames.values()),
                                "expected_frames": sum(len(v.get("frames", v.get("sample_frames", []))) for v in dataset.videos)})
            return {"default_run": self.default, "runs": sorted(batches, key=lambda b: (b["id"] != self.default, b["name"])), "unavailable": errors}

    def get(self, key=None):
        key = self.default if key is None else key
        with self.guard:
            if key not in self.datasets or not any(self.datasets[key].frames.values()):
                raise ValueError("Unknown batch or no local masks available for this batch")
            if key not in self.stores:
                dataset = self.datasets[key]
                output = self.output_root / key if self.output_root else dataset.run / "review"
                self.stores[key] = ReviewStore(dataset, output)
            return key, self.stores[key]


def make_server(store, port=0, runs=None):
    token = secrets.token_urlsafe(32)
    runs = runs or ReviewRuns(store)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            print(fmt % args, flush=True)

        def send(self, status, data, mime="application/json", etag=None, filename=None):
            body = json.dumps(data, allow_nan=False).encode() if mime == "application/json" else data
            compressed = len(body) > 1024 and "gzip" in self.headers.get("Accept-Encoding", "")
            if compressed:
                body = gzip.compress(body, compresslevel=1, mtime=0)
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Vary", "Accept-Encoding")
            if compressed:
                self.send_header("Content-Encoding", "gzip")
            if etag:
                self.send_header("ETag", etag)
            if filename:
                self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'")
            self.end_headers()
            self.wfile.write(body)

        def host_allowed(self):
            return self.headers.get("Host") in (f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}")

        def do_GET(self):
            if not self.host_allowed():
                return self.send(403, {"error": "Local access only"})
            parsed, query = urlsplit(self.path), parse_qs(urlsplit(self.path).query)
            try:
                if parsed.path == "/api/runs":
                    return self.send(200, runs.catalog())
                run_id, selected = runs.get(query.get("run", [None])[0])
                if parsed.path == "/api/catalog":
                    return self.send(200, {**selected.dataset.catalog(), "token": token, "run_id": run_id,
                                           "review_directory": str(selected.output)})
                if parsed.path == "/api/preferences":
                    return self.send(200, selected.preferences())
                if parsed.path == "/api/frame":
                    video, frame = query["video"][0], int(query["frame"][0])
                    native = query.get("native") == ["1"]
                    brightfield = query.get("bf") == ["1"]
                    etag = selected.frame_version(video, frame, native=native, brightfield=brightfield)
                    if self.headers.get("If-None-Match") == etag:
                        self.send_response(304)
                        self.send_header("ETag", etag)
                        self.send_header("Cache-Control", "no-store")
                        self.end_headers()
                        return
                    data = selected.frame(video, frame, native=native, brightfield=brightfield)
                    return self.send(200, data, etag=etag if etag == selected.frame_version(video, frame, native=native, brightfield=brightfield) else None)
                if parsed.path == "/api/correction-log":
                    payload = selected.audit(query.get("video", [None])[0])
                    if query.get("format") == ["csv"]:
                        return self.send(200, audit_csv(payload).encode(), "text/csv; charset=utf-8", filename="correction_log.csv")
                    return self.send(200, payload, filename="correction_log.json" if query.get("download") == ["1"] else None)
                if parsed.path == "/api/history":
                    return self.send(200, selected.history(query["video"][0], int(query["frame"][0]), int(query["channel"][0])))
                if parsed.path == "/api/export-file":
                    export_id, name = query["id"][0], query["file"][0]
                    if len(export_id) != 12 or any(c not in "0123456789abcdef" for c in export_id):
                        raise ValueError("Unknown export")
                    if name not in ("masks_corrected.tif", "manifest.json", "edit_history.json", "correction_log.json", "correction_log.csv"):
                        raise ValueError("Unknown export file")
                    path = selected.output / "exports" / export_id / name
                    with path.open("rb") as handle:
                        self.send_response(200)
                        self.send_header("Content-Type", "application/octet-stream")
                        self.send_header("Content-Length", str(path.stat().st_size))
                        self.send_header("Content-Disposition", f'attachment; filename="{name}"')
                        self.send_header("Cache-Control", "no-store")
                        self.send_header("X-Content-Type-Options", "nosniff")
                        self.end_headers()
                        for block in iter(lambda: handle.read(1024 * 1024), b""):
                            self.wfile.write(block)
                    return
                assets = {"/": ("index.html", "text/html; charset=utf-8"), "/app.js": ("app.js", "text/javascript"),
                          "/editor.js": ("editor.js", "text/javascript"), "/cache.js": ("cache.js", "text/javascript"),
                          "/display.js": ("display.js", "text/javascript"),
                          "/style.css": ("style.css", "text/css")}
                if parsed.path not in assets:
                    return self.send(404, {"error": "Not found"})
                name, mime = assets[parsed.path]
                self.send(200, (ROOT / "viewer" / name).read_bytes(), mime)
            except Conflict as exc:
                self.send(409, {"error": str(exc)})
            except (ValueError, KeyError, OSError) as exc:
                self.send(400, {"error": str(exc)})

        def do_POST(self):
            origin = self.headers.get("Origin")
            if (not self.host_allowed() or self.headers.get("X-Review-Token") != token
                    or origin not in (None, f"http://127.0.0.1:{self.server.server_port}", f"http://localhost:{self.server.server_port}")):
                return self.send(403, {"error": "Open the editor locally before saving"})
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 16 * 1024 * 1024 or not self.headers.get("Content-Type", "").startswith("application/json"):
                    raise ValueError("Expected a JSON request smaller than 16 MiB")
                body = json.loads(self.rfile.read(size))
                if not isinstance(body, dict):
                    raise ValueError("Expected a JSON object")
                _, selected = runs.get(body.get("run"))
                if self.path == "/api/preferences":
                    return self.send(200, selected.save_preference(body))
                if self.path == "/api/save":
                    return self.send(200, selected.save(body))
                if self.path == "/api/export":
                    return self.send(200, selected.export(body["video"]))
                self.send(404, {"error": "Not found"})
            except Conflict as exc:
                self.send(409, {"error": str(exc)})
            except (ValueError, KeyError, OSError, TypeError, sqlite3.Error) as exc:
                self.send(400, {"error": str(exc)})

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def default_run(results):
    candidates = sorted(Path(results).glob("segmentation_*"), key=lambda p: p.stat().st_mtime, reverse=True)
    return next((p for p in candidates if (p / "plan.json").is_file() and any(p.glob("videos/*/*/*/frames/*/complete.json"))), Path(results) / "local_pilot_002")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, help="Defaults to the newest downloaded segmentation_* run, or the local pilot")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--port", type=int, default=8776)
    parser.add_argument("--open", action="store_true")
    args = parser.parse_args()
    if args.run is None:
        args.run = default_run(ROOT / "results")
    dataset = Dataset(args.run)
    store = ReviewStore(dataset, args.output or args.run / "review")
    runs = ReviewRuns(store, discover=True, output_root=args.output / "batches" if args.output else None)
    runs.catalog()
    server = make_server(store, args.port, runs=runs)
    url = f"http://127.0.0.1:{server.server_port}"
    print(f"Mask editor: {url}\nCorrections: {store.database}", flush=True)
    if args.open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
