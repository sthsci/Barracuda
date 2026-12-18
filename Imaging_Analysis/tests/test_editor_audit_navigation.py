"""Lossless navigation, source provenance and durable correction-log checks."""
import base64
import csv
import gzip
import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch
import urllib.error
import urllib.parse
import urllib.request
import uuid

import numpy as np
import tifffile
import pipeline as p
from mask_review import Dataset, ReviewStore, Conflict, encoded, make_server
from test_pipeline_review import fixture


class EditorAuditNavigationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.run = Path(self.temp.name) / "run"
        self.plan, self.video, self.masks = fixture(self.run)
        p.atomic_json(self.run / "remote_execution.json", {"plan_id": self.plan["plan_id"], "host": "ruben"})
        self.dataset = Dataset(self.run)
        self.store = ReviewStore(self.dataset, Path(self.temp.name) / "review")

    def tearDown(self):
        self.temp.cleanup()

    def body(self):
        channel = self.store.frame(self.video["video_id"], 0)["channels"][0]
        return {"video": self.video["video_id"], "frame": 0, "channel": 0, "request_id": str(uuid.uuid4()),
                "base_revision": channel["revision"], "original_hash": channel["original_hash"],
                "reviewer": "=test reviewer", "labels": channel["labels"], "status": "corrected", "objects": {},
                "notes": "@test note", "actions": []}

    def test_logs_measure_changes_against_cellpose_and_keep_undo_and_source(self):
        body = self.body()
        action_id = uuid.uuid4().hex
        body.update(labels=encoded(np.zeros((16, 18), np.uint32)), actions=[{
            "action": "delete_cell", "id": action_id, "timestamp_utc": p.now(), "changed_pixels": 20,
            "labels_before": [7], "labels_after": [], "bbox_yx": [2, 3, 6, 8], "description": "Delete cell 7"}])
        saved = self.store.save(body)
        self.assertEqual(self.store.save(body), saved)
        restored = self.body()
        restored.update(labels=encoded(self.masks[0]), actions=[{"action": "undo", "undo_of": action_id}])
        self.store.save(restored)
        log = p.read_json(self.store.output / "correction_log.json")
        first, second = log["actions"]
        self.assertEqual(len(log["actions"]), 2)
        self.assertEqual((first["changed_pixels_from_original"], second["changed_pixels_from_original"]), (20, 0))
        self.assertEqual(second["previous_mask_sha256"], first["saved_mask_sha256"])
        self.assertEqual(first["original_mask_sha256"], second["saved_mask_sha256"])
        self.assertEqual(second["undo_of"], action_id)
        self.assertEqual(first["prediction_origin"], "SSH lab")
        self.assertEqual(first["prediction_host"], "ruben")
        self.assertEqual(first["reviewer"], "=test reviewer")
        rows = list(csv.DictReader(io.StringIO((self.store.output / "correction_log.csv").read_text())))
        self.assertEqual(rows[0]["reviewer"], "'=test reviewer")
        self.assertEqual(rows[0]["notes"], "'@test note")
        np.testing.assert_array_equal(self.dataset.predictions(self.video["video_id"], 0), self.masks)
        exported = self.store.export(self.video["video_id"])
        folder = Path(exported["directory"])
        self.assertEqual(p.read_json(folder / "manifest.json")["prediction_source"]["kind"], "ssh_lab")
        self.assertEqual(p.read_json(folder / "correction_log.json")["actions"], log["actions"])
        (self.store.output / "correction_log.csv").unlink()
        ReviewStore(self.dataset, self.store.output)
        self.assertTrue((self.store.output / "correction_log.csv").is_file())

    def test_unknown_actions_are_rejected_before_saving(self):
        body = self.body()
        body["actions"] = [None]
        with self.assertRaisesRegex(ValueError, "journal"):
            self.store.save(body)
        self.assertEqual(self.store.audit()["saved_revisions"], 0)

    def test_source_uses_execution_receipts_not_the_folder_name(self):
        self.assertEqual(self.dataset.catalog()["prediction_source"]["kind"], "ssh_lab")
        (self.run / "remote_execution.json").unlink()
        self.assertEqual(Dataset(self.run).provenance["kind"], "unrecorded")
        p.atomic_json(self.run / "submissions/job/receipt.json", {"plan_id": self.plan["plan_id"], "job_id": "123[].pbs"})
        self.assertEqual(Dataset(self.run).provenance["kind"], "hpc")
        p.atomic_json(self.run / "remote_execution.json", {"plan_id": "wrong", "host": "ruben"})
        with self.assertRaises(Conflict):
            Dataset(self.run)

    def test_frame_versions_change_for_saved_edits_and_changed_prediction_files(self):
        original = self.store.frame_version(self.video["video_id"], 0)
        self.store.save(self.body())
        saved = self.store.frame_version(self.video["video_id"], 0)
        self.assertNotEqual(original, saved)
        folder = p.frame_folder(p.video_folder(self.run, self.video), 0)
        (folder / "objects.csv").write_text("corrupt")
        self.assertNotEqual(saved, self.store.frame_version(self.video["video_id"], 0))
        with self.assertRaises(Conflict):
            self.store.frame(self.video["video_id"], 0)

    def test_native_frames_keep_model_precision_and_compact_original_labels(self):
        data = self.store.frame(self.video["video_id"], 0, native=True)
        saved_input = tifffile.imread(p.frame_folder(p.video_folder(self.run, self.video), 0) / "normalized.tif")
        decoded = np.frombuffer(base64.b64decode(data["normalized"]), dtype="<f4").reshape(saved_input.shape)
        np.testing.assert_array_equal(decoded, saved_input)
        self.assertFalse(data["raw_available"])
        self.assertEqual(data["intensity_domain"]["raw"], [0, 1])
        for c, channel in enumerate(data["channels"]):
            self.assertIsNone(channel["labels"])
            np.testing.assert_array_equal(np.frombuffer(base64.b64decode(channel["original"]), dtype="<u4").reshape(16, 18), self.masks[c])
        self.assertNotEqual(self.store.frame_version(self.video["video_id"], 0), self.store.frame_version(self.video["video_id"], 0, native=True))
        body = self.body()
        body.update(labels=encoded(np.zeros((16, 18), np.uint32)), actions=[{"action": "delete_cell"}])
        self.store.save(body)
        edited = self.store.frame(self.video["video_id"], 0, native=True)
        self.assertEqual(np.frombuffer(base64.b64decode(edited["channels"][0]["labels"]), dtype="<u4").max(), 0)
        self.assertIsNone(edited["channels"][1]["labels"])
        np.testing.assert_array_equal(self.dataset.predictions(self.video["video_id"], 0), self.masks)

    def test_native_raw_detector_counts_and_display_metadata_are_lossless(self):
        raw = np.arange(3*16*18, dtype=np.uint16).reshape(3, 16, 18) * 70
        norm = raw.astype(np.float32) / 65535
        bounds = [[321, 22691], [550, 53204], [1600, 11067]]
        p.atomic_json(p.video_folder(self.run, self.video) / "preprocessing.json", {"raw_display_bounds": bounds})
        with patch.object(self.dataset, "images", return_value=(raw, norm, True)) as read:
            data = self.store.frame(self.video["video_id"], 0, native=True)
        read.assert_called_once_with(self.video["video_id"], 0, native=True)
        self.assertEqual(data["image_encoding"], {"raw": "u2", "normalized": "f4"})
        self.assertEqual(data["display_bounds"]["raw"], bounds)
        self.assertEqual(data["intensity_domain"]["raw"], [0, 65535])
        np.testing.assert_array_equal(np.frombuffer(base64.b64decode(data["raw"]), dtype="<u2").reshape(raw.shape), raw)
        np.testing.assert_array_equal(np.frombuffer(base64.b64decode(data["normalized"]), dtype="<f4").reshape(norm.shape), norm)

    def test_http_compression_is_lossless_and_conditional_frames_revalidate(self):
        server = make_server(self.store)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{server.server_port}"
        url = base + "/api/frame?" + urllib.parse.urlencode({"video": self.video["video_id"], "frame": 0})
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"Accept-Encoding": "gzip"})) as response:
                compressed = response.read()
                self.assertEqual(response.headers["Content-Encoding"], "gzip")
                etag = response.headers["ETag"]
            decoded = gzip.decompress(compressed)
            self.assertLess(len(compressed), len(decoded) / 2)
            data = json.loads(decoded)
            labels = np.frombuffer(base64.b64decode(data["channels"][1]["labels"]), dtype="<u4")
            self.assertEqual(int(labels.max()), 80000)
            with patch.object(self.store, "frame", side_effect=AssertionError("Cached pixels were read again")):
                with self.assertRaises(urllib.error.HTTPError) as caught:
                    urllib.request.urlopen(urllib.request.Request(url, headers={"If-None-Match": etag}))
                self.assertEqual(caught.exception.code, 304)
            with urllib.request.urlopen(urllib.request.Request(url + "&native=1", headers={"If-None-Match": etag})) as response:
                native = json.load(response)
                self.assertEqual(native["image_encoding"]["normalized"], "f4")
                self.assertIsNone(native["channels"][1]["labels"])
                native_etag = response.headers["ETag"]
                self.assertNotEqual(native_etag, etag)
            with self.assertRaises(urllib.error.HTTPError) as caught:
                urllib.request.urlopen(urllib.request.Request(url + "&native=1", headers={"If-None-Match": native_etag}))
            self.assertEqual(caught.exception.code, 304)
            self.store.save(self.body())
            with urllib.request.urlopen(urllib.request.Request(url, headers={"If-None-Match": etag})) as response:
                self.assertEqual(response.status, 200)
                self.assertNotEqual(response.headers["ETag"], etag)
            with urllib.request.urlopen(base + "/api/correction-log?format=csv") as response:
                self.assertIn("attachment", response.headers["Content-Disposition"])
                self.assertIn("SSH lab", response.read().decode())
        finally:
            server.shutdown()
            server.server_close()
            thread.join()
