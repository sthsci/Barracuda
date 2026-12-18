"""Persistent display choices, real BF channel identity and batch isolation."""
import base64
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch
import urllib.error
import urllib.request

import numpy as np
import pipeline as p
from mask_review import Dataset, ReviewStore, ReviewRuns, Conflict, encoded, make_server
from test_pipeline_review import fixture


class ReviewLayersTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.plan, self.video, self.masks = fixture(self.root / "run")
        self.dataset = Dataset(self.root / "run")
        self.store = ReviewStore(self.dataset, self.root / "review")

    def tearDown(self):
        self.temp.cleanup()

    def preference(self, channel=0, source="raw"):
        return {"video": self.video["video_id"], "channel": channel, "source": source,
                "value": {"low": 0, "high": 758, "brightness": -.14, "contrast": .95}}

    def test_preferences_survive_reopen_without_changing_masks_or_journal(self):
        self.store.save_preference(self.preference())
        norm = self.preference(source="normalized")
        norm["value"].update(low=.1, high=.85)
        self.store.save_preference(norm)
        layer = self.preference()
        layer.update(source="layer", value={"mode": "masks", "style": "both", "color": "#ff33ee", "contourOpacity": .8, "fillOpacity": .4})
        self.store.save_preference(layer)
        other = self.preference(channel=1)
        other["value"]["high"] = 22000
        self.store.save_preference(other)
        reopened = ReviewStore(Dataset(self.dataset.run), self.store.output)
        profiles = reopened.preferences()["videos"][self.video["video_id"]]
        self.assertEqual(profiles["0"]["raw"], self.preference()["value"])
        self.assertEqual(profiles["0"]["normalized"], norm["value"])
        self.assertEqual(profiles["0"]["layer"], layer["value"])
        self.assertEqual(profiles["1"]["raw"]["high"], 22000)
        self.assertEqual(reopened.audit()["saved_revisions"], 0)
        np.testing.assert_array_equal(self.dataset.predictions(self.video["video_id"], 0), self.masks)

    def test_invalid_preferences_and_bf_mask_controls_are_rejected(self):
        invalid = [dict(channel=True), dict(channel=4), dict(video="../outside"), dict(source="unknown"),
                   dict(channel=3, source="layer", value={"mode": "masks", "imageOpacity": .5}),
                   dict(value={"low": 800, "high": 700, "brightness": 0, "contrast": 1}),
                   dict(value={"low": 0, "high": 758, "brightness": float("nan"), "contrast": 1}),
                   dict(value={"low": 0, "high": 758, "brightness": 0, "contrast": 9}),
                   dict(source="normalized")]
        for changes in invalid:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.store.save_preference({**self.preference(), **changes})
        self.assertFalse((self.store.output / "display_preferences.json").exists())
        p.atomic_json(self.store.output / "display_preferences.json", {"schema_version": 1, "dataset_id": "wrong", "videos": {}})
        with self.assertRaises(Conflict):
            self.store.preferences()

    def test_parallel_preference_writes_merge_channels_and_sources(self):
        bodies = []
        for c in range(3):
            for source in ("raw", "normalized"):
                body = self.preference(c, source)
                if source == "normalized":
                    body["value"]["high"] = 1
                bodies.append(body)
        bodies.append({**self.preference(3, "brightfield"), "value": {"low": 100, "high": 40000, "brightness": 0, "contrast": 1}})
        with ThreadPoolExecutor(max_workers=7) as pool:
            list(pool.map(self.store.save_preference, bodies))
        saved = self.store.preferences()["videos"][self.video["video_id"]]
        for body in bodies:
            self.assertEqual(saved[str(body["channel"])][body["source"]], body["value"])

    def test_brightfield_uses_named_channel_and_same_grid_without_becoming_a_mask(self):
        meta = self.dataset.by_id[self.video["video_id"]]
        meta["channel_names"] = ["Camera GFP", "Brightfield", "Camera Cy3", "Camera Cy5"]
        meta["canonical_raw_indices"] = [2, 0, 3]
        raw = np.arange(4*16*18, dtype=np.uint16).reshape(4, 16, 18) * 50
        p.atomic_json(p.video_folder(self.dataset.run, meta) / "preprocessing.json", {"raw_display_bounds": [[0, 65535]]*3})
        with patch.object(self.dataset, "source_frame", return_value=raw):
            data = self.store.frame(meta["video_id"], 0, native=True, brightfield=True)
        self.assertEqual(len(data["channels"]), 3)
        np.testing.assert_array_equal(np.frombuffer(base64.b64decode(data["brightfield"]), dtype="<u2").reshape(16, 18), raw[1])
        np.testing.assert_array_equal(np.frombuffer(base64.b64decode(data["raw"]), dtype="<u2").reshape(3, 16, 18), raw[[2, 0, 3]])
        self.assertEqual(data["intensity_domain"]["brightfield"], [0, 65535])
        self.assertNotEqual(self.store.frame_version(meta["video_id"], 0, native=True), self.store.frame_version(meta["video_id"], 0, native=True, brightfield=True))
        with self.assertRaises(ValueError):
            self.dataset.check(meta["video_id"], 0, 3)
        with patch.object(self.dataset, "brightfield", return_value=np.zeros((17, 18), np.uint16)):
            with self.assertRaisesRegex(ValueError, "grid"):
                self.store.frame(meta["video_id"], 0, native=True, brightfield=True)

    def test_missing_brightfield_is_explicit_and_legacy_frame_api_remains_usable(self):
        native = self.store.frame(self.video["video_id"], 0, native=True, brightfield=True)
        self.assertIsNone(native["brightfield"])
        legacy = self.store.frame(self.video["video_id"], 0)
        self.assertEqual(len(base64.b64decode(legacy["raw"])), 3*16*18)
        self.assertNotIn("brightfield", legacy)

    def test_cached_nd2_frame_owns_pixels_after_the_reader_closes(self):
        pixels = np.arange(4*16*18, dtype=np.uint16).reshape(4, 16, 18)
        expected = pixels.copy()
        class Reader:
            def __enter__(self): return self
            def read_frame(self, frame): return pixels
            def __exit__(self, *args): pixels.fill(0)
        with patch("nd2.ND2File", return_value=Reader()):
            cached = self.dataset.read_source(self.root / "memory_map.nd2", 0, (1, 2, 3))
        np.testing.assert_array_equal(cached, expected)
        self.assertFalse(np.shares_memory(cached, pixels))

    def test_http_batches_keep_preferences_masks_logs_and_exports_separate(self):
        fixture(self.root / "another_batch")  # Same plan and original labels, different execution batch.
        p.atomic_json(self.root / "another_batch/remote_execution.json", {"plan_id": self.plan["plan_id"], "host": "ruben"})
        registry = ReviewRuns(self.store, discover=True, output_root=self.root / "test_reviews")
        batches = registry.catalog()["runs"]
        other_id = next(b["id"] for b in batches if b["name"] == "another_batch")
        self.assertNotEqual(other_id, registry.default)
        server = make_server(self.store, runs=registry)
        thread = threading.Thread(target=server.serve_forever, daemon=True); thread.start()
        base = f"http://127.0.0.1:{server.server_port}"
        def get(path):
            with urllib.request.urlopen(base+path) as response:
                return json.load(response)
        def post(path, body):
            request = urllib.request.Request(base+path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json", "X-Review-Token": token})
            with urllib.request.urlopen(request) as response:
                return json.load(response)
        try:
            catalog = get("/api/catalog")
            token = catalog["token"]
            self.assertEqual(catalog["run_id"], registry.default)
            other_catalog = get("/api/catalog?run="+other_id)
            self.assertEqual(other_catalog["prediction_source"]["run"], "another_batch")
            self.assertEqual(other_catalog["prediction_source"]["host"], "ruben")
            post("/api/preferences", {**self.preference(), "run": other_id})
            self.assertEqual(get("/api/preferences")["videos"], {})
            self.assertIn(self.video["video_id"], get("/api/preferences?run="+other_id)["videos"])
            import uuid
            original = self.store.frame(self.video["video_id"], 0)["channels"][0]
            body = {"run": other_id, "video": self.video["video_id"], "frame": 0, "channel": 0, "request_id": str(uuid.uuid4()),
                    "base_revision": 0, "original_hash": original["original_hash"], "reviewer": "Batch isolation check", "labels": encoded(np.zeros((16, 18), np.uint32)),
                    "status": "corrected", "objects": {}, "notes": "", "actions": [{"action": "delete_cell"}]}
            post("/api/save", body)
            self.assertEqual(get("/api/correction-log")["saved_revisions"], 0)
            log = get("/api/correction-log?run="+other_id)
            self.assertEqual(log["saved_revisions"], 1)
            self.assertEqual(log["actions"][0]["prediction_run"], "another_batch")
            exported = post("/api/export", {"run": other_id, "video": self.video["video_id"]})
            export_id = Path(exported["directory"]).name
            manifest = get(f"/api/export-file?run={other_id}&id={export_id}&file=manifest.json")
            self.assertEqual(manifest["prediction_source"]["run"], "another_batch")
            with self.assertRaises(urllib.error.HTTPError):
                get(f"/api/export-file?id={export_id}&file=manifest.json")
            for path in ("/api/catalog?run=../outside", "/api/preferences?run=missing"):
                with self.assertRaises(urllib.error.HTTPError) as caught:
                    get(path)
                self.assertEqual(caught.exception.code, 400)
            np.testing.assert_array_equal(self.dataset.predictions(self.video["video_id"], 0), self.masks)
        finally:
            server.shutdown(); server.server_close(); thread.join()
