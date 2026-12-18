"""Integrity, submission, correction and export checks on small temporary images."""
import base64
import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import uuid

import numpy as np
import tifffile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import pipeline as p
from hpc import workflow as hpc
from mask_review import Conflict, Dataset, ReviewStore, default_run, encoded


def fixture(run):
    video = {"video_id": "CC/Donor_0/example", "source": "CC/Donor_0/example.nd2", "group": "CC", "donor": "Donor_0",
             "sizes": {"T": 2, "C": 4, "Y": 16, "X": 18}, "frames": [0, 1], "stored_frame_count": 2,
             "elapsed_s": [0, 180], "timestamps_s": [11, 191], "pixel_size_um": {"x": 1.5, "y": 1.5},
             "canonical_raw_indices": [1, 2, 0], "source_sha256": "0" * 64}
    config = p.read_json(ROOT / "configs/segmentation.json")
    config["task_unit"] = "video"
    config["cellpose"]["device"] = "cuda"
    config["data_root"] = "tests/absent_nd2_fixture"
    plan = {"schema_version": 1, "config": config, "videos": [video],
            "code_sha256": {name: p.sha256(ROOT / name) for name in p.CODE_FILES}}
    plan["plan_id"] = p.digest(plan)
    run.mkdir()
    p.atomic_json(run / "plan.json", plan)
    masks = np.zeros((3, 16, 18), np.uint32)
    masks[0, 2:6, 3:8] = 7
    masks[1, 8:13, 10:15] = 80000
    masks[2, 3:5, 12:14] = 2
    raw = np.arange(16*18*3, dtype=np.uint16).reshape(16, 18, 3)
    norm = raw.astype(np.float32) / raw.max()
    for t in (0, 1):
        p.save_frame(p.frame_folder(p.video_folder(run, video), t), plan, video, t, masks, raw, raw.astype(np.float32), norm, "test-env", .1)
    return plan, video, masks


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.run = Path(self.temp.name) / "run"
        self.plan, self.video, self.masks = fixture(self.run)

    def tearDown(self):
        self.temp.cleanup()

    def test_output_integrity_and_timestamps(self):
        self.assertTrue(p.verify_run(self.run)[0]["complete"])
        folder = p.frame_folder(p.video_folder(self.run, self.video), 1)
        import csv
        with (folder / "objects.csv").open() as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual({r["elapsed_s"] for r in rows}, {"180"})
        self.assertEqual(rows[0]["frame_label"], "7")
        self.assertEqual(float(rows[0]["area_um2"]), 45)
        (folder / "objects.csv").write_text("corrupt")
        self.assertEqual(p.verify_run(self.run)[0]["missing_or_invalid_frames"], [1])

    def test_changed_plan_and_paths_are_rejected(self):
        with self.assertRaises(ValueError): p.within(self.run, "../../escape")
        with self.assertRaises(ValueError): p.within(self.run, "/absolute")
        self.plan["config"]["background_percentile"] = 2
        p.atomic_json(self.run / "plan.json", self.plan)
        with self.assertRaisesRegex(ValueError, "Plan changed"): p.load_plan(self.run)

    def test_incompatible_frame_environment_is_not_resumed(self):
        folder = p.frame_folder(p.video_folder(self.run, self.video), 0)
        self.assertTrue(p.verify_frame(folder, self.plan["plan_id"], self.video, 0, "test-env"))
        self.assertFalse(p.verify_frame(folder, self.plan["plan_id"], self.video, 0, "different-env"))

    def test_resources_use_complete_gpu_videos_and_enforce_caps(self):
        r = hpc.resources(ROOT / "configs/hpc.json")
        path = p.video_folder(self.run, self.video) / "attempts/a.json"
        sample = {"plan_id": self.plan["plan_id"], "video_id": self.video["video_id"], "status": "complete",
                  "device": "mps", "new_frames": 2, "peak_rss_gb": 9, "elapsed_seconds": 1300}
        p.atomic_json(path, sample)
        self.assertEqual(hpc.recommend_resources(self.run, r)[0], r)
        sample["device"] = "cuda"
        p.atomic_json(path, sample)
        sized, _ = hpc.recommend_resources(self.run, r)
        self.assertEqual(sized["memory_gb"], 14)
        self.assertEqual(sized["walltime_minutes"], 35)
        sample["new_frames"] = 1
        p.atomic_json(path, sample)
        self.assertEqual(hpc.recommend_resources(self.run, r)[0], r)
        sample.update(new_frames=2, peak_rss_gb=100)
        p.atomic_json(path, sample)
        with self.assertRaisesRegex(ValueError, "caps"): hpc.recommend_resources(self.run, r)

    def test_submission_argv_and_job_ids(self):
        r = hpc.resources(ROOT / "configs/hpc.json")
        args = hpc.submission_argv(r, 35, Path("/a path/job.sh"), Path("/a path/logs"))
        self.assertIn("1-35%8", args)
        self.assertIn("select=1:ncpus=4:mem=16gb:ngpus=1", args)
        self.assertEqual(args[-1], "/a path/job.sh")
        self.assertEqual(hpc.parse_job_id("123[].pbs-7\n"), "123[].pbs-7")
        with self.assertRaises(ValueError): hpc.parse_job_id("submitted, maybe")
        with self.assertRaises(ValueError): hpc.parse_job_id("123.pbs\n124.pbs")

    def test_scheduler_uncertainty_blocks_duplicate_submissions(self):
        rows = [{"index": 0, "complete": False}, {"index": 1, "complete": True}, {"index": 2, "complete": False}]
        with self.assertRaises(RuntimeError): hpc.choose_indices(rows, [{"state": "unknown", "indices": [0]}], False, None, 3)
        records = [{"state": "terminal", "indices": [0]}]
        self.assertEqual(hpc.choose_indices(rows, records, False, None, 3), [2])
        self.assertEqual(hpc.choose_indices(rows, records, True, None, 3), [0])
        self.assertEqual(hpc.choose_indices(rows, records * 3, True, None, 3), [])

    def test_dry_run_never_contacts_scheduler(self):
        folder = p.frame_folder(p.video_folder(self.run, self.video), 1)
        (folder / "complete.json").unlink()
        with patch.object(hpc.subprocess, "run") as call:
            receipt = hpc.submit(self.run, ROOT / "configs/hpc.json", execute=False)
            call.assert_not_called()
        self.assertEqual(receipt["state"], "dry_run")
        self.assertEqual(receipt["indices"], [0])
        self.assertFalse((self.run / "submissions").exists())

    def test_cpu_submission_omits_gpu_and_rejects_incompatible_requests(self):
        self.plan["config"]["cellpose"]["device"] = "cpu"
        self.plan.pop("plan_id")
        self.plan["plan_id"] = p.digest(self.plan)
        p.atomic_json(self.run / "plan.json", self.plan)
        with patch.object(hpc.subprocess, "run") as call:
            receipt = hpc.submit(self.run, ROOT / "configs/hpc.json", execute=False)
            call.assert_not_called()
        self.assertIn("select=1:ncpus=4:mem=16gb", receipt["argv"])
        self.assertFalse(any("ngpus" in arg or "gpu_type" in arg for arg in receipt["argv"]))
        settings = hpc.resources(ROOT / "configs/hpc.json")
        settings["gpu_type"] = "A100"
        with self.assertRaisesRegex(ValueError, "gpu_type"):
            hpc.submission_argv(settings, 1, Path("job.sh"), Path("logs"), device="cpu")
        with self.assertRaisesRegex(ValueError, "cuda or cpu"):
            hpc.submission_argv(settings, 1, Path("job.sh"), Path("logs"), device="mps")

    def test_cpu_resource_sizing_ignores_local_other_device_and_partial_runs(self):
        self.plan["config"]["cellpose"]["device"] = "cpu"
        self.plan.pop("plan_id")
        self.plan["plan_id"] = p.digest(self.plan)
        p.atomic_json(self.run / "plan.json", self.plan)
        r = hpc.resources(ROOT / "configs/hpc.json")
        path = p.video_folder(self.run, self.video) / "attempts/cpu.json"
        sample = {"plan_id": self.plan["plan_id"], "video_id": self.video["video_id"], "status": "complete",
                  "device": "cpu", "new_frames": 2, "peak_rss_gb": 9, "elapsed_seconds": 1300}
        p.atomic_json(path, sample)
        self.assertEqual(hpc.recommend_resources(self.run, r)[0], r)
        sample["job_id"] = "123[1].pbs"
        p.atomic_json(path, sample)
        sized, _ = hpc.recommend_resources(self.run, r)
        self.assertEqual(sized["memory_gb"], 14)
        self.assertEqual(sized["walltime_minutes"], 35)
        for overrides in ({"device": "cuda"}, {"device": "cpu", "new_frames": 1}):
            sample.update(overrides)
            p.atomic_json(path, sample)
            self.assertEqual(hpc.recommend_resources(self.run, r)[0], r)

    def test_cpu_profile_preserves_scientific_settings(self):
        gpu = p.load_config(ROOT / "configs/segmentation_gpu.json")
        cpu = p.load_config(ROOT / "configs/segmentation_cpu.json")
        self.assertEqual(cpu, p.load_config(ROOT / "configs/segmentation.json"))
        self.assertEqual(cpu["cellpose"]["device"], "cpu")
        cpu["cellpose"]["device"] = gpu["cellpose"]["device"]
        self.assertEqual(cpu, gpu)

    def test_query_distinguishes_active_terminal_and_missing(self):
        from types import SimpleNamespace
        for jobs, expected in (({"123[].pbs":{"job_state":"F"},"123[1].pbs":{"job_state":"Q"}},"active"),
                               ({"123[].pbs":{"job_state":"F"}},"terminal"), ({},"unknown")):
            with patch.object(hpc.subprocess, "run", return_value=SimpleNamespace(returncode=0,stdout=json.dumps({"Jobs":jobs}),stderr="")):
                self.assertEqual(hpc.query_job("123[].pbs")[0],expected)

    def test_uncertain_scheduler_reply_is_saved_and_blocks_a_second_request(self):
        import subprocess
        folder = p.frame_folder(p.video_folder(self.run, self.video), 1)
        (folder / "complete.json").unlink()
        settings = p.read_json(ROOT / "configs/hpc.json")
        settings["python"] = sys.executable
        config_path = Path(self.temp.name) / "resources.json"
        p.atomic_json(config_path, settings)
        with patch.object(hpc.shutil, "which", return_value="/bin/qsub"), patch.object(hpc.subprocess, "run", side_effect=subprocess.TimeoutExpired("qsub",120)) as call:
            with self.assertRaises(subprocess.TimeoutExpired): hpc.submit(self.run,config_path,execute=True)
            self.assertEqual(call.call_count,1)
            with self.assertRaises(RuntimeError): hpc.submit(self.run,config_path,execute=True)
            self.assertEqual(call.call_count,1)
        receipt = p.read_json(hpc.receipt_paths(self.run)[0])
        self.assertEqual(receipt["state"],"unknown")
        self.assertIsNone(receipt["job_id"])


class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.run = Path(self.temp.name) / "run"
        self.plan, self.video, self.masks = fixture(self.run)
        self.dataset = Dataset(self.run)
        self.store = ReviewStore(self.dataset, Path(self.temp.name) / "edits")

    def tearDown(self):
        self.temp.cleanup()

    def request(self, channel=0, frame=0):
        data = self.store.frame(self.video["video_id"], frame)["channels"][channel]
        return {"video": self.video["video_id"], "frame": frame, "channel": channel, "request_id": str(uuid.uuid4()),
                "base_revision": data["revision"], "original_hash": data["original_hash"], "reviewer": "Test reviewer",
                "labels": data["labels"], "status": "corrected", "objects": {}, "notes": "", "actions": []}

    def test_save_preserves_original_and_other_channels_and_frames(self):
        before = self.dataset.predictions(self.video["video_id"], 0).copy()
        body = self.request()
        body.update(labels=encoded(np.zeros((16,18),np.uint32)), actions=[{"action":"delete_cell"}])
        saved = self.store.save(body)
        self.assertTrue(saved["saved"])
        reloaded = self.store.frame(self.video["video_id"], 0)
        self.assertFalse(np.frombuffer(base64.b64decode(reloaded["channels"][0]["labels"]),dtype="<u4").any())
        self.assertEqual(reloaded["channels"][1]["revision"], 0)
        self.assertEqual(self.store.frame(self.video["video_id"],1)["channels"][0]["revision"],0)
        np.testing.assert_array_equal(self.dataset.predictions(self.video["video_id"],0),before)

    def test_stale_saves_conflict_and_network_retry_is_idempotent(self):
        body = self.request()
        first = self.store.save(body)
        self.assertEqual(self.store.save(body),first)
        stale = copy.deepcopy(body); stale["request_id"] = str(uuid.uuid4())
        with self.assertRaises(Conflict): self.store.save(stale)
        altered = copy.deepcopy(body); altered["notes"] = "Different payload"
        with self.assertRaises(Conflict): self.store.save(altered)
        self.assertEqual(len(self.store.history(self.video["video_id"],0,0)),1)

    def test_bad_masks_reviews_and_missing_journal_are_rejected(self):
        body = self.request()
        body["labels"] = encoded(np.zeros((2,2),np.uint32))
        with self.assertRaisesRegex(ValueError,"dimensions"): self.store.save(body)
        body = self.request(); body["objects"] = {"99":"correct"}
        with self.assertRaisesRegex(ValueError,"labels present"): self.store.save(body)
        body = self.request(); body["reviewer"] = " "
        with self.assertRaisesRegex(ValueError,"name"): self.store.save(body)
        body = self.request(); body["labels"] = encoded(np.zeros((16,18),np.uint32))
        with self.assertRaisesRegex(ValueError,"journal"): self.store.save(body)

    def test_export_preserves_deletions_uint32_ids_and_timing(self):
        body = self.request(); body.update(labels=encoded(np.zeros((16,18),np.uint32)),actions=[{"action":"delete_cell"}])
        self.store.save(body)
        review = self.request(channel=1); review.update(status="correct",objects={"80000":"correct"})
        self.store.save(review)
        exported = self.store.export(self.video["video_id"])
        masks = tifffile.imread(exported["mask"])
        self.assertEqual(masks.shape,(2,3,16,18))
        self.assertEqual(masks.dtype,np.uint32)
        self.assertFalse(masks[0,0].any())
        self.assertEqual(int(masks[0,1].max()),80000)
        np.testing.assert_array_equal(masks[1],self.masks)
        manifest = p.read_json(exported["manifest"])
        self.assertEqual(manifest["source_frame_indices"],[0,1])
        self.assertEqual(manifest["elapsed_s"],[0,180])
        self.assertTrue(manifest["all_source_frames"])
        self.assertEqual(len(manifest["saved_revisions"]),2)

    def test_changed_baseline_cannot_reuse_existing_corrections(self):
        self.store.save(self.request())
        row = None
        with self.store.connect() as db:
            row = self.store.latest(db,self.video["video_id"],0,0)
        altered = self.masks[0].copy(); altered[0,0] = 1
        with self.assertRaises(Conflict): self.store.plane(altered,row)
        self.dataset.identity = "different-run"
        with self.assertRaises(Conflict): ReviewStore(self.dataset,self.store.output)

    def test_launcher_selects_completed_production_results_and_skips_empty_plans(self):
        results = Path(self.temp.name) / "results"
        results.mkdir()
        self.assertEqual(default_run(results), results / "local_pilot_002")
        planned = results / "segmentation_001"
        planned.mkdir(); (planned / "plan.json").write_text("{}")
        self.assertEqual(default_run(results), results / "local_pilot_002")
        marker = planned / "videos/CC/Donor_0/example/frames/t00000/complete.json"
        marker.parent.mkdir(parents=True); marker.write_text("{}")
        self.assertEqual(default_run(results), planned)


if __name__ == "__main__":
    unittest.main()
