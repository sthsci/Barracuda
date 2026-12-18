"""Channel isolation, concurrent commits, recovery, task dispatch and editor compatibility."""
import copy
import csv
import multiprocessing
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pipeline as p
from hpc import workflow as hpc
from mask_review import Dataset, ReviewStore
from test_pipeline_review import fixture


def arrays():
    masks = np.zeros((3, 16, 18), np.uint32)
    masks[0, 2:6, 3:8] = 7
    masks[1, 8:13, 10:15] = 80000
    # An empty death-reporter mask is a complete result, not a missing channel.
    raw = np.arange(16 * 18 * 3, dtype=np.uint16).reshape(16, 18, 3)
    return masks, raw, raw.astype(np.float32), raw.astype(np.float32) / raw.max()


def write_channel(run, channel, barrier=None, assemble=True):
    plan = p.load_plan(run)
    video = plan["videos"][0]
    folder = p.video_folder(run, video)
    masks, raw, unmixed, norm = arrays()
    env_id = p.digest(p.read_json(folder / "environment.json"))
    prep_id = p.digest(p.read_json(folder / "preprocessing.json"))
    for frame in video["frames"]:
        p.save_channel_frame(p.frame_folder(p.task_folder(folder, channel), frame), plan, video, frame,
                             channel, masks[channel], raw, unmixed, norm, env_id, 0.1, prep_id)
    if barrier is not None:
        barrier.wait(timeout=30)
    if assemble:
        for frame in video["frames"]:
            p.assemble_frame(folder, plan, video, frame)
        p.finish_task(folder, plan, video, channel)


class ChannelTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.run = Path(self.temp.name) / "run"
        self.plan, self.video, _ = fixture(self.run)
        self.folder = p.video_folder(self.run, self.video)
        shutil.rmtree(self.folder)
        self.plan["config"]["task_unit"] = "channel"
        self.plan["config"]["cellpose"]["device"] = "cpu"
        self.plan.pop("plan_id")
        self.plan["plan_id"] = p.digest(self.plan)
        p.atomic_json(self.run / "plan.json", self.plan)
        p.shared_metadata(self.folder, "environment.json", {"device": "cpu", "test": True})
        p.shared_metadata(self.folder, "preprocessing.json", {"plan_id": self.plan["plan_id"], "fit_frames": 2})

    def tearDown(self):
        self.temp.cleanup()

    def populate(self):
        for channel in (2, 0, 1):
            write_channel(self.run, channel)

    def test_out_of_order_channels_assemble_exactly_and_keep_measurements(self):
        write_channel(self.run, 2)
        write_channel(self.run, 0)
        self.assertFalse(p.frame_folder(self.folder, 0).exists())
        with self.assertRaisesRegex(ValueError, "No completed"):
            Dataset(self.run)
        write_channel(self.run, 1)
        self.assertTrue(all(row["complete"] for row in p.verify_tasks(self.run)))
        self.assertTrue(p.verify_run(self.run)[0]["complete"])
        self.assertTrue((self.folder / "complete.json").is_file())
        folder = p.frame_folder(self.folder, 0)
        masks, raw, unmixed, norm = arrays()
        np.testing.assert_array_equal(tifffile.imread(folder / "masks.tif"), masks)
        np.testing.assert_array_equal(tifffile.imread(folder / "normalized.tif"), np.moveaxis(norm, -1, 0))
        with (folder / "objects.csv").open() as handle:
            rows = list(csv.DictReader(handle))
        fields, expected = p.measurement_rows(masks, raw, unmixed, norm, self.video, 0)
        self.assertEqual(rows, [{key: str(row[key]) for key in fields} for row in expected])
        self.assertEqual([r["channel"] for r in rows], ["0", "1"])
        self.assertEqual(rows[1]["frame_label"], "80000")

    def test_concurrent_processes_commit_without_overwrite(self):
        context = multiprocessing.get_context("spawn")
        barrier = context.Barrier(3)
        processes = [context.Process(target=write_channel, args=(self.run, c, barrier)) for c in range(3)]
        for process in processes:
            process.start()
        try:
            for process in processes:
                process.join(timeout=40)
                self.assertEqual(process.exitcode, 0)
        finally:
            for process in processes:
                if process.is_alive():
                    process.terminate()
                    process.join()
        self.assertTrue(p.verify_run(self.run)[0]["complete"])
        self.assertFalse(list(self.folder.rglob("*.partial-*")))

    def test_interrupted_assembly_is_recoverable_without_replacing_planes(self):
        for c in range(3):
            write_channel(self.run, c, assemble=False)
        files = list(self.folder.glob("channels/*/frames/*/masks.tif"))
        before = {str(f): (p.sha256(f), f.stat().st_mtime_ns) for f in files}
        rows = p.verify_tasks(self.run)
        self.assertEqual([row["complete"] for row in rows], [True, True, False])
        self.assertEqual(rows[2]["assembly_pending_frames"], [0, 1])
        for t in (0, 1):
            self.assertTrue(p.assemble_frame(self.folder, self.plan, self.video, t))
            self.assertTrue(p.assemble_frame(self.folder, self.plan, self.video, t))
        self.assertEqual(before, {str(f): (p.sha256(f), f.stat().st_mtime_ns) for f in files})

    def test_mixed_channel_frame_environment_or_preprocessing_is_refused(self):
        self.populate()
        target = p.frame_folder(p.task_folder(self.folder, 1), 0) / "complete.json"
        original = p.read_json(target)
        for change in ({"channel": 0}, {"frame": 1}, {"plan_id": "different"},
                       {"environment_id": "different"}, {"preprocessing_id": "different"}):
            p.atomic_json(target, {**original, **change})
            with self.assertRaisesRegex(ValueError, "invalid tumour"):
                p.assemble_frame(self.folder, self.plan, self.video, 0)
            self.assertFalse(p.verify_tasks(self.run)[1]["complete"])
        p.atomic_json(target, original)

    def test_changed_shared_metadata_is_refused(self):
        with self.assertRaisesRegex(ValueError, "Incompatible"):
            p.shared_metadata(self.folder, "environment.json", {"device": "cuda"})

    def test_corrupt_assembly_requires_explicit_repair_and_preserves_archive(self):
        self.populate()
        target = p.frame_folder(self.folder, 0)
        (target / "masks.tif").write_bytes(b"broken")
        self.assertEqual(p.verify_tasks(self.run)[2]["assembly_pending_frames"], [0])
        with self.assertRaisesRegex(ValueError, "repair"):
            p.assemble_frame(self.folder, self.plan, self.video, 0)
        self.assertTrue(p.assemble_frame(self.folder, self.plan, self.video, 0, repair=True))
        self.assertEqual(len(list(target.parent.glob("t00000.invalid-*"))), 1)

    def test_corrupt_plane_cannot_be_hidden_by_valid_assembly(self):
        self.populate()
        target = p.frame_folder(p.task_folder(self.folder, 0), 0) / "masks.tif"
        target.write_bytes(b"broken")
        with self.assertRaisesRegex(ValueError, "invalid NK"):
            p.assemble_frame(self.folder, self.plan, self.video, 0)
        self.assertEqual(p.verify_tasks(self.run)[0]["missing_or_invalid_frames"], [0])

    def test_editor_loads_and_exports_assembled_uint32_planes(self):
        self.populate()
        dataset = Dataset(self.run)
        np.testing.assert_array_equal(dataset.predictions(self.video["video_id"], 0), arrays()[0])
        store = ReviewStore(dataset, Path(self.temp.name) / "review")
        result = store.export(self.video["video_id"])
        # Export is also checked through the actual browser against real sampled masks.
        self.assertTrue(result)

    def test_array_mapping_and_individual_retry_keep_video_and_channel(self):
        spec = p.task_specs(self.plan)
        self.assertEqual([(s["video_index"], s["channel"]) for s in spec], [(0, 0), (0, 1), (0, 2)])
        with patch.object(hpc.subprocess, "run") as call:
            receipt = hpc.submit(self.run, p.ROOT / "configs/hpc_channels.json")
            call.assert_not_called()
        self.assertEqual(receipt["indices"], [0, 1, 2])
        self.assertIn("select=1:ncpus=4:mem=8gb", receipt["argv"])
        self.assertFalse(any("ngpus" in arg for arg in receipt["argv"]))
        task_file = next((self.run / "dry_runs").glob("*/tasks.json"))
        tasks = p.read_json(task_file)
        with patch.object(hpc, "worker") as call:
            hpc.run_task(self.run, tasks, 1)
            call.assert_called_once_with(self.run, 0, channel=1)
        tasks["tasks"][1]["channel"] = 2
        with self.assertRaisesRegex(ValueError, "mapping changed"):
            hpc.run_task(self.run, tasks, 1)
        write_channel(self.run, 0)
        write_channel(self.run, 2)
        records = [{"state": "terminal", "indices": [0, 1, 2]}]
        self.assertEqual(hpc.choose_indices(p.verify_tasks(self.run), records, True, None, 3), [1])

    def test_full_dataset_mapping_has_105_unique_tasks(self):
        plan = copy.deepcopy(self.plan)
        plan["videos"] = [{**self.video, "video_id": f"NT/Donor_0/video{i}"} for i in range(35)]
        specs = p.task_specs(plan)
        self.assertEqual(len(specs), 105)
        self.assertEqual(len({(s["video_id"], s["channel"]) for s in specs}), 105)
        self.assertEqual((specs[-1]["index"], specs[-1]["video_index"], specs[-1]["channel"]), (104, 34, 2))
        argv = hpc.submission_argv(hpc.resources(p.ROOT / "configs/hpc_channels.json"), 105, Path("job.sh"), Path("logs"), "cpu")
        self.assertIn("1-105%12", argv)
        self.assertNotIn("-q", argv)

    def test_channel_resource_sizing_uses_only_its_full_hpc_measurement(self):
        r = hpc.resources(p.ROOT / "configs/hpc_channels.json")
        path = p.task_folder(self.folder, 1) / "attempts/a.json"
        sample = {"plan_id": self.plan["plan_id"], "video_id": self.video["video_id"], "channel": 1,
                  "status": "complete", "device": "cpu", "job_id": "123[2].pbs", "new_frames": 2,
                  "elapsed_seconds": 1200, "peak_rss_gb": 4.1}
        p.atomic_json(path, sample)
        sized, evidence = hpc.recommend_resources(self.run, r)
        self.assertEqual((sized["memory_gb"], sized["walltime_minutes"]), (8, 30))
        self.assertEqual(evidence["task_unit"], "channel")
        for changes in ({"job_id": None}, {"new_frames": 1}, {"channel": 0}):
            p.atomic_json(path, {**sample, **changes})
            self.assertEqual(hpc.recommend_resources(self.run, r)[0], r)


if __name__ == "__main__":
    unittest.main()
