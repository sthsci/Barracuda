"""Workstation execution, frame identities, resume and isolation from HPC runs."""
import contextlib
import io
import os
from pathlib import Path
import shutil
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import pipeline as p
import remote_runner as r
from test_pipeline_review import fixture
from test_channel_jobs import write_channel


class RemoteRunnerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.run = self.root / "run"
        self.plan, self.video, _ = fixture(self.run)
        shutil.rmtree(p.video_folder(self.run, self.video))
        self.plan["config"]["task_unit"] = "channel"
        self.plan["config"]["cellpose"]["device"] = "cpu"
        self.plan.pop("plan_id")
        self.plan["plan_id"] = p.digest(self.plan)
        p.atomic_json(self.run / "plan.json", self.plan)
        p.atomic_json(self.root / "science.json", self.plan["config"])
        self.profile = self.root / "execution.json"
        self.execution = {"run": "run", "segmentation_config": "science.json", "gpu": None,
                          "progress_interval_seconds": 1}
        p.atomic_json(self.profile, self.execution)
        folder = p.video_folder(self.run, self.video)
        p.shared_metadata(folder, "environment.json", {"device": "cpu", "test": True})
        p.shared_metadata(folder, "preprocessing.json", {"plan_id": self.plan["plan_id"], "fit_frames": 2})
        self.root_patch = patch.object(r, "ROOT", self.root)
        self.root_patch.start()

    def tearDown(self):
        self.root_patch.stop()
        self.temp.cleanup()

    def test_progress_preserves_channel_identity_and_assembly_counts(self):
        for channel in (0, 2):
            write_channel(self.run, channel)
        report = r.progress(self.run, self.plan, "running")
        self.assertEqual((report["completed_channel_frames"], report["assembled_frames"]), (4, 0))
        self.assertEqual(report["completed_channel_tasks"], 2)
        write_channel(self.run, 1)
        report = r.progress(self.run, self.plan, "verifying")
        self.assertEqual((report["completed_channel_frames"], report["assembled_frames"], report["completed_videos"]), (6, 2, 1))
        part = p.task_folder(p.video_folder(self.run, self.video), 0) / "frames/t00000"
        archived = part.with_name("t00000.invalid-previous")
        shutil.copytree(part, archived)
        meta = p.read_json(part / "complete.json")
        p.atomic_json(part / "complete.json", {**meta, "plan_id": "another-run"})
        self.assertEqual(r.progress(self.run, self.plan, "checking")["completed_channel_frames"], 5)

    def test_sequential_workers_finish_verify_and_resume_without_inference(self):
        write_channel(self.run, 0)
        def worker(command, **kwargs):
            channel = int(command[command.index("--channel") + 1])
            self.assertEqual(kwargs["env"]["CUDA_VISIBLE_DEVICES"], "")
            self.assertEqual(kwargs["env"]["OMP_NUM_THREADS"], "4")
            write_channel(self.run, channel)
            return SimpleNamespace(wait=lambda **kw: 0, poll=lambda: 0)
        with patch.object(r.subprocess, "Popen", side_effect=worker) as calls, contextlib.redirect_stdout(io.StringIO()):
            r.run(self.profile)
        self.assertEqual(calls.call_count, 2)
        self.assertEqual(p.read_json(self.run / "progress.json")["state"], "complete")
        self.assertIn("Channel frames: 6/6 (100.0%)", (self.run / "progress.txt").read_text())
        self.assertTrue(all(v["complete"] for v in p.read_json(self.run / "verification.json")["videos"]))
        before = {str(f):p.sha256(f) for f in self.run.glob("videos/**/masks.tif")}
        with patch.object(r.subprocess, "Popen") as calls, contextlib.redirect_stdout(io.StringIO()):
            r.run(self.profile)
            calls.assert_not_called()
        self.assertEqual(before, {str(f):p.sha256(f) for f in self.run.glob("videos/**/masks.tif")})

    def test_failed_worker_stops_and_records_actionable_progress(self):
        child = SimpleNamespace(wait=lambda **kw: 7, poll=lambda: 7)
        with patch.object(r.subprocess, "Popen", return_value=child) as calls, contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(RuntimeError, "Worker exited 7"):
                r.run(self.profile)
        self.assertEqual(calls.call_count, 1)
        report = p.read_json(self.run / "progress.json")
        self.assertEqual(report["state"], "failed")
        self.assertEqual(report["active_task"]["channel"], 0)
        self.assertIn("remote_logs/task_000.log", report["error"])

    def test_successful_exit_without_outputs_is_not_reported_complete(self):
        child = SimpleNamespace(wait=lambda **kw: 0, poll=lambda: 0)
        with patch.object(r.subprocess, "Popen", return_value=child), contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(RuntimeError, "Final output verification"):
                r.run(self.profile)
        self.assertEqual(p.read_json(self.run / "progress.json")["state"], "failed")

    def test_hpc_receipts_and_duplicate_runner_block_execution(self):
        (self.run / "submissions").mkdir()
        with patch.object(r.subprocess, "Popen") as calls:
            with self.assertRaisesRegex(ValueError, "HPC"):
                r.run(self.profile)
            calls.assert_not_called()
        (self.run / "submissions").rmdir()
        with p.lock(self.run / ".remote.lock"), patch.object(r.subprocess, "Popen") as calls:
            with self.assertRaisesRegex(RuntimeError, "Another process"):
                r.run(self.profile)
            calls.assert_not_called()

    def test_configuration_and_gpu_visibility_are_explicit(self):
        for change in ({"run":"../escape"}, {"gpu":"GPU-abcd"}, {"progress_interval_seconds":0}):
            p.atomic_json(self.profile, {**self.execution, **change})
            with self.assertRaises(ValueError):
                r.settings(self.profile)
        with patch.dict(os.environ, {"PBS_JOBID":"unrelated", "SLURM_JOB_ID":"another"}):
            env = r.worker_environment(self.plan["config"], "GPU-abcd")
        self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "GPU-abcd")
        self.assertNotIn("PBS_JOBID", env)
        self.assertNotIn("SLURM_JOB_ID", env)


if __name__ == "__main__":
    unittest.main()
