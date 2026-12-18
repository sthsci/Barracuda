"""HX2 submission, array identity, accounting lag and duplicate prevention."""
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import pipeline as p
from hpc import workflow as hpc
from test_pipeline_review import fixture


def reply(stdout="", returncode=0, stderr=""):
    return SimpleNamespace(stdout=stdout, returncode=returncode, stderr=stderr)


class SlurmTests(unittest.TestCase):
    def test_cpu_array_resources_and_distinct_log_files(self):
        r = hpc.resources(p.ROOT / "configs/hpc_hx2.json")
        argv = hpc.submission_argv(r, 105, Path("/a path/job.sh"), Path("/a path/logs"), "cpu")
        for value in ("sbatch", "--parsable", "--partition=small", "--nodes=1", "--ntasks=1",
                      "--cpus-per-task=4", "--mem=8G", "--time=02:00:00", "--array=1-105%12",
                      "--no-requeue", "--output=/a path/logs/%A_%a.out", "--error=/a path/logs/%A_%a.err"):
            self.assertIn(value, argv)
        self.assertFalse(any("gpu" in a for a in argv))
        self.assertEqual(argv[-1], "/a path/job.sh")
        self.assertIn("--array=1-1%1", hpc.submission_argv(r, 1, Path("job.sh"), Path("logs"), "cpu"))
        r["account"] = "research_group"
        self.assertIn("--account=research_group", hpc.submission_argv(r, 1, Path("job.sh"), Path("logs"), "cpu"))
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "resources.json"
            for changes in ({"partition": None}, {"partition": "small --exclusive"}, {"queue": "pbs"}, {"account": "bad\nname"}):
                p.atomic_json(target, {**r, **changes})
                with self.assertRaises(ValueError):
                    hpc.resources(target)

    def test_only_unambiguous_sbatch_ids_are_accepted(self):
        for output in ("123\n", "123;hx2\n"):
            self.assertEqual(hpc.parse_job_id(output, "slurm"), "123")
        for output in ("123\n124", "Submitted batch job 123", "123_1", "123[].pbs", "", "0"):
            with self.assertRaises(ValueError):
                hpc.parse_job_id(output, "slurm")

    def test_queue_and_accounting_require_every_array_slot(self):
        scenarios = [
            ([reply("123_1|COMPLETING\n123_2|PENDING\n")], "active"),
            ([reply(), reply("123_1|COMPLETED|0:0\n123_2|CANCELLED by 1000|0:15\n")], "terminal"),
            ([reply(), reply("123_1|FAILED|1:0\n123_2|OUT_OF_MEMORY|0:9\n")], "terminal"),
            ([reply(), reply("123_1|COMPLETED|0:0\n")], "unknown"),
            ([reply(), reply("123|COMPLETED|0:0\n")], "unknown"),
            ([reply(), reply()], "unknown"),
            ([reply(), reply("123_1|RUNNING|0:0\n")], "active"),
            ([reply(returncode=1, stderr="scheduler unavailable")], "unknown"),
            ([reply(), reply(returncode=1, stderr="accounting unavailable")], "unknown"),
            ([reply("malformed")], "unknown"),
            ([reply(), reply("123_1||0:0\n")], "unknown"),
        ]
        for responses, expected in scenarios:
            with self.subTest(expected=expected, responses=responses), patch.object(hpc.subprocess, "run", side_effect=responses):
                self.assertEqual(hpc.query_job("123", "slurm", 2)[0], expected)
        with patch.object(hpc.subprocess, "run", side_effect=subprocess.TimeoutExpired("squeue", 30)):
            self.assertEqual(hpc.query_job("123", "slurm", 2)[0], "unknown")

    def test_slurm_slot_does_not_use_individual_job_id_or_pbs_environment(self):
        tasks = {"scheduler": "slurm"}
        with patch.dict(os.environ, {"SLURM_ARRAY_TASK_ID": "2", "SLURM_JOB_ID": "9876", "PBS_ARRAY_INDEX": "99"}, clear=True):
            self.assertEqual(hpc.array_slot(tasks), 1)
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(ValueError, "SLURM_ARRAY_TASK_ID"):
                hpc.array_slot(tasks)
            self.assertEqual(hpc.array_slot({}), 0)

    def test_submission_dispatch_and_uncertain_retry_guard(self):
        for scheduler_response in (reply("123;hx2\n"), subprocess.TimeoutExpired("sbatch", 120)):
            with tempfile.TemporaryDirectory() as folder:
                run = Path(folder) / "run"
                plan, video, _ = fixture(run)
                shutil.rmtree(p.video_folder(run, video))
                plan["config"]["task_unit"] = "channel"
                plan["config"]["cellpose"]["device"] = "cpu"
                plan.pop("plan_id")
                plan["plan_id"] = p.digest(plan)
                p.atomic_json(run / "plan.json", plan)
                settings = hpc.resources(p.ROOT / "configs/hpc_hx2.json")
                settings["python"] = sys.executable
                config = Path(folder) / "resources.json"
                p.atomic_json(config, settings)
                with patch.object(hpc.shutil, "which", return_value="/bin/sbatch"), patch.object(hpc.subprocess, "run", side_effect=[scheduler_response]) as call:
                    if isinstance(scheduler_response, Exception):
                        with self.assertRaises(subprocess.TimeoutExpired):
                            hpc.submit(run, config, execute=True)
                        with self.assertRaises(RuntimeError):
                            hpc.submit(run, config, execute=True)
                    else:
                        receipt = hpc.submit(run, config, execute=True)
                        self.assertEqual(receipt["job_id"], "123")
                    self.assertEqual(call.call_count, 1)
                    self.assertEqual(call.call_args.args[0][0], "sbatch")
                receipt = p.read_json(hpc.receipt_paths(run)[0])
                self.assertEqual(receipt["state"], "unknown" if isinstance(scheduler_response, Exception) else "submitted")
                tasks = p.read_json(hpc.receipt_paths(run)[0].with_name("tasks.json"))
                with patch.dict(os.environ, {"SLURM_ARRAY_TASK_ID": "2"}), patch.object(hpc, "worker") as worker:
                    hpc.run_task(run, tasks, hpc.array_slot(tasks))
                    worker.assert_called_once_with(run, 0, channel=1)
                with patch.object(hpc, "query_job", return_value=("active", {})) as query:
                    if receipt["job_id"]:
                        hpc.refresh_receipts(run)
                        query.assert_called_once_with("123", "slurm", 3)

    def test_worker_records_slurm_job_for_resource_measurement(self):
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder) / "run"
            plan, video, _ = fixture(run)
            with patch.dict(os.environ, {"SLURM_JOB_ID": "9876"}, clear=True), patch.object(p, "_worker"):
                p.worker(run, 0)
            telemetry = p.read_json(p.video_folder(run, video) / "telemetry.json")
            self.assertEqual(telemetry["job_id"], "9876")


if __name__ == "__main__":
    unittest.main()
