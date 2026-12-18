"""Measured CPU sizing must never release invalid or mismatched pilot outputs."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hpc.after_pilot import size_from_pilot
from hpc.workflow import resources
import pipeline as p


class PilotSizingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.pilot = Path(self.tmp.name) / "pilot"
        self.run = Path(self.tmp.name) / "production"
        self.r = resources(p.ROOT / "configs/hpc.json")
        video = {"video_id": "CC/Donor_0/example", "source_sha256": "a"*64,
                 "sizes": {"Y": 512, "X": 512}, "stored_frame_count": 101, "frames": [0,50,100]}
        plan = {"config": p.load_config(p.ROOT / "configs/segmentation_cpu.json"), "videos": [video],
                "code_sha256": {name:p.sha256(p.ROOT/name) for name in p.CODE_FILES}}
        plan["config"]["task_unit"] = "video"
        for folder, selected in ((self.pilot, [0,50,100]), (self.run, list(range(101)))):
            value = copy.deepcopy(plan)
            value["videos"][0]["frames"] = selected
            value["plan_id"] = p.digest(value)
            p.atomic_json(folder / "plan.json", value)
        self.telemetry_path = p.video_folder(self.pilot, video) / "telemetry.json"
        self.telemetry = {"plan_id": p.load_plan(self.pilot)["plan_id"], "status":"complete",
                          "device":"cpu", "job_id":"123[1].pbs", "new_frames":3, "requested_frames":3,
                          "elapsed_seconds":90, "peak_rss_gb":5}
        p.atomic_json(self.telemetry_path, self.telemetry)

    def tearDown(self):
        self.tmp.cleanup()

    def test_extrapolation_includes_setup_and_adds_margin(self):
        with patch('hpc.after_pilot.verify_run', return_value=[{"complete":True}]):
            sized, evidence = size_from_pilot(self.pilot,self.run,self.r)
        self.assertEqual(sized["memory_gb"],8)
        self.assertEqual(sized["walltime_minutes"],105)
        self.assertEqual(sized["max_concurrent"],8)
        self.assertEqual(evidence["estimated_full_video_seconds_before_headroom"],3030)

    def test_missing_outputs_stop_before_sizing(self):
        with self.assertRaisesRegex(ValueError,"integrity"):
            size_from_pilot(self.pilot,self.run,self.r)

    def test_local_resumed_or_excessive_measurements_are_rejected(self):
        for change, message in (({"job_id":None},"batch-job"),({"new_frames":1},"batch-job"),
                                ({"elapsed_seconds":10000},"caps"),({"peak_rss_gb":100},"caps")):
            p.atomic_json(self.telemetry_path,{**self.telemetry,**change})
            with patch('hpc.after_pilot.verify_run',return_value=[{"complete":True}]):
                with self.assertRaisesRegex(ValueError,message):
                    size_from_pilot(self.pilot,self.run,self.r)

    def test_different_scientific_settings_are_rejected(self):
        plan = p.load_plan(self.run)
        plan["config"]["background_percentile"] = 2
        plan.pop("plan_id")
        plan["plan_id"] = p.digest(plan)
        p.atomic_json(self.run/'plan.json',plan)
        with self.assertRaisesRegex(ValueError,"identical settings"):
            size_from_pilot(self.pilot,self.run,self.r)


if __name__ == '__main__':
    unittest.main()
