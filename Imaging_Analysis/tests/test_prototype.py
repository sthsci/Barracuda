"""Numerical and source-layout checks for the local imaging prototype."""

import json
import sys
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inspect_dataset import validate_layout
from prototype_segmentation import ROOT, load_config, normalize_video, unmix_video


class PrototypeChecks(unittest.TestCase):
    def test_unmix_recovers_known_fluorophores_in_detector_order(self):
        matrix = np.array([[0.566, 0.035, 0.210], [0, 0.697, 0.001], [0.091, 0, 0.464]])
        truth = np.random.default_rng(42).uniform(10, 1000, (2, 8, 9, 3))
        detector_cy3_gfp_cy5 = truth @ matrix.T
        native_cy5_cy3_gfp = detector_cy3_gfp_cy5[..., [2, 0, 1]]
        restored, _, _ = unmix_video(native_cy5_cy3_gfp[..., [1, 2, 0]], matrix)
        np.testing.assert_allclose(restored, truth, rtol=1e-6, atol=1e-4)

    def test_notebook_baseline_matches_its_framewise_calculation(self):
        matrix = np.array([[0.566, 0.035, 0.210], [0, 0.697, 0.001], [0.091, 0, 0.464]])
        raw = np.random.default_rng(4).integers(0, 60000, (3, 9, 8, 3), dtype=np.uint16)
        expected = np.empty(raw.shape, np.float32)
        for t, frame in enumerate(raw):
            expected[t] = np.clip(np.dot(frame.reshape(-1, 3), np.linalg.pinv(matrix).T), 0, None).reshape(frame.shape)
        actual, offsets, _ = unmix_video(raw, matrix)
        np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-3)
        self.assertEqual(offsets, [0, 0, 0])

    def test_normalization_is_shared_across_time_and_safe_for_blank_channels(self):
        raw = np.zeros((2, 2, 2, 3), np.float32)
        raw[0, ..., 0], raw[1, ..., 0] = 10, 100
        norm, bounds = normalize_video(raw, [0, 0, 0], [100, 100, 100])
        self.assertTrue(np.isfinite(norm).all())
        self.assertTrue((norm[0] == 0).all())
        self.assertTrue((norm[1, ..., 0] == 1).all())
        self.assertEqual(bounds[1], [0, 0])

    def test_background_offsets_are_subtracted_before_unmixing(self):
        raw = np.full((1, 3, 3, 3), [100, 200, 300], dtype=float)
        raw[0, 1, 1] += [12, 25, 40]
        result, offsets, _ = unmix_video(raw, np.eye(3), 0)
        self.assertEqual(offsets, [100, 200, 300])
        np.testing.assert_allclose(result[0, 1, 1], [12, 25, 40])
        self.assertEqual(np.count_nonzero(result), 3)

    def test_layout_flags_stale_position_loop_but_rejects_true_multiple_positions(self):
        sizes = {"T": 101, "P": 18, "C": 4, "Y": 512, "X": 512}
        self.assertIn("inconsistent", validate_layout(sizes, 101))
        with self.assertRaises(ValueError):
            validate_layout(sizes, 1818)

    def test_reject_double_normalization_and_singular_mixing_matrix(self):
        original = json.loads((ROOT / "configs/local_pilot.json").read_text())
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "config.json"
            original["samples"] = ["fixture.nd2"]
            (Path(temp) / "fixture.nd2").touch()
            with patch("prototype_segmentation.DATA", Path(temp)):
                path.write_text(json.dumps(original))
                load_config(path)
                original["cellpose"]["normalize"] = True
                path.write_text(json.dumps(original))
                with self.assertRaisesRegex(ValueError, "normalize"):
                    load_config(path)
                original["mixing_matrix"] = [[0, 0, 0]] * 3
                path.write_text(json.dumps(original))
                with self.assertRaisesRegex(ValueError, "full-rank"):
                    load_config(path)


if __name__ == "__main__":
    unittest.main()
