"""Time-independent scaling, empty-signal flags, provenance and execution parity."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

import pipeline as p
from prototype_segmentation import normalize_video
from test_pipeline_review import fixture


class FrameNormalizationTests(unittest.TestCase):
    def test_fading_frames_get_the_same_scale_without_cross_frame_leakage(self):
        image = np.arange(90, dtype=np.float32).reshape(5, 6, 3)
        stack = np.stack([image, image * .1])
        actual, bounds = normalize_video(stack, [1, 0, .1], [99.5, 99.9, 99.9], scope='frame')
        np.testing.assert_allclose(actual[0], actual[1], atol=1e-6)
        changed = stack.copy(); changed[0] *= 1000
        other, other_bounds = normalize_video(changed, [1, 0, .1], [99.5, 99.9, 99.9], scope='frame')
        np.testing.assert_array_equal(actual[1], other[1])
        self.assertEqual(bounds[1], other_bounds[1])
        self.assertEqual(np.asarray(bounds).shape, (2, 3, 2))
        self.assertEqual(actual.dtype, np.float32)

    def test_blank_and_sparse_signal_are_finite_and_explicitly_flagged(self):
        config = p.read_json(p.ROOT / 'configs/segmentation.json')
        config['mixing_matrix'] = np.eye(3).tolist()
        raw = np.zeros((2, 20, 20, 3), np.uint16)
        raw[1, 3, 4, 0] = 1000  # Below 0.5% occupancy: chosen upper percentile is zero.
        _, normalized, prep = p.preprocess(raw, config, 'test-plan')
        self.assertTrue(np.isfinite(normalized).all())
        self.assertFalse(normalized.any())
        self.assertEqual(prep['normalization_fit_frames'], 1)
        self.assertEqual(prep['normalization_bounds_axes'], 'TCB')
        quality = p.frame_quality(prep, 1, 0, np.zeros((20, 20), np.uint32))
        self.assertEqual(quality['flags'], ['empty_normalization_range', 'zero_masks'])
        self.assertTrue(quality['inference_skipped'])
        self.assertEqual(quality['unmixed_positive_fraction'], 1 / 400)

    def test_unmixing_and_background_are_unchanged_by_normalization_scope(self):
        config = p.read_json(p.ROOT / 'configs/segmentation.json')
        raw = np.random.default_rng(5).integers(300, 5000, (3, 12, 13, 3), dtype=np.uint16)
        frame_unmixed, frame_norm, frame_prep = p.preprocess(raw, config, 'test')
        video = copy.deepcopy(config); video['normalization']['scope'] = 'video'
        video_unmixed, _, video_prep = p.preprocess(raw, video, 'test')
        np.testing.assert_array_equal(frame_unmixed, video_unmixed)
        self.assertEqual(frame_prep['background_offsets'], video_prep['background_offsets'])
        for t in range(3):
            for c, (lo, hi) in enumerate(frame_prep['normalization_bounds'][t]):
                expected = np.clip((frame_unmixed[t, ..., c] - lo) / (hi - lo), 0, 1)
                np.testing.assert_allclose(frame_norm[t, ..., c], expected, atol=1e-7)

    def test_profiles_have_identical_scientific_parameters(self):
        profiles = [p.load_config(p.ROOT / 'configs' / name) for name in
                    ('segmentation.json', 'segmentation_cpu.json', 'segmentation_gpu.json')]
        self.assertEqual([c['cellpose'].pop('device') for c in profiles], ['cpu', 'cpu', 'cuda'])
        self.assertEqual(profiles[0], profiles[1]); self.assertEqual(profiles[1], profiles[2])
        self.assertEqual(profiles[0]['normalization']['scope'], 'frame')

    def test_invalid_scope_or_policy_is_rejected_and_legacy_default_is_video(self):
        cfg = p.read_json(p.ROOT / 'configs/segmentation.json')
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'config.json'
            for key, value in [('scope', 'auto'), ('zero_range_policy', 'invent_signal')]:
                bad = copy.deepcopy(cfg); bad['normalization'][key] = value
                path.write_text(json.dumps(bad))
                with self.assertRaises(ValueError): p.load_config(path)
            cfg['normalization'].pop('scope'); path.write_text(json.dumps(cfg)); p.load_config(path)
        raw = np.stack([np.zeros((2, 2, 3)), np.ones((2, 2, 3))])
        legacy, limits = normalize_video(raw, [0] * 3, [100] * 3)
        self.assertEqual(np.asarray(limits).shape, (3, 2)); self.assertEqual(float(legacy[1].min()), 1)

    def test_qc_report_retains_video_frame_channel_and_status(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp) / 'run'; plan, video, _ = fixture(run)
            path = p.frame_folder(p.video_folder(run, video), 1) / 'complete.json'
            meta = p.read_json(path)
            meta['quality_control'] = [{'channel': 0, 'cell_type': 'NK', 'mask_count': 0,
                                       'flags': ['empty_normalization_range', 'zero_masks']}]
            p.atomic_json(path, meta)
            report = p.quality_report(run)
            self.assertEqual(report['flagged_channel_frames'], 1)
            row = report['records'][0]
            self.assertEqual((row['video_id'], row['frame'], row['channel'], row['donor']),
                             (video['video_id'], 1, 0, video['donor']))
            self.assertEqual(p.read_json(run / 'quality_control.json'), report)


if __name__ == '__main__':
    unittest.main()
