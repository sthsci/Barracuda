"""Authenticated SSH reuse without invoking a real network transfer."""
import contextlib
import io
import json
from pathlib import Path
import shlex
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from hpc import transfer


class TransferChecks(unittest.TestCase):
    def test_code_only_manifest_excludes_data_models_results_and_reports(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for folder in ('configs', 'hpc', 'viewer', 'tests', 'reports', 'models', 'results', 'time-lapse-imaging_data'):
                (root / folder).mkdir()
            for name in ('.gitignore', 'pipeline.py', 'configs/README.md', 'configs/example.json',
                         'reports/private.json', 'models/cpsam_v2', 'results/masks.tif', 'time-lapse-imaging_data/video.nd2'):
                (root / name).write_text('fixture')
            with patch.object(transfer, 'ROOT', root), contextlib.redirect_stdout(io.StringIO()):
                transfer.prepare(code_only=True)
            manifest = json.loads((root / 'dist/transfer_manifest.json').read_text())
            self.assertTrue(manifest['code_only'])
            self.assertEqual({r['path'] for r in manifest['files']},
                             {'.gitignore', 'pipeline.py', 'configs/README.md', 'configs/example.json'})

    def test_push_reuses_the_socket_for_both_mkdir_and_rsync(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'dist').mkdir()
            (root / 'dist/transfer_files.txt').write_text('pipeline.py\n')
            with patch.object(transfer, 'ROOT', root), patch.object(Path, 'is_socket', return_value=True), patch.object(transfer.subprocess, 'run') as run, contextlib.redirect_stdout(io.StringIO()):
                transfer.transfer('push', 'eu23@imperial', '~/FUCK_IT', execute=True, control_path='/tmp/test socket')
            self.assertEqual(run.call_count, 2)
            ssh = run.call_args_list[0].args[0]
            self.assertEqual(ssh[:5], ['ssh', '-S', '/tmp/test socket', '-o', 'BatchMode=yes'])
            self.assertEqual(ssh[-2:], ['eu23@imperial', 'mkdir -p -- FUCK_IT'])
            rsync = run.call_args_list[1].args[0]
            self.assertEqual(shlex.split(rsync[rsync.index('-e') + 1]), ssh[:-2])
            self.assertEqual(rsync[-1], 'eu23@imperial:FUCK_IT/')
            self.assertNotIn('--delete', rsync)

    def test_missing_socket_and_invalid_host_stop_before_network_access(self):
        with patch.object(transfer.subprocess, 'run') as run:
            with self.assertRaises(ValueError):
                transfer.transfer('push', 'eu23@imperial', 'FUCK_IT', execute=True, control_path='/nonexistent/imaging-socket')
            with self.assertRaises(ValueError):
                transfer.transfer('push', '-option@imperial', 'FUCK_IT', execute=True)
            run.assert_not_called()

    def test_preview_never_connects(self):
        with patch.object(transfer.subprocess, 'run') as run, contextlib.redirect_stdout(io.StringIO()):
            transfer.transfer('pull', 'eu23@imperial', 'FUCK_IT', execute=False)
            run.assert_not_called()


if __name__ == '__main__':
    unittest.main()
