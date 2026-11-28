from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

from benchmark_tapnext_glove import _tracker_files, _tracker_weights


class TAPNextCheckpointTests(unittest.TestCase):
    def test_instructions_when_the_tracker_is_missing(self):
        with TemporaryDirectory() as folder:
            with self.assertRaisesRegex(RuntimeError, 'control-panel/POSE-ACCURACY.md'):
                _tracker_files(Path(folder))

    def test_prefer_public_files_and_keep_legacy_cache_supported(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            runtime = root / 'tapnext-replay'
            legacy_source = root / 'bootstapir-runtime/source'
            official_source = runtime / 'source'
            legacy = runtime / 'tapnextpp-inference.pt'
            official = runtime / 'tapnextpp_ckpt.pt'
            runtime.mkdir()
            legacy.touch()
            for source in (legacy_source, official_source):
                tapnext = source / 'tapnet/tapnext'
                tapnext.mkdir(parents=True)
                (tapnext / 'tapnext_torch.py').touch()
                if source == legacy_source:
                    self.assertEqual(_tracker_files(root), ([str(legacy_source)], legacy))
            official.touch()
            self.assertEqual(_tracker_files(root), ([str(official_source)], official))

    def test_load_public_lightning_and_legacy_checkpoint_layouts(self):
        model = Mock()
        model.load_state_dict.return_value = ([], [])
        weights = {'tapnext.lin_proj.weight': object(), 'tapnext.query_pos_embed': object()}
        _tracker_weights(model, {'state_dict': weights, 'epoch': 1})
        model.load_state_dict.assert_called_once_with({
            'lin_proj.weight': weights['tapnext.lin_proj.weight'],
            'query_pos_embed': weights['tapnext.query_pos_embed'],
        }, strict=False)

        model.load_state_dict.return_value = (['query_pos_embed'], [])
        legacy = {'lin_proj.weight': object()}
        _tracker_weights(model, legacy)
        model.load_state_dict.assert_called_with(legacy, strict=False)

    def test_reject_other_missing_or_ambiguous_weights(self):
        model = Mock()
        model.load_state_dict.return_value = (['lin_proj.weight'], [])
        with self.assertRaisesRegex(RuntimeError, 'does not match'):
            _tracker_weights(model, {})
        with self.assertRaisesRegex(RuntimeError, 'duplicate weight names'):
            _tracker_weights(model, {'a': None, 'tapnext.a': None})
        with self.assertRaisesRegex(RuntimeError, 'invalid weight table'):
            _tracker_weights(model, {'state_dict': None})


if __name__ == '__main__':
    unittest.main()
