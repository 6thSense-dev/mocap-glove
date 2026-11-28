import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from glove_pose_inference import _update_saved_estimates, infer_pose_estimates


def recorded_gap():
    ports = {str(port): [80 + 20 * port, 50, .95] for port in range(1, 6)}
    report = {'frames': [{'frame': index, 'seconds': stamp, 'pose_id': 1}
                         for index, stamp in enumerate((0., .1, .23, .3))],
              'summary': {'compared_pairs': 10}}
    tracks = {'frames': {'0': {'0': [30, 30], **ports},
                         '1': {'0': [31, 30]},
                         '2': {'0': [32, 30], **{port: [x + 4, y + 2, c] for port, (x, y, c) in ports.items()}},
                         '3': {'0': [32, 30]}}}
    return tracks, report


class PoseInferenceTests(unittest.TestCase):
    @patch('glove_pose_inference.track_thumb_board')
    def test_estimates_use_verified_anchors_and_remain_separate(self, track_board):
        tracks, report = recorded_gap()
        original = copy.deepcopy((tracks, report))
        track_board.return_value = {'0': {'xy': [999, 999]},
                                    '1': {'xy': [104, 52], 'evidence': {'anchor_frame': 0}},
                                    '91': {'xy': [104, 52]}}
        estimates = infer_pose_estimates(Path('/recording'), tracks, report)
        self.assertEqual(track_board.call_args.args[1], {0: (100., 50.), 2: (104., 52.)})
        self.assertEqual(set(estimates), {'1'})
        self.assertEqual(estimates['1']['1'], {'xy': [104., 52.], 'basis': 'board_geometry',
                                              'evidence': {'anchor_frame': 0}})
        for port in range(2, 6):
            result = estimates['1'][str(port)]
            self.assertEqual(result['basis'], 'short_gap')
            self.assertAlmostEqual(result['xy'][0], 80 + 20 * port + 4 * .1 / .23)
            self.assertAlmostEqual(result['xy'][1], 50 + 2 * .1 / .23)
        self.assertEqual((tracks, report), original)

    @patch('glove_pose_inference.track_thumb_board', return_value={})
    def test_rejects_unbounded_or_unstable_short_gaps(self, _):
        for problem in ('long', 'pose change', 'missing marker', 'moving marker', 'moving finger'):
            with self.subTest(problem=problem):
                tracks, report = recorded_gap()
                if problem == 'long':
                    report['frames'][2]['seconds'] = .36
                elif problem == 'pose change':
                    report['frames'][1]['pose_id'] = 2
                elif problem == 'missing marker':
                    del tracks['frames']['1']['0']
                elif problem == 'moving marker':
                    tracks['frames']['1']['0'] = [51, 30]
                else:
                    for port in range(1, 6):
                        tracks['frames']['2'][str(port)][0] = 300
                self.assertEqual(infer_pose_estimates(Path('/recording'), tracks, report), {})

    @patch('glove_pose_inference.track_thumb_board', return_value={})
    def test_bundle_update_preserves_the_saved_measurements(self, _):
        tracks, report = recorded_gap()
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'package-analysis.json'
            old = {'tracks': tracks, 'report': report, 'schema_note': 'keep'}
            path.write_text(json.dumps(old), encoding='utf-8')
            expected = _update_saved_estimates(path.parent)
            self.assertEqual(set(expected['1']), set('12345'))
            self.assertEqual(expected['1']['1']['basis'], 'short_gap')
            self.assertEqual(json.loads(path.read_text(encoding='utf-8')), {**old, 'estimates': expected})
            self.assertEqual(list(path.parent.iterdir()), [path])


if __name__ == '__main__':
    unittest.main()
