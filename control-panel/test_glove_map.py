import json
import unittest
from unittest.mock import Mock, patch

from iphone_tdk import GloveCapture
from server import Hub


class GloveMapTests(unittest.TestCase):
    def setUp(self):
        self.hub = Hub()
        self.hub.port = 'test-hub'
        self.hub.status = {'found': 31, 'firmware': '0.2.7-diagnostics', 'sensors': True, 'coil_drive': True}
        self.hub.link = Mock()
        self.hub.exchange = self.exchange
        self.commands = []
        calibration = {'phase': [[0,0,0]] * 3, 'gains': [[1,1,1]] * 3, 'parity': 1,
                       'hemisphere': [1,0,0], 'metres_per_unit': None,
                       'units': 'relative', 'frame': 'fixture', 'zero_rotation': [[1,0,0],[0,1,0],[0,0,1]]}
        profiles = {str(port): {'file': f'receiver-{port}.json', 'cal': calibration} for port in (1,2,3,5)}
        profile_loader = patch('unified_tracking.load_profiles', return_value=(profiles, []))
        profile_loader.start()
        self.addCleanup(profile_loader.stop)

    def exchange(self, command):
        self.commands.append(command)
        if command == 'tx_profile':
            return b'TX profile=premo_3dc11lp_0720j active_trip_ma=30 idle_trip_ma=25\n'
        if command == 'imu on':
            return b'OK imu on\n'
        mask = int(command.removeprefix('capture_stream '))
        lines = []
        for port in range(1,6):
            if not (mask & (1 << (port - 1))):
                continue
            lines.append(f'SENSOR {port} clipped={int(port == 2)}\n'.encode())
            strength = 1000 if port == 3 else 100000
            for index, hz in enumerate((4500,5625,6750)):
                row = [0] * 6
                row[index * 2] = strength * (2 if index == 0 else -1)
                lines.append((f'TONE {hz} ' + ' '.join(map(str, row)) + '\n').encode())
        lines += [b'IMU accel=0,0,0 gyro=0,0,0 temp_raw=0 time=1\n', b'END\n']
        self.hub.link.readline.side_effect = lines
        tick_b = 4294967295 if mask == 18 else 0
        return f'TRACK mask={mask} samples=128 rate=24000 skip=64 phase_ticks=0,{tick_b} imu=1\n'.encode()

    def test_independent_diagnostics_through_three_fresh_capture_groups(self):
        setup = self.hub.action('glove_map_prepare', {})
        self.assertEqual(setup['transmitter'], 'TX profile=premo_3dc11lp_0720j active_trip_ma=30 idle_trip_ma=25')
        request = {'profiles': setup['profiles'], 'bench_ready': True}
        result = self.hub.action('glove_map_frame', request)
        self.assertEqual(self.commands, ['tx_profile', 'imu on', 'capture_stream 9', 'capture_stream 18', 'capture_stream 4'])
        self.assertEqual([g['mask'] for g in result['groups']], [9,18,4])
        self.assertEqual(set(result['fingers']), set('12345'))
        self.assertEqual(result['fingers']['1']['capture'], result['groups'][0]['capture'])
        self.assertGreater(result['fingers']['1']['position'][0], 0)
        self.assertFalse(result['fingers']['1']['metric'])
        for port, reason in [(2,'clipped'), (3,'weak'), (4,'missing_profile'), (5,'timing')]:
            reading = result['fingers'][str(port)]
            self.assertEqual(reading['reason'], reason)
            self.assertEqual(len(reading['tone_counts']), 3)
            self.assertNotIn('position', reading)
        self.assertIsNone(result['fingers']['4']['profile'])

    def test_prepare_requires_all_five_and_frame_rejects_stale_profiles(self):
        self.hub.status['found'] = 30
        with self.assertRaisesRegex(ValueError, 'all five'):
            self.hub.action('glove_map_prepare', {})
        self.hub.status['found'] = 31
        self.hub.action('glove_map_prepare', {})
        with self.assertRaisesRegex(ValueError, 'Prepare'):
            self.hub.action('glove_map_frame', {'profiles': {'1': 'stale.json'}, 'bench_ready': True})
        self.assertEqual(self.commands, ['tx_profile', 'imu on'])

    def test_stock_firmware_has_an_unreported_transmitter_identity(self):
        with patch.object(self.hub, 'exchange',
                          side_effect=[b'ERR unknown command; use help\n', b'OK imu on\n']) as exchange:
            result = self.hub.action('glove_map_prepare', {})
        self.assertEqual(result['transmitter'], 'unreported (firmware 0.2.7-diagnostics)')
        self.assertEqual([call.args[0] for call in exchange.call_args_list], ['tx_profile', 'imu on'])

    def test_other_transmitter_errors_abort_preparation(self):
        with patch.object(self.hub, 'exchange', return_value=b'ERR transmitter fault\n') as exchange:
            with self.assertRaisesRegex(ValueError, 'transmitter fault'):
                self.hub.action('glove_map_prepare', {})
        exchange.assert_called_once_with('tx_profile')
        self.assertIsNone(self.hub.glove_map_profiles)

    def test_partial_capture_borrows_the_panel_and_restores_power(self):
        self.hub.status.update(found=17, sensors=False)

        def action(name, **data):
            if name in ('power_on', 'power_off'):
                self.hub.status['sensors'] = name == 'power_on'
                return self.hub.state()
            if name == 'probe':
                return self.hub.state()
            return json.loads(json.dumps(self.hub.action(name, data)))

        capture = GloveCapture(ports=(1, 5))
        with (patch.object(capture, '_request', return_value=b"<script>const token='testing_token_12345';</script>") as request,
              patch.object(capture, '_state', side_effect=self.hub.state),
              patch.object(capture, '_action', side_effect=action)):
            with capture as glove:
                self.assertEqual(glove.identity['capture_masks'], [1, 16])
                self.assertEqual(glove.identity['profiles'], {'1': 'receiver-1.json', '5': 'receiver-5.json'})
                acquired = glove.capture_timed()
                self.assertEqual(set(acquired.readings), {1, 5})
                self.assertTrue(all(reading.native_range > 0 for reading in acquired.readings.values()))
                self.assertLess(acquired.window[0], acquired.window[1])
            self.assertFalse(self.hub.status['sensors'])
            request.assert_called_once_with('GET', '/unified')
        self.assertEqual(self.commands, ['tx_profile', 'imu on', 'capture_stream 1', 'capture_stream 16'])

    def test_one_receiver_and_stale_selection(self):
        self.hub.status['found'] = 16
        with self.assertRaisesRegex(ValueError, 'J4'):
            self.hub.action('glove_map_prepare', {'ports': [4, 5]})
        with self.assertRaisesRegex(ValueError, 'distinct'):
            self.hub.action('glove_map_prepare', {'ports': [5, 5]})
        setup = self.hub.action('glove_map_prepare', {'ports': [5]})
        self.assertEqual(setup['capture_masks'], (16,))
        self.assertEqual(setup['profiles'], {'5': 'receiver-5.json'})
        request = {'profiles': setup['profiles'], 'bench_ready': True}
        with self.assertRaisesRegex(ValueError, 'Prepare'):
            self.hub.action('glove_map_frame', request)
        result = self.hub.action('glove_map_frame', {**request, 'ports': [5]})
        self.assertEqual([group['mask'] for group in result['groups']], [16])
        self.assertEqual(set(result['fingers']), {'5'})
        self.hub.status['found'] = 0
        with self.assertRaisesRegex(ValueError, 'J5'):
            self.hub.action('glove_map_frame', {**request, 'ports': [5]})
        self.assertEqual(self.commands, ['tx_profile', 'imu on', 'capture_stream 16'])


if __name__ == '__main__':
    unittest.main()
