"""Unit tests for basic_commands.py."""
import ast
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import basic_commands as bc
import nova_actions as na


class BasicCommandsExportsAndSafetyTests(unittest.TestCase):
    def test_exports_and_sensitive_intents(self):
        expected = {
            'get_date',
            'battery_status',
            'system_status',
            'disk_usage',
            'internet_status',
            'calculate',
            'adjust_volume',
            'take_screenshot',
            'window_control',
            'lock_screen',
            'small_talk',
            'show_help',
        }
        self.assertEqual(bc.BASIC_INTENTS, expected)
        self.assertIsInstance(bc.BASIC_INTENTS, frozenset)
        self.assertEqual(bc.SENSITIVE_BASIC_INTENTS, frozenset({'lock_screen'}))
        handlers = bc.get_basic_handlers()
        self.assertEqual(set(handlers.keys()), bc.BASIC_INTENTS)
        for name, fn in handlers.items():
            self.assertTrue(callable(fn), f'{name} handler is not callable')
        self.assertIn('lock_screen', bc.BASIC_PROMPTS)
        self.assertTrue(callable(bc.BASIC_PROMPTS['lock_screen']))
        self.assertIn('confirm', bc.BASIC_PROMPTS['lock_screen']('').lower())

    def test_no_eval_exec_os_system_or_shell_true_in_source(self):
        source_path = Path(bc.__file__)
        tree = ast.parse(source_path.read_text(encoding='utf-8'))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name):
                    self.assertNotIn(node.func.id, {'eval', 'exec', '__import__', 'compile'})
                if isinstance(node.func, ast.Attribute):
                    if isinstance(node.func.value, ast.Name) and node.func.value.id == 'os':
                        self.assertNotIn(node.func.attr, {'system', 'popen'})
                for kw in node.keywords:
                    if kw.arg == 'shell' and isinstance(kw.value, ast.Constant):
                        self.assertIsNot(kw.value.value, True)


class BasicCommandHandlerTests(unittest.TestCase):
    def test_get_date_format(self):
        fake_now = datetime(2026, 12, 30, 10, 15, 0)
        with patch.object(bc, 'datetime') as mock_dt:
            mock_dt.now.return_value = fake_now
            result = bc.get_date()
        self.assertEqual(result, 'Today is Wednesday, 30 December 2026.')

    def test_battery_status_on_battery_with_time_left(self):
        fake_battery = SimpleNamespace(percent=72.4, power_plugged=False, secsleft=5400)
        with patch.object(bc.psutil, 'sensors_battery', return_value=fake_battery):
            result = bc.battery_status()
        self.assertIn('72.4%', result)
        self.assertIn('on battery', result)
        self.assertIn('1h 30m', result)

    def test_battery_status_charging(self):
        fake_battery = SimpleNamespace(percent=80.0, power_plugged=True, secsleft=-2)
        with patch.object(bc.psutil, 'sensors_battery', return_value=fake_battery):
            result = bc.battery_status()
        self.assertIn('80%', result)
        self.assertIn('charging', result)

    def test_battery_status_desktop_no_battery(self):
        with patch.object(bc.psutil, 'sensors_battery', return_value=None):
            result = bc.battery_status()
        self.assertIn('No battery detected', result)

    def test_system_status(self):
        fake_mem = SimpleNamespace(percent=50.0, used=8 * bc.GIB, total=16 * bc.GIB)
        fake_disk = SimpleNamespace(percent=61.5)
        with patch.object(bc.psutil, 'cpu_percent', return_value=23.4), \
                patch.object(bc.psutil, 'virtual_memory', return_value=fake_mem), \
                patch.object(bc.psutil, 'disk_usage', return_value=fake_disk):
            result = bc.system_status()
        self.assertIn('CPU 23.4%', result)
        self.assertIn('RAM 50.0%', result)
        self.assertIn('61.5%', result)

    def test_disk_usage_skips_permission_errors_and_cdrom(self):
        partitions = [
            SimpleNamespace(mountpoint='C:\\', opts='rw,fixed'),
            SimpleNamespace(mountpoint='D:\\', opts='rw,fixed'),
            SimpleNamespace(mountpoint='E:\\', opts='ro,cdrom'),
        ]

        def fake_usage(mount):
            if mount == 'D:\\':
                raise PermissionError('Access denied')
            return SimpleNamespace(free=120 * bc.GIB, total=500 * bc.GIB, percent=76.0)

        with patch.object(bc.psutil, 'disk_partitions', return_value=partitions), \
                patch.object(bc.psutil, 'disk_usage', side_effect=fake_usage):
            result = bc.disk_usage()
        self.assertIn('C:\\: 120.0 GiB free of 500.0 GiB (76.0% used)', result)
        self.assertNotIn('D:\\', result)
        self.assertNotIn('E:\\', result)

    def test_disk_usage_handles_empty_partitions_and_errors(self):
        with patch.object(bc.psutil, 'disk_partitions', return_value=[]), \
                patch.object(bc.psutil, 'disk_usage', side_effect=OSError('Unavailable')):
            result = bc.disk_usage()
        self.assertIn('No readable disk drives', result)

    def test_internet_status_online_and_offline(self):
        with patch.object(bc.network_status, 'is_offline', return_value=False):
            self.assertIn('connected', bc.internet_status().lower())
        with patch.object(bc.network_status, 'is_offline', return_value=True):
            self.assertIn('offline', bc.internet_status().lower())

    def test_calculate_arithmetic_and_natural_language(self):
        self.assertEqual(bc.calculate('2 + 3 * 4'), 'The result is 14.')
        self.assertEqual(bc.calculate('(2 + 3) * 4'), 'The result is 20.')
        self.assertEqual(bc.calculate('10 / 4'), 'The result is 2.5.')
        self.assertEqual(bc.calculate('10 // 3'), 'The result is 3.')
        self.assertEqual(bc.calculate('10 % 3'), 'The result is 1.')
        self.assertEqual(bc.calculate('2 ** 10'), 'The result is 1024.')
        self.assertEqual(bc.calculate('-5 + +12'), 'The result is 7.')
        self.assertEqual(bc.calculate('15% of 200'), '15% of 200 is 30.')
        self.assertEqual(bc.calculate('25 percent of 80'), '25% of 80 is 20.')
        self.assertEqual(bc.calculate('square root of 144'), 'The square root of 144 is 12.')
        self.assertEqual(bc.calculate('sqrt(9 + 16)'), 'The square root of 25 is 5.')
        self.assertEqual(bc.calculate('7 plus 5'), 'The result is 12.')
        self.assertEqual(bc.calculate('20 minus 8'), 'The result is 12.')
        self.assertEqual(bc.calculate('6 times 7'), 'The result is 42.')
        self.assertEqual(bc.calculate('18 divided by 3'), 'The result is 6.')

    def test_calculate_edge_cases_and_safety_limits(self):
        self.assertIn('divide by zero', bc.calculate('5 / 0').lower())
        self.assertIn('divide by zero', bc.calculate('5 // 0').lower())
        self.assertIn('divide by zero', bc.calculate('5 % 0').lower())
        self.assertIn('exponent', bc.calculate('2 ** 1001').lower())
        self.assertIn('too large', bc.calculate('10 ** 200').lower())
        self.assertIn('negative', bc.calculate('square root of -9').lower())
        self.assertIn('not allowed', bc.calculate("os.system('calc')").lower())
        self.assertIn('could not safely', bc.calculate('True + 1').lower())
        self.assertIn('could not safely', bc.calculate('abs(-5)').lower())
        self.assertIn('too long', bc.calculate('1+' * 120 + '1').lower())

    def test_adjust_volume_up_down_and_clamping(self):
        mock_volume = MagicMock()
        mock_volume.GetMasterVolumeLevelScalar.return_value = 0.5
        mock_device = MagicMock(spec=['Activate'])
        with patch.object(bc.AudioUtilities, 'GetSpeakers', return_value=mock_device), \
                patch.object(bc.ctypes, 'cast', return_value=mock_volume):
            res_up = bc.adjust_volume({'direction': 'up', 'amount': 15})
            mock_device.Activate.assert_called_once()
            mock_volume.SetMasterVolumeLevelScalar.assert_called_with(0.65, None)
            self.assertIn('65%', res_up)

            mock_volume.GetMasterVolumeLevelScalar.return_value = 0.95
            res_clamp_high = bc.adjust_volume({'direction': 'up', 'amount': 20})
            mock_volume.SetMasterVolumeLevelScalar.assert_called_with(1.0, None)
            self.assertIn('100%', res_clamp_high)

            mock_volume.GetMasterVolumeLevelScalar.return_value = 0.05
            res_clamp_low = bc.adjust_volume({'direction': 'down', 'amount': 20})
            mock_volume.SetMasterVolumeLevelScalar.assert_called_with(0.0, None)
            self.assertIn('0%', res_clamp_low)

    def test_adjust_volume_endpoint_volume_wrapper(self):
        mock_volume = MagicMock()
        mock_volume.GetMasterVolumeLevelScalar.return_value = 0.4
        mock_device = SimpleNamespace(EndpointVolume=mock_volume)
        with patch.object(bc.AudioUtilities, 'GetSpeakers', return_value=mock_device), \
                patch.object(bc.ctypes, 'cast') as mock_cast:
            res = bc.adjust_volume({'direction': 'up', 'amount': 10})
        mock_cast.assert_not_called()
        mock_volume.SetMasterVolumeLevelScalar.assert_called_once_with(0.5, None)
        self.assertEqual(res, 'Volume turned up to 50%.')

    def test_nova_actions_volume_and_mute_endpoint_volume_and_legacy_fallback(self):
        mock_volume = MagicMock()
        mock_device_new = SimpleNamespace(EndpointVolume=mock_volume)
        with patch.object(na.AudioUtilities, 'GetSpeakers', return_value=mock_device_new), \
                patch.object(na, 'cast') as mock_cast:
            self.assertEqual(na.set_system_volume(50), 'Volume set to 50%.')
            mock_volume.SetMasterVolumeLevelScalar.assert_called_once_with(0.5, None)
            self.assertEqual(na.toggle_system_mute(True), 'System muted.')
            mock_volume.SetMute.assert_called_once_with(True, None)
            self.assertEqual(na.toggle_system_mute(False), 'System unmuted.')
            mock_cast.assert_not_called()

        mock_volume_legacy = MagicMock()
        mock_device_legacy = MagicMock(spec=['Activate'])
        with patch.object(na.AudioUtilities, 'GetSpeakers', return_value=mock_device_legacy), \
                patch.object(na, 'cast', return_value=mock_volume_legacy):
            self.assertEqual(na.set_system_volume(25), 'Volume set to 25%.')
            mock_device_legacy.Activate.assert_called_once()
            mock_volume_legacy.SetMasterVolumeLevelScalar.assert_called_once_with(0.25, None)
            self.assertEqual(na.toggle_system_mute(True), 'System muted.')
            mock_volume_legacy.SetMute.assert_called_once_with(True, None)

        self.assertIn('between 0 and 100', na.set_system_volume(150))

    def test_adjust_volume_rejects_invalid_amount(self):
        self.assertIn('between 1 and 100', bc.adjust_volume({'direction': 'up', 'amount': 0}))
        self.assertIn('between 1 and 100', bc.adjust_volume({'direction': 'down', 'amount': 101}))
        self.assertIn('up or down', bc.adjust_volume({'direction': 'sideways', 'amount': 10}))

    def test_take_screenshot_startfile_and_fallback(self):
        with patch.object(bc.os, 'startfile', create=True) as mock_start, \
                patch.object(bc.pyautogui, 'hotkey') as mock_hotkey:
            res = bc.take_screenshot()
        mock_start.assert_called_once_with('ms-screenclip:')
        mock_hotkey.assert_not_called()
        self.assertIn('screenshot', res.lower())

        with patch.object(bc.os, 'startfile', side_effect=OSError('unavailable'), create=True), \
                patch.object(bc.pyautogui, 'hotkey') as mock_hotkey:
            res = bc.take_screenshot()
        mock_hotkey.assert_called_once_with('win', 'shift', 's')
        self.assertIn('screenshot', res.lower())

    def test_window_control_allowlist_and_rejection(self):
        with patch.object(bc.pyautogui, 'hotkey') as mock_hotkey, \
                patch.object(bc.pyautogui, 'scroll') as mock_scroll:
            self.assertIn('desktop', bc.window_control('show_desktop').lower())
            mock_hotkey.assert_called_with('win', 'd')
            bc.window_control('minimize_window')
            mock_hotkey.assert_called_with('win', 'down')
            bc.window_control('maximize_window')
            mock_hotkey.assert_called_with('win', 'up')
            bc.window_control('switch_window')
            mock_hotkey.assert_called_with('alt', 'tab')
            bc.window_control('new_tab')
            mock_hotkey.assert_called_with('ctrl', 't')
            bc.window_control('close_tab')
            mock_hotkey.assert_called_with('ctrl', 'w')
            bc.window_control('refresh_page')
            mock_hotkey.assert_called_with('ctrl', 'r')
            bc.window_control('copy')
            mock_hotkey.assert_called_with('ctrl', 'c')
            bc.window_control('paste')
            mock_hotkey.assert_called_with('ctrl', 'v')
            bc.window_control('undo')
            mock_hotkey.assert_called_with('ctrl', 'z')
            bc.window_control('redo')
            mock_hotkey.assert_called_with('ctrl', 'y')
            bc.window_control('select_all')
            mock_hotkey.assert_called_with('ctrl', 'a')
            bc.window_control('scroll_up')
            mock_scroll.assert_called_with(500)
            bc.window_control('scroll_down')
            mock_scroll.assert_called_with(-500)

        with patch.object(bc.pyautogui, 'hotkey') as mock_hotkey:
            res = bc.window_control('alt_f4_destroy')
        mock_hotkey.assert_not_called()
        self.assertIn('not supported', res.lower())

    def test_lock_screen_calls_lock_workstation(self):
        mock_user32 = MagicMock()
        mock_user32.LockWorkStation.return_value = 1
        fake_windll = SimpleNamespace(user32=mock_user32)
        with patch.object(bc.ctypes, 'windll', fake_windll, create=True):
            res = bc.lock_screen()
        mock_user32.LockWorkStation.assert_called_once_with()
        self.assertEqual(res, 'Screen locked.')

    def test_small_talk_and_show_help(self):
        self.assertIn('hello', bc.small_talk('hi').lower())
        self.assertIn('nova', bc.small_talk('who are you').lower())
        self.assertIn('welcome', bc.small_talk('thank you').lower())
        self.assertIn('goodbye', bc.small_talk('bye').lower())
        self.assertIn('got it', bc.small_talk('ack').lower())

        help_text = bc.show_help()
        for keyword in ('open', 'close', 'search', 'volume', 'screenshot', 'battery',
                        'disk', 'memory', 'internet', 'reminders', 'timers', 'math',
                        'memories', 'learn', 'routines'):
            self.assertIn(keyword, help_text.lower())


class ParseBasicCommandTests(unittest.TestCase):
    def test_matches_basic_commands(self):
        cases = [
            ('what is the date', ('get_date', '')),
            ('NOVA, please tell me today\'s date?', ('get_date', '')),
            ('battery status', ('battery_status', '')),
            ('is my laptop charging?', ('battery_status', '')),
            ('system status', ('system_status', '')),
            ('check cpu usage', ('system_status', '')),
            ('disk usage', ('disk_usage', '')),
            ('how much disk space is left', ('disk_usage', '')),
            ('am i online?', ('internet_status', '')),
            ('check internet connection', ('internet_status', '')),
            ('calculate 12 * 8', ('calculate', '12 * 8')),
            ('what is 15% of 200?', ('calculate', '15% of 200')),
            ('square root of 81', ('calculate', 'square root of 81')),
            ('2 ** 8', ('calculate', '2 ** 8')),
            ('7 plus 5', ('calculate', '7 plus 5')),
            ('volume up', ('adjust_volume', {'direction': 'up', 'amount': 10})),
            ('turn down the volume by 25%', ('adjust_volume', {'direction': 'down', 'amount': 25})),
            ('increase volume 15', ('adjust_volume', {'direction': 'up', 'amount': 15})),
            ('louder', ('adjust_volume', {'direction': 'up', 'amount': 10})),
            ('take a screenshot', ('take_screenshot', '')),
            ('show desktop', ('window_control', 'show_desktop')),
            ('minimize window', ('window_control', 'minimize_window')),
            ('maximize window', ('window_control', 'maximize_window')),
            ('switch window', ('window_control', 'switch_window')),
            ('new tab', ('window_control', 'new_tab')),
            ('close tab', ('window_control', 'close_tab')),
            ('refresh page', ('window_control', 'refresh_page')),
            ('scroll down', ('window_control', 'scroll_down')),
            ('select all', ('window_control', 'select_all')),
            ('lock screen', ('lock_screen', '')),
            ('hi', ('small_talk', 'hi')),
            ('good morning', ('small_talk', 'good morning')),
            ('what is your name', ('small_talk', 'what is your name')),
            ('thank you', ('small_talk', 'thank you')),
            ('goodbye', ('small_talk', 'goodbye')),
            ('Bye folks.', ('small_talk', 'bye')),
            ('goodbye folks', ('small_talk', 'goodbye')),
            ('see ya', ('small_talk', 'bye')),
            ('ok bye', ('small_talk', 'bye')),
            ('catch you later', ('small_talk', 'bye')),
            ('talk soon', ('small_talk', 'bye')),
            ('ok', ('small_talk', 'ack')),
            ('okay', ('small_talk', 'ack')),
            ('cool', ('small_talk', 'ack')),
            ('nice', ('small_talk', 'ack')),
            ('great', ('small_talk', 'ack')),
            ('awesome', ('small_talk', 'ack')),
            ('got it', ('small_talk', 'ack')),
            ('sounds good', ('small_talk', 'ack')),
            ('no problem', ('small_talk', 'ack')),
            ('help', ('show_help', '')),
            ('what can you do?', ('show_help', '')),
        ]
        for message, expected in cases:
            with self.subTest(message=message):
                self.assertEqual(bc.parse_basic_command(message), expected)

    def test_does_not_hijack_existing_or_unsafe_commands(self):
        non_basic = [
            'open notepad',
            'open chrome',
            'open github',
            'open settings',
            'open wifi',
            'open downloads',
            'close notepad',
            'close chrome',
            'quit firefox',
            'search Google for python',
            'search YouTube for jazz',
            'remind me in 10 minutes to stretch',
            'remember that my dog is Max',
            'forget that my dog is Max',
            'learn about black holes',
            'set volume to 50',
            'set volume 50%',
            'mute',
            'unmute',
            'play',
            'pause',
            'next',
            'previous',
            'stop',
            'check memory',
            'show reminders',
            'show my memories',
            'what time is it',
            'yes confirm',
            'no cancel',
            'never mind',
            'retrain command model',
            '2 + 2; os.system("calc")',
            'powershell -Command Get-Process',
            'calculate 2 + 2 && del /q *',
        ]
        for message in non_basic:
            with self.subTest(message=message):
                self.assertIsNone(bc.parse_basic_command(message))


if __name__ == '__main__':
    unittest.main()
