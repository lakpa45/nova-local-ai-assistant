from types import SimpleNamespace
import unittest
from unittest.mock import patch

import memory_monitor


class MemoryMonitorTests(unittest.TestCase):
    def test_report_identifies_large_process_and_service(self):
        system_memory = SimpleNamespace(total=16 * memory_monitor.GIB,
                                        used=12 * memory_monitor.GIB,
                                        percent=75.0)
        processes = [
            SimpleNamespace(info={'pid': 42, 'name': 'servicehost.exe',
                                  'memory_info': SimpleNamespace(rss=1024 * memory_monitor.MIB)}),
            SimpleNamespace(info={'pid': 7, 'name': 'small-app.exe',
                                  'memory_info': SimpleNamespace(rss=100 * memory_monitor.MIB)}),
        ]
        service = SimpleNamespace(as_dict=lambda: {
            'pid': 42, 'name': 'ExampleService', 'display_name': 'Example Service'
        })
        with patch.object(memory_monitor.psutil, 'virtual_memory', return_value=system_memory), \
                patch.object(memory_monitor.psutil, 'process_iter', return_value=processes), \
                patch.object(memory_monitor.psutil, 'win_service_iter', return_value=[service], create=True):
            report = memory_monitor.get_memory_report()
        self.assertIn('Memory in use: 75.0%', report)
        self.assertIn('servicehost.exe (PID 42): 1024 MiB', report)
        self.assertIn('services: Example Service', report)
        self.assertNotIn('small-app.exe (PID 7)', report)

    def test_no_high_processes_still_shows_largest_process(self):
        system_memory = SimpleNamespace(total=8 * memory_monitor.GIB,
                                        used=2 * memory_monitor.GIB,
                                        percent=25.0)
        processes = [SimpleNamespace(info={
            'pid': 8, 'name': 'desktop.exe',
            'memory_info': SimpleNamespace(rss=200 * memory_monitor.MIB),
        })]
        with patch.object(memory_monitor.psutil, 'virtual_memory', return_value=system_memory), \
                patch.object(memory_monitor.psutil, 'process_iter', return_value=processes), \
                patch.object(memory_monitor.psutil, 'win_service_iter', return_value=[], create=True):
            report = memory_monitor.get_memory_report()
        self.assertIn('No process is above the high-usage threshold', report)
        self.assertIn('desktop.exe (PID 8)', report)


if __name__ == '__main__':
    unittest.main()
