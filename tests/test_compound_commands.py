import sqlite3
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from command_processor import CommandProcessor
from knowledge_manager import KnowledgeManager
from nova_actions import ActionExecutor


class CompoundCommandTests(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(':memory:')
        self.addCleanup(self.db.close)
        self.open_app = Mock(side_effect=lambda t: f'Opening {t}.')
        self.search_web = Mock(side_effect=lambda t: f'Searching {t}.')
        self.app = SimpleNamespace(
            actions=ActionExecutor(
                {'auto_approve': ['open_app', 'open_website', 'search_web']},
                {'open_app': self.open_app, 'search_web': self.search_web},
            ),
            handle_builtin_command=Mock(return_value='ok'),
            save_reminder=Mock(),
            database_path=':memory:',
        )
        self.processor = CommandProcessor(self.app, KnowledgeManager(self.db))

    def test_open_firefox_and_search_youtube_from_screenshot(self):
        with patch('command_processor.webbrowser.open', return_value=True) as browser, \
             patch('command_processor.network_status.is_offline', return_value=False):
            reply = self.processor.handle('Open Firefox and search YouTube.')
        self.assertIn('Opening Firefox.', reply)
        self.assertIn('Opening youtube.', reply)
        self.open_app.assert_called_once_with('Firefox')
        browser.assert_called_once_with('https://www.youtube.com')

    def test_bare_firefox_and_search_google_from_screenshot(self):
        with patch('command_processor.webbrowser.open', return_value=True) as browser, \
             patch('command_processor.network_status.is_offline', return_value=False):
            reply = self.processor.handle('Firefox and search Google.')
        self.assertIn('Opening Firefox.', reply)
        self.assertIn('Opening google.', reply)
        self.open_app.assert_called_once_with('Firefox')
        browser.assert_called_once_with('https://www.google.com')

    def test_open_firefox_and_search_youtube_with_query(self):
        reply = self.processor.handle('Open Firefox and search YouTube for Python tutorials.')
        self.assertIn('Opening Firefox.', reply)
        self.assertIn('Searching youtube for Python tutorials.', reply)
        self.open_app.assert_called_once_with('Firefox')
        self.search_web.assert_called_once_with('youtube for Python tutorials')

    def test_strips_trailing_period_on_single_open(self):
        reply = self.processor.handle('Open Firefox.')
        self.assertEqual(reply, 'Opening Firefox.')
        self.open_app.assert_called_once_with('Firefox')

    def test_bare_search_google_opens_google(self):
        with patch('command_processor.webbrowser.open', return_value=True) as browser, \
             patch('command_processor.network_status.is_offline', return_value=False):
            reply = self.processor.handle('Search Google.')
        self.assertEqual(reply, 'Opening google.')
        browser.assert_called_once_with('https://www.google.com')

    def test_does_not_split_search_query_with_and(self):
        reply = self.processor.handle('Search Google for cats and dogs')
        self.assertEqual(reply, 'Searching google for cats and dogs.')
        self.search_web.assert_called_once_with('google for cats and dogs')

    def test_does_not_split_settings_name_with_and(self):
        reply = self.processor.handle('Open date and time settings.')
        self.assertEqual(reply, 'Opening date and time.')
        self.open_app.assert_called_once_with('date and time')

    def test_compound_stops_at_confirmation_and_never_bypasses_safety(self):
        close_app = Mock(return_value='Closed notepad.')
        app = SimpleNamespace(
            actions=ActionExecutor(
                {
                    'auto_approve': ['open_app', 'open_website', 'search_web'],
                    'require_confirmation': ['close_app'],
                },
                {'open_app': self.open_app, 'close_app': close_app, 'search_web': self.search_web},
            ),
            handle_builtin_command=Mock(return_value='ok'),
            save_reminder=Mock(),
            database_path=':memory:',
        )
        processor = CommandProcessor(app, KnowledgeManager(self.db))
        reply = processor.handle('Open Firefox and close notepad')
        self.assertIn('Opening Firefox.', reply)
        self.assertIn('yes confirm', reply.lower())
        self.open_app.assert_called_once_with('Firefox')
        close_app.assert_not_called()
        self.assertEqual(app.actions.pending, {'action': 'close_app', 'target': 'notepad'})


if __name__ == '__main__':
    unittest.main()
