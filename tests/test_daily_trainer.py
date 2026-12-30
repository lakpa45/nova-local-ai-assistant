from pathlib import Path
import sqlite3
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from command_processor import CommandProcessor
from daily_trainer import DailyTrainer
from knowledge_manager import KnowledgeManager
from nova_actions import ActionExecutor
from training.train_model import load_examples


class DailyTrainerTests(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(':memory:', check_same_thread=False)
        self.addCleanup(self.db.close)
        self.classifier = Mock()

    def test_records_safe_unique_phrases_and_counts_repeats(self):
        trainer = DailyTrainer(self.db, db_path=':memory:', classifier=self.classifier,
                               min_new_examples=10, async_retrain=False)
        self.assertTrue(trainer.record('pull up my favorite music player', 'open_app',
                                       source='llm', response='Opening Spotify.'))
        # Repeat increments hit count without duplicating or flipping label.
        self.assertFalse(trainer.record('Pull up my favorite music player!', 'search_web',
                                        source='llm', response='Searching...'))
        row = self.db.execute(
            'SELECT phrase, intent, hits, trained FROM daily_training_examples'
        ).fetchone()
        self.assertEqual(row, ('pull up my favorite music player', 'open_app', 2, 0))

    def test_rejects_unsafe_failed_seed_and_non_teachable_inputs(self):
        trainer = DailyTrainer(self.db, db_path=':memory:', min_new_examples=1, async_retrain=False)
        self.assertFalse(trainer.record('Open Spotify', 'open_app', response='Opening Spotify.'))  # seed
        self.assertFalse(trainer.record('powershell Remove-Item x', 'open_app', response='ok'))  # unsafe
        self.assertFalse(trainer.record('open ghostapp', 'open_app', response='Action rejected: open_app.'))
        self.assertFalse(trainer.record('confirm', 'confirm_action', response='ok'))
        self.assertFalse(trainer.record('lock screen', 'lock_screen', response='ok'))
        self.assertFalse(trainer.record('hi', 'open_app', response='ok'))  # too short
        self.assertEqual(trainer.stats()['total_daily'], 0)

    def test_auto_retrains_on_threshold_and_respects_cooldown(self):
        now = [100.0]
        train_fn = Mock(return_value={'examples': 185, 'training_accuracy': 0.985})
        trainer = DailyTrainer(
            self.db,
            db_path='fake_path.db',
            classifier=self.classifier,
            min_new_examples=2,
            cooldown_seconds=300,
            clock=lambda: now[0],
            train_fn=train_fn,
            async_retrain=False,
        )
        trainer.record('bring up slack workspace', 'open_app', response='Opening Slack.')
        train_fn.assert_not_called()
        trainer.record('fire up notion notes', 'open_app', response='Opening Notion.')
        train_fn.assert_called_once()
        self.classifier.reload.assert_called_once()
        stats = trainer.stats()
        self.assertEqual(stats['pending_daily'], 0)
        self.assertEqual(stats['last_example_count'], '185')
        self.assertEqual(stats['last_accuracy'], '98.5%')

        # Inside cooldown window: accumulates without retraining immediately.
        now[0] = 200.0
        trainer.record('bring up brave browser', 'open_app', response='Opening Brave.')
        trainer.record('launch pycharm ide', 'open_app', response='Opening PyCharm.')
        train_fn.assert_called_once()
        self.assertEqual(trainer.stats()['pending_daily'], 2)

        # Past cooldown window: next new phrase triggers retrain.
        now[0] = 450.0
        trainer.record('start figma desktop', 'open_app', response='Opening Figma.')
        self.assertEqual(train_fn.call_count, 2)
        self.assertEqual(trainer.stats()['pending_daily'], 0)

    def test_pause_and_resume_persist_in_db(self):
        trainer = DailyTrainer(self.db, db_path='fake.db', min_new_examples=1,
                               train_fn=Mock(return_value={'examples': 10}), async_retrain=False)
        self.assertIn('paused', trainer.set_enabled(False))
        reopened = DailyTrainer(self.db, db_path='fake.db', min_new_examples=1,
                                train_fn=Mock(return_value={'examples': 10}), async_retrain=False)
        self.assertFalse(reopened.enabled)
        self.assertIn('resumed', reopened.set_enabled(True))
        self.assertTrue(reopened.enabled)

    def test_load_examples_includes_daily_training_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            db_path = Path(directory) / 'nova.db'
            conn = sqlite3.connect(db_path)
            try:
                trainer = DailyTrainer(conn, db_path=db_path, min_new_examples=50, async_retrain=False)
                trainer.record('bring up telegram chat', 'open_app', response='Opening Telegram.')
                # Inject an unapproved intent row directly to verify load_examples ignores it.
                with conn:
                    conn.execute(
                        "INSERT INTO daily_training_examples(phrase, phrase_norm, intent) "
                        "VALUES('run evil', 'run evil', 'arbitrary_shell')"
                    )
                examples = load_examples(db_path=db_path)
                self.assertIn(('bring up telegram chat', 'open_app'), examples)
                self.assertNotIn(('run evil', 'arbitrary_shell'), examples)
            finally:
                conn.close()

    def test_command_processor_status_pause_resume_and_llm_capture(self):
        open_mock = Mock(return_value='Opening Slack.')
        app = SimpleNamespace(
            actions=ActionExecutor({'auto_approve': ['open_app']}, {'open_app': open_mock}),
            handle_builtin_command=Mock(return_value='ok'),
            save_reminder=Mock(),
            database_path=':memory:',
        )
        processor = CommandProcessor(app, KnowledgeManager(self.db))
        processor.classifier = Mock()
        processor.classifier.predict.return_value = {'intent': 'unknown', 'confidence': 0.0}
        with patch('config.ENABLE_LOCAL_LLM', True), patch(
            'optional_llm.interpret_command',
            return_value={'intent': 'open_app', 'values': {'target': 'Slack'}},
        ):
            self.assertEqual(processor.handle('pull up my team chat'), 'Opening Slack.')
        status = processor.handle('training status')
        self.assertIn('pull up my team chat', status)
        self.assertIn('open_app', status)
        self.assertIn('paused', processor.handle('pause auto training'))
        self.assertIn('resumed', processor.handle('resume auto training'))

    def test_never_auto_trains_on_memory_db(self):
        trainer = DailyTrainer(self.db, db_path=':memory:', min_new_examples=1, async_retrain=False)
        self.assertTrue(trainer.record('bring up slack now', 'open_app', response='Opening Slack.'))
        self.assertFalse(trainer.maybe_retrain())
        self.assertEqual(trainer.stats()['pending_daily'], 1)


if __name__ == '__main__':
    unittest.main()
