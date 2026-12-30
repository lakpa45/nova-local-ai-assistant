"""Safe continuous learning from daily command use.

Records validated, non-sensitive command examples during normal operation and
triggers debounced background retraining of the local PyTorch intent classifier
once enough new unique phrases accumulate.

Never executes user text, never trains on unsafe/shell input, and never writes
to model artifacts when running against an in-memory database (tests/smoke).
"""
from datetime import datetime
import json
from pathlib import Path
import threading
import time

import config
from action_registry import TEACHABLE_INTENTS
from command_parser import phrase as normalize_phrase, unsafe_command

_MIN_PHRASE_LEN = 3
_MAX_PHRASE_LEN = 200
_FAILURE_PREFIXES = (
    'action rejected',
    'action cancelled',
    'please ',
    'i could not ',
    'i cannot ',
    'i recognized ',
    'unknown application',
    'cannot close protected',
    'give a ',
    'choose ',
    'specify ',
    'that window control',
    'raw programs',
    'the confirmation expired',
    'there is no pending',
)


def _is_successful_response(response):
    if not isinstance(response, str):
        return False
    lower = response.strip().lower()
    if not lower:
        return False
    return not lower.startswith(_FAILURE_PREFIXES)


def _load_seed_phrases(data_path):
    """Return normalized seed phrases and allowed intents from training_data.json."""
    try:
        data = json.loads(Path(data_path).read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return set(), set()
    seeds = set()
    for phrases in data.values():
        if isinstance(phrases, list):
            for text in phrases:
                norm = normalize_phrase(text)
                if norm:
                    seeds.add(norm)
    return seeds, set(data.keys())


def _is_memory_db(db_path):
    return db_path is None or str(db_path).strip() == ':memory:'


class DailyTrainer:
    def __init__(
        self,
        connection,
        lock=None,
        db_path=None,
        classifier=None,
        data_path=config.TRAINING_DATA,
        model_dir=config.MODEL_DIR,
        enabled=None,
        min_new_examples=None,
        cooldown_seconds=None,
        clock=time.monotonic,
        train_fn=None,
        async_retrain=True,
    ):
        self.db = connection
        self.lock = lock if lock is not None else threading.RLock()
        self.db_path = db_path
        self.classifier = classifier
        self.data_path = Path(data_path)
        self.model_dir = Path(model_dir)
        self.enabled = config.ENABLE_AUTO_TRAINING if enabled is None else bool(enabled)
        self.min_new_examples = (
            config.AUTO_TRAIN_MIN_EXAMPLES if min_new_examples is None else max(1, int(min_new_examples))
        )
        self.cooldown_seconds = (
            config.AUTO_TRAIN_COOLDOWN_SECONDS if cooldown_seconds is None else max(0, float(cooldown_seconds))
        )
        self.clock = clock
        self._train_fn = train_fn
        self._async_retrain = bool(async_retrain)
        self._train_lock = threading.Lock()
        self._training = False
        self._last_train_monotonic = None
        self._stopping = False
        self._seed_phrases, self._allowed_intents = _load_seed_phrases(self.data_path)
        self._migrate()
        self._restore_enabled_flag()

    def _migrate(self):
        with self.lock, self.db:
            self.db.execute('''CREATE TABLE IF NOT EXISTS daily_training_examples (
                example_id INTEGER PRIMARY KEY AUTOINCREMENT,
                phrase TEXT NOT NULL,
                phrase_norm TEXT NOT NULL UNIQUE,
                intent TEXT NOT NULL,
                source TEXT NOT NULL DEFAULT 'usage',
                hits INTEGER NOT NULL DEFAULT 1,
                trained INTEGER NOT NULL DEFAULT 0,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                last_seen TEXT DEFAULT CURRENT_TIMESTAMP
            )''')
            self.db.execute('''CREATE TABLE IF NOT EXISTS daily_training_meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            )''')

    def _get_meta(self, key, default=None):
        with self.lock:
            row = self.db.execute('SELECT value FROM daily_training_meta WHERE key=?', (key,)).fetchone()
        return row[0] if row else default

    def _set_meta(self, key, value):
        with self.lock, self.db:
            self.db.execute(
                'INSERT INTO daily_training_meta(key, value) VALUES(?, ?) '
                'ON CONFLICT(key) DO UPDATE SET value=excluded.value',
                (key, str(value)),
            )

    def _restore_enabled_flag(self):
        saved = self._get_meta('auto_train_enabled')
        if saved in {'0', '1'}:
            self.enabled = saved == '1'

    def set_enabled(self, enabled):
        self.enabled = bool(enabled)
        self._set_meta('auto_train_enabled', '1' if self.enabled else '0')
        if self.enabled:
            return (
                f'Daily auto-training resumed. It retrains after '
                f'{self.min_new_examples} new unique phrases.'
            )
        return 'Daily auto-training paused. Phrases are still not auto-trained until resumed.'

    def shutdown(self):
        self._stopping = True

    def record(self, text, intent, source='usage', response=None):
        """Record a validated daily-use phrase and trigger background training if due.

        Returns True when a new unique example was stored, False otherwise.
        """
        if self._stopping or not isinstance(text, str) or not isinstance(intent, str):
            return False
        if intent not in TEACHABLE_INTENTS or intent not in self._allowed_intents:
            return False
        if response is not None and not _is_successful_response(response):
            return False
        cleaned = text.strip()
        if not (_MIN_PHRASE_LEN <= len(cleaned) <= _MAX_PHRASE_LEN):
            return False
        if unsafe_command(cleaned):
            return False
        norm = normalize_phrase(cleaned)
        if not norm or len(norm) < _MIN_PHRASE_LEN:
            return False
        if norm in self._seed_phrases:
            return False

        is_new = False
        now_iso = datetime.now().isoformat(timespec='seconds')
        with self.lock, self.db:
            existing = self.db.execute(
                'SELECT example_id, intent FROM daily_training_examples WHERE phrase_norm=?',
                (norm,),
            ).fetchone()
            if existing is not None:
                # Never silently flip an existing phrase's intent label.
                self.db.execute(
                    'UPDATE daily_training_examples SET hits = hits + 1, last_seen = ? WHERE example_id = ?',
                    (now_iso, existing[0]),
                )
            else:
                self.db.execute(
                    'INSERT INTO daily_training_examples(phrase, phrase_norm, intent, source, created_at, last_seen) '
                    'VALUES(?, ?, ?, ?, ?, ?)',
                    (cleaned, norm, intent, str(source)[:32], now_iso, now_iso),
                )
                is_new = True

        if is_new and self.enabled:
            self.maybe_retrain()
        return is_new

    def maybe_retrain(self, force=False):
        """Start retraining if enough new examples accumulated and cooldown elapsed."""
        if self._stopping:
            return False
        if _is_memory_db(self.db_path) and self._train_fn is None:
            return False
        if not force and not self.enabled:
            return False
        pending = self.pending_count()
        if not force and pending < self.min_new_examples:
            return False
        now = self.clock()
        if (
            not force
            and self._last_train_monotonic is not None
            and now - self._last_train_monotonic < self.cooldown_seconds
        ):
            return False
        if not self._train_lock.acquire(blocking=False):
            return False
        self._training = True
        self._last_train_monotonic = now

        if self._async_retrain:
            worker = threading.Thread(target=self._run_retrain, daemon=True)
            worker.start()
            return True
        self._run_retrain()
        return True

    def _run_retrain(self):
        try:
            with self.lock:
                trained_ids = [
                    row[0]
                    for row in self.db.execute(
                        'SELECT example_id FROM daily_training_examples WHERE trained=0'
                    ).fetchall()
                ]
            if self._train_fn is not None:
                result = self._train_fn(
                    data_path=self.data_path,
                    model_dir=self.model_dir,
                    db_path=self.db_path,
                )
            else:
                from training.train_model import train
                result = train(
                    data_path=self.data_path,
                    model_dir=self.model_dir,
                    db_path=self.db_path,
                )
            if self.classifier is not None:
                self.classifier.reload()
            now_iso = datetime.now().isoformat(timespec='seconds')
            with self.lock, self.db:
                if trained_ids:
                    placeholders = ','.join('?' for _ in trained_ids)
                    self.db.execute(
                        f'UPDATE daily_training_examples SET trained=1 WHERE example_id IN ({placeholders})',
                        trained_ids,
                    )
                self.db.execute(
                    'INSERT INTO daily_training_meta(key, value) VALUES(?, ?) '
                    'ON CONFLICT(key) DO UPDATE SET value=excluded.value',
                    ('last_trained_at', now_iso),
                )
                self.db.execute(
                    'INSERT INTO daily_training_meta(key, value) VALUES(?, ?) '
                    'ON CONFLICT(key) DO UPDATE SET value=excluded.value',
                    ('last_example_count', str(result.get('examples', 0))),
                )
                accuracy = result.get('training_accuracy')
                if accuracy is not None:
                    self.db.execute(
                        'INSERT INTO daily_training_meta(key, value) VALUES(?, ?) '
                        'ON CONFLICT(key) DO UPDATE SET value=excluded.value',
                        ('last_accuracy', f'{float(accuracy) * 100:.1f}%'),
                    )
        except Exception as error:
            print(f'Daily auto-training error: {error}')
        finally:
            self._training = False
            self._train_lock.release()

    def pending_count(self):
        with self.lock:
            row = self.db.execute(
                'SELECT COUNT(*) FROM daily_training_examples WHERE trained=0'
            ).fetchone()
        return int(row[0]) if row else 0

    def stats(self):
        with self.lock:
            total = self.db.execute('SELECT COUNT(*) FROM daily_training_examples').fetchone()[0]
            pending = self.db.execute(
                'SELECT COUNT(*) FROM daily_training_examples WHERE trained=0'
            ).fetchone()[0]
            confirmed = self.db.execute(
                "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name='command_examples'"
            ).fetchone()
            taught = 0
            if confirmed and confirmed[0]:
                taught = self.db.execute(
                    'SELECT COUNT(*) FROM command_examples WHERE confirmed=1'
                ).fetchone()[0]
            recent = self.db.execute(
                'SELECT phrase, intent, source, hits FROM daily_training_examples '
                'ORDER BY example_id DESC LIMIT 5'
            ).fetchall()
        return {
            'enabled': self.enabled,
            'training': self._training,
            'total_daily': int(total),
            'pending_daily': int(pending),
            'taught_confirmed': int(taught),
            'min_new_examples': self.min_new_examples,
            'cooldown_seconds': self.cooldown_seconds,
            'last_trained_at': self._get_meta('last_trained_at', 'never'),
            'last_example_count': self._get_meta('last_example_count', 'n/a'),
            'last_accuracy': self._get_meta('last_accuracy', 'n/a'),
            'recent': recent,
        }

    def format_status(self):
        info = self.stats()
        state = 'on' if info['enabled'] else 'paused'
        if info['training']:
            state += ' (retraining now)'
        lines = [
            f'Daily auto-training: {state}.',
            f'Captured daily phrases: {info["total_daily"]} '
            f'({info["pending_daily"]} pending / retrains every {info["min_new_examples"]}).',
            f'Explicitly taught confirmed phrases: {info["taught_confirmed"]}.',
            f'Last retrain: {info["last_trained_at"]} '
            f'(examples: {info["last_example_count"]}, accuracy: {info["last_accuracy"]}).',
        ]
        if info['recent']:
            lines.append('Recent daily phrases:')
            for phrase_text, intent, source, hits in info['recent']:
                lines.append(f'- "{phrase_text}" -> {intent} ({source}, used {hits}x)')
        else:
            lines.append('No new daily phrases captured yet — use NOVA normally to train it.')
        return '\n'.join(lines)
