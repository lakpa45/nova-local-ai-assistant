"""Shared voice/text pipeline: classify, extract, validate, dispatch."""
import network_status
from datetime import datetime, timedelta
import json
import threading
import time
import re
import webbrowser
from urllib.parse import quote_plus
import config
import open_resolver
import optional_llm
from action_registry import Action, SUPPORTED_INTENTS, TEACHABLE_INTENTS, extend_registry
from basic_commands import (BASIC_PROMPTS, WINDOW_SHORTCUTS,
                            get_basic_handlers, parse_basic_command)
from command_parser import clean, extract, phrase, unsafe_command
from command_teaching import CommandTeacher
from daily_trainer import DailyTrainer
from topic_learning import TopicLearning
from intent_classifier import IntentClassifier
from nova_actions import (parse_command, CONFIRM_PHRASES, CANCEL_PHRASES,
                          media_control, set_system_volume, toggle_system_mute)
from memory_monitor import get_memory_report
import semantic_matcher
import unknown_lookup
from web_research import BrowserResearch, browser_command

WEBSITES = open_resolver.WEBSITE_ALIASES
_EXACT_OPEN_KEYS = (
    set(open_resolver.APP_ALIASES)
    | set(open_resolver.WEBSITE_ALIASES)
    | set(open_resolver.WINDOWS_SETTINGS)
    | set(open_resolver.BUILTIN_TOOLS)
    | set(open_resolver.USER_FOLDERS)
)


def _is_known_open_target(target):
    key = open_resolver.normalize_target(target)
    return key in _EXACT_OPEN_KEYS or bool(open_resolver.valid_website_url(target))
_MEDIA_STOP_PHRASES = {
    'stop music', 'stop the music', 'stop media', 'stop the media',
    'stop song', 'stop the song', 'stop track', 'stop the track',
}
_TAB_CLOSE_PHRASES = {'close tab', 'close this tab', 'close the tab', 'close current tab'}
_TEACH_TRIGGER_PHRASES = {
    'teach command', 'teach a command', 'teach this command',
    'teach you a command', 'teach new command',
}
_TEACH_ESCAPE_PREFIXES = (
    'open ', 'launch ', 'start ', 'close ', 'battery', 'system status',
    'what time', 'what is the date',
)
_TEACH_ESCAPE_PHRASES = {
    'help', 'show help', 'commands', 'time', 'date', 'battery',
    'battery status', 'system status', 'what time', 'what time is it',
    'what is the date',
}
_TIMER_RE = re.compile(
    r'(?:(?:set|start)\s+(?:a\s+)?timer|timer)\s+for\s+(\d+)\s*'
    r'(seconds?|secs?|minutes?|mins?|hours?|hrs?)(?:\s+(?:to|for)\s+(.+))?',
    re.I,
)
_BARE_SEARCH_RE = re.compile(r'search\s+(google|youtube|the web)', re.I)
_COMPOUND_SKIP_PREFIXES = (
    'remember', 'forget', 'learn', 'remind', 'search', 'google',
    'look up', 'find information', 'research', 'browse', 'summarize',
    'summarise', 'calculate', 'what is', 'what are', 'set a timer', 'start a timer',
)
_COMPOUND_ACTION_PREFIX = re.compile(
    r'^(?:open|launch|start|close|quit|exit|visit|go to|search|google|'
    r'play|pause|next|skip|previous|prev|stop|mute|unmute|set volume|'
    r'volume up|volume down|increase volume|decrease volume|turn (?:up|down)|'
    r'take (?:a )?screenshot|screenshot|show|check|list|get|battery|system|'
    r'disk|internet|memory|help|new tab|close tab|refresh)\b|'
    r'^(?:time|date|what(?:\x27s| is) the (?:time|date))$',
    re.I,
)
_COMPOUND_SPLIT_RE = re.compile(r'\s+(?:and\s+then|then|and)\s+|,\s+then\s+', re.I)


def _parse_timer_command(message):
    if not isinstance(message, str) or unsafe_command(message):
        return None
    found = _TIMER_RE.fullmatch(clean(message))
    if not found:
        return None
    delay = int(found.group(1))
    raw_unit = found.group(2).lower()
    if raw_unit.startswith('sec'):
        unit = 'second' if delay == 1 else 'seconds'
    elif raw_unit.startswith('min'):
        unit = 'minute' if delay == 1 else 'minutes'
    else:
        unit = 'hour' if delay == 1 else 'hours'
    task = (found.group(3) or '').strip() or 'Timer'
    return {'reminder': task, 'delay': delay, 'unit': unit}


def website_url(target):
    if not isinstance(target, str):
        return None
    key = open_resolver.normalize_target(target)
    if key in WEBSITES:
        return WEBSITES[key]
    return open_resolver.valid_website_url(target)


class CommandProcessor:
    def __init__(self, app, knowledge, classifier=None):
        self.app, self.knowledge = app, knowledge
        self.executor = app.actions
        self.classifier = classifier if classifier is not None else IntentClassifier()
        self.lock = threading.RLock()
        self.awaiting_target = None
        self.browser = BrowserResearch(config.NOVA_SCREENSHOT_DIR, config.NOVA_BROWSER_HEADLESS,
                                       config.NOVA_BROWSER_CHANNEL, config.NOVA_BROWSER_ENGINE)
        self.topic_learning = TopicLearning(self.executor, knowledge)
        self.teacher = CommandTeacher(self.executor, knowledge)
        self._routines_cache_key = None
        self._routines_cache = {}
        self.daily_trainer = DailyTrainer(
            knowledge.db,
            lock=knowledge.lock,
            db_path=getattr(app, 'database_path', None),
            classifier=self.classifier,
        )
        extend_registry(self.executor, {
            'open_website': self.open_website,
            'set_reminder': self.set_reminder,
            'get_time': lambda _: app.handle_builtin_command('time'),
            'get_weather': self.get_weather,
            'remember_information': lambda data: app.handle_builtin_command('remember that ' + data['content']),
            'recall_information': self.recall,
            'list_learned_topics': lambda _: ', '.join(knowledge.topics()) or 'No learned topics yet.',
            'retrain_model': self.retrain,
            'set_volume': set_system_volume,
            'toggle_mute': toggle_system_mute,
            'media_control': media_control,
            'memory_report': lambda _: get_memory_report(),
            **get_basic_handlers(),
        }, prompts=BASIC_PROMPTS)

    def handle(self, message, cancellation=None):
        with self.lock:
            return self._handle(message, cancellation)

    def _split_compound_command(self, message):
        """Split safe multi-action commands like 'Open Firefox and search YouTube.'"""
        text = clean(message)
        if not text or unsafe_command(text):
            return None
        lower = text.lower()
        if lower.startswith(_COMPOUND_SKIP_PREFIXES):
            return None
        # Never split known open targets that contain "and" (e.g. "open date and time settings").
        open_match = re.fullmatch(r'(?:open|launch|start)\s+(.+)', text, re.I)
        if open_match and _is_known_open_target(open_match.group(1).rstrip('.!?').strip()):
            return None
        raw_parts = [part.strip().rstrip('.!?').strip() for part in _COMPOUND_SPLIT_RE.split(text)]
        raw_parts = [part for part in raw_parts if part]
        if len(raw_parts) < 2 or len(raw_parts) > 4:
            return None
        normalized_parts = []
        for idx, part in enumerate(raw_parts):
            if _COMPOUND_ACTION_PREFIX.match(part):
                normalized_parts.append(part)
            elif idx == 0 and _is_known_open_target(part):
                # Handles Whisper dropping leading "open", e.g. "Firefox and search Google."
                normalized_parts.append(f'open {part}')
            else:
                return None
        # Do not split names like "Open date and time settings" (second clause must be a real command).
        return normalized_parts

    def _handle_bare_search(self, message):
        """Handle 'search Google' / 'search YouTube' with no query by opening the site."""
        match = _BARE_SEARCH_RE.fullmatch(clean(message))
        if not match:
            return None
        site = match.group(1).lower()
        target = 'youtube' if site == 'youtube' else 'google'
        result = self.executor.execute(Action('open_website', target))
        self.daily_trainer.record(message, 'open_website', source='usage', response=result)
        return result

    def _handle(self, message, cancellation=None, _allow_compound=True):
        with self.lock:
            if cancellation is not None and cancellation.is_set():
                return None
            # 1. Check for Routines first (cached by mtime_ns + size)
            normalized = phrase(message)
            for routine_name, actions_data in self._load_routines().items():
                if routine_name.replace('_', ' ') in normalized:
                    action_list = [Action(a['action'], a['target']) for a in actions_data]
                    return self.executor.execute_routine(action_list)

            # Confirmation can never be inferred by the neural network.
            if self.executor.pending is not None or self.executor.expired:
                return self.executor.handle(message)
        if _allow_compound and not self.topic_learning.state and not self.teacher.state:
            parts = self._split_compound_command(message)
            if parts:
                replies = []
                for part in parts:
                    if cancellation is not None and cancellation.is_set():
                        break
                    reply = self._handle(part, cancellation, _allow_compound=False)
                    if reply:
                        replies.append(reply)
                    # Stop chaining if an action asked for confirmation or target clarification.
                    if self.executor.pending is not None or self.awaiting_target is not None:
                        break
                if replies:
                    return '\n'.join(replies)
        if not self.topic_learning.state and not self.teacher.state:
            browser_request = browser_command(message)
            if browser_request:
                action, target = browser_request
                result = self.browser.run(action, target, cancellation)
                if action == 'summarize' and result.startswith('Page:'):
                    return optional_llm.summarize_web(result, cancellation)
                return result
        closing = extract(message, 'close_app')
        if closing and not unsafe_command(message):
            target = closing.values['target']
            # Preserve stop music/media and close tab as non-app commands.
            if normalized not in _MEDIA_STOP_PHRASES and normalized not in _TAB_CLOSE_PHRASES:
                self.awaiting_target = None
                self.teacher.state = None
                return self.executor.execute(Action('close_app', target))
        memory_report = parse_command(message)
        if memory_report and memory_report.action == 'memory_report':
            return self.executor.execute(memory_report)
        if self.topic_learning.state:
            return self.executor.execute(Action('learn_topic', {'reply': message}))
        if self.teacher.state:
            if not self._should_escape_teacher(message, normalized):
                return self.teacher.handle(message)
            self.teacher.state = None
        visit = re.fullmatch(r'(?:open|visit|go to)\s+(.+)', clean(message), re.I)
        if visit and not unsafe_command(message):
            target = visit[1].rstrip('.!?')
            target = re.sub(r'(?<=\w)\s+dot\s+(?=\w)', '.', target, flags=re.I)
            if website_url(target):
                self.awaiting_target = None
                result = self.executor.execute(Action('open_website', target))
                self.daily_trainer.record(message, 'open_website', source='usage', response=result)
                return result
        if self.awaiting_target:
            intent, deadline = self.awaiting_target
            if normalized in CANCEL_PHRASES:
                self.awaiting_target = None
                return 'Action cancelled.'
            if time.monotonic() >= deadline:
                self.awaiting_target = None
                return 'The command expired. Please give it again.'
            if unsafe_command(message) or not message.strip():
                return 'Give only an application name, or say cancel.'
            self.awaiting_target = None
            return self.executor.execute(Action(intent, message.strip()))
        if normalized in CONFIRM_PHRASES | CANCEL_PHRASES:
            return self.executor.handle(message)
        if normalized == 'retrain command model':
            return self.executor.execute(Action('retrain_model', 'confirmed command examples'))
        if normalized in {
            'training status', 'show training status', 'show learning stats',
            'learning stats', 'learning status', 'what have you learned today',
            'daily training status',
        }:
            return self.daily_trainer.format_status()
        if normalized in {'pause auto training', 'stop auto training', 'disable auto training'}:
            return self.daily_trainer.set_enabled(False)
        if normalized in {'resume auto training', 'enable auto training', 'start auto training'}:
            return self.daily_trainer.set_enabled(True)
        if normalized in _TEACH_TRIGGER_PHRASES:
            return self.teacher.begin(message)
        if unsafe_command(message):
            return 'Raw programs and shell commands are not supported.'
        # Preserve deterministic legacy commands, including personal memory deletion.
        legacy = parse_command(message)
        if legacy and legacy.action in {'save_memory', 'forget_memory', 'show_memories',
                                        'create_reminder', 'show_reminders', 'show_time',
                                        'open_folder', 'open_camera'}:
            clean_target = legacy.target.rstrip('.!?').strip() if isinstance(legacy.target, str) else legacy.target
            return self.executor.execute(Action(legacy.action, clean_target))
        if legacy and legacy.action not in self.executor.handlers and '_' in legacy.action:
            return self.executor.execute(legacy)
        bare_search = self._handle_bare_search(message)
        if bare_search is not None:
            return bare_search
        timer = _parse_timer_command(message)
        if timer is not None:
            result = self.executor.execute(Action('set_reminder', timer))
            self.daily_trainer.record(message, 'set_reminder', source='usage', response=result)
            return result
        basic = parse_basic_command(message)
        if basic is not None:
            basic_intent, basic_payload = basic
            if basic_intent == 'small_talk' and config.ENABLE_LOCAL_LLM:
                return None
            return self.executor.execute(Action(basic_intent, basic_payload))
        if legacy and legacy.action == 'open_app' and legacy.target:
            target = legacy.target.rstrip('.!?').strip()
            if target:
                if not _is_known_open_target(target):
                    semantic_result = self._dispatch_semantic(message)
                    if semantic_result is not None:
                        return semantic_result
                result = self.executor.execute(Action('open_app', target))
                self.daily_trainer.record(message, 'open_app', source='usage', response=result)
                return result
        polite_open = re.fullmatch(r'(?:open|launch|start)\s+(.+)', clean(message), re.I)
        if polite_open:
            target = polite_open.group(1).strip().rstrip('.!?')
            if target:
                if not _is_known_open_target(target):
                    semantic_result = self._dispatch_semantic(message)
                    if semantic_result is not None:
                        return semantic_result
                result = self.executor.execute(Action('open_app', target))
                self.daily_trainer.record(message, 'open_app', source='usage', response=result)
                return result
        semantic_result = self._dispatch_semantic(message)
        if semantic_result is not None:
            return semantic_result
        prediction = self.classifier.predict(message)
        intent = prediction['intent']
        if intent in {'unknown', 'confirm_action', 'reject_action'}:
            if config.ENABLE_LOCAL_LLM:
                interpreted = self._interpret_and_dispatch(message, cancellation)
                if interpreted is not None:
                    return interpreted
            if intent == 'unknown':
                looked_up = unknown_lookup.lookup_and_learn(
                    message, knowledge=self.knowledge, browser=None, cancellation=cancellation
                )
                if looked_up:
                    return looked_up
            return (
                config.COMMAND_ONLY_RESPONSE
                + " I didn't recognize that—say 'help' for commands, or 'teach command' to teach a phrase."
            )
        parsed = extract(message, intent)
        if parsed is None:
            if config.ENABLE_LOCAL_LLM:
                interpreted = self._interpret_and_dispatch(message, cancellation)
                if interpreted is not None:
                    return interpreted
            if intent in {'open_app', 'close_app'}:
                self.awaiting_target = (intent, time.monotonic() + 30)
                return f'Which application should I {"open" if intent == "open_app" else "close"}?'
            return (f'I recognized {intent}, but could not safely extract its values. '
                    'Please use a complete command with an application, topic, query, or time.')
        values = parsed.values
        if intent in {'open_app', 'close_app'}:
            target = values.get('target')
            if not target:
                return "I recognized the intent to open or close an application, but no target was specified."
            result = self.executor.execute(Action(intent, target))
            if intent == 'open_app':
                self.daily_trainer.record(message, intent, source='classifier', response=result)
            return result
        if intent == 'search_web':
            target = values['engine'] + ' for ' + values['query']
            result = self.executor.execute(Action(intent, target))
            self.daily_trainer.record(message, intent, source='classifier', response=result)
            return result
        if intent == 'forget_topic':
            return self.topic_learning.request_forget(values['topic'])
        if intent == 'set_volume':
            level = values.get('level')
            if type(level) is not int or not 0 <= level <= 100:
                return 'Give a volume from 0 to 100 percent.'
            result = self.executor.execute(Action(intent, str(level)))
            self.daily_trainer.record(message, intent, source='classifier', response=result)
            return result
        if intent == 'toggle_mute':
            state = values.get('state')
            if state not in {'on', 'off'}:
                return 'Say mute or unmute.'
            result = self.executor.execute(Action(intent, state))
            self.daily_trainer.record(message, intent, source='classifier', response=result)
            return result
        if intent == 'media_control':
            target = values.get('target')
            if target not in {'play', 'pause', 'next', 'previous', 'stop'}:
                return 'Choose play, pause, next, previous, or stop.'
            result = self.executor.execute(Action(intent, target))
            self.daily_trainer.record(message, intent, source='classifier', response=result)
            return result
        result = self.executor.execute(Action(intent, values))
        self.daily_trainer.record(message, intent, source='classifier', response=result)
        return result

    def _should_escape_teacher(self, message, normalized):
        if not self.teacher.state or not isinstance(message, str):
            return False
        raw_intent = message.lower().strip().replace(' ', '_')
        if self.teacher.state.get('stage') == 'intent' and raw_intent in TEACHABLE_INTENTS:
            return False
        text = clean(message).lower()
        return (
            normalized in _TEACH_ESCAPE_PHRASES
            or text.startswith(_TEACH_ESCAPE_PREFIXES)
        )

    def _load_routines(self):
        path = config.BASE_DIR / 'routines.json'
        try:
            stat = path.stat()
            cache_key = (stat.st_mtime_ns, stat.st_size)
        except OSError:
            self._routines_cache_key = None
            self._routines_cache = {}
            return self._routines_cache
        if cache_key == self._routines_cache_key:
            return self._routines_cache
        try:
            with path.open(encoding='utf-8') as f:
                data = json.load(f)
            if isinstance(data, dict):
                self._routines_cache = data
                self._routines_cache_key = cache_key
            else:
                self._routines_cache = {}
                self._routines_cache_key = cache_key
        except Exception as e:
            print(f"Routine error: {e}")
            self._routines_cache = {}
            self._routines_cache_key = None
        return self._routines_cache

    def _dispatch_semantic(self, message):
        matched = semantic_matcher.match_semantic(message)
        if matched is None:
            return None
        sem_intent, sem_payload, _confidence = matched
        if sem_intent in semantic_matcher.SENSITIVE_INTENTS:
            return None
        result = self.executor.execute(Action(sem_intent, sem_payload))
        self.daily_trainer.record(message, sem_intent, source='semantic', response=result)
        return result

    def _interpret_and_dispatch(self, message, cancellation=None):
        try:
            interpreted = optional_llm.interpret_command(message, cancellation)
        except Exception:
            return None
        if not isinstance(interpreted, dict):
            return None
        intent, values = interpreted.get('intent'), interpreted.get('values')
        if intent == 'unknown':
            return None
        if intent not in SUPPORTED_INTENTS or intent in {'confirm_action', 'reject_action'}:
            return 'I could not safely map that request to a supported NOVA action.'
        if not isinstance(values, dict):
            return 'I could not safely read the values for that request.'

        allowed_fields = {
            'open_app': {'target'}, 'close_app': {'target'}, 'open_website': {'target'},
            'search_web': {'engine', 'query'}, 'set_reminder': {'reminder', 'delay', 'unit', 'time'},
            'get_time': set(), 'get_weather': {'location'},
            'remember_information': {'content'}, 'recall_information': {'topic', 'personal'},
            'learn_topic': {'topic', 'content', 'mode', 'path'}, 'forget_topic': {'topic'},
            'list_learned_topics': set(), 'set_volume': {'level'},
            'toggle_mute': {'state'}, 'media_control': {'target'},
            'open_folder': {'target'}, 'open_camera': set(),
            'save_memory': {'content'}, 'forget_memory': {'content'},
            'show_memories': set(), 'show_reminders': set(), 'show_time': set(),
            'memory_report': set(), 'get_date': set(), 'battery_status': set(),
            'system_status': set(), 'disk_usage': set(), 'internet_status': set(),
            'show_help': set(), 'take_screenshot': set(), 'calculate': {'expression'},
            'adjust_volume': {'direction', 'amount'}, 'window_control': {'target'},
        }
        if intent not in allowed_fields or set(values) - allowed_fields[intent]:
            return 'I could not safely map that request to a supported NOVA action.'

        def dispatch(action):
            output = self.executor.execute(action)
            self.daily_trainer.record(message, intent, source='llm', response=output)
            return output

        if intent == 'calculate':
            expr = values.get('expression')
            if not isinstance(expr, str) or not expr.strip() or len(expr) > 200:
                return 'Please provide a valid math expression to calculate.'
            return dispatch(Action(intent, expr.strip()))
        if intent == 'adjust_volume':
            direction = values.get('direction')
            amount = values.get('amount', 10)
            if direction not in {'up', 'down'} or type(amount) is not int or not 1 <= amount <= 100:
                return 'Specify up or down and an amount from 1 to 100 percent.'
            return dispatch(Action(intent, {'direction': direction, 'amount': amount}))
        if intent == 'window_control':
            target = values.get('target')
            if not isinstance(target, str) or target not in WINDOW_SHORTCUTS:
                return 'That window control action is not supported.'
            return dispatch(Action(intent, target))
        if intent in {'open_app', 'close_app', 'open_website'}:
            target = values.get('target')
            if not isinstance(target, str) or not target.strip() or len(target) > 200:
                return 'Please give a valid application or website name.'
            return dispatch(Action(intent, target.strip()))
        if intent == 'open_folder':
            folder = values.get('target')
            approved = {'downloads', 'documents', 'pictures', 'music', 'videos', 'desktop'}
            if not isinstance(folder, str) or folder.strip().lower() not in approved:
                return 'Choose Downloads, Documents, Pictures, Music, Videos, or Desktop.'
            return dispatch(Action(intent, folder.strip().lower()))
        if intent == 'open_camera':
            return dispatch(Action(intent, 'camera'))
        if intent == 'search_web':
            engine, query = values.get('engine', 'google'), values.get('query')
            if engine not in {'google', 'youtube', 'the web'} or not isinstance(query, str) or not query.strip() or len(query) > 500:
                return 'Please give a search query and choose Google or YouTube.'
            engine = 'youtube' if engine == 'youtube' else 'google'
            return dispatch(Action(intent, engine + ' for ' + query.strip()))
        if intent == 'set_reminder':
            reminder = values.get('reminder')
            if not isinstance(reminder, str) or not reminder.strip() or len(reminder) > 500:
                return 'Please give the reminder text.'
            if 'delay' in values:
                if type(values['delay']) is not int or values['delay'] < 1 or values.get('unit') not in {'minute', 'minutes', 'hour', 'hours'}:
                    return 'Give a reminder delay in minutes or hours.'
            elif not isinstance(values.get('time'), str):
                return 'Give a reminder time, such as 8 PM.'
            return dispatch(Action(intent, values))
        if intent == 'get_weather':
            location = values.get('location', '')
            if not isinstance(location, str) or len(location) > 150:
                return 'Please give a valid location.'
            return dispatch(Action(intent, {'location': location}))
        if intent == 'remember_information':
            content = values.get('content')
            if not isinstance(content, str) or not content.strip() or len(content) > 5000:
                return 'Please tell me what to remember.'
            return dispatch(Action(intent, {'content': content.strip()}))
        if intent in {'save_memory', 'forget_memory'}:
            content = values.get('content')
            if not isinstance(content, str) or not content.strip() or len(content) > 5000:
                return 'Please give the memory text.'
            verb = 'remember that ' if intent == 'save_memory' else 'forget that '
            return dispatch(Action(intent, verb + content.strip()))
        if intent == 'recall_information':
            if values.get('personal') is True:
                return dispatch(Action(intent, {'personal': True}))
            topic = values.get('topic')
            if not isinstance(topic, str) or not topic.strip() or len(topic) > 200:
                return 'Please name a topic or ask to see your memories.'
            return dispatch(Action(intent, {'topic': topic.strip()}))
        if intent == 'learn_topic':
            for field in ('topic', 'content', 'mode', 'path'):
                value = values.get(field)
                if value is not None and (not isinstance(value, str) or len(value) > (260000 if field == 'content' else 2048)):
                    return 'I could not safely read the learning request.'
            return dispatch(Action(intent, values))
        if intent == 'forget_topic':
            topic = values.get('topic')
            if not isinstance(topic, str) or not topic.strip() or len(topic) > 200:
                return 'Please name the topic to forget.'
            return self.topic_learning.request_forget(topic.strip())
        if intent == 'set_volume':
            level = values.get('level')
            if type(level) is not int or not 0 <= level <= 100:
                return 'Give a volume from 0 to 100 percent.'
            return dispatch(Action(intent, str(level)))
        if intent == 'toggle_mute':
            state = values.get('state')
            if state not in {'on', 'off'}:
                return 'Say mute or unmute.'
            return dispatch(Action(intent, state))
        if intent == 'media_control':
            target = values.get('target')
            if target not in {'play', 'pause', 'next', 'previous', 'stop'}:
                return 'Choose play, pause, next, previous, or stop.'
            return dispatch(Action(intent, target))
        if intent == 'show_memories':
            return dispatch(Action(intent, 'show my memories'))
        if intent == 'show_reminders':
            return dispatch(Action(intent, 'show reminders'))
        if intent == 'show_time':
            return dispatch(Action(intent, 'time'))
        return dispatch(Action(intent, values))

    def open_website(self, data):
        target = data['target'] if isinstance(data, dict) else data
        url = website_url(target)
        if not url:
            return 'Give a website address such as facebook.com.'
        if network_status.is_offline():
            return network_status.OFFLINE_MESSAGE
        if not webbrowser.open(url):
            return 'Windows could not open the default browser.'
        return f'Opening {target}.'

    def set_reminder(self, data):
        now = datetime.now()
        try:
            if 'delay' in data:
                unit = str(data['unit']).lower()
                if 'second' in unit:
                    if not 1 <= data['delay'] <= 8760 * 3600:
                        return 'Please choose a timer delay between 1 second and 1 year.'
                    when = now + timedelta(seconds=data['delay'])
                    self.app.save_reminder(data['reminder'], when)
                    return f'Timer set for {data["delay"]} {unit} ({data["reminder"]}), due at {when:%I:%M:%S %p on %d %b}.'
                if 'minute' in unit:
                    if not 1 <= data['delay'] <= 8760 * 60:
                        return 'Please choose a reminder delay between 1 minute and 1 year.'
                    when = now + timedelta(minutes=data['delay'])
                else:
                    if not 1 <= data['delay'] <= 8760:
                        return 'Please choose a reminder delay between 1 and 8,760 hours (1 year).'
                    when = now + timedelta(hours=data['delay'])
            else:
                text = data['time'].replace(' ', '')
                clock = datetime.strptime(text, '%I:%M%p' if ':' in text else '%I%p')
                when = now.replace(hour=clock.hour, minute=clock.minute, second=0, microsecond=0)
                if when <= now:
                    when += timedelta(days=1)
        except (ValueError, OverflowError):
            return 'Unrecognized time format. Try "8 PM" or "8:30 PM".'
        self.app.save_reminder(data['reminder'], when)
        return f'Reminder set: {data["reminder"]} at {when:%I:%M %p on %d %b}.'

    def get_weather(self, data):
        if network_status.is_offline():
            return network_status.OFFLINE_MESSAGE
        location = data['location'] or 'my location'
        webbrowser.open('https://www.google.com/search?q=' + quote_plus('weather in ' + location))
        return f'Checking the weather for {location}.'

    def recall(self, data):
        if data.get('personal'):
            return self.app.handle_builtin_command('show my memories')
        rows = self.knowledge.search(data['topic'])
        if not rows:
            return f'I have no saved information about {data["topic"]}.'
        return '\n\n'.join(f'{topic}: {content}\nSource: {source or "unspecified"}'
                            for _, topic, content, source in rows)

    def retrain(self, _):
        from training.train_model import train
        result = train(db_path=self.app.database_path)
        self.classifier.reload()
        return f'Command model retrained using {result["examples"]} examples.'
