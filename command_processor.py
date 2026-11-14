"""Shared voice/text pipeline: classify, extract, validate, dispatch."""
from datetime import datetime, timedelta
import json
import threading
import time
import webbrowser
from urllib.parse import quote_plus
import config
import optional_llm
from action_registry import Action, SUPPORTED_INTENTS, extend_registry
from command_parser import extract, phrase, unsafe_command
from command_teaching import CommandTeacher
from topic_learning import TopicLearning
from intent_classifier import IntentClassifier
from nova_actions import (parse_command, CONFIRM_PHRASES, CANCEL_PHRASES,
                          media_control, set_system_volume, toggle_system_mute)

WEBSITES = {'youtube': 'https://www.youtube.com', 'google': 'https://www.google.com',
            'wikipedia': 'https://www.wikipedia.org', 'browser': 'https://www.google.com'}


class CommandProcessor:
    def __init__(self, app, knowledge, classifier=None):
        self.app, self.knowledge = app, knowledge
        self.executor = app.actions
        self.classifier = classifier if classifier is not None else IntentClassifier()
        self.lock = threading.RLock()
        self.awaiting_target = None
        self.topic_learning = TopicLearning(self.executor, knowledge)
        self.teacher = CommandTeacher(self.executor, knowledge)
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
        })

    def handle(self, message):
        with self.lock:
            return self._handle(message)

    def _handle(self, message):
        with self.lock:
            # 1. Check for Routines first
            normalized = phrase(message)
            try:
                with (config.BASE_DIR / 'routines.json').open(encoding='utf-8') as f:
                    routines = json.load(f)
                for routine_name, actions_data in routines.items():
                    if routine_name.replace('_', ' ') in normalized:
                        # Convert raw data to Action objects
                        action_list = [Action(a['action'], a['target']) for a in actions_data]
                        return self.executor.execute_routine(action_list)
            except Exception as e:
                print(f"Routine error: {e}")

            # Confirmation can never be inferred by the neural network.
            if self.executor.pending is not None or self.executor.expired:
                return self.executor.handle(message)
        normalized = phrase(message)
        if self.topic_learning.state:
            return self.executor.execute(Action('learn_topic', {'reply': message}))
        if self.teacher.state:
            return self.teacher.handle(message)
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
        if unsafe_command(message):
            return 'Raw programs and shell commands are not supported.'
        prediction = self.classifier.predict(message)
        # Preserve deterministic legacy commands, including personal memory deletion.
        legacy = parse_command(message)
        if legacy and legacy.action in {'save_memory', 'forget_memory', 'show_memories',
                                        'create_reminder', 'show_reminders', 'show_time',
                                        'open_folder', 'open_camera'}:
            return self.executor.execute(legacy)
        if legacy and legacy.action not in self.executor.handlers and '_' in legacy.action:
            return self.executor.execute(legacy)
        intent = prediction['intent']
        if intent in {'unknown', 'confirm_action', 'reject_action'}:
            if config.ENABLE_LOCAL_LLM:
                return self._interpret_and_dispatch(message)
            return self.teacher.begin(message)
        parsed = extract(message, intent)
        if parsed is None:
            if config.ENABLE_LOCAL_LLM:
                interpreted = self._interpret_and_dispatch(message)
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
            return self.executor.execute(Action(intent, target))
        if intent == 'search_web':
            target = values['engine'] + ' for ' + values['query']
            return self.executor.execute(Action(intent, target))
        if intent == 'forget_topic':
            return self.topic_learning.request_forget(values['topic'])
        if intent == 'set_volume':
            level = values.get('level')
            if type(level) is not int or not 0 <= level <= 100:
                return 'Give a volume from 0 to 100 percent.'
            return self.executor.execute(Action(intent, str(level)))
        if intent == 'toggle_mute':
            state = values.get('state')
            if state not in {'on', 'off'}:
                return 'Say mute or unmute.'
            return self.executor.execute(Action(intent, state))
        if intent == 'media_control':
            target = values.get('target')
            if target not in {'play', 'pause', 'next', 'previous', 'stop'}:
                return 'Choose play, pause, next, previous, or stop.'
            return self.executor.execute(Action(intent, target))
        return self.executor.execute(Action(intent, values))

    def _interpret_and_dispatch(self, message):
        try:
            interpreted = optional_llm.interpret_command(message)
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
        }
        if intent not in allowed_fields or set(values) - allowed_fields[intent]:
            return 'I could not safely map that request to a supported NOVA action.'
        if intent in {'open_app', 'close_app', 'open_website'}:
            target = values.get('target')
            if not isinstance(target, str) or not target.strip() or len(target) > 200:
                return 'Please give a valid application or website name.'
            return self.executor.execute(Action(intent, target.strip()))
        if intent == 'open_folder':
            folder = values.get('target')
            approved = {'downloads', 'documents', 'pictures', 'music', 'videos', 'desktop'}
            if not isinstance(folder, str) or folder.strip().lower() not in approved:
                return 'Choose Downloads, Documents, Pictures, Music, Videos, or Desktop.'
            return self.executor.execute(Action(intent, folder.strip().lower()))
        if intent == 'open_camera':
            return self.executor.execute(Action(intent, 'camera'))
        if intent == 'search_web':
            engine, query = values.get('engine', 'google'), values.get('query')
            if engine not in {'google', 'youtube', 'the web'} or not isinstance(query, str) or not query.strip() or len(query) > 500:
                return 'Please give a search query and choose Google or YouTube.'
            engine = 'youtube' if engine == 'youtube' else 'google'
            return self.executor.execute(Action(intent, engine + ' for ' + query.strip()))
        if intent == 'set_reminder':
            reminder = values.get('reminder')
            if not isinstance(reminder, str) or not reminder.strip() or len(reminder) > 500:
                return 'Please give the reminder text.'
            if 'delay' in values:
                if type(values['delay']) is not int or values['delay'] < 1 or values.get('unit') not in {'minute', 'minutes', 'hour', 'hours'}:
                    return 'Give a reminder delay in minutes or hours.'
            elif not isinstance(values.get('time'), str):
                return 'Give a reminder time, such as 8 PM.'
            return self.executor.execute(Action(intent, values))
        if intent == 'get_weather':
            location = values.get('location', '')
            if not isinstance(location, str) or len(location) > 150:
                return 'Please give a valid location.'
            return self.executor.execute(Action(intent, {'location': location}))
        if intent == 'remember_information':
            content = values.get('content')
            if not isinstance(content, str) or not content.strip() or len(content) > 5000:
                return 'Please tell me what to remember.'
            return self.executor.execute(Action(intent, {'content': content.strip()}))
        if intent in {'save_memory', 'forget_memory'}:
            content = values.get('content')
            if not isinstance(content, str) or not content.strip() or len(content) > 5000:
                return 'Please give the memory text.'
            verb = 'remember that ' if intent == 'save_memory' else 'forget that '
            return self.executor.execute(Action(intent, verb + content.strip()))
        if intent == 'recall_information':
            if values.get('personal') is True:
                return self.executor.execute(Action(intent, {'personal': True}))
            topic = values.get('topic')
            if not isinstance(topic, str) or not topic.strip() or len(topic) > 200:
                return 'Please name a topic or ask to see your memories.'
            return self.executor.execute(Action(intent, {'topic': topic.strip()}))
        if intent == 'learn_topic':
            for field in ('topic', 'content', 'mode', 'path'):
                value = values.get(field)
                if value is not None and (not isinstance(value, str) or len(value) > (260000 if field == 'content' else 2048)):
                    return 'I could not safely read the learning request.'
            return self.executor.execute(Action(intent, values))
        if intent == 'forget_topic':
            topic = values.get('topic')
            if not isinstance(topic, str) or not topic.strip() or len(topic) > 200:
                return 'Please name the topic to forget.'
            return self.topic_learning.request_forget(topic.strip())
        if intent == 'set_volume':
            level = values.get('level')
            if type(level) is not int or not 0 <= level <= 100:
                return 'Give a volume from 0 to 100 percent.'
            return self.executor.execute(Action(intent, str(level)))
        if intent == 'toggle_mute':
            state = values.get('state')
            if state not in {'on', 'off'}:
                return 'Say mute or unmute.'
            return self.executor.execute(Action(intent, state))
        if intent == 'media_control':
            target = values.get('target')
            if target not in {'play', 'pause', 'next', 'previous', 'stop'}:
                return 'Choose play, pause, next, previous, or stop.'
            return self.executor.execute(Action(intent, target))
        if intent == 'show_memories':
            return self.executor.execute(Action(intent, 'show my memories'))
        if intent == 'show_reminders':
            return self.executor.execute(Action(intent, 'show reminders'))
        if intent == 'show_time':
            return self.executor.execute(Action(intent, 'time'))
        return self.executor.execute(Action(intent, values))

    def open_website(self, data):
        target = data['target'] if isinstance(data, dict) else data
        url = WEBSITES.get(target.lower())
        if not url:
            return f'I am afraid I cannot locate the website for {target}, sir. Approved systems include: ' + ', '.join(WEBSITES)
        webbrowser.open(url)
        return f'Of course. Accessing {target} for you now, sir.'

    def set_reminder(self, data):
        now = datetime.now()
        try:
            if 'delay' in data:
                if not 1 <= data['delay'] <= 8760:
                    return 'I suggest a reminder delay between 1 and 8,760 hours (1 year), sir.'
                delta = {'hours' if 'hour' in data['unit'] else 'minutes': data['delay']}
                when = now + timedelta(**delta)
            else:
                text = data['time'].replace(' ', '')
                clock = datetime.strptime(text, '%I:%M%p' if ':' in text else '%I%p')
                when = now.replace(hour=clock.hour, minute=clock.minute, second=0, microsecond=0)
                if when <= now:
                    when += timedelta(days=1)
        except (ValueError, OverflowError):
            return 'I apologize, but the time format was unrecognized. Perhaps try "8 PM" or "8:30 PM", sir?'
        self.app.save_reminder(data['reminder'], when)
        return f'Consider it done, sir. I shall remind you to {data["reminder"]} at {when:%I:%M %p on %d %b}.'

    def get_weather(self, data):
        location = data['location'] or 'my location'
        webbrowser.open('https://www.google.com/search?q=' + quote_plus('weather in ' + location))
        return f'Retrieving the current weather for {location} now, sir.'

    def recall(self, data):
        if data.get('personal'):
            return self.app.handle_builtin_command('show my memories')
        rows = self.knowledge.search(data['topic'])
        if not rows:
            return f'I have no recorded information regarding {data["topic"]} in my database, sir.'
        return '\n\n'.join(f'{topic}: {content}\nSource: {source or "unspecified"}'
                            for _, topic, content, source in rows)

    def retrain(self, _):
        from training.train_model import train
        result = train(db_path=self.app.database_path)
        self.classifier.reload()
        return f'Command model retrained using {result["examples"]} examples.'
