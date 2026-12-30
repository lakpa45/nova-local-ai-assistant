"""Safe, deterministic handlers and matcher for basic desktop assistant commands.

All handlers avoid shell execution, dynamic code evaluation, and arbitrary system calls.
"""
import ast
import ctypes
from datetime import datetime
import math
import operator
import os
import re

import psutil
import pyautogui
from comtypes import CLSCTX_ALL
from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume

from command_parser import clean, phrase, unsafe_command
import network_status

GIB = 1024 ** 3
DEFAULT_VOLUME_STEP = 10
MAX_EXPRESSION_LENGTH = 200
MAX_EXPONENT = 1000
MAX_RESULT_ABS = 1e100
MAX_AST_NODES = 64

BASIC_INTENTS = frozenset({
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
})

SENSITIVE_BASIC_INTENTS = frozenset({'lock_screen'})

BASIC_PROMPTS = {
    'lock_screen': lambda _target='': (
        'Locking the screen will secure your session immediately. '
        'Say yes confirm or no cancel.'
    ),
}

_BINARY_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

WINDOW_SHORTCUTS = {
    'show_desktop': ('hotkey', ('win', 'd'), 'Showing desktop.'),
    'minimize_window': ('hotkey', ('win', 'down'), 'Minimized the active window.'),
    'maximize_window': ('hotkey', ('win', 'up'), 'Maximized the active window.'),
    'switch_window': ('hotkey', ('alt', 'tab'), 'Switched window.'),
    'new_tab': ('hotkey', ('ctrl', 't'), 'Opened a new tab.'),
    'close_tab': ('hotkey', ('ctrl', 'w'), 'Closed the current tab.'),
    'refresh_page': ('hotkey', ('ctrl', 'r'), 'Refreshed the page.'),
    'scroll_up': ('scroll', (500,), 'Scrolled up.'),
    'scroll_down': ('scroll', (-500,), 'Scrolled down.'),
    'copy': ('hotkey', ('ctrl', 'c'), 'Copied selection.'),
    'paste': ('hotkey', ('ctrl', 'v'), 'Pasted from clipboard.'),
    'undo': ('hotkey', ('ctrl', 'z'), 'Undid last action.'),
    'redo': ('hotkey', ('ctrl', 'y'), 'Redid last action.'),
    'select_all': ('hotkey', ('ctrl', 'a'), 'Selected all.'),
}

_WINDOW_PHRASES = {
    'show desktop': 'show_desktop',
    'go to desktop': 'show_desktop',
    'minimize all': 'show_desktop',
    'minimize all windows': 'show_desktop',
    'hide all windows': 'show_desktop',
    'minimize': 'minimize_window',
    'minimize window': 'minimize_window',
    'minimize this window': 'minimize_window',
    'minimize active window': 'minimize_window',
    'minimize the window': 'minimize_window',
    'maximize': 'maximize_window',
    'maximize window': 'maximize_window',
    'maximize this window': 'maximize_window',
    'maximize active window': 'maximize_window',
    'maximize the window': 'maximize_window',
    'fullscreen window': 'maximize_window',
    'switch window': 'switch_window',
    'next window': 'switch_window',
    'alt tab': 'switch_window',
    'switch app': 'switch_window',
    'switch active window': 'switch_window',
    'swap window': 'switch_window',
    'new tab': 'new_tab',
    'open new tab': 'new_tab',
    'open a new tab': 'new_tab',
    'create tab': 'new_tab',
    'create a new tab': 'new_tab',
    'close tab': 'close_tab',
    'close this tab': 'close_tab',
    'close the tab': 'close_tab',
    'close current tab': 'close_tab',
    'refresh': 'refresh_page',
    'refresh page': 'refresh_page',
    'refresh the page': 'refresh_page',
    'reload': 'refresh_page',
    'reload page': 'refresh_page',
    'reload the page': 'refresh_page',
    'scroll up': 'scroll_up',
    'page up': 'scroll_up',
    'scroll down': 'scroll_down',
    'page down': 'scroll_down',
    'copy': 'copy',
    'copy that': 'copy',
    'copy this': 'copy',
    'copy selection': 'copy',
    'copy text': 'copy',
    'paste': 'paste',
    'paste that': 'paste',
    'paste here': 'paste',
    'paste it': 'paste',
    'paste text': 'paste',
    'undo': 'undo',
    'undo that': 'undo',
    'undo last action': 'undo',
    'redo': 'redo',
    'redo that': 'redo',
    'redo last action': 'redo',
    'select all': 'select_all',
    'select everything': 'select_all',
}

_DATE_PHRASES = frozenset({
    'date',
    'get date',
    'show date',
    'tell me the date',
    'tell me today s date',
    'tell me todays date',
    'tell me what day it is',
    'tell me what the date is',
    'what is the date',
    'whats the date',
    'what date is it',
    'what is today s date',
    'what is todays date',
    'todays date',
    'today s date',
    'today date',
    'current date',
    'what day is it',
    'what day is today',
    'what is today',
})

_BATTERY_PHRASES = frozenset({
    'battery',
    'battery status',
    'battery level',
    'battery percentage',
    'check battery',
    'check my battery',
    'show battery',
    'show battery status',
    'how much battery',
    'how much battery is left',
    'how much battery left',
    'is it charging',
    'is my laptop charging',
    'is my battery charging',
    'power status',
})

_SYSTEM_STATUS_PHRASES = frozenset({
    'system status',
    'pc status',
    'computer status',
    'cpu usage',
    'check cpu',
    'check cpu usage',
    'show cpu usage',
    'system info',
    'system health',
    'check system',
    'check system status',
    'show system status',
    'how is my computer doing',
    'how is my pc doing',
    'hardware status',
})

_DISK_USAGE_PHRASES = frozenset({
    'disk usage',
    'disk space',
    'check disk',
    'check disk usage',
    'check disk space',
    'show disk usage',
    'show disk space',
    'storage',
    'storage status',
    'check storage',
    'free disk space',
    'how much disk space',
    'how much disk space is left',
    'how much storage',
    'how much storage is left',
    'drive space',
    'check drives',
    'show drives',
})

_INTERNET_PHRASES = frozenset({
    'internet status',
    'check internet',
    'check internet connection',
    'am i online',
    'am i offline',
    'is the internet working',
    'is internet working',
    'do i have internet',
    'network status',
    'check network',
    'connection status',
    'wifi status',
    'am i connected to the internet',
    'are we online',
})

_SCREENSHOT_PHRASES = frozenset({
    'screenshot',
    'take screenshot',
    'take a screenshot',
    'capture screen',
    'capture the screen',
    'screen capture',
    'snip',
    'snip screen',
    'take a snip',
    'snipping tool',
    'grab screenshot',
    'grab a screenshot',
})

_LOCK_PHRASES = frozenset({
    'lock',
    'lock screen',
    'lock the screen',
    'lock my screen',
    'lock pc',
    'lock my pc',
    'lock computer',
    'lock my computer',
    'lock workstation',
    'lock windows',
    'lock desktop',
})

_HELP_PHRASES = frozenset({
    'help',
    'show help',
    'help menu',
    'commands',
    'show commands',
    'list commands',
    'available commands',
    'what can you do',
    'what commands do you have',
})

_SMALL_TALK_REPLIES = {
    'hi': 'Hello! How can I help you today?',
    'hello': 'Hello! What can I do for you?',
    'hey': 'Hey there! Ready to help.',
    'good morning': 'Good morning! How can I assist you today?',
    'good afternoon': 'Good afternoon! What can I help you with?',
    'good evening': 'Good evening! How can I help?',
    'how are you': "I'm doing great and ready to help. What do you need?",
    'who are you': "I'm NOVA, your local desktop AI assistant.",
    'what is your name': "My name is NOVA, your local desktop assistant.",
    'thanks': "You're welcome!",
    'thank you': "You're welcome! Let me know if you need anything else.",
    'bye': 'Goodbye! Reach out anytime you need me.',
    'goodbye': 'Goodbye! Have a great day.',
    'ack': 'Got it! Let me know if you need anything else.',
}

_SMALL_TALK_ALIASES = {
    'hi': 'hi',
    'hi nova': 'hi',
    'hello': 'hello',
    'hello nova': 'hello',
    'hey': 'hey',
    'hey nova': 'hey',
    'good morning': 'good morning',
    'good afternoon': 'good afternoon',
    'good evening': 'good evening',
    'how are you': 'how are you',
    'how are you doing': 'how are you',
    'how is it going': 'how are you',
    'hows it going': 'how are you',
    'who are you': 'who are you',
    'what are you': 'who are you',
    'what is your name': 'what is your name',
    'whats your name': 'what is your name',
    'thanks': 'thanks',
    'thanks a lot': 'thanks',
    'thx': 'thanks',
    'thank you': 'thank you',
    'thank you very much': 'thank you',
    'appreciate it': 'thank you',
    'bye': 'bye',
    'bye folks': 'bye',
    'ok bye': 'bye',
    'see you': 'bye',
    'see ya': 'bye',
    'see you later': 'bye',
    'catch you later': 'bye',
    'talk soon': 'bye',
    'goodbye': 'goodbye',
    'goodbye folks': 'goodbye',
    'good night': 'goodbye',
    'goodnight': 'goodbye',
    'ok': 'ack',
    'okay': 'ack',
    'cool': 'ack',
    'nice': 'ack',
    'great': 'ack',
    'awesome': 'ack',
    'got it': 'ack',
    'sounds good': 'ack',
    'no problem': 'ack',
}

_MATH_PREFIX_RE = re.compile(
    r'^(?:calculate|compute|solve|math|what(?:\s+is|\'s|s)|how\s+much\s+is)\s+(.+)$',
    re.I,
)
_PERCENT_OF_RE = re.compile(
    r'^\s*(\d+(?:\.\d+)?)\s*(?:%|percent)\s+of\s+(-?\d+(?:\.\d+)?)\s*$',
    re.I,
)
_SQRT_RE = re.compile(
    r'^(?:the\s+)?(?:square\s+root\s+of|sqrt\s+of)\s+(.+)$|^sqrt\s*\((.+)\)$',
    re.I,
)
_WORD_OP_RE = re.compile(
    r'\b(?:plus|minus|times|multiplied\s+by|divided\s+by|mod(?:ulo)?|over)\b',
    re.I,
)
_SAFE_MATH_CHARS_RE = re.compile(r'^[\d\s.+\-*/()%^]+$')
_VOLUME_ADJUST_RE = re.compile(
    r'^(?:(?:turn|move|bump|put)\s+(?:the\s+)?(?:system\s+)?volume\s+(up|down)'
    r'|(?:turn|move|bump)\s+(up|down)\s+(?:the\s+)?(?:system\s+)?volume'
    r'|volume\s+(up|down)'
    r'|(increase|raise|boost)\s+(?:the\s+)?(?:system\s+)?volume'
    r'|(decrease|lower|reduce)\s+(?:the\s+)?(?:system\s+)?volume'
    r'|(?:make\s+it\s+)?(louder|quieter|softer))'
    r'(?:\s+(?:by\s+)?(\d{1,3})\s*(?:%|percent)?)?$',
    re.I,
)


def _format_number(value):
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if isinstance(value, int):
        return str(value)
    return f'{value:.10g}'


def _check_magnitude(value):
    if isinstance(value, complex):
        raise ValueError('Complex numbers are not supported.')
    if isinstance(value, float) and not math.isfinite(value):
        raise OverflowError('Result is out of range.')
    if abs(value) > MAX_RESULT_ABS:
        raise OverflowError('Result is too large.')
    return value


def _eval_ast_node(node):
    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body)
    if isinstance(node, ast.Constant):
        if type(node.value) not in (int, float):
            raise ValueError('Only numeric values are allowed.')
        return _check_magnitude(node.value)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        operand = _eval_ast_node(node.operand)
        return _check_magnitude(_UNARY_OPS[type(node.op)](operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPS:
        left = _eval_ast_node(node.left)
        right = _eval_ast_node(node.right)
        if isinstance(node.op, ast.Pow):
            if abs(right) > MAX_EXPONENT:
                raise ValueError(f'Exponent must be between -{MAX_EXPONENT} and {MAX_EXPONENT}.')
            if left == 0 and right < 0:
                raise ZeroDivisionError('Cannot divide by zero.')
            if left != 0 and abs(left) > 1 and right > 0:
                if right * math.log10(abs(left)) > 100:
                    raise OverflowError('Result is too large.')
            if left < 0 and isinstance(right, float) and not right.is_integer():
                raise ValueError('Cannot raise a negative number to a fractional power.')
        result = _BINARY_OPS[type(node.op)](left, right)
        return _check_magnitude(result)
    raise ValueError('Unsupported expression.')


def _safe_eval_arithmetic(expr):
    if len(expr) > MAX_EXPRESSION_LENGTH:
        raise ValueError('Expression is too long.')
    tree = ast.parse(expr, mode='eval')
    if sum(1 for _ in ast.walk(tree)) > MAX_AST_NODES:
        raise ValueError('Expression is too complex.')
    return _eval_ast_node(tree)


def _normalize_math_text(raw):
    text = raw.strip().rstrip('?.!').strip()
    text = re.sub(r'(?<=\d),(?=\d{3}\b)', '', text)
    text = text.replace('×', '*').replace('÷', '/').replace('−', '-')
    text = re.sub(r'(?<=\d)\s*[xX]\s*(?=\d)', ' * ', text)
    text = re.sub(r'\bmultiplied\s+by\b', '*', text, flags=re.I)
    text = re.sub(r'\bdivided\s+by\b', '/', text, flags=re.I)
    text = re.sub(r'\bplus\b', '+', text, flags=re.I)
    text = re.sub(r'\bminus\b', '-', text, flags=re.I)
    text = re.sub(r'\btimes\b', '*', text, flags=re.I)
    text = re.sub(r'\b(?:modulo|mod)\b', '%', text, flags=re.I)
    text = re.sub(r'\bover\b', '/', text, flags=re.I)
    text = text.replace('^', '**')
    return text.strip()


def _format_duration(seconds):
    minutes = seconds // 60
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f'{hours}h {minutes}m'
    return f'{minutes}m'


def _primary_drive():
    system_drive = os.environ.get('SystemDrive')
    if system_drive:
        return system_drive.rstrip('\\/') + os.sep
    return os.path.abspath(os.sep)


def get_date(_target=None):
    """Return today's weekday and calendar date."""
    now = datetime.now()
    return f"Today is {now.strftime('%A')}, {now.day} {now.strftime('%B %Y')}."


def battery_status(_target=None):
    """Return battery percentage and charging state via psutil."""
    try:
        battery = psutil.sensors_battery()
    except (psutil.Error, OSError) as exc:
        return f'I could not read battery status: {exc}'
    if battery is None:
        return 'No battery detected. This device appears to be running without a battery sensor.'
    percent = round(float(battery.percent), 1)
    percent_str = str(int(percent)) if percent.is_integer() else f'{percent:.1f}'
    state = 'plugged in and charging' if battery.power_plugged else 'on battery'
    secsleft = battery.secsleft
    unlimited = getattr(psutil, 'POWER_TIME_UNLIMITED', -2)
    unknown = getattr(psutil, 'POWER_TIME_UNKNOWN', -1)
    if (
        not battery.power_plugged
        and isinstance(secsleft, (int, float))
        and secsleft not in (unlimited, unknown)
        and secsleft >= 0
    ):
        return f'Battery is at {percent_str}% ({state}, about {_format_duration(int(secsleft))} remaining).'
    return f'Battery is at {percent_str}% ({state}).'


_CPU_BASELINE_READY = False


def _prime_cpu_percent():
    global _CPU_BASELINE_READY
    if not _CPU_BASELINE_READY:
        try:
            psutil.cpu_percent(interval=None)
        except (psutil.Error, OSError):
            pass
        _CPU_BASELINE_READY = True


def system_status(_target=None):
    """Return concise CPU, RAM, and primary disk utilization via psutil."""
    parts = []
    try:
        _prime_cpu_percent()
        cpu = psutil.cpu_percent(interval=None)
        parts.append(f'CPU {cpu:.1f}%')
    except (psutil.Error, OSError):
        pass
    try:
        mem = psutil.virtual_memory()
        parts.append(f'RAM {mem.percent:.1f}% ({mem.used / GIB:.1f}/{mem.total / GIB:.1f} GiB)')
    except (psutil.Error, OSError):
        pass
    drive = _primary_drive()
    try:
        disk = psutil.disk_usage(drive)
        parts.append(f'Disk ({drive}) {disk.percent:.1f}%')
    except (psutil.Error, OSError):
        pass
    if not parts:
        return 'I could not read system status right now.'
    return 'System status: ' + ' | '.join(parts) + '.'


def disk_usage(_target=None):
    """Return free and total GiB for mounted drives via psutil."""
    seen = set()
    entries = []
    try:
        partitions = psutil.disk_partitions(all=False)
    except (psutil.Error, OSError) as exc:
        return f'I could not read disk information: {exc}'

    candidates = [p.mountpoint for p in partitions if p.mountpoint and 'cdrom' not in (p.opts or '').lower()]
    if not candidates:
        candidates = [_primary_drive()]

    for mount in candidates:
        if mount in seen:
            continue
        seen.add(mount)
        try:
            usage = psutil.disk_usage(mount)
        except (PermissionError, OSError, psutil.Error):
            continue
        if usage.total <= 0:
            continue
        entries.append(
            f'- {mount}: {usage.free / GIB:.1f} GiB free of {usage.total / GIB:.1f} GiB ({usage.percent:.1f}% used)'
        )

    if not entries:
        return 'No readable disk drives were found.'
    return 'Disk usage:\n' + '\n'.join(entries)


def internet_status(_target=None):
    """Check whether Windows reports an active internet connection."""
    if network_status.is_offline():
        return 'You appear to be offline. No internet connection detected.'
    return 'You are connected to the internet.'


def calculate(expression):
    """Evaluate a basic arithmetic expression safely using Python's AST."""
    if not isinstance(expression, str) or not expression.strip():
        return 'Please provide a math expression to calculate.'
    raw = expression.strip().rstrip('?.!').strip()
    if len(raw) > MAX_EXPRESSION_LENGTH:
        return 'That expression is too long.'
    if unsafe_command(raw):
        return 'That expression is not allowed.'

    pct_match = _PERCENT_OF_RE.fullmatch(raw)
    if pct_match:
        try:
            pct = float(pct_match.group(1))
            base = float(pct_match.group(2))
            result = _check_magnitude((pct / 100.0) * base)
            return f'{_format_number(pct)}% of {_format_number(base)} is {_format_number(result)}.'
        except (ValueError, OverflowError) as exc:
            return f'Could not calculate that: {exc}'

    sqrt_match = _SQRT_RE.fullmatch(raw)
    if sqrt_match:
        inner = _normalize_math_text(sqrt_match.group(1) or sqrt_match.group(2))
        if not _SAFE_MATH_CHARS_RE.fullmatch(inner):
            return 'Please provide a valid numeric expression.'
        try:
            value = _safe_eval_arithmetic(inner)
            if value < 0:
                return 'Cannot take the square root of a negative number.'
            result = math.sqrt(value)
            return f'The square root of {_format_number(value)} is {_format_number(result)}.'
        except ZeroDivisionError:
            return 'Cannot divide by zero.'
        except (SyntaxError, ValueError, OverflowError, TypeError):
            return 'I could not safely calculate that expression.'

    normalized = _normalize_math_text(raw)
    if not normalized or not _SAFE_MATH_CHARS_RE.fullmatch(normalized):
        return 'I could not safely calculate that expression.'
    try:
        result = _safe_eval_arithmetic(normalized)
        return f'The result is {_format_number(result)}.'
    except ZeroDivisionError:
        return 'Cannot divide by zero.'
    except ValueError as exc:
        msg = str(exc)
        if 'Exponent' in msg:
            return msg
        return 'I could not safely calculate that expression.'
    except OverflowError:
        return 'That result is too large to calculate.'
    except (SyntaxError, TypeError):
        return 'I could not safely calculate that expression.'


def adjust_volume(target):
    """Adjust system master volume relatively (up/down by 1-100%, default 10%)."""
    direction = None
    amount = DEFAULT_VOLUME_STEP
    if isinstance(target, dict):
        direction = str(target.get('direction', '')).lower()
        raw_amount = target.get('amount', DEFAULT_VOLUME_STEP)
        if type(raw_amount) is not int or not 1 <= raw_amount <= 100:
            return 'Volume adjustment must be between 1 and 100 percent.'
        amount = raw_amount
    elif isinstance(target, str):
        parts = target.strip().lower().split()
        if parts:
            direction = parts[0]
        if len(parts) >= 2:
            try:
                amount = int(parts[1].rstrip('%'))
            except ValueError:
                return 'Volume adjustment must be between 1 and 100 percent.'
            if not 1 <= amount <= 100:
                return 'Volume adjustment must be between 1 and 100 percent.'
    if direction not in {'up', 'down'}:
        return 'Specify whether to turn the volume up or down.'

    try:
        devices = AudioUtilities.GetSpeakers()
        if hasattr(devices, 'EndpointVolume'):
            volume = devices.EndpointVolume
        else:
            interface = devices.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
            volume = ctypes.cast(interface, ctypes.POINTER(IAudioEndpointVolume))
        current = float(volume.GetMasterVolumeLevelScalar())
        delta = (amount / 100.0) if direction == 'up' else -(amount / 100.0)
        new_level = max(0.0, min(1.0, current + delta))
        volume.SetMasterVolumeLevelScalar(new_level, None)
        return f'Volume turned {direction} to {round(new_level * 100)}%.'
    except Exception as exc:
        return f'I encountered an error adjusting the volume: {exc}'


def take_screenshot(_target=None):
    """Launch Windows screen capture overlay, falling back to Win+Shift+S."""
    try:
        os.startfile('ms-screenclip:')
        return 'Opened the screenshot capture tool.'
    except (AttributeError, OSError):
        try:
            pyautogui.hotkey('win', 'shift', 's')
            return 'Opened the screenshot capture tool.'
        except Exception as exc:
            return f'I could not open the screenshot tool: {exc}'


def window_control(action_key):
    """Execute an allowlisted window, browser, clipboard, or scroll shortcut."""
    if not isinstance(action_key, str) or action_key not in WINDOW_SHORTCUTS:
        return 'That window control action is not supported.'
    kind, args, reply = WINDOW_SHORTCUTS[action_key]
    try:
        if kind == 'hotkey':
            pyautogui.hotkey(*args)
        elif kind == 'scroll':
            pyautogui.scroll(*args)
        return reply
    except Exception as exc:
        return f'Could not perform window action: {exc}'


def lock_screen(_target=None):
    """Lock the Windows workstation (requires confirmation via SENSITIVE_BASIC_INTENTS)."""
    try:
        windll = getattr(ctypes, 'windll', None)
        if windll is None:
            return 'Lock screen is only supported on Windows.'
        ok = windll.user32.LockWorkStation()
        if ok:
            return 'Screen locked.'
        return 'Could not lock the screen.'
    except (AttributeError, OSError) as exc:
        return f'Could not lock the screen: {exc}'


def small_talk(kind):
    """Return a concise friendly reply for greetings, thanks, identity, or farewells."""
    return _SMALL_TALK_REPLIES.get(kind, 'How can I help you today?')


def show_help(_target=None):
    """Return a categorized summary of supported NOVA commands."""
    return (
        'Here is what I can help you with:\n'
        '- Open anything: "open chrome", "open github", "open settings", "open wifi", "open downloads"\n'
        '- Close apps: "close notepad", "quit chrome" (asks confirmation)\n'
        '- Search web: "search Google for python", "search YouTube for lo-fi"\n'
        '- Volume & media: "volume up", "volume down 20", "set volume to 50", "mute", "unmute", "play/pause/next/previous/stop"\n'
        '- Windows & screenshot: "take a screenshot", "show desktop", "minimize window", "maximize window", "switch window", "new tab", "close tab", "refresh page", "scroll up/down", "copy/paste/undo/redo/select all"\n'
        '- System info: "system status", "battery status", "disk usage", "check memory", "internet status", "lock screen"\n'
        '- Time, date, reminders & timers: "what time is it", "what is the date", "remind me in 10 minutes to stretch", "show reminders", "set a timer for 5 minutes"\n'
        '- Math: "calculate 15% of 240", "square root of 144", "12 * 8"\n'
        '- Memories: "remember that ...", "forget that ...", "show my memories"\n'
        '- Learning: "learn about ...", "what do you know about ...", "forget topic ...", "retrain command model"\n'
        '- Routines: trigger any saved routine by name from routines.json'
    )


def _match_math(text):
    raw = text.strip().rstrip('?.!').strip()
    if not raw or len(raw) > MAX_EXPRESSION_LENGTH:
        return None
    if _PERCENT_OF_RE.fullmatch(raw) or _SQRT_RE.fullmatch(raw):
        return raw

    prefixed = _MATH_PREFIX_RE.fullmatch(raw)
    candidate = prefixed.group(1).strip() if prefixed else raw
    if _PERCENT_OF_RE.fullmatch(candidate) or _SQRT_RE.fullmatch(candidate):
        return candidate

    normalized = _normalize_math_text(candidate)
    has_digit = any(ch.isdigit() for ch in normalized)
    has_operator = any(op in normalized for op in ('+', '-', '*', '/', '%'))
    if prefixed and has_digit and has_operator and _SAFE_MATH_CHARS_RE.fullmatch(normalized):
        return candidate
    if (
        not prefixed
        and has_digit
        and has_operator
        and _SAFE_MATH_CHARS_RE.fullmatch(normalized)
        and (
            re.search(r'\d\s*(?:\+|-|\*\*|//|\*|/|%|\^)\s*-?\d', normalized)
            or _WORD_OP_RE.search(candidate)
            or re.search(r'\)\s*(?:\+|-|\*\*|//|\*|/|%|\^)\s*-?\(?[\d(]|\d\s*(?:\+|-|\*\*|//|\*|/|%|\^)\s*-?\(', normalized)
        )
    ):
        return candidate
    return None


def _match_volume_adjust(text):
    match = _VOLUME_ADJUST_RE.fullmatch(text)
    if not match:
        return None
    up_down = match.group(1) or match.group(2) or match.group(3)
    inc = match.group(4)
    dec = match.group(5)
    relative = match.group(6)
    if up_down:
        direction = up_down.lower()
    elif inc:
        direction = 'up'
    elif dec:
        direction = 'down'
    elif relative:
        direction = 'up' if relative.lower() == 'louder' else 'down'
    else:
        return None

    amount = DEFAULT_VOLUME_STEP
    if match.group(7) is not None:
        parsed = int(match.group(7))
        if not 1 <= parsed <= 100:
            return None
        amount = parsed
    return {'direction': direction, 'amount': amount}


def parse_basic_command(message):
    """Return (intent_name, payload) for a basic command, or None if unmatched."""
    if not isinstance(message, str) or not message.strip():
        return None
    if unsafe_command(message):
        return None

    cleaned = clean(message)
    if not cleaned:
        return None
    normalized = phrase(cleaned)
    if not normalized:
        return None

    if normalized in _SMALL_TALK_ALIASES:
        return ('small_talk', _SMALL_TALK_ALIASES[normalized])
    if normalized in _HELP_PHRASES:
        return ('show_help', '')
    if normalized in _DATE_PHRASES:
        return ('get_date', '')
    if normalized in _BATTERY_PHRASES:
        return ('battery_status', '')
    if normalized in _SYSTEM_STATUS_PHRASES:
        return ('system_status', '')
    if normalized in _DISK_USAGE_PHRASES:
        return ('disk_usage', '')
    if normalized in _INTERNET_PHRASES:
        return ('internet_status', '')
    if normalized in _SCREENSHOT_PHRASES:
        return ('take_screenshot', '')
    if normalized in _LOCK_PHRASES:
        return ('lock_screen', '')
    if normalized in _WINDOW_PHRASES:
        return ('window_control', _WINDOW_PHRASES[normalized])

    volume_payload = _match_volume_adjust(cleaned)
    if volume_payload is not None:
        return ('adjust_volume', volume_payload)

    math_expr = _match_math(cleaned)
    if math_expr is not None:
        return ('calculate', math_expr)

    return None


def get_basic_handlers():
    """Return {intent_name: callable} mapping ready for action_registry.extend_registry()."""
    return {
        'get_date': get_date,
        'battery_status': battery_status,
        'system_status': system_status,
        'disk_usage': disk_usage,
        'internet_status': internet_status,
        'calculate': calculate,
        'adjust_volume': adjust_volume,
        'take_screenshot': take_screenshot,
        'window_control': window_control,
        'lock_screen': lock_screen,
        'small_talk': small_talk,
        'show_help': show_help,
    }
