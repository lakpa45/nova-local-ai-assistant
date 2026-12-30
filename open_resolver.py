"""Safe, deterministic resolver for opening apps, websites, settings, tools, folders, and local files."""

from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import subprocess
import threading
import time
from typing import Callable, Optional
from urllib.parse import urlsplit
import webbrowser

try:
    import winreg
except ImportError:  # pragma: no cover - non-Windows fallback
    winreg = None

import network_status

# Spoken app aliases -> Start Menu display names.
APP_ALIASES: dict[str, str] = {
    "vscode": "Visual Studio Code",
    "vs code": "Visual Studio Code",
    "code": "Visual Studio Code",
    "visual studio code": "Visual Studio Code",
    "chrome": "Google Chrome",
    "google chrome": "Google Chrome",
    "edge": "Microsoft Edge",
    "microsoft edge": "Microsoft Edge",
    "word": "Microsoft Word",
    "excel": "Microsoft Excel",
    "powerpoint": "Microsoft PowerPoint",
    "power point": "Microsoft PowerPoint",
    "vlc": "VLC media player",
    "obs": "OBS Studio",
    "obs studio": "OBS Studio",
    "steam": "Steam",
    "teams": "Microsoft Teams",
    "microsoft teams": "Microsoft Teams",
    "slack": "Slack",
    "zoom": "Zoom",
    "telegram": "Telegram Desktop",
    "discord": "Discord",
    "spotify": "Spotify",
    "whatsapp": "WhatsApp",
    "brave": "Brave",
    "firefox": "Firefox",
    "notepad++": "Notepad++",
    "notepad plus plus": "Notepad++",
    "pycharm": "PyCharm",
    "postman": "Postman",
    "figma": "Figma",
}

# Spoken app aliases -> candidate executable names for fast direct discovery.
APP_EXECUTABLES: dict[str, list[str]] = {
    "firefox": ["firefox.exe"],
    "chrome": ["chrome.exe"],
    "google chrome": ["chrome.exe"],
    "edge": ["msedge.exe"],
    "microsoft edge": ["msedge.exe"],
    "vscode": ["code.exe"],
    "vs code": ["code.exe"],
    "code": ["code.exe"],
    "visual studio code": ["code.exe"],
    "spotify": ["spotify.exe"],
    "discord": ["discord.exe"],
    "vlc": ["vlc.exe"],
    "brave": ["brave.exe"],
    "telegram": ["telegram.exe"],
    "steam": ["steam.exe"],
    "obs": ["obs64.exe", "obs.exe"],
    "obs studio": ["obs64.exe", "obs.exe"],
    "notepad++": ["notepad++.exe"],
    "notepad plus plus": ["notepad++.exe"],
    "word": ["winword.exe"],
    "excel": ["excel.exe"],
    "powerpoint": ["powerpnt.exe"],
    "power point": ["powerpnt.exe"],
}

# Relative install paths keyed by (env_var_name, relative_path) for common desktop apps.
_APP_INSTALL_LOCATIONS: dict[str, tuple[tuple[str, str], ...]] = {
    "firefox": (
        ("ProgramFiles", r"Mozilla Firefox\firefox.exe"),
        ("ProgramFiles(x86)", r"Mozilla Firefox\firefox.exe"),
        ("LOCALAPPDATA", r"Mozilla Firefox\firefox.exe"),
    ),
    "chrome": (
        ("ProgramFiles", r"Google\Chrome\Application\chrome.exe"),
        ("ProgramFiles(x86)", r"Google\Chrome\Application\chrome.exe"),
        ("LOCALAPPDATA", r"Google\Chrome\Application\chrome.exe"),
    ),
    "edge": (
        ("ProgramFiles(x86)", r"Microsoft\Edge\Application\msedge.exe"),
        ("ProgramFiles", r"Microsoft\Edge\Application\msedge.exe"),
    ),
    "vscode": (
        ("LOCALAPPDATA", r"Programs\Microsoft VS Code\Code.exe"),
        ("ProgramFiles", r"Microsoft VS Code\Code.exe"),
        ("ProgramFiles(x86)", r"Microsoft VS Code\Code.exe"),
    ),
    "vlc": (
        ("ProgramFiles", r"VideoLAN\VLC\vlc.exe"),
        ("ProgramFiles(x86)", r"VideoLAN\VLC\vlc.exe"),
    ),
    "brave": (
        ("ProgramFiles", r"BraveSoftware\Brave-Browser\Application\brave.exe"),
        ("ProgramFiles(x86)", r"BraveSoftware\Brave-Browser\Application\brave.exe"),
        ("LOCALAPPDATA", r"BraveSoftware\Brave-Browser\Application\brave.exe"),
    ),
    "notepad++": (
        ("ProgramFiles", r"Notepad++\notepad++.exe"),
        ("ProgramFiles(x86)", r"Notepad++\notepad++.exe"),
    ),
    "spotify": (
        ("APPDATA", r"Spotify\Spotify.exe"),
        ("LOCALAPPDATA", r"Microsoft\WindowsApps\Spotify.exe"),
    ),
    "telegram": (
        ("APPDATA", r"Telegram Desktop\Telegram.exe"),
        ("LOCALAPPDATA", r"Telegram Desktop\Telegram.exe"),
    ),
    "steam": (
        ("ProgramFiles(x86)", r"Steam\steam.exe"),
        ("ProgramFiles", r"Steam\steam.exe"),
    ),
    "obs": (
        ("ProgramFiles", r"obs-studio\bin\64bit\obs64.exe"),
        ("ProgramFiles(x86)", r"obs-studio\bin\64bit\obs64.exe"),
        ("ProgramFiles(x86)", r"obs-studio\bin\32bit\obs32.exe"),
    ),
}

# Canonical alias key mapping for install location lookup.
_INSTALL_KEY_ALIASES: dict[str, str] = {
    "google chrome": "chrome",
    "microsoft edge": "edge",
    "vs code": "vscode",
    "code": "vscode",
    "visual studio code": "vscode",
    "obs studio": "obs",
    "notepad plus plus": "notepad++",
}

_APP_PATHS_SUBKEY = r"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths"
_SHORTCUT_CACHE_TTL = 300.0
_shortcut_lock = threading.Lock()
_shortcut_cache: list[tuple[str, Path]] | None = None
_shortcut_cache_ts: float = 0.0
_SHORTCUT_NOISE_TERMS: tuple[str, ...] = (
    "uninstall",
    "private browsing",
    "safe mode",
    "troubleshoot",
    "documentation",
    "readme",
)

# Spoken website aliases -> HTTPS URLs.
WEBSITE_ALIASES: dict[str, str] = {
    "youtube": "https://www.youtube.com",
    "google": "https://www.google.com",
    "wikipedia": "https://www.wikipedia.org",
    "browser": "https://www.google.com",
    "github": "https://github.com",
    "gmail": "https://mail.google.com",
    "outlook": "https://outlook.live.com",
    "chatgpt": "https://chatgpt.com",
    "reddit": "https://www.reddit.com",
    "x": "https://x.com",
    "twitter": "https://x.com",
    "instagram": "https://www.instagram.com",
    "facebook": "https://www.facebook.com",
    "linkedin": "https://www.linkedin.com",
    "netflix": "https://www.netflix.com",
    "amazon": "https://www.amazon.com",
    "maps": "https://maps.google.com",
    "google maps": "https://maps.google.com",
    "drive": "https://drive.google.com",
    "google drive": "https://drive.google.com",
    "docs": "https://docs.google.com",
    "google docs": "https://docs.google.com",
    "sheets": "https://sheets.google.com",
    "google sheets": "https://sheets.google.com",
    "slides": "https://slides.google.com",
    "google slides": "https://slides.google.com",
    "calendar": "https://calendar.google.com",
    "google calendar": "https://calendar.google.com",
    "translate": "https://translate.google.com",
    "google translate": "https://translate.google.com",
    "stackoverflow": "https://stackoverflow.com",
    "stack overflow": "https://stackoverflow.com",
    "twitch": "https://www.twitch.tv",
    "whatsapp web": "https://web.whatsapp.com",
    "spotify web": "https://open.spotify.com",
    "notion": "https://www.notion.so",
    "claude": "https://claude.ai",
    "gemini": "https://gemini.google.com",
}

# Friendly labels for website responses.
_WEBSITE_LABELS: dict[str, str] = {
    "youtube": "YouTube",
    "google": "Google",
    "wikipedia": "Wikipedia",
    "browser": "your browser",
    "github": "GitHub",
    "gmail": "Gmail",
    "outlook": "Outlook",
    "chatgpt": "ChatGPT",
    "reddit": "Reddit",
    "x": "X",
    "twitter": "X",
    "instagram": "Instagram",
    "facebook": "Facebook",
    "linkedin": "LinkedIn",
    "netflix": "Netflix",
    "amazon": "Amazon",
    "maps": "Google Maps",
    "google maps": "Google Maps",
    "drive": "Google Drive",
    "google drive": "Google Drive",
    "docs": "Google Docs",
    "google docs": "Google Docs",
    "sheets": "Google Sheets",
    "google sheets": "Google Sheets",
    "slides": "Google Slides",
    "google slides": "Google Slides",
    "calendar": "Google Calendar",
    "google calendar": "Google Calendar",
    "translate": "Google Translate",
    "google translate": "Google Translate",
    "stackoverflow": "Stack Overflow",
    "stack overflow": "Stack Overflow",
    "twitch": "Twitch",
    "whatsapp web": "WhatsApp Web",
    "spotify web": "Spotify Web",
    "notion": "Notion",
    "claude": "Claude",
    "gemini": "Gemini",
}

# Natural names -> Windows ms-settings: URIs.
WINDOWS_SETTINGS: dict[str, str] = {
    "settings": "ms-settings:",
    "windows settings": "ms-settings:",
    "wifi": "ms-settings:network-wifi",
    "wi-fi": "ms-settings:network-wifi",
    "wifi settings": "ms-settings:network-wifi",
    "network": "ms-settings:network-status",
    "network settings": "ms-settings:network-status",
    "bluetooth": "ms-settings:bluetooth",
    "bluetooth settings": "ms-settings:bluetooth",
    "display": "ms-settings:display",
    "display settings": "ms-settings:display",
    "sound": "ms-settings:sound",
    "sound settings": "ms-settings:sound",
    "audio settings": "ms-settings:sound",
    "battery": "ms-settings:batterysaver",
    "battery settings": "ms-settings:batterysaver",
    "power": "ms-settings:powersleep",
    "power settings": "ms-settings:powersleep",
    "storage": "ms-settings:storagesense",
    "storage settings": "ms-settings:storagesense",
    "apps": "ms-settings:appsfeatures",
    "installed apps": "ms-settings:appsfeatures",
    "windows update": "ms-settings:windowsupdate",
    "update": "ms-settings:windowsupdate",
    "privacy": "ms-settings:privacy",
    "personalization": "ms-settings:personalization",
    "themes": "ms-settings:themes",
    "taskbar": "ms-settings:taskbar",
    "date and time": "ms-settings:dateandtime",
    "mouse": "ms-settings:mousetouchpad",
    "keyboard": "ms-settings:easeofaccess-keyboard",
    "accessibility": "ms-settings:easeofaccess-display",
    "camera privacy": "ms-settings:privacy-webcam",
    "startup apps": "ms-settings:startupapps",
    "about": "ms-settings:about",
}

_SETTINGS_LABELS: dict[str, str] = {
    "settings": "Settings",
    "windows settings": "Windows Settings",
    "wifi": "Wi-Fi settings",
    "wi-fi": "Wi-Fi settings",
    "wifi settings": "Wi-Fi settings",
    "network": "Network settings",
    "network settings": "Network settings",
    "bluetooth": "Bluetooth settings",
    "bluetooth settings": "Bluetooth settings",
    "display": "Display settings",
    "display settings": "Display settings",
    "sound": "Sound settings",
    "sound settings": "Sound settings",
    "audio settings": "Audio settings",
    "battery": "Battery settings",
    "battery settings": "Battery settings",
    "power": "Power settings",
    "power settings": "Power settings",
    "storage": "Storage settings",
    "storage settings": "Storage settings",
    "apps": "Apps settings",
    "installed apps": "Installed apps settings",
    "windows update": "Windows Update",
    "update": "Windows Update",
    "privacy": "Privacy settings",
    "personalization": "Personalization settings",
    "themes": "Themes settings",
    "taskbar": "Taskbar settings",
    "date and time": "Date and time settings",
    "mouse": "Mouse settings",
    "keyboard": "Keyboard settings",
    "accessibility": "Accessibility settings",
    "camera privacy": "Camera privacy settings",
    "startup apps": "Startup apps settings",
    "about": "About settings",
}

# Built-in Windows tools -> safe URI/shell string or exact argv list (never shell strings).
BUILTIN_TOOLS: dict[str, str | list[str]] = {
    "calculator": ["calc.exe"],
    "calc": ["calc.exe"],
    "notepad": ["notepad.exe"],
    "paint": ["mspaint.exe"],
    "mspaint": ["mspaint.exe"],
    "explorer": ["explorer.exe"],
    "file explorer": ["explorer.exe"],
    "files": ["explorer.exe"],
    "this pc": "shell:MyComputerFolder",
    "task manager": ["taskmgr.exe"],
    "snipping tool": ["snippingtool.exe"],
    "control panel": ["control.exe"],
    "device manager": ["mmc.exe", "devmgmt.msc"],
    "recycle bin": "shell:RecycleBinFolder",
    "camera": "microsoft.windows.camera:",
    "magnifier": ["magnify.exe"],
    "on screen keyboard": ["osk.exe"],
    "on-screen keyboard": ["osk.exe"],
    "clock": "ms-clock:",
    "alarms": "ms-clock:",
    "photos": "ms-photos:",
    "store": "ms-windows-store:",
    "microsoft store": "ms-windows-store:",
    "terminal": ["wt.exe"],
    "windows terminal": ["wt.exe"],
    "wordpad": ["write.exe"],
}

_TOOL_LABELS: dict[str, str] = {
    "calculator": "Calculator",
    "calc": "Calculator",
    "notepad": "Notepad",
    "paint": "Paint",
    "mspaint": "Paint",
    "explorer": "File Explorer",
    "file explorer": "File Explorer",
    "files": "File Explorer",
    "this pc": "This PC",
    "task manager": "Task Manager",
    "snipping tool": "Snipping Tool",
    "control panel": "Control Panel",
    "device manager": "Device Manager",
    "recycle bin": "Recycle Bin",
    "camera": "Camera",
    "magnifier": "Magnifier",
    "on screen keyboard": "On-Screen Keyboard",
    "on-screen keyboard": "On-Screen Keyboard",
    "clock": "Clock",
    "alarms": "Alarms & Clock",
    "photos": "Photos",
    "store": "Microsoft Store",
    "microsoft store": "Microsoft Store",
    "terminal": "Windows Terminal",
    "windows terminal": "Windows Terminal",
    "wordpad": "WordPad",
}

_HOME = Path.home()

# Standard user folders relative to Path.home().
USER_FOLDERS: dict[str, Path] = {
    "home": _HOME,
    "downloads": _HOME / "Downloads",
    "documents": _HOME / "Documents",
    "pictures": _HOME / "Pictures",
    "music": _HOME / "Music",
    "videos": _HOME / "Videos",
    "desktop": _HOME / "Desktop",
    "onedrive": _HOME / "OneDrive",
    "screenshots": _HOME / "Pictures" / "Screenshots",
}

# Ordered list of folders searched for safe local file/folder lookup.
_LOCAL_LOOKUP_FOLDERS: tuple[str, ...] = (
    "desktop",
    "downloads",
    "documents",
    "pictures",
    "music",
    "videos",
)

# Strict allowlist of non-executable document/media extensions for local file lookup.
SAFE_LOCAL_EXTENSIONS: frozenset[str] = frozenset({
    ".pdf",
    ".txt",
    ".md",
    ".csv",
    ".docx",
    ".xlsx",
    ".pptx",
    ".png",
    ".jpg",
    ".jpeg",
    ".mp3",
    ".mp4",
    ".wav",
})

# Extensions that should not be treated as bare website domains when no scheme is provided.
_NON_DOMAIN_EXTENSIONS: frozenset[str] = frozenset({
    "pdf", "txt", "md", "csv", "doc", "docx", "xls", "xlsx", "ppt", "pptx",
    "png", "jpg", "jpeg", "gif", "bmp", "webp", "mp3", "mp4", "wav", "mkv",
    "avi", "flac", "log", "ini", "cfg", "json", "xml", "yaml", "yml",
    "bat", "ps1", "cmd", "vbs", "exe", "msi", "lnk", "dll",
})

_IN_BROWSER_RE = re.compile(r"\s+in\s+(?:my|the|my default)\s+browser$", re.IGNORECASE)
_SPOKEN_DOT_RE = re.compile(r"\s+dot\s+", re.IGNORECASE)
_LEADING_FILLER_RE = re.compile(r"^(?:the|my|app)\s+", re.IGNORECASE)
_TRAILING_FILLER_RE = re.compile(
    r"\s+(?:settings\s+page|application|website|app)$",
    re.IGNORECASE,
)
_HOST_LABEL = r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?"
_HOST_RE = re.compile(rf"^(?:{_HOST_LABEL}\.)+{_HOST_LABEL}$", re.IGNORECASE)


def normalize_target(target: str | None) -> str:
    """Clean spoken filler words and normalize spoken domains like 'github dot com'."""
    if not isinstance(target, str):
        return ""
    cleaned = re.sub(r"\s+", " ", target.strip())
    if not cleaned:
        return ""
    cleaned = cleaned.rstrip(".!?").strip()
    cleaned = _IN_BROWSER_RE.sub("", cleaned).strip()
    cleaned = _SPOKEN_DOT_RE.sub(".", cleaned)
    cleaned = cleaned.lower()

    while True:
        updated = _TRAILING_FILLER_RE.sub("", cleaned).strip()
        updated = _LEADING_FILLER_RE.sub("", updated).strip()
        if updated == cleaned:
            break
        cleaned = updated

    return cleaned


def valid_website_url(target: str | None) -> Optional[str]:
    """Validate an explicit website domain or http/https URL safely.

    Rejects non-http(s) schemes, userinfo, whitespace, backslashes, control
    characters, invalid ports, invalid IDNA host labels, and bare local file names.
    """
    if not isinstance(target, str):
        return None
    raw = target.strip()
    if not raw:
        return None
    raw = _IN_BROWSER_RE.sub("", raw).strip()
    has_scheme = "://" in raw
    if not has_scheme:
        raw = _SPOKEN_DOT_RE.sub(".", raw)
    # Strip trailing sentence punctuation only when it's not part of a URL path/query.
    if not has_scheme:
        raw = raw.rstrip("!?").strip()
        if raw.endswith(".") and raw.count(".") >= 2:
            raw = raw[:-1]

    if not raw or re.search(r"[\s\\\x00-\x1f\x7f]", raw):
        return None

    url = raw if has_scheme else f"https://{raw}"
    try:
        parts = urlsplit(url)
        host_raw = parts.hostname or ""
        if not host_raw:
            return None
        host = host_raw.encode("idna").decode("ascii")
        _ = parts.port
    except (ValueError, UnicodeError):
        return None

    if parts.scheme.lower() not in {"http", "https"}:
        return None
    if parts.username is not None or parts.password is not None:
        return None
    if not _HOST_RE.fullmatch(host):
        return None

    if not has_scheme and not parts.path and not parts.query and not parts.fragment:
        tld = host.rsplit(".", 1)[-1].lower()
        if tld in _NON_DOMAIN_EXTENSIONS:
            return None

    return url


def _is_safe_local_entry(entry: Path, parent_dir: Path) -> bool:
    """Return True if entry is a direct folder or allowlisted document/media file."""
    try:
        resolved_parent = parent_dir.resolve()
        resolved_entry = entry.resolve()
        if resolved_entry.parent != resolved_parent:
            return False
        if entry.is_dir():
            return True
        if entry.is_file():
            return entry.suffix.lower() in SAFE_LOCAL_EXTENSIONS
        return False
    except OSError:
        return False


def _find_local_entry(target: str) -> Optional[Path]:
    """Find an exact or single clear prefix match directly inside safe user folders."""
    key = target.strip().lower()
    if not key or "/" in key or "\\" in key or ".." in key:
        return None

    exact_matches: list[Path] = []
    prefix_matches: list[Path] = []

    for folder_key in _LOCAL_LOOKUP_FOLDERS:
        folder = USER_FOLDERS.get(folder_key)
        if not folder:
            continue
        try:
            if not folder.exists() or not folder.is_dir():
                continue
            entries = list(folder.iterdir())
        except OSError:
            continue

        for entry in entries:
            if not _is_safe_local_entry(entry, folder):
                continue
            name_lower = entry.name.lower()
            stem_lower = entry.stem.lower() if entry.is_file() else name_lower
            if name_lower == key or stem_lower == key:
                exact_matches.append(entry)
            elif len(key) >= 2 and (name_lower.startswith(key) or stem_lower.startswith(key)):
                prefix_matches.append(entry)

    if len(exact_matches) == 1:
        return exact_matches[0]
    if exact_matches:
        return None
    if len(prefix_matches) == 1:
        return prefix_matches[0]
    return None


def _clean_registry_exe_path(value: object) -> Optional[Path]:
    if not isinstance(value, str):
        return None
    cleaned = value.strip().strip('"').strip()
    if not cleaned:
        return None
    path = Path(cleaned)
    try:
        if path.suffix.lower() == ".exe" and path.is_file():
            return path
    except OSError:
        return None
    return None


def _find_in_registry(exes: list[str], hive: int) -> Optional[Path]:
    if winreg is None or not exes:
        return None
    for exe in exes:
        try:
            with winreg.OpenKey(hive, rf"{_APP_PATHS_SUBKEY}\{exe}") as reg_key:
                value, _ = winreg.QueryValueEx(reg_key, None)
        except OSError:
            continue
        found = _clean_registry_exe_path(value)
        if found is not None:
            return found
    return None


def _find_in_install_dirs(key: str) -> Optional[Path]:
    location_key = _INSTALL_KEY_ALIASES.get(key, key)
    candidates = _APP_INSTALL_LOCATIONS.get(location_key, ())
    for env_var, rel_path in candidates:
        base = os.environ.get(env_var)
        if not base:
            continue
        path = Path(base) / rel_path
        try:
            if path.is_file():
                return path
        except OSError:
            continue

    if location_key == "discord":
        local_app_data = os.environ.get("LOCALAPPDATA")
        if local_app_data:
            discord_root = Path(local_app_data) / "Discord"
            try:
                if discord_root.is_dir():
                    app_dirs = sorted(
                        (p for p in discord_root.iterdir() if p.is_dir() and p.name.lower().startswith("app-")),
                        key=lambda p: p.name,
                        reverse=True,
                    )
                    for app_dir in app_dirs:
                        exe = app_dir / "Discord.exe"
                        if exe.is_file():
                            return exe
            except OSError:
                pass
    return None


def _find_on_path(exes: list[str]) -> Optional[Path]:
    for exe in exes:
        found = shutil.which(exe)
        if not found:
            continue
        path = Path(found)
        try:
            if path.suffix.lower() == ".exe" and path.is_file():
                return path
        except OSError:
            continue
    return None


def _start_menu_dirs() -> list[Path]:
    dirs: list[Path] = []
    for env_var in ("ProgramData", "APPDATA"):
        base = os.environ.get(env_var)
        if base:
            dirs.append(Path(base) / "Microsoft" / "Windows" / "Start Menu" / "Programs")
    return dirs


def _get_start_menu_shortcuts() -> list[tuple[str, Path]]:
    global _shortcut_cache, _shortcut_cache_ts
    now = time.monotonic()
    with _shortcut_lock:
        if _shortcut_cache is not None and (now - _shortcut_cache_ts) < _SHORTCUT_CACHE_TTL:
            return _shortcut_cache

    entries: list[tuple[str, Path]] = []
    for root in _start_menu_dirs():
        try:
            if not root.is_dir():
                continue
            for lnk in root.rglob("*.lnk"):
                entries.append((lnk.stem.lower(), lnk))
        except OSError:
            continue

    with _shortcut_lock:
        _shortcut_cache = entries
        _shortcut_cache_ts = now
    return entries


def _find_start_menu_shortcut(names: list[str]) -> Optional[Path]:
    candidates = [n.strip().lower() for n in names if n and n.strip()]
    if not candidates:
        return None
    shortcuts = _get_start_menu_shortcuts()

    # Exact stem match first (deterministic).
    for cand in candidates:
        for stem, path in shortcuts:
            if stem == cand:
                return path

    # Single unambiguous non-noise word/prefix match second.
    matches: list[Path] = []
    seen: set[Path] = set()
    for cand in candidates:
        if len(cand) < 3:
            continue
        for stem, path in shortcuts:
            if path in seen:
                continue
            if any(noise in stem for noise in _SHORTCUT_NOISE_TERMS):
                continue
            if stem.startswith(cand + " ") or stem.endswith(" " + cand):
                seen.add(path)
                matches.append(path)
    if len(matches) == 1:
        return matches[0]
    return None


def find_app_executable(target: str | None) -> Optional[Path]:
    """Locate an installed desktop app executable or Start Menu shortcut quickly.

    Search order:
    1) HKCU Windows Registry App Paths
    2) Standard install directories (ensures standard Firefox beats Dev Edition in HKLM)
    3) HKLM Windows Registry App Paths
    4) shutil.which (.exe paths only)
    5) Cached Start Menu .lnk scan
    """
    key = normalize_target(target)
    if not key or "/" in key or "\\" in key or ".." in key:
        return None

    canonical = APP_ALIASES.get(key)
    exes = APP_EXECUTABLES.get(key, [])
    if not exes and canonical:
        exes = APP_EXECUTABLES.get(canonical.lower(), [])

    if exes:
        # 1) HKCU App Paths (user-level override).
        if winreg is not None:
            found = _find_in_registry(exes, winreg.HKEY_CURRENT_USER)
            if found is not None:
                return found

        # 2) Standard install directories.
        found = _find_in_install_dirs(key)
        if found is not None:
            return found

        # 3) HKLM App Paths (machine-wide fallback).
        if winreg is not None:
            found = _find_in_registry(exes, winreg.HKEY_LOCAL_MACHINE)
            if found is not None:
                return found

        # 4) PATH lookup (.exe only).
        found = _find_on_path(exes)
        if found is not None:
            return found

    # 5) Cached Start Menu .lnk scan (skip dotted filenames unless known alias).
    if canonical or "." not in key:
        search_names: list[str] = [key]
        if canonical and canonical.lower() != key:
            search_names.append(canonical)
        if key == "firefox" and "mozilla firefox" not in [n.lower() for n in search_names]:
            search_names.append("Mozilla Firefox")
        found = _find_start_menu_shortcut(search_names)
        if found is not None:
            return found

    return None


_CAMERA_URI = "microsoft.windows.camera:"
_CAMERA_FALLBACK_ARGS = [
    "explorer.exe",
    r"shell:AppsFolder\Microsoft.WindowsCamera_8wekyb3d8bbwe!App",
]


def _is_access_denied(error: OSError) -> bool:
    return isinstance(error, PermissionError) or getattr(error, "winerror", None) == 5


def _launch_startfile(path_or_uri: str, label: str) -> str:
    try:
        os.startfile(path_or_uri)
    except OSError as error:
        if path_or_uri.lower() == _CAMERA_URI:
            try:
                subprocess.Popen(list(_CAMERA_FALLBACK_ARGS))
                return f"Opening {label}."
            except OSError as fallback_error:
                if _is_access_denied(fallback_error):
                    return f"Windows blocked opening {label} in this session."
                return f"Windows could not open {label}."
        if _is_access_denied(error):
            return f"Windows blocked opening {label} in this session."
        return f"Windows could not open {label}."
    return f"Opening {label}."


def _launch_process(args: list[str], label: str) -> str:
    try:
        subprocess.Popen(list(args))
    except OSError:
        return f"Windows could not open {label}."
    return f"Opening {label}."


def _launch_website(url: str, label: str) -> str:
    if network_status.is_offline():
        return network_status.OFFLINE_MESSAGE
    try:
        opened = webbrowser.open(url)
    except OSError:
        return "Windows could not open the default browser."
    if not opened:
        return "Windows could not open the default browser."
    return f"Opening {label}."


def resolve_open(
    target: str | None,
    open_installed_app: Optional[Callable[[str], Optional[str]]] = None,
) -> str:
    """Resolve and safely open a setting, tool, folder, website, app, or local file."""
    if not isinstance(target, str) or not target.strip():
        return "Please tell me what you want to open."

    raw_target = target.strip()
    key = normalize_target(raw_target)
    if not key:
        return "Please tell me what you want to open."

    # 1) Windows settings URIs.
    settings_uri = WINDOWS_SETTINGS.get(key)
    if settings_uri:
        label = _SETTINGS_LABELS.get(key, key.title())
        return _launch_startfile(settings_uri, label)

    # 2) Built-in Windows tools.
    tool_descriptor = BUILTIN_TOOLS.get(key)
    if tool_descriptor is not None:
        label = _TOOL_LABELS.get(key, key.title())
        if isinstance(tool_descriptor, str):
            return _launch_startfile(tool_descriptor, label)
        return _launch_process(tool_descriptor, label)

    # 3) Standard user folders.
    folder_path = USER_FOLDERS.get(key)
    if folder_path is not None and folder_path.exists():
        label = "OneDrive folder" if key == "onedrive" else f"{key.title()} folder"
        return _launch_startfile(str(folder_path), label)

    # 4) Known website aliases.
    website_url = WEBSITE_ALIASES.get(key)
    if website_url:
        label = _WEBSITE_LABELS.get(key, key.title())
        return _launch_website(website_url, label)

    # 5) Explicit website domain or http/https URL.
    explicit_url = valid_website_url(raw_target) or valid_website_url(key)
    if explicit_url:
        label = raw_target if valid_website_url(raw_target) else key
        return _launch_website(explicit_url, label)

    # 6) Fast direct app discovery (Registry, install dirs, PATH .exe, Start Menu .lnk).
    canonical_app = APP_ALIASES.get(key)
    direct_path = find_app_executable(key)
    if direct_path is None and key != raw_target.lower():
        direct_path = find_app_executable(raw_target)
    if direct_path is not None:
        label = canonical_app or direct_path.stem or raw_target
        if direct_path.suffix.lower() == ".lnk":
            return _launch_startfile(str(direct_path), label)
        return _launch_process([str(direct_path)], label)

    # 7) Known app aliases -> installed Start Menu app fallback.
    tried_names: set[str] = set()
    if canonical_app and open_installed_app is not None:
        tried_names.add(canonical_app.lower())
        result = open_installed_app(canonical_app)
        if result:
            return result

    # 8) Fallback installed app lookup using the raw target.
    if open_installed_app is not None and raw_target.lower() not in tried_names:
        result = open_installed_app(raw_target)
        if result:
            return result

    # 9) Safe local file/folder lookup inside direct user folders.
    local_match = _find_local_entry(key)
    if local_match is None and key != raw_target.lower():
        local_match = _find_local_entry(raw_target)
    if local_match is not None:
        return _launch_startfile(str(local_match), local_match.name)

    if canonical_app or key in APP_EXECUTABLES:
        missing_label = canonical_app or key.title()
        return f"{missing_label} does not appear to be installed on this PC."

    return f"I couldn't find {raw_target} to open."
