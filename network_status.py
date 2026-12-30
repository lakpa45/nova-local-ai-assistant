"""Windows internet status for commands that need a remote service."""
import threading
import time
import comtypes
from comtypes.client import CreateObject

OFFLINE_MESSAGE = "This command needs an internet connection. Please connect to the internet and try again."
_CACHE_TTL_SECONDS = 4.0
_CACHE_LOCK = threading.Lock()
_CACHED_OFFLINE = None
_CACHED_AT = 0.0


def is_offline():
    # The Network List Manager checks Windows connectivity without fetching a page.
    global _CACHED_OFFLINE, _CACHED_AT
    now = time.monotonic()
    with _CACHE_LOCK:
        if _CACHED_OFFLINE is not None and (now - _CACHED_AT) < _CACHE_TTL_SECONDS:
            return _CACHED_OFFLINE
    try:
        comtypes.CoInitialize()
        try:
            manager = CreateObject("{DCB00C01-570F-4A9B-8D69-199FDBA5723B}", dynamic=True)
            result = not bool(manager.IsConnectedToInternet)
        finally:
            comtypes.CoUninitialize()
    except OSError:
        # An unavailable status service should not prevent a browser request.
        result = False
    with _CACHE_LOCK:
        _CACHED_OFFLINE = result
        _CACHED_AT = time.monotonic()
    return result
