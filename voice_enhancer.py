"""Audio preprocessing, adaptive VAD, wake-word, and transcript helpers for NOVA."""

import re

import numpy as np

TARGET_RMS = 3200.0
MIN_SPEECH_RMS = 15.0
MAX_GAIN = 12.0
INT16_MAX = 32767.0

_WAKE_SINGLE_RE = re.compile(r"\b(?:nova's|novah|noba|nova)\b")
_WAKE_SPLIT_RE = re.compile(r"\bno\s+va\b")

_ARTIFACT_TAG_RE = re.compile(r"\[(?:blank[_\s]*audio|music|silence)\]", re.IGNORECASE)
_HALLUCINATION_RE = re.compile(
    r"^(?:thank you for watching|thanks for watching|subscribe)[.!?]*$",
    re.IGNORECASE,
)
_WHITESPACE_RE = re.compile(r"\s+")


def preprocess_audio(
    audio,
    target_rms=TARGET_RMS,
    max_gain=MAX_GAIN,
    min_rms=MIN_SPEECH_RMS,
):
    """Normalize quiet int16/float audio with DC removal and soft clipping.

    Returns an ``np.int16`` array preserving the input shape (or an empty
    ``int16`` array for empty/None input).
    """
    if audio is None:
        return np.array([], dtype=np.int16)

    arr = np.asarray(audio)
    if arr.size == 0:
        return np.zeros(arr.shape, dtype=np.int16)

    orig_shape = arr.shape
    is_float = np.issubdtype(arr.dtype, np.floating)
    samples = np.nan_to_num(arr.astype(np.float32, copy=True).ravel(), nan=0.0, posinf=0.0, neginf=0.0)

    if is_float:
        peak = float(np.max(np.abs(samples))) if samples.size else 0.0
        if peak <= 1.5:
            samples *= INT16_MAX

    # Remove DC offset.
    samples -= float(np.mean(samples))

    rms = float(np.sqrt(np.mean(samples * samples)))
    if rms >= min_rms and target_rms > 0.0:
        gain = min(float(max_gain), float(target_rms) / rms)
        if gain > 1.0:
            samples *= gain
        # Smooth soft saturation limiter keeps output safely inside int16 range.
        samples = INT16_MAX * np.tanh(samples / INT16_MAX)
    else:
        samples = np.clip(samples, -INT16_MAX, INT16_MAX)

    return np.rint(samples).astype(np.int16).reshape(orig_shape)


def adaptive_threshold(noise_rms, base=180.0, factor=2.6, max_threshold=1200.0):
    """Compute a dynamic speech-detection RMS threshold above the ambient noise floor."""
    try:
        noise = float(noise_rms)
    except (TypeError, ValueError):
        noise = 0.0

    if not np.isfinite(noise) or noise < 0.0:
        noise = 0.0

    base_val = float(base)
    max_val = float(max_threshold)
    threshold = max(base_val, noise * float(factor))
    return min(max_val, threshold)


def build_whisper_options():
    """Return domain-tuned Faster-Whisper ``transcribe()`` keyword arguments."""
    return {
        "language": "en",
        "beam_size": 1,
        "best_of": 1,
        "vad_filter": True,
        "vad_parameters": {"min_silence_duration_ms": 350},
        "condition_on_previous_text": False,
        "temperature": 0.0,
        "initial_prompt": (
            "NOVA voice assistant commands: open browser, Chrome, Edge, YouTube, "
            "Google, Spotify, WhatsApp, Discord, VS Code, Calculator, Notepad, "
            "Settings, Wi-Fi, Task Manager, battery status, memory usage, "
            "volume up, volume down, mute, screenshot, timer, reminders, help."
        ),
    }


def is_wake_word(text):
    """Return True if *text* contains 'nova' or a close Vosk phonetic mishear."""
    if not text or not isinstance(text, str):
        return False

    normalized = text.lower().replace("\u2019", "'")
    return bool(_WAKE_SINGLE_RE.search(normalized) or _WAKE_SPLIT_RE.search(normalized))


def clean_transcript(text):
    """Remove Whisper silence artifacts/hallucinations and normalize whitespace."""
    if not text or not isinstance(text, str):
        return ""

    cleaned = _ARTIFACT_TAG_RE.sub(" ", text)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    if not cleaned:
        return ""

    if _HALLUCINATION_RE.match(cleaned):
        return ""

    return cleaned
