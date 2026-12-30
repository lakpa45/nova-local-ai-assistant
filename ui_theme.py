"""OpenAI Codex-style dark desktop design system for NOVA."""

from __future__ import annotations

THEME = {
    # Surfaces
    "bg_root": "#0D0D0D",
    "bg_sidebar": "#111111",
    "bg_surface": "#171717",
    "bg_elevated": "#1F1F1F",
    "bg_input": "#1A1A1A",
    "bg_hover": "#262626",
    "bg_hud": "#111111",
    # Borders
    "border_subtle": "#262626",
    "border_default": "#303030",
    "border_strong": "#404040",
    # Text
    "text_primary": "#ECECEC",
    "text_secondary": "#A1A1AA",
    "text_muted": "#71717A",
    # Monochrome primary accent
    "accent_primary": "#ECECEC",
    "accent_primary_hover": "#D4D4D8",
    "accent_primary_text": "#0D0D0D",
    "accent_subtle": "#262626",
    # Semantic statuses
    "status_ready": "#10A37F",
    "status_ready_bg": "#0F2922",
    "status_listening": "#F59E0B",
    "status_listening_bg": "#2B1F0A",
    "status_thinking": "#A78BFA",
    "status_thinking_bg": "#1F1A33",
    "status_speaking": "#38BDF8",
    "status_speaking_bg": "#0D2533",
    "status_danger": "#EF4444",
    "status_danger_bg": "#7F1D1D",
    "status_danger_hover": "#991B1B",
    "status_danger_subtle": "#2A1215",
    # Visualizer & orb defaults
    "viz_idle": "#3F3F46",
    "orb_core_bg": "#151515",
    "orb_ring_outer": "#242424",
    "orb_ring_inner": "#2E2E2E",
}

FONT_UI = "Segoe UI"
FONT_MONO = "Consolas"

FONTS = {
    "brand": (FONT_UI, 15, "bold"),
    "heading": (FONT_UI, 14, "bold"),
    "title": (FONT_UI, 13, "bold"),
    "section": (FONT_UI, 10, "bold"),
    "body": (FONT_UI, 12),
    "body_sm": (FONT_UI, 11),
    "button": (FONT_UI, 11, "bold"),
    "button_sm": (FONT_UI, 10),
    "caption": (FONT_UI, 10),
    "mono": (FONT_MONO, 12),
    "mono_sm": (FONT_MONO, 11),
    "mono_xs": (FONT_MONO, 10),
    "composer": (FONT_MONO, 12),
    "pill": (FONT_MONO, 10),
    "telemetry": (FONT_MONO, 10),
}

RADIUS = {
    "xs": 4,
    "sm": 6,
    "md": 8,
    "lg": 10,
    "card": 12,
    "composer": 14,
    "hud": 16,
    "pill": 999,
}

SPACING = {
    "xs": 4,
    "sm": 8,
    "md": 12,
    "lg": 16,
    "xl": 20,
    "xxl": 24,
}

STATE_COLORS = {
    "idle": THEME["status_ready"],
    "ready": THEME["status_ready"],
    "listening": THEME["status_listening"],
    "thinking": THEME["status_thinking"],
    "speaking": THEME["status_speaking"],
    "error": THEME["status_danger"],
    "danger": THEME["status_danger"],
}

STATE_BACKGROUNDS = {
    "idle": THEME["status_ready_bg"],
    "ready": THEME["status_ready_bg"],
    "listening": THEME["status_listening_bg"],
    "thinking": THEME["status_thinking_bg"],
    "speaking": THEME["status_speaking_bg"],
    "error": THEME["status_danger_subtle"],
    "danger": THEME["status_danger_subtle"],
}

LEGACY_COLOR_MAP = {
    "#00f2ff": THEME["status_ready"],
    "#00c2cc": THEME["status_ready"],
    "#75e5cf": THEME["status_ready"],
    "#f6e05e": THEME["status_listening"],
    "#ffcb77": THEME["status_speaking"],
    "#63b3ed": THEME["status_speaking"],
    "#c0a0ff": THEME["status_thinking"],
    "#805ad5": THEME["status_thinking"],
    "#fc8181": THEME["status_danger"],
    "#f56565": THEME["status_danger"],
    "#e53e3e": THEME["status_danger"],
    "#9b2c2c": THEME["status_danger"],
}


def pet_state_color(state: str | None) -> str:
    """Return the Codex accent color for a visualizer/orb state."""
    return STATE_COLORS.get((state or "idle").lower(), THEME["status_ready"])


def status_state(status_text: str | None = "", explicit_color: str | None = None) -> str:
    """Infer a canonical status state from UI status text or legacy color."""
    text = (status_text or "").strip().lower()
    if any(
        token in text
        for token in ("error", "unavailable", "failed", "denied", "critical")
    ):
        return "error"
    if any(token in text for token in ("speaking", "responding")):
        return "speaking"
    if any(
        token in text
        for token in ("thinking", "understanding", "loading", "processing", "working")
    ):
        return "thinking"
    if any(
        token in text
        for token in ("listening", "speak now", "detected", "hearing", "recording")
    ):
        return "listening"
    if any(
        token in text
        for token in ("ready", "online", "awaiting", "say nova", "say jarvis", "stopped", "cancelled", "canceled")
    ):
        return "ready"

    color = (explicit_color or "").strip().lower()
    if color in ("#fc8181", "#f56565", "#e53e3e", "#9b2c2c", THEME["status_danger"].lower()):
        return "error"
    if color in ("#63b3ed", "#ffcb77", THEME["status_speaking"].lower()):
        return "speaking"
    if color in ("#c0a0ff", "#805ad5", THEME["status_thinking"].lower()):
        return "thinking"
    if color in ("#f6e05e", THEME["status_listening"].lower()):
        return "listening"
    return "ready"


def normalize_legacy_color(color: str | None, fallback: str | None = None) -> str:
    """Map legacy neon/palette hex colors to refined Codex equivalents."""
    if not color:
        return fallback or THEME["status_ready"]
    normalized = color.strip().lower()
    return LEGACY_COLOR_MAP.get(normalized, color)


def status_color(status_text: str | None = "", explicit_color: str | None = None) -> str:
    """Resolve a subtle Codex foreground/accent color for a status message."""
    state = status_state(status_text, explicit_color)
    return STATE_COLORS[state]


def status_bg(status_text: str | None = "", explicit_color: str | None = None) -> str:
    """Resolve a subtle tinted pill background matching a status message."""
    state = status_state(status_text, explicit_color)
    return STATE_BACKGROUNDS[state]


def status_style(status_text: str | None = "", explicit_color: str | None = None) -> dict[str, str]:
    """Return foreground, background, and canonical state for a status badge."""
    state = status_state(status_text, explicit_color)
    return {
        "state": state,
        "fg": STATE_COLORS[state],
        "bg": STATE_BACKGROUNDS[state],
        "border": blend_hex(STATE_COLORS[state], THEME["bg_surface"], 0.30),
    }


def blend_hex(fg: str, bg: str, alpha: float) -> str:
    """Blend two #RRGGBB colors using alpha in [0.0, 1.0]."""
    alpha = max(0.0, min(1.0, float(alpha)))
    fg_hex = fg.lstrip("#")
    bg_hex = bg.lstrip("#")
    if len(fg_hex) != 6 or len(bg_hex) != 6:
        return fg
    fr, fg_c, fb = int(fg_hex[0:2], 16), int(fg_hex[2:4], 16), int(fg_hex[4:6], 16)
    br, bg_c, bb = int(bg_hex[0:2], 16), int(bg_hex[2:4], 16), int(bg_hex[4:6], 16)
    r = round(br + (fr - br) * alpha)
    g = round(bg_c + (fg_c - bg_c) * alpha)
    b = round(bb + (fb - bb) * alpha)
    return f"#{r:02X}{g:02X}{b:02X}"
