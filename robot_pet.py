"""Minimal geometric AI orb / waveform companion for NOVA's floating HUD."""

from __future__ import annotations

import math
import time
import tkinter as tk

from ui_theme import THEME, blend_hex, pet_state_color


class RobotPet(tk.Canvas):
    """Codex-style geometric AI orb with smooth state-driven Canvas animations."""

    def __init__(self, parent, bg: str | None = None, width: int = 240, height: int = 130):
        self._bg = bg or THEME["bg_hud"]
        self._width = int(width)
        self._height = int(height)
        super().__init__(
            parent,
            width=self._width,
            height=self._height,
            bg=self._bg,
            highlightthickness=0,
            bd=0,
        )

    def _current_bg(self) -> str:
        try:
            bg = self.cget("bg")
            if isinstance(bg, str) and bg.startswith("#") and len(bg) == 7:
                return bg
        except tk.TclError:
            pass
        return self._bg

    def _width_height(self) -> tuple[float, float]:
        w = self.winfo_width()
        h = self.winfo_height()
        if w <= 1 or h <= 1:
            return float(self._width), float(self._height)
        return float(w), float(h)

    def animate(self, state, level=0.0):
        self.delete("all")
        now = time.monotonic()
        mode = state if state in ("idle", "listening", "thinking", "speaking") else "idle"
        try:
            lvl = max(0.0, min(1.0, float(level)))
        except (TypeError, ValueError):
            lvl = 0.0

        bg = self._current_bg()
        accent = pet_state_color(mode)
        w, h = self._width_height()
        cx, cy = w * 0.5, h * 0.5
        unit = min(w, h) * 0.5  # 65px on default 240x130 canvas

        # Subtle precision hairline outer rings
        outer_r = unit * 0.88
        mid_r = unit * 0.68
        core_r = unit * 0.45

        if mode == "idle":
            pulse = 0.5 + 0.5 * math.sin(now * 2.1)
            breath = unit * 0.03 * pulse
            self._draw_glow_rings(cx, cy, core_r + breath, unit, accent, bg, 0.14 + 0.10 * pulse)
            self._draw_frame_rings(cx, cy, outer_r, mid_r, accent, bg, 0.10 + 0.05 * pulse)
            self._draw_core_disc(cx, cy, core_r + breath * 0.6, accent, bg, 0.34 + 0.16 * pulse)
            self._draw_idle_core(cx, cy, core_r, accent, bg, now, pulse)

        elif mode == "listening":
            energy = max(0.10, lvl)
            pulse = 0.5 + 0.5 * math.sin(now * 5.2)
            expand = unit * (0.04 * pulse + 0.13 * lvl)
            self._draw_glow_rings(cx, cy, core_r + expand * 0.7, unit, accent, bg, 0.18 + 0.22 * energy)
            self._draw_frame_rings(cx, cy, outer_r + expand * 0.35, mid_r + expand * 0.5, accent, bg, 0.22 + 0.24 * energy)
            self._draw_radial_waveform(cx, cy, mid_r + expand * 0.15, unit, accent, bg, now, energy)
            self._draw_core_disc(cx, cy, core_r + expand * 0.35, accent, bg, 0.55 + 0.35 * lvl)
            # Crisp inner responsive pulse ring
            inner_r = core_r * (0.48 + 0.18 * energy + 0.04 * pulse)
            self.create_oval(
                cx - inner_r, cy - inner_r, cx + inner_r, cy + inner_r,
                outline=blend_hex(accent, THEME["text_primary"], 0.25),
                width=1.8,
            )
            dot_r = max(2.2, core_r * (0.14 + 0.06 * energy))
            self.create_oval(
                cx - dot_r, cy - dot_r, cx + dot_r, cy + dot_r,
                fill=accent,
                outline="",
            )

        elif mode == "thinking":
            pulse = 0.5 + 0.5 * math.sin(now * 3.4)
            self._draw_glow_rings(cx, cy, core_r, unit, accent, bg, 0.16 + 0.10 * pulse)
            self._draw_frame_rings(cx, cy, outer_r, mid_r, accent, bg, 0.16)
            self._draw_core_disc(cx, cy, core_r, accent, bg, 0.40 + 0.16 * pulse)
            self._draw_orbit_arcs(cx, cy, mid_r, outer_r, accent, bg, now)
            # Three calm pulsing dots representing reasoning flow
            dot_spacing = core_r * 0.44
            for idx in (-1, 0, 1):
                phase = (now * 4.2 - idx * 0.7)
                wave = 0.5 + 0.5 * math.sin(phase)
                dr = 2.0 + 1.4 * wave
                dx = cx + idx * dot_spacing
                color = blend_hex(accent, bg, 0.32 + 0.68 * wave)
                self.create_oval(dx - dr, cy - dr, dx + dr, cy + dr, fill=color, outline="")

        else:  # speaking
            speech_energy = max(0.32, lvl)
            pulse = 0.5 + 0.5 * math.sin(now * 7.5)
            halo_boost = unit * (0.04 * pulse + 0.09 * speech_energy)
            self._draw_glow_rings(cx, cy, core_r + halo_boost * 0.6, unit, accent, bg, 0.20 + 0.16 * speech_energy)
            self._draw_frame_rings(cx, cy, outer_r + halo_boost * 0.25, mid_r + halo_boost * 0.4, accent, bg, 0.20 + 0.14 * pulse)
            self._draw_core_disc(cx, cy, core_r + halo_boost * 0.22, accent, bg, 0.52 + 0.25 * pulse)
            self._draw_equalizer(cx, cy, core_r, accent, bg, now, speech_energy)

    def _draw_glow_rings(
        self,
        cx: float,
        cy: float,
        base_r: float,
        unit: float,
        accent: str,
        bg: str,
        strength: float,
    ) -> None:
        for i, (offset, weight) in enumerate(((0.34, 0.22), (0.20, 0.42), (0.08, 0.68))):
            r = base_r + unit * offset
            tint = blend_hex(accent, bg, strength * weight)
            self.create_oval(
                cx - r, cy - r, cx + r, cy + r,
                fill=tint if i > 0 else "",
                outline=blend_hex(accent, bg, strength * (0.45 + 0.18 * i)),
                width=1,
            )

    def _draw_frame_rings(
        self,
        cx: float,
        cy: float,
        outer_r: float,
        mid_r: float,
        accent: str,
        bg: str,
        accent_alpha: float,
    ) -> None:
        outer_col = blend_hex(THEME["border_default"], bg, 0.85)
        mid_col = blend_hex(accent, bg, accent_alpha)
        self.create_oval(
            cx - outer_r, cy - outer_r, cx + outer_r, cy + outer_r,
            outline=outer_col,
            width=1,
        )
        self.create_oval(
            cx - mid_r, cy - mid_r, cx + mid_r, cy + mid_r,
            outline=mid_col,
            width=1,
        )
        # Subtle cardinal dial ticks outside the outer ring
        tick_col = blend_hex(THEME["border_strong"], bg, 0.72)
        for angle_deg in (0, 90, 180, 270):
            ang = math.radians(angle_deg)
            x1 = cx + math.cos(ang) * (outer_r - 3)
            y1 = cy + math.sin(ang) * (outer_r - 3)
            x2 = cx + math.cos(ang) * (outer_r + 3)
            y2 = cy + math.sin(ang) * (outer_r + 3)
            self.create_line(x1, y1, x2, y2, fill=tick_col, width=1)

    def _draw_core_disc(
        self,
        cx: float,
        cy: float,
        core_r: float,
        accent: str,
        bg: str,
        border_alpha: float,
    ) -> None:
        fill = blend_hex(THEME["orb_core_bg"], accent, 0.06)
        outline = blend_hex(accent, THEME["border_strong"], border_alpha)
        self.create_oval(
            cx - core_r, cy - core_r, cx + core_r, cy + core_r,
            fill=fill,
            outline=outline,
            width=1.4,
        )
        # Inner hairline bevel ring for subtle glass depth
        bevel_r = core_r - 4
        if bevel_r > 4:
            self.create_oval(
                cx - bevel_r, cy - bevel_r, cx + bevel_r, cy + bevel_r,
                outline=blend_hex(THEME["text_primary"], bg, 0.09),
                width=1,
            )

    def _draw_idle_core(
        self,
        cx: float,
        cy: float,
        core_r: float,
        accent: str,
        bg: str,
        now: float,
        pulse: float,
    ) -> None:
        # Clean minimal floating ring + centered subtle beacon dot
        ring_r = core_r * (0.44 + 0.05 * pulse)
        self.create_oval(
            cx - ring_r, cy - ring_r, cx + ring_r, cy + ring_r,
            outline=blend_hex(accent, bg, 0.45 + 0.30 * pulse),
            width=1.3,
        )
        # Gentle resting dot orbiting very subtly on the ring perimeter
        angle = now * 0.65
        ox = cx + math.cos(angle) * ring_r
        oy = cy + math.sin(angle) * ring_r
        self.create_oval(ox - 1.8, oy - 1.8, ox + 1.8, oy + 1.8, fill=accent, outline="")
        dot_r = 3.0 + 0.8 * pulse
        self.create_oval(
            cx - dot_r, cy - dot_r, cx + dot_r, cy + dot_r,
            fill=blend_hex(accent, THEME["text_primary"], 0.15 * pulse),
            outline="",
        )

    def _draw_radial_waveform(
        self,
        cx: float,
        cy: float,
        radius: float,
        unit: float,
        accent: str,
        bg: str,
        now: float,
        energy: float,
    ) -> None:
        count = 24
        for i in range(count):
            ang = (2 * math.pi * i) / count
            wave = (
                0.55
                + 0.25 * math.sin(now * 9.5 + i * 0.9)
                + 0.20 * math.cos(now * 6.0 - i * 1.4)
            )
            bar_len = max(2.5, unit * (0.04 + 0.18 * energy * wave))
            r0 = radius - bar_len * 0.25
            r1 = radius + bar_len * 0.75
            x0 = cx + math.cos(ang) * r0
            y0 = cy + math.sin(ang) * r0
            x1 = cx + math.cos(ang) * r1
            y1 = cy + math.sin(ang) * r1
            alpha = 0.35 + 0.65 * min(1.0, energy * 0.9 + 0.25 * wave)
            self.create_line(
                x0, y0, x1, y1,
                fill=blend_hex(accent, bg, alpha),
                width=2,
                capstyle=tk.ROUND,
            )

    def _draw_orbit_arcs(
        self,
        cx: float,
        cy: float,
        mid_r: float,
        outer_r: float,
        accent: str,
        bg: str,
        now: float,
    ) -> None:
        # Primary tapered progress arc (outer orbital)
        start_outer = (now * 165) % 360
        trail_r = (mid_r + outer_r) * 0.5
        for seg_idx, (offset, extent, alpha, width) in enumerate(
            (
                (-56, 46, 0.20, 1.5),
                (-18, 34, 0.50, 2.0),
                (12, 24, 0.95, 2.4),
            )
        ):
            self.create_arc(
                cx - trail_r, cy - trail_r, cx + trail_r, cy + trail_r,
                start=start_outer + offset,
                extent=extent,
                style=tk.ARC,
                outline=blend_hex(accent, bg, alpha),
                width=width,
            )
        # Glowing leading node on the outer arc
        lead_ang = math.radians(-(start_outer + 36))
        lx = cx + math.cos(lead_ang) * trail_r
        ly = cy + math.sin(lead_ang) * trail_r
        self.create_oval(
            lx - 3.2, ly - 3.2, lx + 3.2, ly + 3.2,
            fill=blend_hex(accent, THEME["text_primary"], 0.45),
            outline="",
        )

        # Subtle counter-rotating inner orbital arc
        start_inner = (-now * 110) % 360
        inner_orbit_r = mid_r * 0.84
        self.create_arc(
            cx - inner_orbit_r, cy - inner_orbit_r, cx + inner_orbit_r, cy + inner_orbit_r,
            start=start_inner,
            extent=90,
            style=tk.ARC,
            outline=blend_hex(accent, bg, 0.42),
            width=1.4,
        )

    def _draw_equalizer(
        self,
        cx: float,
        cy: float,
        core_r: float,
        accent: str,
        bg: str,
        now: float,
        energy: float,
    ) -> None:
        bar_count = 7
        span = core_r * 1.18
        step = span / (bar_count - 1)
        max_half_h = core_r * 0.56
        weights = (0.42, 0.72, 0.92, 1.0, 0.92, 0.72, 0.42)
        for i in range(bar_count):
            x = cx - span * 0.5 + i * step
            harmonic = (
                0.55
                + 0.30 * math.sin(now * 13.0 + i * 1.05)
                + 0.15 * math.cos(now * 8.5 - i * 1.7)
            )
            half_h = max(2.2, max_half_h * weights[i] * energy * (0.48 + 0.65 * harmonic))
            color = blend_hex(accent, THEME["text_primary"], 0.10 + 0.22 * weights[i])
            if i in (0, bar_count - 1):
                color = blend_hex(accent, bg, 0.72)
            self.create_line(
                x, cy - half_h, x, cy + half_h,
                fill=color,
                width=2.8,
                capstyle=tk.ROUND,
            )
