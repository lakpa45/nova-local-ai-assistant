import network_status
import threading
import subprocess
import sqlite3
import re
import json
import os
import queue
import webbrowser
import time
import math
from pathlib import Path
from datetime import datetime, timedelta
from urllib.parse import quote_plus
from nova_actions import Action, ActionExecutor
from nova_processes import close_application
from knowledge_manager import KnowledgeManager
from command_processor import CommandProcessor
from open_resolver import resolve_open
from voice_manager import VoiceManager
import voice_enhancer
from robot_pet import RobotPet
from ui_theme import (
    THEME,
    FONTS,
    RADIUS,
    SPACING,
    blend_hex,
    pet_state_color,
    status_style,
)

import customtkinter as ctk
import config
import optional_llm
import pyttsx3
import numpy as np
import sounddevice as sd
from faster_whisper import WhisperModel
from vosk import Model, KaldiRecognizer, SetLogLevel


BASE_DIR = Path(__file__).resolve().parent
VOSK_MODEL_PATH = str(BASE_DIR / "models/vosk-model-small-en-us-0.15")

SAMPLE_RATE = 16000
RECORD_SECONDS = 20
INITIAL_SPEECH_TIMEOUT = 6
COMMAND_SILENCE_SECONDS = 1.0
SPEECH_RMS_THRESHOLD = 200

SetLogLevel(-1)

ctk.set_appearance_mode("dark")


class NovaApp(ctk.CTk):
    def __init__(self, db_path=None, start_listener=True):
        super().__init__()

        self.closing = False
        self.mic_level = (0.0, 0.0)
        self.busy = False
        self.ui_queue = queue.Queue()
        self.speech_lock = threading.Lock()
        self.tts_engine_lock = threading.Lock()
        self.active_tts_engine = None
        self.active_response_event = None
        self.active_speech_event = None
        self.voice_manager = VoiceManager()
        self.after(10, self.drain_ui_queue)
        self.whisper_model = None
        self.vosk_model = None

        self.db_lock = threading.Lock()
        self._installed_apps_lock = threading.Lock()
        self._installed_apps_cache = None
        self._installed_apps_ts = 0.0
        self.wake_stop_event = threading.Event()
        self.wake_thread = None
        self.monitor_thread = None
        self.monitor_running = False

        self.setup_database(db_path)

        # Each first command word is connected to a handler.
        self.command_handlers = {
            "open": self.handle_open_command,
            "launch": self.handle_open_command,
            "start": self.handle_open_command,
            "search": self.handle_search_command,
            "close": lambda target: self.handle_command(f"close {target}"),
            "quit": lambda target: self.handle_command(f"quit {target}")
        }
        with (BASE_DIR / "permission.json").open(encoding="utf-8") as policy_file:
            policy = json.load(policy_file)
        with (BASE_DIR / "permissions.json").open(encoding="utf-8") as policy_file:
            additional_policy = json.load(policy_file)
        for category, names in additional_policy.items():
            policy.setdefault(category, []).extend(names)
        self.actions = ActionExecutor(policy, {
            "close_app": close_application,
            "open_app": self.handle_open_command,
            "open_folder": self.open_folder,
            "open_website": self.handle_open_command,
            "open_camera": lambda target: self.launch_camera(),
            "search_web": self.handle_search_command,
            **{kind: self.handle_builtin_command for kind in (
                "save_memory", "forget_memory", "show_memories",
                "create_reminder", "show_reminders", "show_time"
            )},
        })
        self.command_processor = CommandProcessor(self, self.knowledge)

        self.title("NOVA — Local Command Workspace")
        self.geometry("1040x700")
        self.minsize(780, 540)
        self.configure(fg_color=THEME["bg_root"])
        self.protocol("WM_DELETE_WINDOW", self.hide_chat)

        self.create_chat_window()
        self.create_floating_widget()
        self.check_reminders()

        # Start system monitoring thread
        self.monitor_running = True
        self.monitor_thread = threading.Thread(target=self.update_system_stats, daemon=True)
        self.monitor_thread.start()

        if start_listener:
            self.start_wake_listener()

        self.withdraw()

    # --------------------------------------------------
    # DATABASE
    # --------------------------------------------------

    def setup_database(self, db_path=None):
        self.database_path = db_path if db_path is not None else BASE_DIR / "nova.db"
        self.db = sqlite3.connect(
            self.database_path,
            check_same_thread=False
        )
        self.cursor = self.db.cursor()

        self.cursor.execute("""
            CREATE TABLE IF NOT EXISTS reminders (
                reminder_id INTEGER PRIMARY KEY AUTOINCREMENT,
                task TEXT NOT NULL,
                reminder_time TEXT NOT NULL,
                completed INTEGER DEFAULT 0
            )
        """)

        self.cursor.execute("""
            CREATE TABLE IF NOT EXISTS memories (
                memory_id INTEGER PRIMARY KEY AUTOINCREMENT,
                fact TEXT NOT NULL UNIQUE,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
        """)

        self.db.commit()
        self.knowledge = KnowledgeManager(self.db, self.db_lock)

    # --------------------------------------------------
    # PERSONAL MEMORY
    # --------------------------------------------------

    def save_memory(self, fact):
        with self.db_lock:
            self.cursor.execute(
                "INSERT OR IGNORE INTO memories (fact) VALUES (?)",
                (fact,)
            )
            self.db.commit()

    def get_memories(self):
        with self.db_lock:
            self.cursor.execute("""
                SELECT fact
                FROM memories
                ORDER BY memory_id DESC
                LIMIT 20
            """)

            return [row[0] for row in self.cursor.fetchall()]

    def forget_memory(self, fact):
        with self.db_lock:
            self.cursor.execute(
                "DELETE FROM memories WHERE LOWER(fact) = LOWER(?)",
                (fact,)
            )

            deleted = self.cursor.rowcount
            self.db.commit()

        return deleted > 0

    def get_memory_context(self):
        memories = self.get_memories()

        if not memories:
            return "No saved personal memories."

        return "\n".join(
            f"- {memory}" for memory in memories
        )

    # --------------------------------------------------
    # REMINDERS
    # --------------------------------------------------

    def save_reminder(self, task, reminder_time):
        with self.db_lock:
            self.cursor.execute(
                """
                INSERT INTO reminders (task, reminder_time)
                VALUES (?, ?)
                """,
                (task, reminder_time.isoformat())
            )
            self.db.commit()

    def get_active_reminders(self):
        with self.db_lock:
            self.cursor.execute("""
                SELECT task, reminder_time
                FROM reminders
                WHERE completed = 0
                ORDER BY reminder_time
            """)

            return self.cursor.fetchall()

    def check_reminders(self):
        now = datetime.now().isoformat()

        with self.db_lock:
            self.cursor.execute("""
                SELECT reminder_id, task
                FROM reminders
                WHERE completed = 0
                AND reminder_time <= ?
            """, (now,))

            reminders = self.cursor.fetchall()

            for reminder_id, _ in reminders:
                self.cursor.execute(
                    """
                    UPDATE reminders
                    SET completed = 1
                    WHERE reminder_id = ?
                    """,
                    (reminder_id,)
                )

            self.db.commit()

        for _, task in reminders:
            message = f"Reminder: {task}"
            self.add_message(f"NOVA: {message}\n\n")

            self.voice_manager.start(
                target=self.speak_and_restart,
                args=(message,),
            )

        self.post_ui(15000, self.check_reminders)

    # --------------------------------------------------
    # CHAT WINDOW (CODEX-STYLE WORKSPACE)
    # --------------------------------------------------

    def _run_quick_command(self, command_text):
        if self.closing or self.busy:
            return
        self.message_entry.delete(0, "end")
        self.message_entry.insert(0, command_text)
        self.send_message()

    def _configure_chat_tags(self):
        tb = getattr(self.chat_box, "_textbox", None)
        if tb is None:
            return
        try:
            tb.tag_configure(
                "user_label",
                foreground=THEME["text_secondary"],
                font=(FONTS["button_sm"][0], 10, "bold"),
                spacing1=10,
                spacing3=2,
            )
            tb.tag_configure(
                "user_body",
                foreground=THEME["text_primary"],
                font=(FONTS["body"][0], 12),
                lmargin1=10,
                lmargin2=10,
                spacing3=8,
            )
            tb.tag_configure(
                "assistant_label",
                foreground=THEME["status_ready"],
                font=(FONTS["button_sm"][0], 10, "bold"),
                spacing1=8,
                spacing3=2,
            )
            tb.tag_configure(
                "assistant_body",
                foreground=THEME["text_primary"],
                font=(FONTS["body"][0], 12),
                lmargin1=10,
                lmargin2=10,
                spacing3=10,
            )
            tb.tag_configure(
                "system_tag",
                foreground=THEME["text_secondary"],
                font=(FONTS["mono_sm"][0], 11),
                spacing1=4,
                spacing3=6,
            )
            tb.tag_configure(
                "alert_tag",
                foreground=THEME["status_listening"],
                font=(FONTS["mono_sm"][0], 11),
                spacing1=6,
                spacing3=6,
            )
            tb.tag_configure(
                "error_tag",
                foreground=THEME["status_danger"],
                font=(FONTS["body"][0], 12),
                lmargin1=10,
                lmargin2=10,
                spacing3=10,
            )
            tb.tag_configure(
                "meta_tag",
                foreground=THEME["text_muted"],
                font=(FONTS["caption"][0], 10),
            )
        except Exception:
            pass

    def _update_voice_preview_wrap(self, event):
        if hasattr(self, "voice_preview") and event is not None:
            new_wrap = max(180, int(event.width) - 28)
            self.voice_preview.configure(wraplength=new_wrap)

    def show_hud(self):
        if hasattr(self, "widget") and self.widget.winfo_exists():
            self.widget.deiconify()
            self.widget.lift()

    def create_chat_window(self):
        self.grid_rowconfigure(0, weight=1)
        self.grid_columnconfigure(0, weight=0, minsize=232)
        self.grid_columnconfigure(1, weight=0, minsize=1)
        self.grid_columnconfigure(2, weight=1)

        # ---- Left Sidebar ----
        sidebar = ctk.CTkFrame(
            self,
            width=232,
            fg_color=THEME["bg_sidebar"],
            corner_radius=0,
        )
        sidebar.grid(row=0, column=0, sticky="nsew")
        sidebar.grid_propagate(False)

        # Hairline vertical divider
        ctk.CTkFrame(
            self,
            width=1,
            fg_color=THEME["border_subtle"],
            corner_radius=0,
        ).grid(row=0, column=1, sticky="ns")

        # Brand Header
        brand_frame = ctk.CTkFrame(sidebar, fg_color="transparent")
        brand_frame.pack(fill="x", padx=SPACING["lg"], pady=(SPACING["lg"], SPACING["md"]))

        brand_row = ctk.CTkFrame(brand_frame, fg_color="transparent")
        brand_row.pack(fill="x")

        self._sidebar_status_dot = ctk.CTkLabel(
            brand_row,
            text="●",
            font=(FONTS["caption"][0], 10),
            text_color=THEME["status_ready"],
            width=14,
        )
        self._sidebar_status_dot.pack(side="left", padx=(0, 6))

        ctk.CTkLabel(
            brand_row,
            text="NOVA",
            font=ctk.CTkFont(
                family=FONTS["brand"][0],
                size=16,
                weight="bold",
            ),
            text_color=THEME["text_primary"],
        ).pack(side="left")

        ctk.CTkLabel(
            brand_frame,
            text="Local Assistant",
            font=ctk.CTkFont(family=FONTS["caption"][0], size=11),
            text_color=THEME["text_muted"],
            anchor="w",
        ).pack(fill="x", padx=(20, 0), pady=(1, 0))

        # Divider
        ctk.CTkFrame(
            sidebar,
            height=1,
            fg_color=THEME["border_subtle"],
            corner_radius=0,
        ).pack(fill="x", padx=SPACING["lg"], pady=(0, SPACING["md"]))

        # Quick Actions Section
        ctk.CTkLabel(
            sidebar,
            text="ACTIONS",
            font=ctk.CTkFont(
                family=FONTS["section"][0],
                size=10,
                weight="bold",
            ),
            text_color=THEME["text_muted"],
            anchor="w",
        ).pack(fill="x", padx=SPACING["lg"], pady=(0, SPACING["sm"]))

        quick_actions = (
            ("Check memory usage", lambda: self._run_quick_command("check memory usage")),
            ("Show reminders", lambda: self._run_quick_command("show reminders")),
            ("Show my memories", lambda: self._run_quick_command("show my memories")),
            ("List learned topics", lambda: self._run_quick_command("list learned topics")),
            ("What time is it?", lambda: self._run_quick_command("what time is it?")),
            ("Open Camera", self.open_camera),
        )
        for label_text, action_cmd in quick_actions:
            ctk.CTkButton(
                sidebar,
                text=label_text,
                command=action_cmd,
                anchor="w",
                height=30,
                corner_radius=RADIUS["sm"],
                fg_color="transparent",
                hover_color=THEME["bg_hover"],
                text_color=THEME["text_secondary"],
                font=ctk.CTkFont(family=FONTS["body_sm"][0], size=12),
            ).pack(fill="x", padx=SPACING["md"], pady=1)

        # Spacer pushing telemetry & controls to bottom
        ctk.CTkFrame(sidebar, fg_color="transparent").pack(fill="both", expand=True)

        # Compact SYSTEM Telemetry Card
        sys_card = ctk.CTkFrame(
            sidebar,
            fg_color=THEME["bg_surface"],
            border_color=THEME["border_subtle"],
            border_width=1,
            corner_radius=RADIUS["md"],
        )
        sys_card.pack(fill="x", padx=SPACING["md"], pady=(0, SPACING["md"]))

        ctk.CTkLabel(
            sys_card,
            text="SYSTEM",
            font=ctk.CTkFont(
                family=FONTS["section"][0],
                size=10,
                weight="bold",
            ),
            text_color=THEME["text_muted"],
            anchor="w",
        ).pack(fill="x", padx=SPACING["md"], pady=(10, 6))

        cpu_row = ctk.CTkFrame(sys_card, fg_color="transparent")
        cpu_row.pack(fill="x", padx=SPACING["md"])
        ctk.CTkLabel(
            cpu_row,
            text="CPU",
            font=ctk.CTkFont(family=FONTS["telemetry"][0], size=10),
            text_color=THEME["text_muted"],
        ).pack(side="left")
        self._sidebar_cpu_label = ctk.CTkLabel(
            cpu_row,
            text="  0%",
            font=ctk.CTkFont(family=FONTS["telemetry"][0], size=10),
            text_color=THEME["text_primary"],
        )
        self._sidebar_cpu_label.pack(side="right")

        self._sidebar_cpu_bar = ctk.CTkProgressBar(
            sys_card,
            height=3,
            corner_radius=2,
            fg_color=THEME["border_subtle"],
            progress_color=THEME["status_ready"],
        )
        self._sidebar_cpu_bar.pack(fill="x", padx=SPACING["md"], pady=(3, 8))
        self._sidebar_cpu_bar.set(0.0)

        ram_row = ctk.CTkFrame(sys_card, fg_color="transparent")
        ram_row.pack(fill="x", padx=SPACING["md"])
        ctk.CTkLabel(
            ram_row,
            text="RAM",
            font=ctk.CTkFont(family=FONTS["telemetry"][0], size=10),
            text_color=THEME["text_muted"],
        ).pack(side="left")
        self._sidebar_ram_label = ctk.CTkLabel(
            ram_row,
            text="  0%",
            font=ctk.CTkFont(family=FONTS["telemetry"][0], size=10),
            text_color=THEME["text_primary"],
        )
        self._sidebar_ram_label.pack(side="right")

        self._sidebar_ram_bar = ctk.CTkProgressBar(
            sys_card,
            height=3,
            corner_radius=2,
            fg_color=THEME["border_subtle"],
            progress_color=THEME["status_ready"],
        )
        self._sidebar_ram_bar.pack(fill="x", padx=SPACING["md"], pady=(3, 10))
        self._sidebar_ram_bar.set(0.0)

        # Sidebar Footer Utility Row
        footer_row = ctk.CTkFrame(sidebar, fg_color="transparent")
        footer_row.pack(fill="x", padx=SPACING["md"], pady=(0, SPACING["lg"]))
        footer_row.grid_columnconfigure(0, weight=1)
        footer_row.grid_columnconfigure(1, weight=1)

        ctk.CTkButton(
            footer_row,
            text="Float HUD",
            command=self.show_hud,
            height=30,
            corner_radius=RADIUS["sm"],
            fg_color="transparent",
            hover_color=THEME["bg_hover"],
            border_color=THEME["border_subtle"],
            border_width=1,
            text_color=THEME["text_secondary"],
            font=ctk.CTkFont(family=FONTS["button_sm"][0], size=11),
        ).grid(row=0, column=0, sticky="ew", padx=(0, 3))

        ctk.CTkButton(
            footer_row,
            text="Hide Console",
            command=self.hide_chat,
            height=30,
            corner_radius=RADIUS["sm"],
            fg_color="transparent",
            hover_color=THEME["bg_hover"],
            border_color=THEME["border_subtle"],
            border_width=1,
            text_color=THEME["text_secondary"],
            font=ctk.CTkFont(family=FONTS["button_sm"][0], size=11),
        ).grid(row=0, column=1, sticky="ew", padx=(3, 0))

        # ---- Main Conversation Pane ----
        main_pane = ctk.CTkFrame(
            self,
            fg_color=THEME["bg_root"],
            corner_radius=0,
        )
        main_pane.grid(row=0, column=2, sticky="nsew")
        main_pane.grid_rowconfigure(2, weight=1)
        main_pane.grid_columnconfigure(0, weight=1)

        # Top Header Bar
        header = ctk.CTkFrame(
            main_pane,
            height=54,
            fg_color=THEME["bg_root"],
            corner_radius=0,
        )
        header.grid(row=0, column=0, sticky="ew", padx=SPACING["xxl"])
        header.grid_propagate(False)

        header_title_group = ctk.CTkFrame(header, fg_color="transparent")
        header_title_group.pack(side="left", pady=10)

        ctk.CTkLabel(
            header_title_group,
            text="Command Workspace",
            font=ctk.CTkFont(
                family=FONTS["heading"][0],
                size=14,
                weight="bold",
            ),
            text_color=THEME["text_primary"],
        ).pack(side="left")

        ctk.CTkLabel(
            header_title_group,
            text="  ·  Local & Private",
            font=ctk.CTkFont(family=FONTS["caption"][0], size=11),
            text_color=THEME["text_muted"],
        ).pack(side="left")

        initial_style = status_style("Ready")
        self._status_pill = ctk.CTkFrame(
            header,
            fg_color=initial_style["bg"],
            border_color=initial_style["border"],
            border_width=1,
            corner_radius=RADIUS["md"],
        )
        self._status_pill.pack(side="right", pady=12)

        self._status_dot = ctk.CTkLabel(
            self._status_pill,
            text="●",
            font=(FONTS["caption"][0], 9),
            text_color=initial_style["fg"],
            width=10,
        )
        self._status_dot.pack(side="left", padx=(10, 4), pady=4)

        self.status_label = ctk.CTkLabel(
            self._status_pill,
            text="Ready",
            text_color=initial_style["fg"],
            font=ctk.CTkFont(family=FONTS["pill"][0], size=11),
        )
        self.status_label.pack(side="left", padx=(0, 10), pady=4)

        # Hairline header separator
        ctk.CTkFrame(
            main_pane,
            height=1,
            fg_color=THEME["border_subtle"],
            corner_radius=0,
        ).grid(row=1, column=0, sticky="ew")

        # Spacious Conversation Thread
        self.chat_box = ctk.CTkTextbox(
            main_pane,
            wrap="word",
            font=ctk.CTkFont(family=FONTS["body"][0], size=12),
            fg_color=THEME["bg_root"],
            text_color=THEME["text_primary"],
            border_width=0,
            corner_radius=0,
            scrollbar_button_color=THEME["bg_hover"],
            scrollbar_button_hover_color=THEME["border_strong"],
        )
        self.chat_box.grid(
            row=2,
            column=0,
            sticky="nsew",
            padx=(SPACING["xxl"], SPACING["lg"]),
            pady=(SPACING["md"], SPACING["sm"]),
        )
        self._configure_chat_tags()
        self.add_message("NOVA: Online and ready. Ask a question or enter a command.\n\n")

        # Bottom Composer Card
        composer_outer = ctk.CTkFrame(main_pane, fg_color="transparent")
        composer_outer.grid(
            row=3,
            column=0,
            sticky="ew",
            padx=SPACING["xxl"],
            pady=(SPACING["xs"], SPACING["xl"]),
        )

        composer_card = ctk.CTkFrame(
            composer_outer,
            fg_color=THEME["bg_surface"],
            border_color=THEME["border_default"],
            border_width=1,
            corner_radius=RADIUS["card"],
        )
        composer_card.pack(fill="x")
        composer_card.bind("<Configure>", self._update_voice_preview_wrap)

        # Live Voice Preview Bar inside composer
        self.voice_preview = ctk.CTkLabel(
            composer_card,
            text="Your spoken words will appear here.",
            anchor="w",
            justify="left",
            wraplength=620,
            text_color=THEME["text_muted"],
            font=ctk.CTkFont(family=FONTS["caption"][0], size=11),
        )
        self.voice_preview.pack(
            fill="x",
            padx=SPACING["md"] + 2,
            pady=(9, 6),
        )

        ctk.CTkFrame(
            composer_card,
            height=1,
            fg_color=THEME["border_subtle"],
            corner_radius=0,
        ).pack(fill="x", padx=SPACING["md"])

        self.message_entry = ctk.CTkEntry(
            composer_card,
            placeholder_text="Message NOVA or type a command...",
            placeholder_text_color=THEME["text_muted"],
            font=ctk.CTkFont(family=FONTS["composer"][0], size=13),
            fg_color="transparent",
            text_color=THEME["text_primary"],
            border_width=0,
            height=40,
        )
        self.message_entry.pack(
            fill="x",
            padx=SPACING["md"],
            pady=(6, 4),
        )
        self.message_entry.bind("<Return>", self.send_message)

        # Action Row inside composer
        action_row = ctk.CTkFrame(composer_card, fg_color="transparent")
        action_row.pack(
            fill="x",
            padx=SPACING["md"],
            pady=(2, 10),
        )

        ctk.CTkLabel(
            action_row,
            text='Enter to send  ·  Say "nova" to wake',
            font=ctk.CTkFont(family=FONTS["caption"][0], size=10),
            text_color=THEME["text_muted"],
        ).pack(side="left", padx=(2, 0))

        self.send_button = ctk.CTkButton(
            action_row,
            text="Send",
            width=74,
            height=30,
            command=self.send_message,
            fg_color=THEME["accent_primary"],
            text_color=THEME["accent_primary_text"],
            hover_color=THEME["accent_primary_hover"],
            corner_radius=RADIUS["md"],
            font=ctk.CTkFont(
                family=FONTS["button"][0],
                size=12,
                weight="bold",
            ),
        )
        self.send_button.pack(side="right", padx=(6, 0))

        self.stop_button = ctk.CTkButton(
            action_row,
            text="Stop",
            width=66,
            height=30,
            command=self.stop_response,
            fg_color=THEME["bg_elevated"],
            hover_color=THEME["status_danger_hover"],
            text_color=THEME["text_muted"],
            border_color=THEME["border_subtle"],
            border_width=1,
            corner_radius=RADIUS["md"],
            font=ctk.CTkFont(family=FONTS["button_sm"][0], size=11),
            state="disabled",
        )
        self.stop_button.pack(side="right", padx=(6, 0))

        self.listen_button = ctk.CTkButton(
            action_row,
            text="Listen",
            width=82,
            height=30,
            command=self.start_listening,
            fg_color=THEME["bg_elevated"],
            hover_color=THEME["bg_hover"],
            text_color=THEME["text_primary"],
            border_color=THEME["border_default"],
            border_width=1,
            corner_radius=RADIUS["md"],
            font=ctk.CTkFont(family=FONTS["button_sm"][0], size=11),
        )
        self.listen_button.pack(side="right")

    # --------------------------------------------------
    # FLOATING WIDGET (CODEX-STYLE HUD)
    # --------------------------------------------------

    def create_floating_widget(self):
        self.widget = ctk.CTkToplevel(self)
        self.widget.geometry("280x366+1000+200")
        self.widget.resizable(False, False)
        self.widget.attributes("-topmost", True)
        self.widget.overrideredirect(True)
        self.widget.configure(fg_color=THEME["bg_sidebar"])

        card = ctk.CTkFrame(
            self.widget,
            corner_radius=RADIUS["card"],
            fg_color=THEME["bg_sidebar"],
            border_color=THEME["border_default"],
            border_width=1,
        )
        card.pack(fill="both", expand=True)

        # Clean header row (no .place overlap)
        hud_header = ctk.CTkFrame(card, fg_color="transparent")
        hud_header.pack(fill="x", padx=SPACING["md"], pady=(SPACING["md"], 0))

        hud_brand = ctk.CTkFrame(hud_header, fg_color="transparent")
        hud_brand.pack(side="left")

        self._widget_brand_dot = ctk.CTkLabel(
            hud_brand,
            text="●",
            font=(FONTS["caption"][0], 9),
            text_color=THEME["status_ready"],
            width=12,
        )
        self._widget_brand_dot.pack(side="left", padx=(2, 5))

        title = ctk.CTkLabel(
            hud_brand,
            text="NOVA",
            font=ctk.CTkFont(
                family=FONTS["title"][0],
                size=13,
                weight="bold",
            ),
            text_color=THEME["text_primary"],
        )
        title.pack(side="left")

        hud_badge = ctk.CTkLabel(
            hud_brand,
            text="HUD",
            font=ctk.CTkFont(family=FONTS["mono_xs"][0], size=9),
            text_color=THEME["text_muted"],
        )
        hud_badge.pack(side="left", padx=(6, 0))

        ctk.CTkButton(
            hud_header,
            text="×",
            width=26,
            height=26,
            corner_radius=RADIUS["sm"],
            fg_color="transparent",
            hover_color=THEME["status_danger_bg"],
            text_color=THEME["text_secondary"],
            font=ctk.CTkFont(family=FONTS["body"][0], size=14),
            command=self.close_app,
        ).pack(side="right")

        # Sleek AI Orb
        self.robot_pet = RobotPet(card, bg=THEME["bg_sidebar"], width=220, height=118)
        self.robot_pet.pack(pady=(2, 4))
        self.robot_pet.bind("<Double-Button-1>", lambda event: self.show_chat())
        self.robot_pet.animate("idle")

        # Minimal Status Pill
        initial_style = status_style("Ready")
        self._widget_status_pill = ctk.CTkFrame(
            card,
            fg_color=initial_style["bg"],
            border_color=initial_style["border"],
            border_width=1,
            corner_radius=RADIUS["md"],
        )
        self._widget_status_pill.pack(pady=(0, 8))

        self._widget_status_dot = ctk.CTkLabel(
            self._widget_status_pill,
            text="●",
            font=(FONTS["caption"][0], 8),
            text_color=initial_style["fg"],
            width=10,
        )
        self._widget_status_dot.pack(side="left", padx=(9, 4), pady=2)

        self.widget_status = ctk.CTkLabel(
            self._widget_status_pill,
            text="Ready",
            text_color=initial_style["fg"],
            font=ctk.CTkFont(family=FONTS["pill"][0], size=10),
        )
        self.widget_status.pack(side="left", padx=(0, 9), pady=2)

        # Subtle Minimal Waveform Strip
        viz_frame = ctk.CTkFrame(
            card,
            fg_color=THEME["bg_surface"],
            border_color=THEME["border_subtle"],
            border_width=1,
            corner_radius=RADIUS["md"],
        )
        viz_frame.pack(fill="x", padx=SPACING["lg"], pady=(0, 10))

        self.viz_canvas = ctk.CTkCanvas(
            viz_frame,
            width=220,
            height=28,
            bg=THEME["bg_surface"],
            highlightthickness=0,
            bd=0,
        )
        self.viz_canvas.pack(padx=6, pady=4)

        # Compact Telemetry Chips
        self.hud_frame = ctk.CTkFrame(card, fg_color="transparent")
        self.hud_frame.pack(fill="x", padx=SPACING["lg"], pady=(0, 12))
        self.hud_frame.grid_columnconfigure(0, weight=1)
        self.hud_frame.grid_columnconfigure(1, weight=1)

        cpu_chip = ctk.CTkFrame(
            self.hud_frame,
            fg_color=THEME["bg_surface"],
            border_color=THEME["border_subtle"],
            border_width=1,
            corner_radius=RADIUS["sm"],
        )
        cpu_chip.grid(row=0, column=0, sticky="ew", padx=(0, 4))
        self.cpu_label = ctk.CTkLabel(
            cpu_chip,
            text="CPU   0%",
            font=ctk.CTkFont(family=FONTS["telemetry"][0], size=10),
            text_color=THEME["text_secondary"],
        )
        self.cpu_label.pack(pady=4)

        ram_chip = ctk.CTkFrame(
            self.hud_frame,
            fg_color=THEME["bg_surface"],
            border_color=THEME["border_subtle"],
            border_width=1,
            corner_radius=RADIUS["sm"],
        )
        ram_chip.grid(row=0, column=1, sticky="ew", padx=(4, 0))
        self.ram_label = ctk.CTkLabel(
            ram_chip,
            text="RAM   0%",
            font=ctk.CTkFont(family=FONTS["telemetry"][0], size=10),
            text_color=THEME["text_secondary"],
        )
        self.ram_label.pack(pady=4)

        # Action Buttons Row
        button_frame = ctk.CTkFrame(card, fg_color="transparent")
        button_frame.pack(fill="x", padx=SPACING["lg"], pady=(0, 8))
        button_frame.grid_columnconfigure(0, weight=1)
        button_frame.grid_columnconfigure(1, weight=1)

        self.widget_listen_button = ctk.CTkButton(
            button_frame,
            text="Listen",
            height=30,
            command=self.start_listening,
            fg_color=THEME["accent_primary"],
            text_color=THEME["accent_primary_text"],
            hover_color=THEME["accent_primary_hover"],
            border_color=THEME["border_subtle"],
            border_width=0,
            corner_radius=RADIUS["md"],
            font=ctk.CTkFont(
                family=FONTS["button_sm"][0],
                size=11,
                weight="bold",
            ),
        )
        self.widget_listen_button.grid(row=0, column=0, sticky="ew", padx=(0, 4))

        ctk.CTkButton(
            button_frame,
            text="Camera",
            height=30,
            command=self.open_camera,
            fg_color=THEME["bg_elevated"],
            hover_color=THEME["bg_hover"],
            text_color=THEME["text_primary"],
            border_color=THEME["border_default"],
            border_width=1,
            corner_radius=RADIUS["md"],
            font=ctk.CTkFont(family=FONTS["button_sm"][0], size=11),
        ).grid(row=0, column=1, sticky="ew", padx=(4, 0))

        ctk.CTkButton(
            card,
            text="Open Workspace",
            height=30,
            command=self.show_chat,
            fg_color="transparent",
            hover_color=THEME["bg_hover"],
            text_color=THEME["text_secondary"],
            border_color=THEME["border_subtle"],
            border_width=1,
            corner_radius=RADIUS["md"],
            font=ctk.CTkFont(family=FONTS["button_sm"][0], size=11),
        ).pack(fill="x", padx=SPACING["lg"], pady=(0, SPACING["lg"]))

        for item in (
            card,
            hud_header,
            hud_brand,
            title,
            hud_badge,
            self._widget_brand_dot,
            self._widget_status_pill,
            self._widget_status_dot,
            self.widget_status,
            self.robot_pet,
            self.hud_frame,
            cpu_chip,
            ram_chip,
            self.cpu_label,
            self.ram_label,
            viz_frame,
            self.viz_canvas,
        ):
            item.bind("<Button-1>", self.start_drag)
            item.bind("<B1-Motion>", self.drag_widget)

    def start_drag(self, event):
        self.drag_x = (
            event.x_root - self.widget.winfo_x()
        )
        self.drag_y = (
            event.y_root - self.widget.winfo_y()
        )

    def drag_widget(self, event):
        x = event.x_root - self.drag_x
        y = event.y_root - self.drag_y

        self.widget.geometry(f"+{x}+{y}")

    def show_chat(self):
        self.deiconify()
        self.lift()
        self.message_entry.focus()

    def hide_chat(self):
        self.withdraw()

    def close_app(self):
        if getattr(self, "_shutdown_done", False):
            return
        self._shutdown_done = True
        self.closing = True
        if hasattr(self, "command_processor"):
            try:
                self.command_processor.browser.shutdown()
            except Exception:
                pass
        self.monitor_running = False
        if hasattr(self, "wake_stop_event"):
            self.wake_stop_event.set()
        if hasattr(self, "voice_manager"):
            try:
                self.voice_manager.stop()
            except Exception:
                pass
        try:
            sd.stop()
        except Exception:
            pass
        try:
            if hasattr(self, "widget") and self.widget.winfo_exists():
                self.widget.withdraw()
        except Exception:
            pass
        try:
            self.withdraw()
        except Exception:
            pass
        monitor = getattr(self, "monitor_thread", None)
        if monitor and monitor.is_alive() and monitor is not threading.current_thread():
            monitor.join(timeout=1.0)
        if hasattr(self, "db") and self.db is not None:
            try:
                with self.db_lock:
                    self.db.close()
            except Exception:
                pass
            self.db = None
        try:
            if hasattr(self, "widget") and self.widget.winfo_exists():
                self.widget.destroy()
        except Exception:
            pass
        try:
            self.quit()
        except Exception:
            pass
        try:
            self.destroy()
        except Exception:
            pass

    def update_system_stats(self):
        import psutil
        high_since = {"CPU": None, "RAM": None}
        alerted = {"CPU": False, "RAM": False}
        last_alert = {"CPU": float("-inf"), "RAM": float("-inf")}
        last_stats_poll = float("-inf")
        while self.monitor_running:
            try:
                self.post_ui(0, self.animate_visualizer)

                now = time.monotonic()
                if now - last_stats_poll >= 0.5:
                    last_stats_poll = now
                    cpu = psutil.cpu_percent()
                    ram = psutil.virtual_memory().percent

                    self.post_ui(0, lambda c=cpu, r=ram: self.update_hud(c, r))

                    for resource, usage in (("CPU", cpu), ("RAM", ram)):
                        if usage < 80:
                            alerted[resource] = False
                        if usage <= 90:
                            high_since[resource] = None
                            continue
                        if high_since[resource] is None:
                            high_since[resource] = now
                        if (not alerted[resource] and now - high_since[resource] >= 5
                                and now - last_alert[resource] >= 60):
                            alerted[resource] = True
                            last_alert[resource] = now
                            message = f"System alert: {resource} usage is high ({usage:.0f}%)."
                            self.post_ui(0, lambda text=message: self.add_message(text + "\n\n"))
            except psutil.AccessDenied as e:
                print(f"Monitor permission error: {e}")
                time.sleep(5)
            except Exception as e:
                print(f"Monitor critical error: {e}")
                time.sleep(5)

            time.sleep(0.1)

    def update_hud(self, cpu, ram):
        cpu_val = max(0.0, min(100.0, float(cpu)))
        ram_val = max(0.0, min(100.0, float(ram)))
        self.cpu_label.configure(text=f"CPU {cpu_val:3.0f}%")
        self.ram_label.configure(text=f"RAM {ram_val:3.0f}%")

        cpu_color = (
            THEME["status_danger"] if cpu_val > 90
            else THEME["status_listening"] if cpu_val > 75
            else THEME["status_ready"]
        )
        ram_color = (
            THEME["status_danger"] if ram_val > 90
            else THEME["status_listening"] if ram_val > 75
            else THEME["status_ready"]
        )
        cpu_lbl = getattr(self, "_sidebar_cpu_label", None)
        if cpu_lbl is not None:
            cpu_lbl.configure(text=f"{cpu_val:3.0f}%")
        ram_lbl = getattr(self, "_sidebar_ram_label", None)
        if ram_lbl is not None:
            ram_lbl.configure(text=f"{ram_val:3.0f}%")
        cpu_bar = getattr(self, "_sidebar_cpu_bar", None)
        if cpu_bar is not None:
            cpu_bar.set(cpu_val / 100.0)
            cpu_bar.configure(progress_color=cpu_color)
        ram_bar = getattr(self, "_sidebar_ram_bar", None)
        if ram_bar is not None:
            ram_bar.set(ram_val / 100.0)
            ram_bar.configure(progress_color=ram_color)

    def update_mic_level(self, samples):
        if isinstance(samples, (bytes, bytearray, memoryview)):
            usable = len(samples) - (len(samples) % 2)
            if usable < 2:
                return
            pcm = np.frombuffer(samples[:usable], dtype=np.int16).astype(np.float32)
        else:
            arr = np.asarray(samples)
            if arr.size == 0:
                return
            pcm = arr.astype(np.float32).ravel()
        if pcm.size:
            rms = float(np.sqrt(np.mean(pcm * pcm)))
            db = 20 * math.log10(max(rms, 1) / 32768)
            self.mic_level = (time.monotonic(), min(1.0, max(0.0, (db + 55) / 48)))

    def animate_visualizer(self):
        self.viz_canvas.delete("all")
        updated, level = self.mic_level
        age = time.monotonic() - updated
        level *= max(0.0, 1.0 - max(0.0, age - 0.12) * 4)
        if self.active_tts_engine is not None:
            pet_state = "speaking"
        elif age < 0.4 and level > 0.03:
            pet_state = "listening"
        elif self.busy:
            pet_state = "thinking"
        else:
            pet_state = "idle"
        self.robot_pet.animate(pet_state, level)

        width = self.viz_canvas.winfo_width()
        height = self.viz_canvas.winfo_height()
        if width <= 1:
            width = 220
        if height <= 1:
            height = 28
        cy = height * 0.5
        accent = THEME["viz_idle"] if (pet_state == "idle" and level < 0.03) else pet_state_color(pet_state)

        # Subtle baseline hairline
        self.viz_canvas.create_line(
            8, cy, width - 8, cy,
            fill=THEME["border_subtle"],
            width=1,
        )

        # Minimal centered wave bars matching Codex aesthetic
        bar_count = 24
        margin = 12
        usable_w = max(40, width - margin * 2)
        step = usable_w / max(1, bar_count - 1)
        now = time.monotonic()
        active_energy = (
            max(0.35, level) if pet_state == "speaking"
            else max(0.18, level) if pet_state == "listening"
            else 0.24 if pet_state == "thinking"
            else 0.06
        )
        for i in range(bar_count):
            x = margin + i * step
            edge_fade = math.sin(math.pi * i / (bar_count - 1))
            harmonic = (
                0.55
                + 0.30 * math.sin(now * 8.5 + i * 0.65)
                + 0.15 * math.cos(now * 5.2 - i * 1.1)
            )
            half_h = max(1.5, (height * 0.40) * edge_fade * active_energy * harmonic)
            bar_color = blend_hex(accent, THEME["bg_surface"], 0.35 + 0.65 * edge_fade)
            self.viz_canvas.create_line(
                x, cy - half_h, x, cy + half_h,
                fill=bar_color,
                width=2,
                capstyle="round",
            )

    # --------------------------------------------------
    # INTERFACE HELPERS
    # --------------------------------------------------

    def post_ui(self, delay, callback):
        """Workers only enqueue work; only the main thread touches Tk."""
        if not self.closing:
            self.ui_queue.put((delay, callback))

    def drain_ui_queue(self):
        if self.closing:
            return
        for _ in range(100):
            try:
                delay, callback = self.ui_queue.get_nowait()
            except queue.Empty:
                break
            if delay:
                self.after(delay, callback)
            else:
                callback()
            if self.closing:
                return
        self.after(10, self.drain_ui_queue)

    def add_message(self, message):
        self.chat_box.configure(state="normal")
        tb = getattr(self.chat_box, "_textbox", None)
        if tb is not None and isinstance(message, str):
            try:
                if message.startswith(("You:", "You 🎙:")):
                    sep = message.find(":") + 1
                    tb.insert("end", message[:sep], "user_label")
                    tb.insert("end", message[sep:], "user_body")
                elif message.startswith(("NOVA:", "JARVIS:")):
                    sep = message.find(":") + 1
                    body = message[sep:]
                    is_error = any(
                        token in body for token in ("Error:", "Voice error:")
                    )
                    tb.insert("end", message[:sep], "assistant_label")
                    tb.insert("end", body, "error_tag" if is_error else "assistant_body")
                elif message.startswith("System alert:"):
                    tb.insert("end", message, "alert_tag")
                else:
                    tb.insert("end", message, "system_tag")
            except Exception:
                self.chat_box.insert("end", message)
        else:
            self.chat_box.insert("end", message)
        self.chat_box.see("end")
        self.chat_box.configure(state="disabled")

    def set_status(
        self,
        text,
        color=THEME["status_ready"],
    ):
        style = status_style(text, color)
        self.status_label.configure(
            text=text,
            text_color=style["fg"],
        )
        self.widget_status.configure(
            text=text,
            text_color=style["fg"],
        )
        for pill_name in ("_status_pill", "_widget_status_pill"):
            pill = getattr(self, pill_name, None)
            if pill is not None:
                pill.configure(fg_color=style["bg"], border_color=style["border"])
        for dot_name in (
            "_status_dot",
            "_sidebar_status_dot",
            "_widget_status_dot",
            "_widget_brand_dot",
        ):
            dot = getattr(self, dot_name, None)
            if dot is not None:
                dot.configure(text_color=style["fg"])

    def set_buttons_state(self, state):
        self.listen_button.configure(state=state)
        self.widget_listen_button.configure(state=state)
        self.send_button.configure(state=state)
        stop_active = state == "disabled"
        self.stop_button.configure(state="normal" if stop_active else "disabled")
        try:
            self.widget_listen_button.configure(
                fg_color=THEME["bg_elevated"] if stop_active else THEME["accent_primary"],
                text_color=THEME["text_muted"] if stop_active else THEME["accent_primary_text"],
                border_color=THEME["border_subtle"],
                border_width=1 if stop_active else 0,
            )
        except Exception:
            pass
        try:
            self.stop_button.configure(
                fg_color=THEME["status_danger_bg"] if stop_active else THEME["bg_elevated"],
                text_color=THEME["text_primary"] if stop_active else THEME["text_muted"],
                border_color=THEME["status_danger"] if stop_active else THEME["border_subtle"],
            )
        except Exception:
            pass

    def stop_response(self):
        """Stop current speech and suppress any response that finishes later."""
        cancellations = {event for event in (self.active_response_event, self.active_speech_event) if event is not None}
        for cancellation in cancellations:
            cancellation.set()
        try:
            sd.stop()
        except Exception as error:
            print(f"Audio stop error: {error}")
        with self.tts_engine_lock:
            engine = self.active_tts_engine
        if engine is not None:
            try:
                engine.stop()
            except Exception as error:
                print(f"Speech stop error: {error}")

        self.active_response_event = None
        self.active_speech_event = None
        self.busy = False
        self.set_buttons_state("normal")
        self.set_status("Response stopped", "#f6e05e")
        self.add_message("NOVA: Response stopped.\n\n")
        self.start_wake_listener()

    # --------------------------------------------------
    # APP AND FOLDER OPENING
    # --------------------------------------------------

    def open_camera(self):
        return self.actions.execute(Action("open_camera", "camera"))

    def launch_camera(self):
        try:
            os.startfile("microsoft.windows.camera:")
            return "Opening Camera."
        except OSError:
            try:
                subprocess.Popen([
                    "explorer.exe",
                    r"shell:AppsFolder\Microsoft.WindowsCamera_8wekyb3d8bbwe!App",
                ])
                return "Opening Camera."
            except OSError:
                return (
                    "Windows blocked opening Camera in this session. "
                    "Try opening Camera from the Start menu or running NOVA outside the sandbox."
                )

    def open_folder(self, folder_name):
        folders = {
            "downloads": Path.home() / "Downloads",
            "documents": Path.home() / "Documents",
            "pictures": Path.home() / "Pictures",
            "music": Path.home() / "Music",
            "videos": Path.home() / "Videos",
            "desktop": Path.home() / "Desktop"
        }

        folder_path = folders.get(
            folder_name.lower()
        )

        if folder_path and folder_path.exists():
            os.startfile(str(folder_path))
            return f"Opening the {folder_name} folder."

        return None

    _INSTALLED_APPS_TTL = 300.0

    def get_installed_apps(self, force_refresh=False):
        inst_dict = self.__dict__
        lock = inst_dict.get("_installed_apps_lock")
        if lock is None:
            lock = threading.Lock()
            self._installed_apps_lock = lock
        now = time.monotonic()
        with lock:
            cache = inst_dict.get("_installed_apps_cache")
            cache_ts = inst_dict.get("_installed_apps_ts", 0.0)
            if (
                not force_refresh
                and cache is not None
                and (now - cache_ts) < self._INSTALLED_APPS_TTL
            ):
                return list(cache)
        try:
            powershell_command = (
                "Get-StartApps | "
                "Select-Object Name, AppID | "
                "ConvertTo-Json -Compress"
            )

            result = subprocess.run(
                [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    powershell_command
                ],
                capture_output=True,
                text=True,
                timeout=15
            )

            if not result.stdout.strip():
                return []

            apps = json.loads(result.stdout)

            if isinstance(apps, dict):
                apps = [apps]

            with lock:
                self._installed_apps_cache = list(apps)
                self._installed_apps_ts = time.monotonic()
            return apps

        except Exception as error:
            print(f"Installed apps error: {error}")
            return []

    def open_installed_app(self, app_name):
        apps = self.get_installed_apps()

        search_name = app_name.lower().strip()
        selected_app = None

        # Exact match first.
        for app in apps:
            name = app.get("Name", "").lower()

            if name == search_name:
                selected_app = app
                break

        # Partial match second.
        if not selected_app:
            for app in apps:
                name = app.get("Name", "").lower()

                if search_name in name:
                    selected_app = app
                    break

        if not selected_app:
            return None

        app_id = selected_app.get("AppID")
        app_display_name = selected_app.get(
            "Name",
            app_name
        )

        try:
            if app_id.lower().endswith(
                (".lnk", ".exe")
            ):
                os.startfile(app_id)
            else:
                subprocess.Popen([
                    "explorer.exe",
                    f"shell:AppsFolder\\{app_id}"
                ])

            return f"Opening {app_display_name}."

        except Exception as error:
            print(f"App opening error: {error}")
            return None

    # --------------------------------------------------
    # COMMAND ROUTER
    # --------------------------------------------------

    def handle_open_command(self, target):
        return resolve_open(target, open_installed_app=self.open_installed_app)

    def handle_search_command(self, target):
        if not target:
            return "Please tell me what you want to search for."

        if network_status.is_offline():
            return network_status.OFFLINE_MESSAGE
        target_lower = target.lower()

        if target_lower.startswith("youtube for "):
            search_text = target[len("youtube for "):].strip()

            webbrowser.open(
                "https://www.youtube.com/results"
                f"?search_query={quote_plus(search_text)}"
            )

            return (
                f"Searching YouTube for {search_text}."
            )

        if target_lower.startswith("google for "):
            search_text = target[len("google for "):].strip()
        else:
            search_text = target

        webbrowser.open(
            "https://www.google.com/search"
            f"?q={quote_plus(search_text)}"
        )

        return f"Searching Google for {search_text}."

    def handle_command(self, message, cancellation=None):
        if cancellation is None:
            return self.command_processor.handle(message)
        return self.command_processor.handle(message, cancellation)

    def handle_builtin_command(self, message):
        message = message.strip()
        command = message.lower().strip()

        # Save personal memory.
        if command.startswith("remember that "):
            fact = message[len("remember that "):].strip()
            self.save_memory(fact)

            return (
                f"Okay. I will remember that {fact}."
            )

        # Delete personal memory.
        if command.startswith("forget that "):
            fact = message[len("forget that "):].strip()

            if self.forget_memory(fact):
                return f"Okay. I forgot that {fact}."

            return "I could not find that memory."

        # Display personal memories.
        if command in (
            "what do you remember about me",
            "what do you remember about me?",
            "show my memories"
        ):
            memories = self.get_memories()

            if not memories:
                return (
                    "I do not have any saved memories yet."
                )

            return (
                "I remember: "
                + ". ".join(memories)
            )

        # Save reminder.
        reminder_match = re.match(
            (
                r"^remind me in (\d+) "
                r"(minute|minutes|hour|hours) "
                r"to (.+)"
            ),
            message.strip(),
            re.IGNORECASE
        )

        if reminder_match:
            number = int(reminder_match.group(1))
            unit = reminder_match.group(2).lower()
            task = reminder_match.group(3).strip()

            if "hour" in unit:
                reminder_time = (
                    datetime.now()
                    + timedelta(hours=number)
                )
            else:
                reminder_time = (
                    datetime.now()
                    + timedelta(minutes=number)
                )

            self.save_reminder(
                task,
                reminder_time
            )

            return (
                f"Okay. I will remind you in "
                f"{number} {unit} to {task}."
            )

        # Display reminders.
        if command in (
            "show reminders",
            "my reminders"
        ):
            reminders = self.get_active_reminders()

            if not reminders:
                return "You have no active reminders."

            items = []

            for task, reminder_time in reminders:
                formatted_time = (
                    datetime.fromisoformat(
                        reminder_time
                    ).strftime("%I:%M %p")
                )

                items.append(
                    f"{task} at {formatted_time}"
                )

            return (
                "Your reminders are: "
                + ". ".join(items)
            )

        # Time command.
        if command in (
            "time",
            "what time is it",
            "what time is it?"
        ):
            current_time = datetime.now().strftime(
                "%I:%M %p"
            )

            return (
                f"The current time is {current_time}."
            )

        # General command router.
        parts = message.strip().split(maxsplit=1)

        action = (
            parts[0].lower()
            if parts
            else ""
        )

        target = (
            parts[1].strip()
            if len(parts) > 1
            else ""
        )

        handler = self.command_handlers.get(action)

        if handler:
            return handler(target)

        return None

    # --------------------------------------------------
    # WAKE-WORD LISTENER
    # --------------------------------------------------

    def start_wake_listener(self):
        if self.closing or self.busy:
            return
        if (
            self.wake_thread
            and self.wake_thread.is_alive()
        ):
            if self.wake_stop_event.is_set():
                self.post_ui(50, self.start_wake_listener)
            return

        self.wake_stop_event.clear()

        self.wake_thread = threading.Thread(
            target=self.wake_word_listener,
            daemon=True
        )
        self.wake_thread.start()

    def stop_wake_listener(self):
        self.wake_stop_event.set()

    def wake_word_listener(self):
        try:
            if self.vosk_model is None:
                self.vosk_model = Model(
                    VOSK_MODEL_PATH
                )

            recognizer = KaldiRecognizer(
                self.vosk_model,
                SAMPLE_RATE
            )

            audio_queue = queue.Queue()

            def audio_callback(
                indata,
                frames,
                time,
                status
            ):
                if not self.wake_stop_event.is_set():
                    audio_queue.put(bytes(indata))

            with self.voice_manager.microphone, sd.RawInputStream(
                samplerate=SAMPLE_RATE,
                blocksize=1600,
                dtype="int16",
                channels=1,
                callback=audio_callback
            ):
                while not self.wake_stop_event.is_set():
                    try:
                        audio_data = audio_queue.get(
                            timeout=0.05
                        )
                    except queue.Empty:
                        continue

                    self.update_mic_level(audio_data)
                    if recognizer.AcceptWaveform(
                        audio_data
                    ):
                        result = json.loads(
                            recognizer.Result()
                        )
                        heard_text = result.get("text", "")
                    else:
                        partial_raw = recognizer.PartialResult()
                        if isinstance(partial_raw, (str, bytes, bytearray)):
                            partial = json.loads(partial_raw)
                            heard_text = partial.get("partial", "")
                        else:
                            heard_text = ""

                    if voice_enhancer.is_wake_word(heard_text):
                        self.wake_stop_event.set()

                        self.post_ui(
                            0,
                            self.on_wake_word_detected
                        )
                        return

        except Exception as error:
            print(f"Wake-word error: {error}")
            self.post_ui(0, lambda error=error: self.set_status(
                f"Wake listener unavailable: {error}", "#fc8181"
            ))

    def on_wake_word_detected(self):
        if self.closing or self.busy:
            return
        cancellation = threading.Event()
        self.active_response_event = cancellation
        self.busy = True
        self.set_status(
            "NOVA detected. Listening...",
            THEME["status_listening"],
        )
        self.set_buttons_state("disabled")

        # Spoken acknowledgment
        self.voice_manager.start(
            target=self.speak_and_restart,
            args=("Yes?", False, cancellation),
        )

        self.post_ui(
            400,
            lambda cancellation=cancellation: self.start_recording_thread(
                cancellation
            )
        )

    # --------------------------------------------------
    # VOICE INPUT
    # --------------------------------------------------

    def start_listening(self):
        if self.closing or self.busy:
            return
        cancellation = threading.Event()
        self.active_response_event = cancellation
        self.busy = True
        self.stop_wake_listener()

        self.set_status(
            "Speak now...",
            "#f6e05e"
        )
        self.set_buttons_state("disabled")

        self.post_ui(
            50,
            lambda cancellation=cancellation: self.start_recording_thread(
                cancellation
            )
        )

    def start_recording_thread(self, cancellation=None):
        if self.closing or (cancellation is not None and cancellation.is_set()):
            return
        args = (cancellation,) if cancellation is not None else ()
        self.voice_manager.start(
            target=self.record_and_transcribe,
            args=args,
        )

    def record_and_transcribe(self, cancellation=None):
        try:
            wake_thread = self.wake_thread
            if wake_thread and wake_thread is not threading.current_thread():
                wake_thread.join(timeout=1.5)
            if self.closing or (cancellation is not None and cancellation.is_set()):
                return
            if self.whisper_model is None:
                self.post_ui(
                    0,
                    lambda: self.set_status(
                        "Loading voice model...",
                        "#f6e05e"
                    )
                )

                self.whisper_model = WhisperModel(
                    "small.en",
                    device="cpu",
                    compute_type="int8"
                )

            with self.voice_manager.microphone:
                if self.closing or (cancellation is not None and cancellation.is_set()):
                    return
                if self.vosk_model is None:
                    self.vosk_model = Model(VOSK_MODEL_PATH)
                recognizer = KaldiRecognizer(self.vosk_model, SAMPLE_RATE)
                chunks = []
                completed = []
                previous = ""

                def show_preview(value):
                    if not self.closing and not (cancellation and cancellation.is_set()):
                        self.voice_preview.configure(text=value)

                self.post_ui(0, lambda: show_preview("Listening..."))
                speech_started = False
                silent_frames = 0
                noise_samples = []
                speech_threshold = SPEECH_RMS_THRESHOLD
                remaining = int(RECORD_SECONDS * SAMPLE_RATE)
                with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="int16") as stream:
                    while remaining:
                        if self.closing or (cancellation and cancellation.is_set()):
                            return
                        frames = min(1600, remaining)
                        chunk, _ = stream.read(frames)
                        self.update_mic_level(chunk)
                        chunks.append(chunk)
                        remaining -= frames
                        if recognizer.AcceptWaveform(chunk.tobytes()):
                            phrase_text = json.loads(recognizer.Result()).get("text", "")
                            if phrase_text:
                                completed.append(phrase_text)
                            partial = ""
                        else:
                            partial = json.loads(recognizer.PartialResult()).get("partial", "")
                        preview = " ".join(filter(None, [*completed, partial]))
                        if preview and preview != previous:
                            previous = preview
                            self.post_ui(0, lambda text=preview: show_preview("You said: " + text))
                        pcm = chunk.astype(np.float32)
                        rms = float(np.sqrt(np.mean(pcm * pcm)))
                        if not speech_started and len(noise_samples) < 3:
                            noise_samples.append(rms)
                            if len(noise_samples) == 3:
                                speech_threshold = voice_enhancer.adaptive_threshold(
                                    float(np.median(noise_samples))
                                )
                        if rms >= speech_threshold:
                            speech_started = True
                            silent_frames = 0
                        elif speech_started:
                            silent_frames += frames
                        if speech_started and silent_frames >= COMMAND_SILENCE_SECONDS * SAMPLE_RATE:
                            break
                        elapsed_frames = RECORD_SECONDS * SAMPLE_RATE - remaining
                        if not speech_started and elapsed_frames >= INITIAL_SPEECH_TIMEOUT * SAMPLE_RATE:
                            break
                audio = np.concatenate(chunks)
            if self.closing or (cancellation is not None and cancellation.is_set()):
                return

            audio = voice_enhancer.preprocess_audio(audio)
            audio_input = (audio.astype(np.float32).reshape(-1) / 32768.0)

            self.post_ui(
                0,
                lambda: self.set_status(
                    "Understanding...",
                    "#f6e05e"
                )
            )

            whisper_options = voice_enhancer.build_whisper_options()
            try:
                segments, _ = (
                    self.whisper_model.transcribe(
                        audio_input,
                        **whisper_options
                    )
                )
            except TypeError:
                segments, _ = (
                    self.whisper_model.transcribe(
                        audio_input,
                        language="en"
                    )
                )
            if self.closing or (cancellation is not None and cancellation.is_set()):
                return

            spoken_text = voice_enhancer.clean_transcript(
                "".join(
                    segment.text
                    for segment in segments
                )
            )

            if spoken_text and not (
                cancellation is not None and cancellation.is_set()
            ):
                self.post_ui(
                    0,
                    lambda: self.handle_voice_text(spoken_text)
                    if not self.closing and not (cancellation and cancellation.is_set()) else None
                )
            elif not (cancellation is not None and cancellation.is_set()):
                self.post_ui(
                    0,
                    lambda: self.voice_error(
                        "I could not hear anything."
                    )
                )

        except Exception as error:
            if cancellation is None or not cancellation.is_set():
                self.post_ui(
                    0,
                    lambda error=error: self.voice_error(
                        f"Voice error: {error}"
                    )
                )

    def handle_voice_text(self, text):
        self.show_chat()
        self.voice_preview.configure(text=f"You said: {text}")
        self.add_message(f"You 🎙: {text}\n")

        self.set_status(
            "NOVA is thinking...",
            "#f6e05e"
        )

        cancellation = threading.Event()
        self.active_response_event = cancellation
        self.voice_manager.start(
            target=self.get_nova_response,
            args=(text, cancellation),
        )

    def voice_error(self, message):
        self.busy = False
        self.add_message(
            f"NOVA: {message}\n\n"
        )
        self.set_status('Say "nova"')
        self.set_buttons_state("normal")
        self.start_wake_listener()

    # --------------------------------------------------
    # VOICE OUTPUT
    # --------------------------------------------------

    def _speak_via_memory_stream(self, voice, text, cancellation=None):
        import comtypes.client

        stream = comtypes.client.CreateObject("SAPI.SpMemoryStream")
        stream.Format.Type = 22  # SAFT22kHz16BitMono
        voice.AudioOutputStream = stream
        voice.Speak(text)
        if self.closing or (cancellation is not None and cancellation.is_set()):
            return
        raw = bytes(stream.GetData())
        usable = len(raw) - (len(raw) % 2)
        if usable < 2:
            return
        pcm = np.frombuffer(raw[:usable], dtype=np.int16)
        duration = pcm.size / 22050.0
        sd.play(pcm, samplerate=22050, blocking=False)
        deadline = time.monotonic() + duration + 0.1
        while time.monotonic() < deadline:
            if self.closing or (cancellation is not None and cancellation.is_set()):
                try:
                    sd.stop()
                except Exception:
                    pass
                return
            try:
                active = sd.get_stream().active
            except Exception:
                active = False
            if not active:
                break
            time.sleep(0.05)

    def _speak_with_sapi_fallback(self, text, cancellation=None):
        import comtypes.client

        voice = comtypes.client.CreateObject("SAPI.SpVoice")

        class _SapiAdapter:
            def stop(self_inner):
                try:
                    sd.stop()
                except Exception:
                    pass
                try:
                    # SVSFlagsAsync (1) | SVSFPurgeBeforeSpeak (2)
                    voice.Speak("", 3)
                except Exception:
                    pass

        adapter = _SapiAdapter()
        with self.tts_engine_lock:
            self.active_tts_engine = adapter
        if self.closing or (cancellation is not None and cancellation.is_set()):
            adapter.stop()
            return
        voice.Rate = 0
        voice.Volume = 100
        if getattr(voice, "AudioOutput", None) is None:
            self._speak_via_memory_stream(voice, text, cancellation)
            return
        try:
            # SVSFlagsAsync = 1 so stop/cancel interrupts promptly without calling GetVoices().
            voice.Speak(text, 1)
            while not voice.WaitUntilDone(100):
                if self.closing or (cancellation is not None and cancellation.is_set()):
                    adapter.stop()
                    return
        except Exception as speak_error:
            if (
                "-2147200966" in str(speak_error)
                or "-2147200967" in str(speak_error)
                or type(speak_error).__name__ == "COMError"
            ):
                self._speak_via_memory_stream(voice, text, cancellation)
                return
            raise

    _prefer_sapi_fallback = False

    def speak(self, text, cancellation=None):
        com_initialized = False
        try:
            try:
                import comtypes
                comtypes.CoInitialize()
                com_initialized = True
            except (ImportError, OSError):
                pass
            if self.__dict__.get("_prefer_sapi_fallback") or NovaApp._prefer_sapi_fallback:
                self._speak_with_sapi_fallback(text, cancellation)
                return
            try:
                engine = pyttsx3.init()
            except Exception as init_error:
                is_com_error = (
                    type(init_error).__name__ == "COMError"
                    or "-2147200967" in str(init_error)
                )
                if is_com_error:
                    NovaApp._prefer_sapi_fallback = True
                    self._prefer_sapi_fallback = True
                    self._speak_with_sapi_fallback(text, cancellation)
                    return
                raise
            with self.tts_engine_lock:
                self.active_tts_engine = engine
            if cancellation is not None and cancellation.is_set():
                engine.stop()
                return
            engine.setProperty("rate", 175)
            engine.setProperty("volume", 1.0)
            engine.say(text)
            engine.runAndWait()

        except Exception as error:
            if (
                "-2147200966" in str(error)
                or "-2147200967" in str(error)
                or type(error).__name__ in ("COMError", "PortAudioError")
            ):
                if not self.__dict__.get("_tts_unavailable_warned", False):
                    self._tts_unavailable_warned = True
                    print("Speech output unavailable on this audio device.")
            else:
                print(f"Speech error: {error}")
        finally:
            with self.tts_engine_lock:
                self.active_tts_engine = None
            if com_initialized:
                try:
                    import comtypes
                    comtypes.CoUninitialize()
                except (ImportError, OSError):
                    pass

    def speak_and_restart(self, text, release_busy=False, cancellation=None):
        if cancellation is None:
            cancellation = threading.Event()
        self.active_speech_event = cancellation
        self.post_ui(0, lambda: self.stop_button.configure(state="normal"))
        try:
            with self.speech_lock:
                self.stop_wake_listener()
                wake_thread = self.wake_thread
                if wake_thread and wake_thread is not threading.current_thread():
                    wake_thread.join(timeout=1.5)
                if not self.closing and not (cancellation and cancellation.is_set()):
                    with self.voice_manager.microphone:
                        self.speak(text, cancellation)
        finally:
            if not (cancellation and cancellation.is_set()):
                self.post_ui(0, lambda: self.finish_response(release_busy))

    def finish_response(self, release_busy=True):
        self.active_speech_event = None
        if release_busy:
            self.stop_button.configure(state="disabled")
            self.busy = False
            self.active_response_event = None
            self.set_buttons_state("normal")
        if not self.busy:
            self.set_status('Say "nova"')
            self.start_wake_listener()

    # --------------------------------------------------
    # TEXT AND AI RESPONSES
    # --------------------------------------------------

    def send_message(self, event=None):
        if self.closing or self.busy:
            return
        user_message = (
            self.message_entry.get().strip()
        )

        if not user_message:
            return

        cancellation = threading.Event()
        self.active_response_event = cancellation
        self.busy = True
        self.stop_wake_listener()
        self.add_message(
            f"You: {user_message}\n"
        )
        self.message_entry.delete(0, "end")

        self.set_status(
            "NOVA is thinking...",
            "#f6e05e"
        )
        self.set_buttons_state("disabled")

        self.voice_manager.start(
            target=self.get_nova_response,
            args=(user_message, cancellation),
        )

    def deliver_response(self, answer, cancellation=None):
        def show_answer():
            if cancellation is None or not cancellation.is_set():
                self.add_message(f"NOVA: {answer}\n\n")

        self.post_ui(0, show_answer)

        self.post_ui(0, lambda: self.set_status("NOVA is speaking...", "#63b3ed")
                     if cancellation is None or not cancellation.is_set() else None)

        self.voice_manager.start(
            target=self.speak_and_restart,
            args=(self.spoken_summary(answer), True, cancellation),
        )

    @staticmethod
    def spoken_summary(answer):
        words = answer.split()
        if len(words) <= 45:
            return answer
        suffix = ' Say yes confirm or no cancel.' if 'Say yes confirm or no cancel.' in answer else ''
        return ' '.join(words[:35]) + '. The full text is in the chat.' + suffix

    def get_nova_response(self, user_message, cancellation=None):
        supplied_cancellation = cancellation is not None
        if cancellation is None:
            cancellation = threading.Event()
        response_sent = False

        try:
            if self.closing or cancellation.is_set():
                return
            if supplied_cancellation:
                command_answer = self.handle_command(user_message, cancellation)
            else:
                command_answer = self.handle_command(user_message)
            if cancellation.is_set():
                return

            if command_answer:
                if supplied_cancellation:
                    self.deliver_response(command_answer, cancellation)
                else:
                    self.deliver_response(command_answer)
                response_sent = True
                return

            if supplied_cancellation:
                answer = optional_llm.answer(user_message, self.get_memory_context(), cancellation)
            else:
                answer = optional_llm.answer(user_message, self.get_memory_context())
            if cancellation.is_set():
                return
            if supplied_cancellation:
                self.deliver_response(answer, cancellation)
            else:
                self.deliver_response(answer)
            response_sent = True

        except Exception as error:
            if not cancellation.is_set():
                self.post_ui(0, lambda error=error: self.add_message(f"NOVA: Error: {error}\n\n"))

        finally:
            if not response_sent and not cancellation.is_set():
                self.post_ui(0, self.finish_response)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="NOVA personal command assistant")
    parser.add_argument('--smoke-test', action='store_true',
                        help='Start with an in-memory database and close after two seconds.')
    options = parser.parse_args()
    app = NovaApp(db_path=':memory:' if options.smoke_test else None)
    if options.smoke_test:
        app.widget.withdraw()
        app.after(2000, app.close_app)
    app.mainloop()
    if options.smoke_test:
        print('NOVA_STARTUP_OK')
