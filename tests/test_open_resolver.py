"""Unit tests for open_resolver."""

import ast
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import open_resolver


class OpenResolverTests(unittest.TestCase):
    def test_required_exports_present(self):
        expected_apps = {
            "vscode", "vs code", "code", "chrome", "google chrome", "edge",
            "microsoft edge", "word", "excel", "powerpoint", "vlc", "obs",
            "steam", "teams", "slack", "zoom", "telegram", "discord", "spotify",
            "whatsapp", "brave", "firefox", "notepad++", "pycharm", "postman",
            "figma",
        }
        expected_sites = {
            "youtube", "google", "wikipedia", "browser", "github", "gmail",
            "outlook", "chatgpt", "reddit", "x", "twitter", "instagram",
            "facebook", "linkedin", "netflix", "amazon", "maps", "google maps",
            "drive", "google drive", "docs", "google docs", "sheets",
            "google sheets", "slides", "google slides", "calendar",
            "google calendar", "translate", "google translate", "stackoverflow",
            "stack overflow", "twitch", "whatsapp web", "spotify web", "notion",
            "claude", "gemini",
        }
        expected_settings = {
            "settings", "windows settings", "wifi", "wi-fi", "wifi settings",
            "network", "network settings", "bluetooth", "bluetooth settings",
            "display", "display settings", "sound", "sound settings",
            "audio settings", "battery", "battery settings", "power",
            "power settings", "storage", "storage settings", "apps",
            "installed apps", "windows update", "update", "privacy",
            "personalization", "themes", "taskbar", "date and time", "mouse",
            "keyboard", "accessibility", "camera privacy", "startup apps",
            "about",
        }
        expected_tools = {
            "calculator", "calc", "notepad", "paint", "mspaint", "explorer",
            "file explorer", "files", "this pc", "task manager",
            "snipping tool", "control panel", "device manager", "recycle bin",
            "camera", "magnifier", "on screen keyboard", "clock", "alarms",
            "photos", "store", "microsoft store", "terminal",
            "windows terminal", "wordpad",
        }
        expected_folders = {
            "home", "downloads", "documents", "pictures", "music", "videos",
            "desktop", "onedrive", "screenshots",
        }
        expected_exes = {
            "firefox", "chrome", "edge", "vscode", "vs code", "code",
            "spotify", "discord", "vlc", "brave", "telegram", "steam", "obs",
            "notepad++", "word", "excel", "powerpoint",
        }

        self.assertTrue(expected_apps.issubset(open_resolver.APP_ALIASES.keys()))
        self.assertTrue(expected_exes.issubset(open_resolver.APP_EXECUTABLES.keys()))
        self.assertTrue(expected_sites.issubset(open_resolver.WEBSITE_ALIASES.keys()))
        self.assertTrue(expected_settings.issubset(open_resolver.WINDOWS_SETTINGS.keys()))
        self.assertTrue(expected_tools.issubset(open_resolver.BUILTIN_TOOLS.keys()))
        self.assertTrue(expected_folders.issubset(open_resolver.USER_FOLDERS.keys()))

        for uri in open_resolver.WINDOWS_SETTINGS.values():
            self.assertTrue(uri.startswith("ms-settings:"), uri)
        for url in open_resolver.WEBSITE_ALIASES.values():
            self.assertTrue(url.startswith("https://"), url)
        for desc in open_resolver.BUILTIN_TOOLS.values():
            self.assertIsInstance(desc, (str, list))
            if isinstance(desc, list):
                self.assertGreaterEqual(len(desc), 1)
                self.assertTrue(all(isinstance(arg, str) for arg in desc))
            else:
                self.assertIn(":", desc)

    def test_no_unsafe_calls_in_module(self):
        source = Path(open_resolver.__file__).read_text(encoding="utf-8")
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if isinstance(node, ast.keyword) and node.arg == "shell":
                self.assertFalse(
                    isinstance(node.value, ast.Constant) and node.value.value is True,
                    "shell=True is forbidden in open_resolver.py",
                )
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name):
                    self.assertNotIn(node.func.id, {"eval", "exec"})
                if isinstance(node.func, ast.Attribute):
                    self.assertNotEqual(node.func.attr, "system")

    def test_normalize_target(self):
        cases = {
            None: "",
            "": "",
            "   ": "",
            "the Calculator": "calculator",
            "my downloads": "downloads",
            "app spotify": "spotify",
            "VS Code app": "vs code",
            "Notion application": "notion",
            "GitHub website": "github",
            "my wifi settings page": "wifi",
            "github dot com": "github.com",
            "docs dot python dot org": "docs.python.org",
            "the youtube website in my browser": "youtube",
            "installed apps": "installed apps",
        }
        for raw, expected in cases.items():
            with self.subTest(raw=raw):
                self.assertEqual(open_resolver.normalize_target(raw), expected)

    def test_valid_website_url(self):
        self.assertEqual(open_resolver.valid_website_url("github.com"), "https://github.com")
        self.assertEqual(open_resolver.valid_website_url("github dot com"), "https://github.com")
        self.assertEqual(
            open_resolver.valid_website_url("https://example.com/Docs?q=1"),
            "https://example.com/Docs?q=1",
        )
        self.assertEqual(
            open_resolver.valid_website_url("http://docs.python.org:8080/3/"),
            "http://docs.python.org:8080/3/",
        )
        self.assertEqual(open_resolver.valid_website_url("brew.sh"), "https://brew.sh")
        self.assertEqual(
            open_resolver.valid_website_url("https://report.pdf"),
            "https://report.pdf",
        )

        invalid = [
            None,
            "",
            "localhost",
            "not a url",
            "ftp://example.com",
            "javascript:alert(1)",
            "file:///C:/Windows/System32",
            "https://user:pass@example.com",
            "https://example.com\\path",
            "https://bad\nexample.com",
            "https://example.com:notaport",
            "https://-bad.example.com",
            "report.pdf",
            "notes.txt",
            "malware.bat",
            "setup.exe",
        ]
        for raw in invalid:
            with self.subTest(raw=raw):
                self.assertIsNone(open_resolver.valid_website_url(raw))

    def test_empty_target(self):
        self.assertEqual(open_resolver.resolve_open(""), "Please tell me what you want to open.")
        self.assertEqual(open_resolver.resolve_open("   "), "Please tell me what you want to open.")
        self.assertEqual(open_resolver.resolve_open(None), "Please tell me what you want to open.")

    def test_windows_settings_launch(self):
        with patch("open_resolver.os.startfile") as startfile:
            reply = open_resolver.resolve_open("my wifi settings page")
            startfile.assert_called_once_with("ms-settings:network-wifi")
            self.assertEqual(reply, "Opening Wi-Fi settings.")

        with patch("open_resolver.os.startfile") as startfile:
            reply = open_resolver.resolve_open("windows update")
            startfile.assert_called_once_with("ms-settings:windowsupdate")
            self.assertEqual(reply, "Opening Windows Update.")

    def test_builtin_tools_uri_and_process_launch(self):
        with patch("open_resolver.os.startfile") as startfile, patch("open_resolver.subprocess.Popen") as popen:
            self.assertEqual(open_resolver.resolve_open("camera"), "Opening Camera.")
            startfile.assert_called_once_with("microsoft.windows.camera:")
            popen.assert_not_called()

        with patch("open_resolver.os.startfile") as startfile, patch("open_resolver.subprocess.Popen") as popen:
            self.assertEqual(open_resolver.resolve_open("calculator"), "Opening Calculator.")
            popen.assert_called_once_with(["calc.exe"])
            startfile.assert_not_called()

        with patch("open_resolver.subprocess.Popen") as popen:
            self.assertEqual(open_resolver.resolve_open("device manager"), "Opening Device Manager.")
            popen.assert_called_once_with(["mmc.exe", "devmgmt.msc"])

        with patch("open_resolver.os.startfile") as startfile:
            self.assertEqual(open_resolver.resolve_open("recycle bin"), "Opening Recycle Bin.")
            startfile.assert_called_once_with("shell:RecycleBinFolder")

    def test_user_folder_launch(self):
        with tempfile.TemporaryDirectory() as tmp:
            downloads = Path(tmp) / "Downloads"
            downloads.mkdir()
            with patch.dict(open_resolver.USER_FOLDERS, {"downloads": downloads}), patch(
                "open_resolver.os.startfile"
            ) as startfile:
                reply = open_resolver.resolve_open("my downloads")
                startfile.assert_called_once_with(str(downloads))
                self.assertEqual(reply, "Opening Downloads folder.")

    def test_website_aliases_online_and_offline(self):
        with patch("open_resolver.network_status.is_offline", return_value=False), patch(
            "open_resolver.webbrowser.open", return_value=True
        ) as browser:
            self.assertEqual(open_resolver.resolve_open("youtube"), "Opening YouTube.")
            browser.assert_called_once_with("https://www.youtube.com")

        with patch("open_resolver.network_status.is_offline", return_value=False), patch(
            "open_resolver.webbrowser.open", return_value=True
        ) as browser:
            self.assertEqual(open_resolver.resolve_open("browser"), "Opening your browser.")
            browser.assert_called_once_with("https://www.google.com")

        with patch("open_resolver.network_status.is_offline", return_value=True), patch(
            "open_resolver.webbrowser.open"
        ) as browser:
            self.assertEqual(
                open_resolver.resolve_open("github"),
                open_resolver.network_status.OFFLINE_MESSAGE,
            )
            browser.assert_not_called()

    def test_explicit_website_url_online_and_offline(self):
        with patch("open_resolver.network_status.is_offline", return_value=False), patch(
            "open_resolver.webbrowser.open", return_value=True
        ) as browser:
            reply = open_resolver.resolve_open("the example dot org website")
            browser.assert_called_once_with("https://example.org")
            self.assertIn("example.org", reply)

        with patch("open_resolver.network_status.is_offline", return_value=True), patch(
            "open_resolver.webbrowser.open"
        ) as browser:
            self.assertEqual(
                open_resolver.resolve_open("https://example.org"),
                open_resolver.network_status.OFFLINE_MESSAGE,
            )
            browser.assert_not_called()

        with patch("open_resolver.network_status.is_offline", return_value=False), patch(
            "open_resolver.webbrowser.open", return_value=False
        ):
            self.assertEqual(
                open_resolver.resolve_open("https://example.org"),
                "Windows could not open the default browser.",
            )

    def test_app_alias_and_fallback(self):
        with patch("open_resolver.find_app_executable", return_value=None):
            launcher = Mock(return_value="Opening Visual Studio Code.")
            reply = open_resolver.resolve_open("vscode", open_installed_app=launcher)
            self.assertEqual(reply, "Opening Visual Studio Code.")
            launcher.assert_called_once_with("Visual Studio Code")

            # Alias miss falls back to raw target once.
            launcher = Mock(side_effect=[None, "Opening CustomCode."])
            reply = open_resolver.resolve_open("vscode", open_installed_app=launcher)
            self.assertEqual(reply, "Opening CustomCode.")
            self.assertEqual(
                [call.args[0] for call in launcher.call_args_list],
                ["Visual Studio Code", "vscode"],
            )

            # Same-name alias (spotify -> Spotify) is not called twice on miss.
            launcher = Mock(return_value=None)
            reply = open_resolver.resolve_open("spotify", open_installed_app=launcher)
            launcher.assert_called_once_with("Spotify")
            self.assertEqual(reply, "Spotify does not appear to be installed on this PC.")

            # Missing Firefox message is explicit and clear.
            launcher = Mock(return_value=None)
            reply = open_resolver.resolve_open("firefox", open_installed_app=launcher)
            launcher.assert_called_once_with("Firefox")
            self.assertEqual(reply, "Firefox does not appear to be installed on this PC.")

            # Direct non-alias app fallback.
            launcher = Mock(return_value="Opening Blender.")
            reply = open_resolver.resolve_open("Blender", open_installed_app=launcher)
            self.assertEqual(reply, "Opening Blender.")
            launcher.assert_called_once_with("Blender")

    def test_find_app_executable_registry_and_install_dirs_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pf = root / "Program Files"
            pf86 = root / "Program Files (x86)"
            local = root / "LocalAppData"
            appdata = root / "AppData"
            progdata = root / "ProgramData"
            for d in (pf, pf86, local, appdata, progdata):
                d.mkdir()

            std_ff = pf / "Mozilla Firefox" / "firefox.exe"
            std_ff.parent.mkdir(parents=True)
            std_ff.write_text("exe", encoding="utf-8")

            dev_ff = pf / "Firefox Developer Edition" / "firefox.exe"
            dev_ff.parent.mkdir(parents=True)
            dev_ff.write_text("exe", encoding="utf-8")

            user_ff = local / "CustomFirefox" / "firefox.exe"
            user_ff.parent.mkdir(parents=True)
            user_ff.write_text("exe", encoding="utf-8")

            env = {
                "ProgramFiles": str(pf),
                "ProgramFiles(x86)": str(pf86),
                "LOCALAPPDATA": str(local),
                "APPDATA": str(appdata),
                "ProgramData": str(progdata),
            }

            class _FakeWinreg:
                HKEY_CURRENT_USER = 1
                HKEY_LOCAL_MACHINE = 2

                def __init__(self, table):
                    self.table = table

                def OpenKey(self, hive, subkey):
                    if (hive, subkey) not in self.table:
                        raise OSError("missing")
                    return _FakeKey(self.table[(hive, subkey)])

                def QueryValueEx(self, key, name):
                    return (key.value, 1)

            class _FakeKey:
                def __init__(self, value):
                    self.value = value

                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    return False

            ff_key = r"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths\firefox.exe"

            # 1) Standard Program Files Mozilla Firefox beats HKLM Dev Edition.
            fake_reg = _FakeWinreg({(2, ff_key): f'"{dev_ff}"'})
            with patch.dict("os.environ", env, clear=True), patch.object(open_resolver, "winreg", fake_reg):
                self.assertEqual(open_resolver.find_app_executable("firefox"), std_ff)

            # 2) HKCU App Paths overrides standard install dirs.
            fake_reg = _FakeWinreg({(1, ff_key): f'"{user_ff}"', (2, ff_key): f'"{dev_ff}"'})
            with patch.dict("os.environ", env, clear=True), patch.object(open_resolver, "winreg", fake_reg):
                self.assertEqual(open_resolver.find_app_executable("firefox"), user_ff)

            # 3) HKLM App Paths used when standard install dir does not exist.
            std_ff.unlink()
            fake_reg = _FakeWinreg({(2, ff_key): f'"{dev_ff}"'})
            with patch.dict("os.environ", env, clear=True), patch.object(open_resolver, "winreg", fake_reg):
                self.assertEqual(open_resolver.find_app_executable("firefox"), dev_ff)

            # 4) resolve_open launches discovered .exe directly without calling open_installed_app.
            launcher = Mock()
            with patch("open_resolver.find_app_executable", return_value=dev_ff), patch(
                "open_resolver.subprocess.Popen"
            ) as popen:
                self.assertEqual(
                    open_resolver.resolve_open("firefox", open_installed_app=launcher),
                    "Opening Firefox.",
                )
                popen.assert_called_once_with([str(dev_ff)])
                launcher.assert_not_called()

    def test_find_app_executable_which_and_start_menu_shortcuts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env = {
                "ProgramFiles": str(root / "pf"),
                "ProgramFiles(x86)": str(root / "pf86"),
                "LOCALAPPDATA": str(root / "local"),
                "APPDATA": str(root / "appdata"),
                "ProgramData": str(root / "progdata"),
            }
            bin_dir = root / "bin"
            bin_dir.mkdir()
            cmd_shim = bin_dir / "code.CMD"
            cmd_shim.write_text("cmd", encoding="utf-8")
            real_exe = bin_dir / "vlc.exe"
            real_exe.write_text("exe", encoding="utf-8")

            # Start Menu shortcuts.
            sm_dir = Path(env["ProgramData"]) / "Microsoft" / "Windows" / "Start Menu" / "Programs"
            sm_dir.mkdir(parents=True)
            ff_lnk = sm_dir / "Firefox.lnk"
            ff_lnk.write_text("lnk", encoding="utf-8")
            (sm_dir / "Firefox Private Browsing.lnk").write_text("lnk", encoding="utf-8")
            (sm_dir / "Uninstall Firefox.lnk").write_text("lnk", encoding="utf-8")
            custom_lnk = sm_dir / "Firefox Developer Edition.lnk"
            custom_lnk.write_text("lnk", encoding="utf-8")

            with patch.dict("os.environ", env, clear=True), patch.object(
                open_resolver, "winreg", None
            ), patch.object(open_resolver, "_shortcut_cache", None), patch.object(
                open_resolver, "_shortcut_cache_ts", 0.0
            ):
                # Non-.exe shim from shutil.which must be rejected.
                with patch("open_resolver.shutil.which", return_value=str(cmd_shim)):
                    self.assertIsNone(open_resolver.find_app_executable("vscode"))

                # Valid .exe from shutil.which is accepted.
                with patch("open_resolver.shutil.which", return_value=str(real_exe)):
                    self.assertEqual(open_resolver.find_app_executable("vlc"), real_exe)

                # Start Menu exact match picks Firefox.lnk (not Private Browsing / Uninstall).
                with patch("open_resolver.shutil.which", return_value=None):
                    self.assertEqual(open_resolver.find_app_executable("firefox"), ff_lnk)
                    self.assertEqual(
                        open_resolver.find_app_executable("firefox developer edition"),
                        custom_lnk,
                    )

                # resolve_open launches .lnk via os.startfile without calling open_installed_app.
                launcher = Mock()
                with patch("open_resolver.shutil.which", return_value=None), patch(
                    "open_resolver.os.startfile"
                ) as startfile:
                    self.assertEqual(
                        open_resolver.resolve_open("firefox", open_installed_app=launcher),
                        "Opening Firefox.",
                    )
                    startfile.assert_called_once_with(str(ff_lnk))
                    launcher.assert_not_called()

                # Cached shortcut scan does not re-walk disk on second call.
                with patch("open_resolver.Path.rglob", side_effect=AssertionError("should use cache")):
                    self.assertEqual(open_resolver.find_app_executable("firefox"), ff_lnk)

    def test_local_file_and_folder_lookup_safety(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folders = {}
            for name in ("desktop", "downloads", "documents", "pictures", "music", "videos"):
                p = root / name
                p.mkdir()
                folders[name] = p

            report = folders["documents"] / "QuarterlyReport.pdf"
            report.write_text("pdf", encoding="utf-8")
            notes = folders["desktop"] / "meeting_notes.txt"
            notes.write_text("hi", encoding="utf-8")
            project_dir = folders["desktop"] / "MyProject"
            project_dir.mkdir()

            # Unsafe executables/scripts must be rejected even on exact match.
            for bad in ("runner.bat", "script.ps1", "task.cmd", "macro.vbs", "installer.exe"):
                (folders["downloads"] / bad).write_text("x", encoding="utf-8")

            # Ambiguous prefix match must not guess.
            (folders["downloads"] / "alpha_one.pdf").write_text("1", encoding="utf-8")
            (folders["downloads"] / "alpha_two.pdf").write_text("2", encoding="utf-8")

            with patch.dict(open_resolver.USER_FOLDERS, folders), patch(
                "open_resolver.find_app_executable", return_value=None
            ), patch("open_resolver.os.startfile") as startfile:
                # Exact match by filename without extension.
                self.assertEqual(
                    open_resolver.resolve_open("quarterlyreport"),
                    "Opening QuarterlyReport.pdf.",
                )
                startfile.assert_called_once_with(str(report))

                startfile.reset_mock()
                # Exact match by filename with extension (not treated as website).
                self.assertEqual(
                    open_resolver.resolve_open("QuarterlyReport.pdf"),
                    "Opening QuarterlyReport.pdf.",
                )
                startfile.assert_called_once_with(str(report))

                startfile.reset_mock()
                # Unique prefix match.
                self.assertEqual(
                    open_resolver.resolve_open("meeting_no"),
                    "Opening meeting_notes.txt.",
                )
                startfile.assert_called_once_with(str(notes))

                startfile.reset_mock()
                # Folder match allowed.
                self.assertEqual(
                    open_resolver.resolve_open("myproject"),
                    "Opening MyProject.",
                )
                startfile.assert_called_once_with(str(project_dir))

                startfile.reset_mock()
                # Ambiguous prefix rejected.
                self.assertEqual(
                    open_resolver.resolve_open("alpha"),
                    "I couldn't find alpha to open.",
                )
                startfile.assert_not_called()

                # Executable/script extensions rejected.
                for bad in ("runner.bat", "script.ps1", "task.cmd", "macro.vbs", "installer.exe", "installer"):
                    with self.subTest(bad=bad):
                        self.assertEqual(
                            open_resolver.resolve_open(bad),
                            f"I couldn't find {bad} to open.",
                        )
                startfile.assert_not_called()

                # Path traversal rejected.
                self.assertEqual(
                    open_resolver.resolve_open("..\\documents\\QuarterlyReport.pdf"),
                    "I couldn't find ..\\documents\\QuarterlyReport.pdf to open.",
                )
                startfile.assert_not_called()

    def test_os_error_handled_gracefully(self):
        with patch("open_resolver.os.startfile", side_effect=OSError("boom")):
            self.assertEqual(
                open_resolver.resolve_open("settings"),
                "Windows could not open Settings.",
            )
        with patch("open_resolver.subprocess.Popen", side_effect=OSError("boom")):
            self.assertEqual(
                open_resolver.resolve_open("calculator"),
                "Windows could not open Calculator.",
            )

    def test_camera_permission_error_falls_back_to_appsfolder(self):
        with patch("open_resolver.os.startfile", side_effect=PermissionError(5, "Access is denied")), patch(
            "open_resolver.subprocess.Popen"
        ) as popen:
            self.assertEqual(open_resolver.resolve_open("camera"), "Opening Camera.")
            popen.assert_called_once_with([
                "explorer.exe",
                r"shell:AppsFolder\Microsoft.WindowsCamera_8wekyb3d8bbwe!App",
            ])

        with patch("open_resolver.os.startfile", side_effect=PermissionError(5, "Access is denied")), patch(
            "open_resolver.subprocess.Popen", side_effect=PermissionError(5, "Access is denied")
        ):
            self.assertEqual(
                open_resolver.resolve_open("camera"),
                "Windows blocked opening Camera in this session.",
            )

    def test_settings_permission_error_returns_friendly_message(self):
        with patch("open_resolver.os.startfile", side_effect=PermissionError(5, "Access is denied")):
            self.assertEqual(
                open_resolver.resolve_open("wifi settings"),
                "Windows blocked opening Wi-Fi settings in this session.",
            )

        err = OSError("Access is denied")
        err.winerror = 5
        with patch("open_resolver.os.startfile", side_effect=err):
            self.assertEqual(
                open_resolver.resolve_open("settings"),
                "Windows blocked opening Settings in this session.",
            )


if __name__ == "__main__":
    unittest.main()
