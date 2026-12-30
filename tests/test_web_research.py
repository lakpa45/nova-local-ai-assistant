from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import Mock, patch

from web_research import BrowserResearch, browser_command, page_url, result_url


class BrowserResearchTests(unittest.TestCase):
    def test_commands(self):
        cases = {
            "NOVA, browse to wikipedia": ("open", "wikipedia"),
            "screenshot example.com": ("screenshot", "example.com"),
            "take a full-page screenshot of wikipedia": ("full_screenshot", "wikipedia"),
            "screenshot this page": ("screenshot", ""),
            "summarize website example.com": ("summarize", "example.com"),
            "research Python updates": ("research", "Python updates"),
            "close browser": ("close", ""),
        }
        for command, expected in cases.items():
            with self.subTest(command=command):
                self.assertEqual(browser_command(command), expected)
        self.assertIsNone(browser_command("open Spotify"))

    def test_url_names(self):
        self.assertEqual(page_url("Wikipedia"), "https://wikipedia.org")
        self.assertEqual(page_url("https://example.com/a"), "https://example.com/a")
        self.assertEqual(result_url("https://www.bing.com/ck/a?u=a1aHR0cHM6Ly9leGFtcGxlLmNvbQ"),
                         "https://example.com")

    def test_summary_returns_page_text_with_source(self):
        service = BrowserResearch("unused")
        page = Mock()
        page.url = "https://example.com"
        page.title.return_value = "Example"
        page.locator.return_value.inner_text.return_value = "Example content"
        service._ensure_page = Mock(return_value=page)
        try:
            self.assertIn("Source: https://example.com", service.run("summarize"))
            self.assertIn("Example content", service.run("summarize"))
        finally:
            service.shutdown()

    def test_screenshot_uses_page_and_unique_path(self):
        with tempfile.TemporaryDirectory() as folder:
            service = BrowserResearch(folder)
            page = Mock()
            page.url = "https://example.com"
            service._ensure_page = Mock(return_value=page)
            try:
                first = service.run("full_screenshot", "example.com")
                second = service.run("screenshot")
                self.assertIn("Screenshot saved", first)
                self.assertNotEqual(first, second)
                calls = page.screenshot.call_args_list
                self.assertTrue(calls[0].kwargs["full_page"])
                self.assertFalse(calls[1].kwargs["full_page"])
                self.assertEqual(Path(calls[0].kwargs["path"]).parent, Path(folder))
                page.goto.assert_called_once()
            finally:
                service.shutdown()

    def test_empty_current_page(self):
        service = BrowserResearch("unused")
        page = Mock()
        page.url = "about:blank"
        service._ensure_page = Mock(return_value=page)
        try:
            self.assertIn("Open a website", service.run("screenshot"))
        finally:
            service.shutdown()

    def test_processor_routes_browser_commands(self):
        from types import SimpleNamespace
        from action_registry import ActionExecutor
        from command_processor import CommandProcessor
        from knowledge_manager import KnowledgeManager

        app = SimpleNamespace(actions=ActionExecutor({}, {}), handle_builtin_command=Mock())
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        processor = CommandProcessor(app, KnowledgeManager(db), classifier=Mock())
        try:
            with patch.object(processor.browser, "run", return_value="Screenshot saved") as run:
                self.assertEqual(processor.handle("NOVA, screenshot example.com"), "Screenshot saved")
                run.assert_called_once_with("screenshot", "example.com", None)
        finally:
            processor.browser.shutdown()

    def test_firefox_engine_is_used(self):
        service = BrowserResearch("unused", headless=True, engine="firefox")
        playwright = Mock()
        service._playwright = playwright
        try:
            service.run("open", "example.com")
            playwright.firefox.launch.assert_called_once_with(headless=True)
            playwright.chromium.launch.assert_not_called()
        finally:
            service.shutdown()
