"""Playwright-backed browsing and research for NOVA.

The Playwright objects live on one worker thread, including during shutdown.
"""
from concurrent.futures import ThreadPoolExecutor, TimeoutError
import base64
from datetime import datetime
from pathlib import Path
import re
import threading
from urllib.parse import parse_qs, quote_plus, urlsplit
from uuid import uuid4


def page_url(value):
    value = value.strip().rstrip(" ,")
    value = {"wikipedia": "wikipedia.org", "youtube": "youtube.com",
             "google": "google.com"}.get(value.lower(), value)
    if not value or any(char.isspace() for char in value):
        raise ValueError("Please give a website address, such as example.com.")
    if "://" not in value:
        value = "https://" + value
    parts = urlsplit(value)
    if parts.scheme not in {"http", "https"} or not parts.hostname or "." not in parts.hostname:
        raise ValueError("Please give a website address, such as example.com.")
    return value


def result_url(value):
    """Return the destination of a Bing search result when provided."""
    parts = urlsplit(value)
    if parts.hostname in {"www.bing.com", "bing.com"} and parts.path == "/ck/a":
        encoded = parse_qs(parts.query).get("u", [""])[0]
        if encoded.startswith("a1"):
            try:
                raw = encoded[2:]
                destination = base64.urlsafe_b64decode(raw + "=" * (-len(raw) % 4)).decode()
                if urlsplit(destination).scheme in {"http", "https"}:
                    return destination
            except (ValueError, UnicodeError):
                pass
    return value


def browser_command(message):
    """Recognize explicit browser requests before intent classification."""
    text = re.sub(r"^(?:nova[,\s]+)?(?:please\s+)?", "", message.strip(), flags=re.I)
    text = text.rstrip(".?!").strip()
    if re.fullmatch(r"(?:close|end) (?:the )?(?:research )?browser", text, re.I):
        return "close", ""
    match = re.fullmatch(r"(?:browse to|browse|open browser to)\s+(.+)", text, re.I)
    if match:
        return "open", match[1]
    match = re.fullmatch(
        r"(?:take (?:a )?)?(?:(full[- ]page|viewport)\s+)?screenshot(?:\s+(?:of|from))?(?:\s+(.+))?",
        text, re.I)
    if match:
        target = (match[2] or "").strip()
        if target.lower() in {"this page", "the current page", "current page", "this website", "the browser"}:
            target = ""
        return ("full_screenshot" if match[1] and match[1].lower().startswith("full") else "screenshot"), target
    match = re.fullmatch(r"(?:summarize|summarise) (?:(?:the|this) )?(?:page|website)(?:\s+(?:at|of))?(?:\s+(.+))?", text, re.I)
    if match:
        return "summarize", match[1] or ""
    match = re.fullmatch(r"(?:research|research the topic|find information about)\s+(.+)", text, re.I)
    if match:
        return "research", match[1]
    return None


class BrowserResearch:
    def __init__(self, screenshot_dir, headless=False, channel=None, engine="chromium"):
        self.screenshot_dir = Path(screenshot_dir)
        self.headless = headless
        self.channel = channel
        self.engine = engine
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="nova-browser")
        self._lock = threading.Lock()
        self._playwright = self._browser = self._page = None
        self._closed = False

    def _ensure_page(self):
        if self._page is not None and not self._page.is_closed():
            return self._page
        if self._playwright is None:
            try:
                from playwright.sync_api import sync_playwright
            except ImportError as error:
                raise RuntimeError("Install Playwright and Chromium using the README instructions.") from error
            self._playwright = sync_playwright().start()
        if self._browser is None or not self._browser.is_connected():
            browser_type = getattr(self._playwright, self.engine)
            options = {"headless": self.headless}
            if self.channel:
                options["channel"] = self.channel
            self._browser = browser_type.launch(**options)
        self._page = self._browser.new_page()
        self._page.set_default_timeout(15000)
        return self._page

    def _close_session(self):
        try:
            if self._browser is not None:
                self._browser.close()
        finally:
            self._browser = self._page = None
            if self._playwright is not None:
                self._playwright.stop()
                self._playwright = None

    def _perform(self, action, target, cancellation):
        if cancellation is not None and cancellation.is_set():
            return ""
        if action == "close":
            self._close_session()
            return "NOVA's browser is closed."
        try:
            page = self._ensure_page()
            if action == "research":
                if not target.strip() or len(target) > 500:
                    return "Please give a research topic of up to 500 characters."
                page.goto("https://www.bing.com/search?q=" + quote_plus(target), wait_until="domcontentloaded", timeout=20000)
                try:
                    page.locator("li.b_algo h2 a").first.wait_for(state="visible", timeout=15000)
                except Exception:
                    return "No search results were available. Try another topic or open the search page in your browser."
                results = page.locator("li.b_algo").evaluate_all(
                    """items => items.slice(0, 5).map(item => ({
                        title: item.querySelector('h2')?.textContent?.trim() || '',
                        url: item.querySelector('h2 a')?.href || '',
                        text: (item.querySelector('.b_caption p, .b_snippet')?.innerText
                            || item.innerText || '').slice(0, 800)
                    }))""")
                results = [r for r in results if r.get("title") and r.get("url")]
                if not results:
                    return "No search results were available. Try another topic or open the search page in your browser."
                return "Search results for " + target + ":\n" + "\n\n".join(
                    f'{r["title"]}\n{result_url(r["url"])}\n{r.get("text", "")}' for r in results)
            if target:
                page.goto(page_url(target), wait_until="domcontentloaded", timeout=20000)
            elif page.url == "about:blank":
                return "Open a website with 'browse to example.com' first."
            if cancellation is not None and cancellation.is_set():
                return ""
            if action == "open":
                return f"Opened {page.url}."
            if action == "summarize":
                title = page.title()
                content = page.locator("body").inner_text(timeout=10000)[:12000]
                return f"Page: {title}\nSource: {page.url}\n\n{content}"
            if action in {"screenshot", "full_screenshot"}:
                self.screenshot_dir.mkdir(parents=True, exist_ok=True)
                filename = datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid4().hex[:8] + ".png"
                path = self.screenshot_dir / filename
                page.screenshot(path=str(path), full_page=action == "full_screenshot", timeout=15000)
                return f"Screenshot saved to {path}."
            return "Unknown browser action."
        except ValueError as error:
            return str(error)
        except Exception as error:
            return f"Browser operation failed: {error}"

    def run(self, action, target="", cancellation=None):
        with self._lock:
            if self._closed:
                return "The browser service has stopped."
            future = self._worker.submit(self._perform, action, target, cancellation)
        while True:
            try:
                return future.result(timeout=0.2)
            except TimeoutError:
                if cancellation is not None and cancellation.is_set():
                    future.cancel()
                    return ""

    def shutdown(self):
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._worker.submit(self._close_session)
            self._worker.shutdown(wait=False)
