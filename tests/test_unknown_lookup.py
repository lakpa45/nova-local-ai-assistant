import ast
import io
import json
from pathlib import Path
import sqlite3
import threading
import unittest
from unittest.mock import Mock, patch
from urllib.error import URLError

import config
from knowledge_manager import KnowledgeManager
import unknown_lookup


class _FakeResponse:
    def __init__(self, payload: bytes):
        self._stream = io.BytesIO(payload)

    def read(self, size: int = -1) -> bytes:
        return self._stream.read(size)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


class ShouldLookupTests(unittest.TestCase):
    def test_accepts_natural_unknown_phrases(self):
        for text in [
            "what is photosynthesis",
            "quantum entanglement",
            "who is Ada Lovelace?",
            "define serendipity",
            "Python asyncio tutorial",
        ]:
            with self.subTest(text=text):
                self.assertTrue(unknown_lookup.should_lookup(text))

    def test_rejects_empty_short_and_non_text(self):
        for text in ["", " ", "hi", "a", "???", "12345", None]:
            with self.subTest(text=text):
                self.assertFalse(unknown_lookup.should_lookup(text))

    def test_rejects_unsafe_commands(self):
        for text in [
            "powershell Remove-Item foo",
            "cmd.exe /c dir",
            "rm -rf; ls",
            "eval('1+1')",
            "exec('1+1')",
            "exec('import os')",
            "os.system('calc')",
            "import subprocess",
            "python -c print(1)",
            "foo && bar",
            "$(whoami)",
        ]:
            with self.subTest(text=text):
                self.assertFalse(unknown_lookup.should_lookup(text))

    def test_rejects_confirmation_and_cancellation_phrases(self):
        for text in ["yes", "yes confirm", "confirm", "no", "no cancel", "cancel", "stop", "ok", "continue"]:
            with self.subTest(text=text):
                self.assertFalse(unknown_lookup.should_lookup(text))

    def test_rejects_obvious_raw_code(self):
        for text in [
            "def foo(x): return x + 1",
            "class MyService:",
            "const x = () => {}",
            "SELECT * FROM users",
            "DROP TABLE knowledge",
            "console.log('hi')",
            "print('hello')",
            "<script>alert(1)</script>",
            "#!/usr/bin/env python",
        ]:
            with self.subTest(text=text):
                self.assertFalse(unknown_lookup.should_lookup(text))


class FetchWebMeaningTests(unittest.TestCase):
    def test_offline_returns_none_immediately(self):
        with patch("network_status.is_offline", return_value=True) as offline, patch(
            "urllib.request.urlopen"
        ) as urlopen:
            result = unknown_lookup.fetch_web_meaning("photosynthesis")
        self.assertIsNone(result)
        offline.assert_called_once()
        urlopen.assert_not_called()

    def test_duckduckgo_abstract_hit(self):
        payload = json.dumps({
            "AbstractText": "Photosynthesis converts light energy into chemical energy.",
            "AbstractURL": "https://en.wikipedia.org/wiki/Photosynthesis",
            "RelatedTopics": [],
        }).encode("utf-8")
        with patch("network_status.is_offline", return_value=False), patch(
            "urllib.request.urlopen", return_value=_FakeResponse(payload)
        ) as urlopen:
            result = unknown_lookup.fetch_web_meaning("photosynthesis")
        self.assertEqual(
            result,
            (
                "Photosynthesis converts light energy into chemical energy.",
                "https://en.wikipedia.org/wiki/Photosynthesis",
            ),
        )
        req = urlopen.call_args.args[0]
        self.assertEqual(req.get_header("User-agent"), "NOVA/1.0")
        self.assertIn("api.duckduckgo.com", req.full_url)
        self.assertEqual(urlopen.call_args.kwargs.get("timeout"), 2.5)

    def test_duckduckgo_related_topics_hit(self):
        payload = json.dumps({
            "AbstractText": "",
            "RelatedTopics": [
                {
                    "Name": "Group",
                    "Topics": [
                        {
                            "Text": "Python - A high-level programming language.",
                            "FirstURL": "https://duckduckgo.com/Python",
                        }
                    ],
                }
            ],
        }).encode("utf-8")
        with patch("network_status.is_offline", return_value=False), patch(
            "urllib.request.urlopen", return_value=_FakeResponse(payload)
        ):
            result = unknown_lookup.fetch_web_meaning("python language")
        self.assertEqual(
            result,
            ("Python - A high-level programming language.", "https://duckduckgo.com/Python"),
        )

    def test_falls_back_to_wikipedia_when_ddg_empty(self):
        ddg_empty = json.dumps({"AbstractText": "", "RelatedTopics": []}).encode("utf-8")
        wiki_hit = json.dumps({
            "extract": "Ada Lovelace was an English mathematician and writer.",
            "content_urls": {
                "desktop": {"page": "https://en.wikipedia.org/wiki/Ada_Lovelace"}
            },
        }).encode("utf-8")
        with patch("network_status.is_offline", return_value=False), patch(
            "urllib.request.urlopen",
            side_effect=[_FakeResponse(ddg_empty), _FakeResponse(wiki_hit)],
        ) as urlopen:
            result = unknown_lookup.fetch_web_meaning("who is Ada Lovelace?")
        self.assertEqual(
            result,
            (
                "Ada Lovelace was an English mathematician and writer.",
                "https://en.wikipedia.org/wiki/Ada_Lovelace",
            ),
        )
        wiki_req = urlopen.call_args_list[1].args[0]
        self.assertIn("en.wikipedia.org/api/rest_v1/page/summary/Ada_Lovelace", wiki_req.full_url)

    def test_falls_back_to_browser_when_apis_miss(self):
        browser = Mock()
        browser.run.return_value = (
            "Search results for obscure topic:\n"
            "Obscure Topic Guide\n"
            "https://example.org/obscure\n"
            "A clear explanation of the obscure topic.\n\n"
            "Second Result\n"
            "https://example.org/second\n"
            "More details."
        )
        with patch("network_status.is_offline", return_value=False), patch(
            "urllib.request.urlopen", side_effect=URLError("blocked")
        ):
            result = unknown_lookup.fetch_web_meaning("obscure topic", browser=browser)
        self.assertEqual(
            result,
            (
                "Obscure Topic Guide: A clear explanation of the obscure topic.",
                "https://example.org/obscure",
            ),
        )
        browser.run.assert_called_once_with("research", "obscure topic", None)

    def test_ignores_browser_non_search_results_output(self):
        browser = Mock()
        browser.run.return_value = "No search results were available."
        with patch("network_status.is_offline", return_value=False), patch(
            "urllib.request.urlopen", side_effect=URLError("offline")
        ):
            result = unknown_lookup.fetch_web_meaning("obscure topic", browser=browser)
        self.assertIsNone(result)

    def test_network_error_returns_none(self):
        with patch("network_status.is_offline", return_value=False), patch(
            "urllib.request.urlopen", side_effect=TimeoutError("timed out")
        ):
            self.assertIsNone(unknown_lookup.fetch_web_meaning("quantum gravity"))

    def test_response_read_is_bounded_to_128kb(self):
        big_payload = b'{"AbstractText":"' + (b"a" * (200 * 1024)) + b'"}'
        response = _FakeResponse(big_payload)
        captured_sizes = []
        orig_read = response.read

        def spying_read(size=-1):
            captured_sizes.append(size)
            return orig_read(size)

        response.read = spying_read
        with patch("network_status.is_offline", return_value=False), patch(
            "urllib.request.urlopen", return_value=response
        ):
            result = unknown_lookup.fetch_web_meaning("huge page")
        self.assertIsNone(result)
        self.assertTrue(captured_sizes)
        self.assertTrue(all(0 < s <= 128 * 1024 for s in captured_sizes))

    def test_cancellation_returns_none_before_fetching(self):
        cancel = threading.Event()
        cancel.set()
        with patch("network_status.is_offline", return_value=False), patch(
            "urllib.request.urlopen"
        ) as urlopen:
            self.assertIsNone(unknown_lookup.fetch_web_meaning("photosynthesis", cancellation=cancel))
        urlopen.assert_not_called()


class LookupAndLearnTests(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.knowledge = KnowledgeManager(self.db)

    def test_saves_bounded_summary_to_knowledge_and_formats_reply(self):
        long_text = "Entropy measures disorder. " * 150
        url = "https://en.wikipedia.org/wiki/Entropy"
        with patch.object(config, "ENABLE_LOCAL_LLM", False):
            reply = unknown_lookup.lookup_and_learn(
                "what is entropy?",
                knowledge=self.knowledge,
                fetcher=lambda q: (long_text, url),
            )
        self.assertIsNotNone(reply)
        self.assertIn(f"Source: {url}", reply)
        self.assertIn("(Saved to local knowledge so I remember it offline.)", reply)
        rows = self.knowledge.exact_topic("what is entropy")
        self.assertEqual(len(rows), 1)
        self.assertLessEqual(len(rows[0][2]), 2000)
        self.assertEqual(rows[0][3], url)

    def test_storage_error_does_not_suppress_answer(self):
        broken_knowledge = Mock()
        broken_knowledge.save.side_effect = sqlite3.OperationalError("locked")
        with patch.object(config, "ENABLE_LOCAL_LLM", False):
            reply = unknown_lookup.lookup_and_learn(
                "serendipity",
                knowledge=broken_knowledge,
                fetcher=lambda q: ("Finding valuable things unexpectedly.", "https://example.com/s"),
            )
        self.assertEqual(
            reply,
            "Finding valuable things unexpectedly.\n"
            "Source: https://example.com/s\n"
            "(Saved to local knowledge so I remember it offline.)",
        )

    def test_uses_optional_llm_summarize_web_when_enabled(self):
        url = "https://example.com/nebula"
        with patch.object(config, "ENABLE_LOCAL_LLM", True), patch(
            "optional_llm.summarize_web",
            return_value=f"A nebula is a giant cloud of dust and gas.\n{url}",
        ) as summarize:
            reply = unknown_lookup.lookup_and_learn(
                "nebula",
                knowledge=self.knowledge,
                fetcher=lambda q: ("Long detailed nebula definition.", url),
            )
        summarize.assert_called_once()
        self.assertEqual(
            reply,
            "A nebula is a giant cloud of dust and gas.\n"
            f"Source: {url}\n"
            "(Saved to local knowledge so I remember it offline.)",
        )

    def test_llm_error_and_fallback_prefix_use_plain_summary(self):
        url = "https://example.com/quark"
        plain = "A quark is an elementary particle."
        with patch.object(config, "ENABLE_LOCAL_LLM", True), patch(
            "optional_llm.summarize_web", side_effect=RuntimeError("ollama offline")
        ):
            reply = unknown_lookup.lookup_and_learn(
                "quark",
                knowledge=self.knowledge,
                fetcher=lambda q: (plain, url),
            )
        self.assertTrue(reply.startswith(plain + "\n"))

        with patch.object(config, "ENABLE_LOCAL_LLM", True), patch(
            "optional_llm.summarize_web",
            return_value="Page excerpt (summary unavailable):\n" + plain,
        ):
            reply2 = unknown_lookup.lookup_and_learn(
                "quark",
                knowledge=self.knowledge,
                fetcher=lambda q: (plain, url),
            )
        self.assertTrue(reply2.startswith(plain + "\n"))

    def test_unsafe_or_empty_returns_none_without_calling_fetcher(self):
        fetcher = Mock()
        self.assertIsNone(unknown_lookup.lookup_and_learn("powershell Remove-Item x", fetcher=fetcher))
        self.assertIsNone(unknown_lookup.lookup_and_learn("no", fetcher=fetcher))
        fetcher.assert_not_called()

    def test_returns_none_when_fetcher_returns_none(self):
        self.assertIsNone(
            unknown_lookup.lookup_and_learn("A completely unknown sentence", knowledge=self.knowledge, fetcher=lambda q: None)
        )
        self.assertEqual(self.knowledge.topics(), [])


class AstSafetyTests(unittest.TestCase):
    def test_no_shell_or_dynamic_execution(self):
        source = Path(unknown_lookup.__file__).read_text(encoding="utf-8")
        tree = ast.parse(source)
        forbidden_names = {"eval", "exec", "compile", "__import__"}
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name) and node.func.id in forbidden_names:
                    self.fail(f"Forbidden call: {node.func.id}")
                if isinstance(node.func, ast.Attribute):
                    if node.func.attr in {"system", "popen"} and isinstance(node.func.value, ast.Name) and node.func.value.id == "os":
                        self.fail(f"Forbidden os call: os.{node.func.attr}")
                    if node.func.attr in {"Popen", "run", "call", "check_output"} and isinstance(node.func.value, ast.Name) and node.func.value.id == "subprocess":
                        self.fail(f"Forbidden subprocess call: subprocess.{node.func.attr}")
                for kw in node.keywords:
                    if kw.arg == "shell" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                        self.fail("shell=True is forbidden")


if __name__ == "__main__":
    unittest.main()
