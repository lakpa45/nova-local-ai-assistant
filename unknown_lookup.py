"""Safe, read-only web meaning lookup for unknown NOVA phrases.

Fetches concise factual summaries from read-only HTTPS APIs (DuckDuckGo Instant
Answer, Wikipedia REST summary, and optional browser research fallback), saves
them to local SQLite knowledge, and never executes retrieved text.
"""
from __future__ import annotations

import json
import re
from urllib.error import URLError
from urllib.parse import quote, quote_plus, urlsplit
import urllib.request

from command_parser import phrase, unsafe_command
import config
import network_status
from nova_actions import CANCEL_PHRASES, CONFIRM_PHRASES

USER_AGENT = "NOVA/1.0"
MAX_RESPONSE_BYTES = 128 * 1024
MAX_QUERY_CHARS = 300
MAX_TOPIC_CHARS = 200
MAX_SUMMARY_CHARS = 2000
SAVED_NOTE = "(Saved to local knowledge so I remember it offline.)"
_LLM_FALLBACK_PREFIX = "Page excerpt (summary unavailable):"

_CONTROL_PHRASES = (
    CONFIRM_PHRASES
    | CANCEL_PHRASES
    | {"yes", "no", "yep", "nope", "sure", "ok", "okay", "abort", "never mind", "nevermind"}
)

_QUESTION_PREFIX_RE = re.compile(
    r"^(?:nova[,\s]+)?(?:please\s+)?"
    r"(?:can you tell me|could you tell me|do you know|tell me about|"
    r"what(?:'s| is| are| was| were)(?:\s+(?:a|an|the))?|"
    r"who(?:'s| is| are| was| were)|"
    r"where(?:'s| is| are)|"
    r"define|meaning of|explain(?:\s+what)?(?:\s+is)?)\s+",
    re.I,
)

_RAW_CODE_PATTERNS = (
    re.compile(r"^\s*(?:def|class|async\s+def|function|const|let|var|from\s+\w+\s+import|return|try|except|finally)\b"),
    re.compile(r"^\s*(?:SELECT|INSERT\s+INTO|UPDATE\s+\w+\s+SET|DELETE\s+FROM|DROP\s+TABLE|CREATE\s+TABLE)\b", re.I),
    re.compile(r"^\s*(?:#!/|<\?php|<script\b|</script>|import\s+\{|export\s+(?:default|const|function))", re.I),
    re.compile(r"(?:=>|===|!==|::|->|\{\s*\}|\(\s*\)\s*;|\bconsole\.log\s*\(|\bprint\s*\(|\b(?:eval|exec|compile|__import__)\s*\()", re.I),
    re.compile(r"^\s*(?:if|for|while)\s*\(.*\)\s*\{?", re.I),
    re.compile(r"^\s*[A-Za-z_]\w*\s*=\s*[^=\s].*[)\]}'\"]\s*$"),
    re.compile(r"^\s*(?:curl|wget|git|pip|npm|node|python|pytest|docker|kubectl)\s+-", re.I),
)


def _is_cancelled(cancellation) -> bool:
    return cancellation is not None and bool(cancellation.is_set())


def _valid_http_url(value: str) -> str:
    if not isinstance(value, str):
        return ""
    cleaned = value.strip()
    if not cleaned:
        return ""
    parts = urlsplit(cleaned)
    if parts.scheme not in {"http", "https"} or not parts.netloc:
        return ""
    return cleaned


def _bound_text(text: str, limit: int = MAX_SUMMARY_CHARS) -> str:
    cleaned = re.sub(r"[ \t\r\f\v]+", " ", (text or "").strip())
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    if len(cleaned) <= limit:
        return cleaned
    clipped = cleaned[: max(0, limit - 3)].rstrip()
    if " " in clipped:
        clipped = clipped.rsplit(" ", 1)[0].rstrip(" ,;:")
    return clipped + "..."


def _clean_query(message: str) -> str:
    cleaned = re.sub(r"^nova[,\s]+", "", (message or "").strip(), flags=re.I)
    cleaned = cleaned.rstrip(" ?!.").strip()
    return cleaned[:MAX_QUERY_CHARS].strip()


def _wikipedia_title(query: str) -> str:
    stripped = _QUESTION_PREFIX_RE.sub("", query).strip(" ?!.'\"")
    candidate = stripped if len(stripped) >= 2 else query.strip(" ?!.'\"")
    return candidate.replace(" ", "_")


def should_lookup(message) -> bool:
    """Return True if message is a safe, natural-language query worth looking up."""
    if not isinstance(message, str):
        return False
    text = message.strip()
    if len(text) < 3:
        return False
    if unsafe_command(text):
        return False
    normalized = phrase(text)
    if not normalized or normalized in _CONTROL_PHRASES:
        return False
    if not re.search(r"[a-zA-Z]{2,}", text):
        return False
    for pattern in _RAW_CODE_PATTERNS:
        if pattern.search(text):
            return False
    return True


def _fetch_json(url: str, timeout: float = 2.5) -> dict | None:
    if not _valid_http_url(url):
        return None
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        raw = response.read(MAX_RESPONSE_BYTES)
    if not raw:
        return None
    data = json.loads(raw.decode("utf-8", errors="replace"))
    return data if isinstance(data, dict) else None


def _extract_ddg_topic(topics) -> tuple[str, str] | None:
    if not isinstance(topics, list):
        return None
    for item in topics:
        if not isinstance(item, dict):
            continue
        text = str(item.get("Text") or "").strip()
        url = _valid_http_url(str(item.get("FirstURL") or ""))
        if text:
            return _bound_text(text), url
        nested = item.get("Topics")
        if isinstance(nested, list):
            found = _extract_ddg_topic(nested)
            if found:
                return found
    return None


def _fetch_duckduckgo(query: str, timeout: float = 2.5) -> tuple[str, str] | None:
    url = (
        "https://api.duckduckgo.com/?q="
        + quote_plus(query)
        + "&format=json&no_html=1&skip_disambig=1"
    )
    data = _fetch_json(url, timeout=timeout)
    if not data:
        return None
    abstract = str(data.get("AbstractText") or "").strip()
    if abstract:
        source_url = _valid_http_url(str(data.get("AbstractURL") or ""))
        if not source_url:
            source_url = "https://duckduckgo.com/?q=" + quote_plus(query)
        return _bound_text(abstract), source_url
    topic_hit = _extract_ddg_topic(data.get("RelatedTopics"))
    if topic_hit:
        text, source_url = topic_hit
        if not source_url:
            source_url = "https://duckduckgo.com/?q=" + quote_plus(query)
        return text, source_url
    return None


def _fetch_wikipedia(query: str, timeout: float = 2.5) -> tuple[str, str] | None:
    title = _wikipedia_title(query)
    if not title:
        return None
    url = "https://en.wikipedia.org/api/rest_v1/page/summary/" + quote(title, safe="")
    data = _fetch_json(url, timeout=timeout)
    if not data:
        return None
    extract = str(data.get("extract") or "").strip()
    if not extract:
        return None
    content_urls = data.get("content_urls")
    desktop = content_urls.get("desktop") if isinstance(content_urls, dict) else None
    page_url = _valid_http_url(str(desktop.get("page") or "")) if isinstance(desktop, dict) else ""
    if not page_url:
        page_url = "https://en.wikipedia.org/wiki/" + quote(title, safe="")
    return _bound_text(extract), page_url


def _parse_browser_results(raw: str) -> tuple[str, str] | None:
    if not isinstance(raw, str) or not raw.startswith("Search results for "):
        return None
    lines = raw.splitlines()
    if len(lines) < 3:
        return None
    body = "\n".join(lines[1:]).strip()
    if not body:
        return None
    first_block = [line.strip() for line in body.split("\n\n")[0].splitlines() if line.strip()]
    if len(first_block) >= 2:
        title = first_block[0]
        candidate_url = _valid_http_url(first_block[1])
        snippet = " ".join(first_block[2:]).strip() if len(first_block) > 2 else ""
        if candidate_url:
            summary = f"{title}: {snippet}" if snippet else title
            return _bound_text(summary), candidate_url
    return _bound_text(body), ""


def fetch_web_meaning(query, browser=None, cancellation=None, timeout=2.5) -> tuple[str, str] | None:
    """Look up a concise meaning/summary for query from read-only web sources."""
    if _is_cancelled(cancellation):
        return None
    clean_query = _clean_query(query)
    if not clean_query or not should_lookup(clean_query):
        return None
    try:
        if network_status.is_offline():
            return None
    except (OSError, ValueError, TimeoutError):
        pass

    for fetcher in (_fetch_duckduckgo, _fetch_wikipedia):
        if _is_cancelled(cancellation):
            return None
        try:
            hit = fetcher(clean_query, timeout=timeout)
            if hit:
                return hit
        except (OSError, URLError, ValueError, TimeoutError, KeyError, TypeError):
            continue

    if browser is not None and not _is_cancelled(cancellation):
        try:
            raw = browser.run("research", clean_query, cancellation)
            hit = _parse_browser_results(raw)
            if hit:
                return hit
        except (OSError, URLError, ValueError, TimeoutError, AttributeError, RuntimeError):
            return None

    return None


def _maybe_summarize_with_llm(topic: str, summary: str, url: str, cancellation=None) -> str | None:
    if not getattr(config, "ENABLE_LOCAL_LLM", False):
        return summary
    try:
        import optional_llm

        summarize = getattr(optional_llm, "summarize_web", None)
        if not callable(summarize):
            return summary
        page_text = f"{topic}\n{url}\n\n{summary}"
        result = summarize(page_text, cancellation=cancellation)
        if _is_cancelled(cancellation):
            return None
        if not isinstance(result, str):
            return summary
        cleaned = result.strip()
        if not cleaned or cleaned.startswith(_LLM_FALLBACK_PREFIX):
            return summary
        lines = cleaned.splitlines()
        if url and len(lines) > 1 and lines[-1].strip() == url.strip():
            cleaned = "\n".join(lines[:-1]).strip()
        return _bound_text(cleaned) if cleaned else summary
    except Exception:
        return summary


def lookup_and_learn(message, knowledge=None, browser=None, cancellation=None, fetcher=None) -> str | None:
    """Look up an unknown phrase, persist the learned summary, and format a reply."""
    if _is_cancelled(cancellation) or not should_lookup(message):
        return None
    query = _clean_query(message)
    if not query:
        return None
    try:
        result = (
            fetcher(query)
            if fetcher is not None
            else fetch_web_meaning(query, browser=browser, cancellation=cancellation)
        )
    except (OSError, URLError, ValueError, TimeoutError):
        return None
    if _is_cancelled(cancellation) or not result:
        return None
    if not isinstance(result, (tuple, list)) or len(result) != 2:
        return None
    raw_summary, raw_url = result
    summary = _bound_text(str(raw_summary or ""), MAX_SUMMARY_CHARS)
    url = _valid_http_url(str(raw_url or "")) or str(raw_url or "").strip()
    if not summary:
        return None

    topic = query[:MAX_TOPIC_CHARS].strip()
    if knowledge is not None and topic:
        try:
            knowledge.save(topic, summary, source=url or "web")
        except Exception:
            pass

    final_summary = _maybe_summarize_with_llm(topic, summary, url, cancellation=cancellation)
    if final_summary is None:
        return None
    return f"{final_summary}\nSource: {url}\n{SAVED_NOTE}"
