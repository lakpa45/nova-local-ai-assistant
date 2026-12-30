"""Neural-inspired, deterministic semantic fuzzy matcher for NOVA commands.

Combines word tokens, character 3/4-gram cosine similarity, phonetic skeletons,
and SequenceMatcher similarity to resolve misspelled, phonetic, and noisy voice
or typed commands safely without executing arbitrary code or triggering sensitive
or destructive intents.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from difflib import SequenceMatcher
from functools import lru_cache
import math
import re
from typing import Any, Mapping

import basic_commands
from command_parser import clean, unsafe_command
import open_resolver

# Intents that must NEVER be auto-triggered by fuzzy semantic matching.
SENSITIVE_INTENTS: frozenset[str] = frozenset({
    'close_app',
    'lock_screen',
    'forget_topic',
    'forget_memory',
    'retrain_model',
})

# Leading verbs that imply destructive/sensitive actions — reject immediately.
_BLOCKED_LEADING_VERBS: frozenset[str] = frozenset({
    'close', 'quit', 'exit', 'kill', 'terminate', 'stop', 'shut', 'shutdown',
    'lock', 'forget', 'delete', 'remove', 'erase', 'wipe', 'uninstall',
    'retrain', 'restart', 'reboot', 'sleep', 'logoff', 'signout', 'format',
})

_OPEN_VERBS: tuple[str, ...] = ('open', 'launch', 'start')
_OPEN_VERB_THRESHOLD = 0.72
_OPEN_TARGET_THRESHOLD = 0.68
_OPEN_SHORT_TARGET_MIN_LEN = 3

_PHRASE_THRESHOLD = 0.72
_SINGLE_WORD_THRESHOLD = 0.80
_DEFAULT_VOLUME_STEP = 10

_FILLER_TOKENS: frozenset[str] = frozenset({'the', 'my', 'a', 'an', 'please'})
_OPEN_LEADING_FILLER: frozenset[str] = frozenset({'the', 'my', 'app', 'a', 'an'})
_OPEN_TRAILING_FILLER: frozenset[str] = frozenset({'app', 'application', 'website', 'page'})

# Canonical aliases so variants like "vs code" / "calcu" resolve cleanly.
_CANONICAL_OPEN_TARGETS: dict[str, str] = {
    'vs code': 'vscode',
    'visual studio code': 'vscode',
    'calc': 'calculator',
    'windows settings': 'settings',
    'wi fi': 'wifi',
    'wi-fi': 'wifi',
    'mspaint': 'paint',
    'file explorer': 'explorer',
    'files': 'explorer',
    'on screen keyboard': 'on-screen keyboard',
}

_VOLUME_TOKEN_GROUPS: dict[str, str] = {
    'up': 'up',
    'increase': 'up',
    'raise': 'up',
    'boost': 'up',
    'higher': 'up',
    'louder': 'up',
    'down': 'down',
    'decrease': 'down',
    'lower': 'down',
    'reduce': 'down',
    'quieter': 'down',
    'softer': 'down',
}

_TOKEN_RE = re.compile(r'[a-z0-9]+')
_NON_ALNUM_RE = re.compile(r'[^a-z0-9]')
_VOWELS_RE = re.compile(r'[aeiou]')
_PHONETIC_REPLACEMENTS: tuple[tuple[str, str], ...] = (
    ('ph', 'f'),
    ('ck', 'k'),
    ('qu', 'kw'),
    ('kn', 'n'),
    ('wr', 'r'),
    ('dg', 'j'),
    ('gh', ''),
    ('ou', 'u'),
    ('oo', 'u'),
    ('ee', 'i'),
    ('ea', 'i'),
    ('ie', 'i'),
    ('ei', 'i'),
    ('ey', 'i'),
    ('ch', 'x'),
    ('sh', 'x'),
    ('th', 't'),
    ('z', 's'),
    ('c', 'k'),
    ('y', 'i'),
    ('v', 'f'),
    ('w', 'u'),
)


def tokenize(text: str) -> list[str]:
    """Extract lowercase alphanumeric tokens."""
    if not isinstance(text, str):
        return []
    return _TOKEN_RE.findall(text.lower())


def phonetic_key(text: str) -> str:
    """Compute a lightweight phonetic skeleton for English/voice typos."""
    value = _NON_ALNUM_RE.sub('', text.lower())
    if not value:
        return ''
    for src, dst in _PHONETIC_REPLACEMENTS:
        value = value.replace(src, dst)
    deduped = [value[0]]
    prev = value[0]
    for ch in value[1:]:
        if ch != prev:
            deduped.append(ch)
            prev = ch
    collapsed = ''.join(deduped)
    head = collapsed[0]
    tail = _VOWELS_RE.sub('', collapsed[1:])
    return head + tail


def _ngram_counts_from_tokens(tokens: tuple[str, ...] | list[str],
                              ns: tuple[int, ...] = (3, 4)) -> dict[str, int]:
    """Fast plain-dict character n-gram vectorizer for precomputed tokens."""
    vector: dict[str, int] = {}
    for token in tokens:
        padded = f'<{token}>'
        plen = len(padded)
        for n in ns:
            if plen >= n:
                prefix = 'c3:' if n == 3 else ('c4:' if n == 4 else f'c{n}:')
                for i in range(plen - n + 1):
                    key = prefix + padded[i:i + n]
                    vector[key] = vector.get(key, 0) + 1
    return vector


def char_ngram_vector(text: str, ns: tuple[int, ...] = (3, 4)) -> Counter[str]:
    """Build a character n-gram count vector with word boundary markers."""
    tokens = tokenize(text)
    if not tokens:
        return Counter()
    return Counter(_ngram_counts_from_tokens(tokens, ns))


def _vector_norm(vec: Mapping[str, int]) -> float:
    return math.sqrt(sum(v * v for v in vec.values()))


def _cosine_fast(vec_a: Mapping[str, int], norm_a: float,
                 vec_b: Mapping[str, int], norm_b: float) -> float:
    if not vec_a or not vec_b or norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    if len(vec_a) > len(vec_b):
        vec_a, vec_b = vec_b, vec_a
    dot = 0
    get_b = vec_b.get
    for key, val in vec_a.items():
        other = get_b(key)
        if other is not None:
            dot += val * other
    if dot == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def cosine_similarity(
    vec_a: Counter[str],
    vec_b: Counter[str],
    norm_a: float | None = None,
    norm_b: float | None = None,
) -> float:
    """Compute cosine similarity between two sparse count vectors."""
    if not vec_a or not vec_b:
        return 0.0
    na = _vector_norm(vec_a) if norm_a is None else norm_a
    nb = _vector_norm(vec_b) if norm_b is None else norm_b
    return _cosine_fast(vec_a, na, vec_b, nb)


@dataclass(frozen=True, slots=True)
class _TextFeatures:
    text: str
    vec: dict[str, int]
    norm: float
    phon: str
    length: int
    phon_length: int


def _make_text_features(text: str, tokens: tuple[str, ...] | list[str]) -> _TextFeatures:
    vec = _ngram_counts_from_tokens(tokens)
    phon = phonetic_key(text)
    return _TextFeatures(
        text=text,
        vec=vec,
        norm=_vector_norm(vec),
        phon=phon,
        length=len(text),
        phon_length=len(phon),
    )


@lru_cache(maxsize=512)
def _featurize_token(token: str) -> _TextFeatures:
    return _make_text_features(token, (token,))


def _is_adjacent_transposition(a: str, b: str, la: int, lb: int) -> bool:
    if la != lb or la < 3:
        return False
    first = -1
    for i in range(la):
        if a[i] != b[i]:
            if first == -1:
                first = i
            elif i == first + 1 and a[first] == b[i] and a[i] == b[first]:
                # Ensure no further differences exist.
                return a[i + 1:] == b[i + 1:]
            else:
                return False
    return False


def _features_similarity(qf: _TextFeatures, cf: _TextFeatures, min_score: float = 0.0) -> float:
    """Blend char n-gram cosine, SequenceMatcher, phonetic skeleton, and prefix cues."""
    q_text = qf.text
    c_text = cf.text
    if not q_text or not c_text:
        return 0.0
    if q_text == c_text:
        return 1.0

    lq = qf.length
    lc = cf.length
    q_phon = qf.phon
    c_phon = cf.phon
    phon_exact = bool(q_phon and c_phon and q_phon == c_phon)
    is_prefix = lq >= 4 and c_text.startswith(q_text) and (lq / lc) >= 0.45
    is_transp = _is_adjacent_transposition(q_text, c_text, lq, lc)

    ngram_sim = _cosine_fast(qf.vec, qf.norm, cf.vec, cf.norm)

    # Mathematically lossless prune: without shared n-grams, exact phonetics,
    # prefix, or adjacent transposition, blended score is strictly <= 0.55.
    if min_score > 0.55 and ngram_sim == 0.0 and not phon_exact and not is_prefix and not is_transp:
        return 0.0

    seq_upper = (2.0 * (lq if lq < lc else lc)) / (lq + lc)
    if min_score > 0.0 and not phon_exact and not is_prefix and not is_transp:
        if 0.45 * ngram_sim + 0.35 * seq_upper + 0.20 < min_score:
            return 0.0

    if phon_exact:
        phon_sim = 1.0
    elif q_phon and c_phon:
        plq = qf.phon_length
        plc = cf.phon_length
        phon_upper = (2.0 * (plq if plq < plc else plc)) / (plq + plc)
        if min_score > 0.0 and not is_prefix and not is_transp:
            if 0.45 * ngram_sim + 0.35 * seq_upper + 0.20 * phon_upper < min_score:
                return 0.0
        phon_sim = SequenceMatcher(None, q_phon, c_phon).ratio()
    else:
        phon_sim = 0.0

    if min_score > 0.0 and not phon_exact and not is_prefix and not is_transp:
        if 0.45 * ngram_sim + 0.35 * seq_upper + 0.20 * phon_sim < min_score:
            return 0.0

    seq_sim = SequenceMatcher(None, q_text, c_text).ratio()

    score = 0.45 * ngram_sim + 0.35 * seq_sim + 0.20 * phon_sim

    # Exact phonetic skeleton + strong edit similarity (e.g. "opn"->"open", "brozer"->"browser").
    if lq >= 3 and lc >= 3 and phon_exact and seq_sim >= 0.72:
        alt = 0.55 * seq_sim + 0.45 * phon_sim
        if alt > score:
            score = alt

    # Bonus for single adjacent transposition (e.g. "taks" -> "task").
    if is_transp and score < 0.86:
        score = 0.86

    # Modest bonus for clear prefixes of longer commands/targets (e.g. "calcu" -> "calculator").
    if is_prefix:
        prefix_score = 0.72 + 0.25 * (lq / lc)
        if prefix_score > score:
            score = prefix_score

    return 1.0 if score > 1.0 else score


def _string_similarity(
    query: str,
    candidate: str,
    q_vec: Mapping[str, int] | None = None,
    q_norm: float | None = None,
    q_phon: str | None = None,
    c_vec: Mapping[str, int] | None = None,
    c_norm: float | None = None,
    c_phon: str | None = None,
) -> float:
    """Compatibility helper wrapping _features_similarity()."""
    if not query or not candidate:
        return 0.0
    if query == candidate:
        return 1.0
    qf = (
        _make_text_features(query, tokenize(query))
        if q_vec is None and q_phon is None
        else _TextFeatures(
            text=query,
            vec=dict(q_vec) if q_vec is not None else _ngram_counts_from_tokens(tokenize(query)),
            norm=q_norm if q_norm is not None else _vector_norm(q_vec or {}),
            phon=q_phon if q_phon is not None else phonetic_key(query),
            length=len(query),
            phon_length=len(q_phon if q_phon is not None else phonetic_key(query)),
        )
    )
    cf = (
        _make_text_features(candidate, tokenize(candidate))
        if c_vec is None and c_phon is None
        else _TextFeatures(
            text=candidate,
            vec=dict(c_vec) if c_vec is not None else _ngram_counts_from_tokens(tokenize(candidate)),
            norm=c_norm if c_norm is not None else _vector_norm(c_vec or {}),
            phon=c_phon if c_phon is not None else phonetic_key(candidate),
            length=len(candidate),
            phon_length=len(c_phon if c_phon is not None else phonetic_key(candidate)),
        )
    )
    return _features_similarity(qf, cf)


@dataclass(frozen=True, slots=True)
class _OpenCandidate:
    alias: str
    canonical: str
    tokens: tuple[str, ...]
    token_count: int
    squashed: str
    phrase_feat: _TextFeatures
    squashed_feat: _TextFeatures
    token_feats: tuple[_TextFeatures, ...]


@dataclass(frozen=True, slots=True)
class _PhraseCandidate:
    intent: str
    payload: Any
    phrase: str
    tokens: tuple[str, ...]
    token_count: int
    squashed: str
    phrase_feat: _TextFeatures
    squashed_feat: _TextFeatures
    token_feats: tuple[_TextFeatures, ...]
    verb: str | None
    direction: str | None = None


def _build_open_candidates() -> tuple[
    tuple[_OpenCandidate, ...],
    dict[str, _OpenCandidate],
    dict[str, _OpenCandidate],
]:
    raw_keys: set[str] = set()
    for mapping in (
        open_resolver.APP_ALIASES,
        open_resolver.WEBSITE_ALIASES,
        open_resolver.WINDOWS_SETTINGS,
        open_resolver.BUILTIN_TOOLS,
        open_resolver.USER_FOLDERS,
    ):
        for key in mapping.keys():
            if isinstance(key, str) and key.strip():
                raw_keys.add(key.strip().lower())

    candidates: list[_OpenCandidate] = []
    by_alias: dict[str, _OpenCandidate] = {}
    by_squashed: dict[str, _OpenCandidate] = {}
    seen_alias: set[str] = set()
    for alias in sorted(raw_keys):
        tokens = tuple(tokenize(alias))
        if not tokens:
            continue
        alias_norm = ' '.join(tokens)
        if alias_norm in seen_alias:
            continue
        seen_alias.add(alias_norm)
        canonical = _CANONICAL_OPEN_TARGETS.get(alias_norm, alias_norm)
        squashed = ''.join(tokens)
        cand = _OpenCandidate(
            alias=alias_norm,
            canonical=canonical,
            tokens=tokens,
            token_count=len(tokens),
            squashed=squashed,
            phrase_feat=_make_text_features(alias_norm, tokens),
            squashed_feat=_featurize_token(squashed),
            token_feats=tuple(_featurize_token(t) for t in tokens),
        )
        candidates.append(cand)
        by_alias[alias_norm] = cand
        if squashed not in by_squashed or alias_norm == squashed:
            by_squashed[squashed] = cand
    return tuple(candidates), by_alias, by_squashed


def _make_phrase_candidate(
    intent: str,
    payload: Any,
    phrase_text: str,
    verb: str | None = None,
    direction: str | None = None,
) -> _PhraseCandidate:
    tokens = tuple(tokenize(phrase_text))
    norm_text = ' '.join(tokens)
    squashed = ''.join(tokens)
    return _PhraseCandidate(
        intent=intent,
        payload=payload,
        phrase=norm_text,
        tokens=tokens,
        token_count=len(tokens),
        squashed=squashed,
        phrase_feat=_make_text_features(norm_text, tokens),
        squashed_feat=_featurize_token(squashed),
        token_feats=tuple(_featurize_token(t) for t in tokens),
        verb=verb,
        direction=direction,
    )


def _build_phrase_candidates() -> tuple[tuple[_PhraseCandidate, ...], dict[str, _PhraseCandidate]]:
    entries: list[_PhraseCandidate] = []
    by_phrase: dict[str, _PhraseCandidate] = {}

    def add(intent: str, payload: Any, phrases: tuple[str, ...], verb: str | None = None,
            direction: str | None = None) -> None:
        if intent in SENSITIVE_INTENTS:
            return
        for text in phrases:
            cand = _make_phrase_candidate(intent, payload, text, verb=verb, direction=direction)
            entries.append(cand)
            by_phrase.setdefault(cand.phrase, cand)

    add('battery_status', '', (
        'battery status', 'battery level', 'battery percentage',
        'check battery', 'show battery', 'check battery status',
        'check battery level', 'battery info', 'power status',
    ))
    add('memory_report', '', (
        'check memory', 'memory usage', 'check memory usage',
        'show memory', 'show memory usage', 'memory report',
        'memory status', 'ram usage', 'check ram', 'check ram usage',
    ))
    add('adjust_volume', {'direction': 'up', 'amount': _DEFAULT_VOLUME_STEP}, (
        'volume up', 'increase volume', 'raise volume', 'boost volume',
        'turn up volume', 'turn volume up', 'louder',
    ), direction='up')
    add('adjust_volume', {'direction': 'down', 'amount': _DEFAULT_VOLUME_STEP}, (
        'volume down', 'decrease volume', 'lower volume', 'reduce volume',
        'turn down volume', 'turn volume down', 'quieter', 'softer',
    ), direction='down')
    add('system_status', '', (
        'system status', 'check system status', 'show system status',
        'pc status', 'computer status', 'system info', 'system health',
        'cpu usage', 'check cpu usage', 'hardware status',
    ))
    add('disk_usage', '', (
        'disk space', 'disk usage', 'check disk space', 'check disk usage',
        'show disk space', 'show disk usage', 'storage status',
        'free disk space', 'check storage', 'drive space',
    ))
    add('internet_status', '', (
        'internet status', 'check internet', 'check internet status',
        'check internet connection', 'network status', 'connection status',
        'wifi status', 'am i online',
    ))
    add('take_screenshot', '', (
        'take screenshot', 'screenshot', 'capture screen',
        'screen capture', 'grab screenshot', 'snip screen',
    ), verb='take')
    add('get_date', '', (
        'what is the date', 'whats the date', 'todays date',
        'current date', 'show date', 'get date', 'what day is it',
    ))
    add('show_help', '', (
        'show help', 'help menu', 'list commands',
        'show commands', 'available commands', 'what can you do',
    ))

    # Reuse basic_commands.WINDOW_SHORTCUTS directly (excluding close_tab fuzzy match
    # so "close <anything>" never risks matching a window shortcut via typo).
    for action_key in basic_commands.WINDOW_SHORTCUTS:
        if action_key == 'close_tab':
            continue
        phrase_text = action_key.replace('_', ' ')
        lead = phrase_text.split()[0] if phrase_text else None
        verb = lead if lead in {'show', 'minimize', 'maximize', 'switch', 'scroll', 'refresh'} else None
        add('window_control', action_key, (phrase_text,), verb=verb)

    # Extra natural phrasing for common window shortcuts.
    add('window_control', 'new_tab', ('open new tab', 'create new tab'), verb='open')
    add('window_control', 'refresh_page', ('reload page',), verb='reload')
    add('window_control', 'show_desktop', ('go to desktop',), verb='go')

    return tuple(entries), by_phrase


_OPEN_VERB_FEATURES: tuple[tuple[str, _TextFeatures], ...] = tuple(
    (verb, _featurize_token(verb)) for verb in _OPEN_VERBS
)
_VOLUME_REF_FEATURES: tuple[tuple[str, str, _TextFeatures], ...] = tuple(
    (ref_tok, ref_dir, _featurize_token(ref_tok))
    for ref_tok, ref_dir in _VOLUME_TOKEN_GROUPS.items()
)
_OPEN_CANDIDATES, _OPEN_BY_ALIAS, _OPEN_BY_SQUASHED = _build_open_candidates()
_PHRASE_CANDIDATES, _PHRASE_BY_TEXT = _build_phrase_candidates()


def _match_open_verb(token: str) -> tuple[str, float] | None:
    if not token:
        return None
    if token in _OPEN_VERBS:
        return (token, 1.0)
    if len(token) < 3:
        return None
    q_feat = _featurize_token(token)
    best_verb = None
    best_score = 0.0
    for verb, v_feat in _OPEN_VERB_FEATURES:
        score = _features_similarity(q_feat, v_feat)
        if score > best_score:
            best_score = score
            best_verb = verb
    if best_verb is not None and best_score >= _OPEN_VERB_THRESHOLD:
        return (best_verb, best_score)
    return None


def _strip_open_target_fillers(tokens: list[str]) -> list[str]:
    start = 0
    end = len(tokens)
    while start < end and tokens[start] in _OPEN_LEADING_FILLER:
        start += 1
    while end > start and tokens[end - 1] in _OPEN_TRAILING_FILLER:
        end -= 1
    return tokens[start:end]


def _match_open_command(tokens: list[str]) -> dict[str, Any] | None:
    if len(tokens) < 2:
        return None
    verb_match = _match_open_verb(tokens[0])
    if verb_match is None:
        return None
    verb, verb_score = verb_match

    target_tokens = _strip_open_target_fillers(tokens[1:])
    if not target_tokens:
        return None

    target_count = len(target_tokens)
    query = ' '.join(target_tokens)
    squashed_query = ''.join(target_tokens)

    # Instant O(1) exact match on alias or squashed form (e.g. "you tube" -> "youtube", "git hub" -> "github").
    exact_cand = _OPEN_BY_ALIAS.get(query) or _OPEN_BY_SQUASHED.get(squashed_query)
    if exact_cand is not None:
        confidence = 0.20 * verb_score + 0.80
        return {
            'tokens': tokens,
            'matched_verb': verb,
            'matched_target': exact_cand.canonical,
            'intent': 'open_app',
            'payload': exact_cand.canonical,
            'confidence': round(confidence, 4),
        }

    # Precompute query features ONCE instead of per candidate.
    q_phrase_feat = _make_text_features(query, target_tokens)
    q_squashed_feat = q_phrase_feat if target_count == 1 else _featurize_token(squashed_query)
    q_token_feats = tuple(_featurize_token(t) for t in target_tokens)

    best_cand: _OpenCandidate | None = None
    best_target_score = 0.0
    for cand in _OPEN_CANDIDATES:
        # Very short targets (1-2 chars like 'x') only match exactly (handled above).
        if len(cand.squashed) < _OPEN_SHORT_TARGET_MIN_LEN:
            continue
        if abs(target_count - cand.token_count) > 2:
            continue

        phrase_score = _features_similarity(q_phrase_feat, cand.phrase_feat, min_score=0.56)
        if target_count == 1 and cand.token_count == 1:
            score = phrase_score
        else:
            squashed_score = _features_similarity(q_squashed_feat, cand.squashed_feat, min_score=0.56)
            score = phrase_score if phrase_score >= squashed_score else squashed_score

        if target_count == cand.token_count and target_count >= 2:
            tok_scores = [
                _features_similarity(qf, cf, min_score=0.55)
                for qf, cf in zip(q_token_feats, cand.token_feats)
            ]
            if min(tok_scores) >= 0.55:
                avg_tok = sum(tok_scores) / target_count
                if avg_tok > score:
                    score = avg_tok

        if score > best_target_score:
            best_target_score = score
            best_cand = cand
        elif score == best_target_score and best_cand is not None:
            if cand.alias == query and best_cand.alias != query:
                best_cand = cand

    if best_cand is None or best_target_score < _OPEN_TARGET_THRESHOLD:
        return None

    confidence = 0.20 * verb_score + 0.80 * best_target_score
    if confidence < _OPEN_TARGET_THRESHOLD:
        return None

    return {
        'tokens': tokens,
        'matched_verb': verb,
        'matched_target': best_cand.canonical,
        'intent': 'open_app',
        'payload': best_cand.canonical,
        'confidence': round(confidence, 4),
    }


def _extract_volume_amount(tokens: list[str]) -> tuple[list[str], int]:
    """Strip an optional trailing integer 1..100 for adjust_volume commands."""
    if len(tokens) >= 2 and tokens[-1].isdigit():
        value = int(tokens[-1])
        if 1 <= value <= 100:
            return tokens[:-1], value
    return tokens, _DEFAULT_VOLUME_STEP


def _detect_volume_direction(query_token_feats: tuple[_TextFeatures, ...]) -> tuple[str | None, float]:
    """Compute dominant volume direction cue once per query."""
    best_dir_score = 0.0
    best_dir: str | None = None
    for q_feat in query_token_feats:
        q_len = q_feat.length
        if q_len < 2:
            continue
        for ref_tok, ref_dir, ref_feat in _VOLUME_REF_FEATURES:
            if q_len == 2 and ref_tok != 'up':
                continue
            sim = _features_similarity(q_feat, ref_feat, min_score=0.55)
            if sim > best_dir_score:
                best_dir_score = sim
                best_dir = ref_dir
    return best_dir, best_dir_score


def _match_phrase_command(tokens: list[str]) -> dict[str, Any] | None:
    filtered = [t for t in tokens if t not in _FILLER_TOKENS]
    if not filtered:
        return None
    vol_tokens, vol_amount = _extract_volume_amount(filtered)

    filtered_text = ' '.join(filtered)
    exact_cand = _PHRASE_BY_TEXT.get(filtered_text)
    if exact_cand is not None:
        payload = exact_cand.payload
        if exact_cand.intent == 'adjust_volume' and isinstance(payload, dict):
            payload = {'direction': payload['direction'], 'amount': vol_amount}
        return {
            'tokens': tokens,
            'matched_verb': exact_cand.verb,
            'matched_target': exact_cand.phrase,
            'intent': exact_cand.intent,
            'payload': payload,
            'confidence': 1.0,
        }

    # Precompute query features ONCE for both normal and volume-stripped forms.
    f_count = len(filtered)
    f_phrase_feat = _make_text_features(filtered_text, filtered)
    f_squashed_feat = f_phrase_feat if f_count == 1 else _featurize_token(''.join(filtered))
    f_token_feats = tuple(_featurize_token(t) for t in filtered)

    if vol_tokens == filtered:
        v_count = f_count
        v_text = filtered_text
        v_phrase_feat = f_phrase_feat
        v_squashed_feat = f_squashed_feat
        v_token_feats = f_token_feats
    else:
        v_count = len(vol_tokens)
        v_text = ' '.join(vol_tokens)
        v_phrase_feat = _make_text_features(v_text, vol_tokens)
        v_squashed_feat = v_phrase_feat if v_count == 1 else _featurize_token(''.join(vol_tokens))
        v_token_feats = tuple(_featurize_token(t) for t in vol_tokens)

    # Compute detected volume direction once (only when needed).
    detected_dir: str | None = None
    detected_dir_score = 0.0
    dir_computed = False

    best_cand: _PhraseCandidate | None = None
    best_score = 0.0

    for cand in _PHRASE_CANDIDATES:
        is_vol = cand.intent == 'adjust_volume'
        q_count = v_count if is_vol else f_count
        if q_count == 0 or abs(q_count - cand.token_count) > 1:
            continue
        q_text = v_text if is_vol else filtered_text
        q_phrase_feat = v_phrase_feat if is_vol else f_phrase_feat
        q_squashed_feat = v_squashed_feat if is_vol else f_squashed_feat
        q_token_feats = v_token_feats if is_vol else f_token_feats

        if q_text == cand.phrase:
            score = 1.0
        else:
            phrase_score = _features_similarity(q_phrase_feat, cand.phrase_feat, min_score=0.56)
            if q_count == 1 and cand.token_count == 1:
                score = phrase_score
            else:
                squashed_score = 0.92 * _features_similarity(
                    q_squashed_feat, cand.squashed_feat, min_score=0.56,
                )
                score = phrase_score if phrase_score >= squashed_score else squashed_score

            if q_count == cand.token_count:
                tok_scores = [
                    _features_similarity(qf, cf, min_score=0.48)
                    for qf, cf in zip(q_token_feats, cand.token_feats)
                ]
                min_tok = min(tok_scores)
                if min_tok < 0.48:
                    if score > 0.55:
                        score = 0.55
                else:
                    avg_tok = sum(tok_scores) / q_count
                    blended = 0.70 * avg_tok + 0.30 * min_tok
                    if blended > score:
                        score = blended
            else:
                score *= 0.92

            if is_vol and cand.direction:
                if not dir_computed:
                    detected_dir, detected_dir_score = _detect_volume_direction(v_token_feats)
                    dir_computed = True
                if (
                    detected_dir is not None
                    and detected_dir != cand.direction
                    and detected_dir_score >= 0.55
                ):
                    score -= 0.5

        if score > best_score:
            best_score = score
            best_cand = cand

    if best_cand is None:
        return None

    threshold = _SINGLE_WORD_THRESHOLD if best_cand.token_count == 1 else _PHRASE_THRESHOLD
    if best_score < threshold:
        return None

    payload = best_cand.payload
    if best_cand.intent == 'adjust_volume' and isinstance(payload, dict):
        payload = {'direction': payload['direction'], 'amount': vol_amount}

    return {
        'tokens': tokens,
        'matched_verb': best_cand.verb,
        'matched_target': best_cand.phrase,
        'intent': best_cand.intent,
        'payload': payload,
        'confidence': round(max(0.0, min(1.0, best_score)), 4),
    }


def explain_match(text: str) -> dict[str, Any] | None:
    """Return match breakdown dict or None if no safe high-confidence match exists.

    Returned dict keys:
        tokens, matched_verb, matched_target, intent, payload, confidence
    """
    if not isinstance(text, str) or not text.strip():
        return None
    if unsafe_command(text):
        return None

    cleaned = clean(text)
    tokens = tokenize(cleaned)
    if not tokens:
        return None

    # Never auto-trigger destructive or sensitive actions via fuzzy matching.
    if tokens[0] in _BLOCKED_LEADING_VERBS:
        return None

    phrase_match = _match_phrase_command(tokens)
    if phrase_match is not None and phrase_match['confidence'] == 1.0:
        return phrase_match if phrase_match['intent'] not in SENSITIVE_INTENTS else None

    open_match = _match_open_command(tokens)

    best: dict[str, Any] | None = None
    if phrase_match is not None and open_match is not None:
        best = phrase_match if phrase_match['confidence'] >= open_match['confidence'] else open_match
    else:
        best = phrase_match or open_match

    if best is None or best['intent'] in SENSITIVE_INTENTS:
        return None
    return best


def match_semantic(text: str) -> tuple[str, object, float] | None:
    """Return (intent, payload, confidence) for a safe high-confidence fuzzy match, else None."""
    result = explain_match(text)
    if result is None:
        return None
    return (result['intent'], result['payload'], result['confidence'])
