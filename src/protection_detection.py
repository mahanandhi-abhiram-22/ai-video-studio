"""Meaningful speech and pause protection assessment (Phase 5.4).

Inspects the speech surrounding a pause and decides whether removing the
pause could harm speech meaning, natural delivery, sentence structure,
emphasis, or conversational rhythm.

Design goals
------------
- Pure and deterministic: output depends only on the inputs.
- Analysis only: no media, EDL, database, or network access.
- Import-cycle free: imports nothing from the rest of the package.
- Conservative: protection requires sufficient contextual evidence; a single
  generic cue (e.g. the word "the" or "is") is never enough on its own.
- Never changes a recommendation by itself: it returns an assessment; the
  caller decides how to act on it.
"""

import re

_TOKEN_RE = re.compile(r"[a-z']+")
_TERMINAL_PUNCT = frozenset({".", "!", "?"})

# Strong clause-continuation words: when one of these follows a pause, the
# following clause is grammatically dependent on the preceding speech.
_STRONG_CONTINUATION = frozenset({
    "and", "but", "or", "nor", "so", "yet",
    "because", "although", "though", "while", "if", "when", "unless",
    "since", "that", "which", "who", "whom", "whose", "where",
    "after", "before", "until", "as",
    "have", "has", "had", "do", "does", "did",
    "will", "would", "can", "could", "should", "shall", "may", "might", "must",
})

# Weak continuation words: generic and not sufficient on their own.
_WEAK_CONTINUATION = frozenset({
    "the", "a", "an",
    "to", "of", "for", "with", "about", "into", "onto", "from", "by",
    "at", "in", "on", "over", "under", "between", "through", "during",
    "without", "within", "upon",
    "is", "are", "was", "were", "be", "been", "being", "am",
})

# Strong dangling (fragment) words: preceding speech ending on one of these
# is an incomplete clause.
_STRONG_FRAGMENT = frozenset({
    "and", "but", "or", "nor", "so", "yet",
    "because", "although", "though", "while", "if", "when", "unless",
    "since", "that", "which", "who", "whom", "whose", "where",
    "after", "before", "until", "as",
    "have", "has", "had", "do", "does", "did",
    "will", "would", "can", "could", "should", "shall", "may", "might", "must",
})

# Weak fragment words: not sufficient on their own.
_WEAK_FRAGMENT = frozenset({
    "the", "a", "an",
    "to", "of", "for", "with", "about", "into", "onto", "from", "by",
    "at", "in", "on", "over", "under", "between", "through", "during",
    "without", "within", "upon",
    "is", "are", "was", "were", "be", "been", "being", "am",
})

# Emphasis / emotional cue words: only protective with corroborating evidence.
_EMPHASIS_WORDS = frozenset({"wait", "look", "listen", "really", "truly", "absolutely", "definitely"})

# Negation / contrast cues: only protective with corroborating evidence.
_NEGATION_WORDS = frozenset({"not", "never", "no", "nor"})
_CONTRAST_WORDS = frozenset({"but", "however", "actually", "yet", "still", "though"})

# Confidence multiplier applied when a recommendation is downgraded to review_worthy.
_PROTECTION_CONFIDENCE_FACTOR = 0.70

# Maximum confidence for a protection-downgraded recommendation.
_PROTECTION_MAX_CONFIDENCE = 0.50

# Number of words inspected on each side of a pause for negation/contrast cues.
_CUE_WINDOW = 3


def _tokens(text):
    """Return lowercase word tokens from *text*."""
    return _TOKEN_RE.findall(str(text).lower())


def _first_word_after(segments, pause_end, tolerance):
    """Return (first token, segment) of the segment starting at/after the pause."""
    candidates = [
        s for s in segments
        if isinstance(s, dict) and s.get("start", 0.0) >= pause_end - tolerance
    ]
    if not candidates:
        return None, None
    seg = min(candidates, key=lambda s: s.get("start", 0.0))
    toks = _tokens(seg.get("text", ""))
    if not toks:
        return None, seg
    return toks[0], seg


def _last_word_before(segments, pause_start, tolerance):
    """Return (last token, segment) of the segment ending at/before the pause."""
    candidates = [
        s for s in segments
        if isinstance(s, dict) and s.get("end", 0.0) <= pause_start + tolerance
    ]
    if not candidates:
        return None, None
    seg = max(candidates, key=lambda s: s.get("end", 0.0))
    toks = _tokens(seg.get("text", ""))
    if not toks:
        return None, seg
    return toks[-1], seg


def _ends_with_terminal_punct(seg):
    """True if *seg*'s text ends with sentence-terminating punctuation."""
    if not seg:
        return False
    text = str(seg.get("text", "")).strip()
    return bool(text) and text[-1] in _TERMINAL_PUNCT


def _starts_with_capital(seg):
    """True if *seg*'s text starts with a capital letter."""
    if not seg:
        return False
    text = str(seg.get("text", "")).strip()
    return bool(text) and text[0].isupper()


def _window_contains(segments, pause_start, pause_end, word_set, tolerance, limit=_CUE_WINDOW):
    """Return words from *word_set* found within *limit* words either side of the pause."""
    found = []
    count = 0

    before_segs = [
        s for s in segments
        if isinstance(s, dict) and s.get("end", 0.0) <= pause_start + tolerance
    ]
    for seg in sorted(before_segs, key=lambda s: s.get("end", 0.0), reverse=True):
        for tok in reversed(_tokens(seg.get("text", ""))):
            if count >= limit:
                break
            count += 1
            if tok in word_set:
                found.append(tok)
        if count >= limit:
            break

    count = 0
    after_segs = [
        s for s in segments
        if isinstance(s, dict) and s.get("start", 0.0) >= pause_end - tolerance
    ]
    for seg in sorted(after_segs, key=lambda s: s.get("start", 0.0)):
        for tok in _tokens(seg.get("text", "")):
            if count >= limit:
                break
            count += 1
            if tok in word_set:
                found.append(tok)
        if count >= limit:
            break

    return found


def assess_protection(
    segments,
    pause_start,
    pause_end,
    pause_duration,
    classification,
    before_boundary,
    after_boundary,
    sentence_tolerance=0.5,
):
    """Assess whether a pause should be protected from removal.

    Args:
        segments: Transcript segments.
        pause_start: Pause start time (seconds).
        pause_end: Pause end time (seconds).
        pause_duration: Pause duration (seconds).
        classification: Current pause classification.
        before_boundary: Whether a sentence boundary precedes the pause.
        after_boundary: Whether a sentence boundary follows the pause.
        sentence_tolerance: Tolerance (seconds) for locating adjacent segments.

    Returns:
        A dict with:
          - ``protected``: bool, whether the pause should be protected.
          - ``reasons``: list of short, human-readable reason strings.
          - ``risk``: risk string, or None to keep the existing value.
          - ``confidence_factor``: multiplier for confidence when downgraded.
          - ``features``: extracted cues (for tests/debugging).
    """
    empty_features = {
        "first_word_after": None,
        "last_word_before": None,
        "mid_sentence": False,
        "strong_continuation": False,
        "strong_fragment": False,
        "weak_continuation": False,
        "weak_fragment": False,
        "unnatural_transition": False,
        "emphasis_nearby": False,
        "negation_contrast": False,
    }
    if not segments:
        return {
            "protected": False,
            "reasons": [],
            "risk": None,
            "confidence_factor": 1.0,
            "features": empty_features,
        }

    reasons = []
    risk = None
    protected = False

    first_after, after_seg = _first_word_after(segments, pause_end, sentence_tolerance)
    last_before, before_seg = _last_word_before(segments, pause_start, sentence_tolerance)

    mid_sentence = (not before_boundary) and (not after_boundary)
    before_terminal = _ends_with_terminal_punct(before_seg)

    strong_continuation = first_after is not None and first_after in _STRONG_CONTINUATION
    weak_continuation = first_after is not None and first_after in _WEAK_CONTINUATION
    strong_fragment = last_before is not None and last_before in _STRONG_FRAGMENT
    weak_fragment = last_before is not None and last_before in _WEAK_FRAGMENT

    # R6: unnatural transition - an incomplete fragment followed by a new sentence.
    unnatural_transition = (not before_boundary) and after_boundary

    emphasis_nearby = False
    if (first_after in _EMPHASIS_WORDS) or (last_before in _EMPHASIS_WORDS):
        adj_text = ""
        if after_seg:
            adj_text += " " + after_seg.get("text", "")
        if before_seg:
            adj_text += " " + before_seg.get("text", "")
        if any(p in adj_text for p in _TERMINAL_PUNCT):
            emphasis_nearby = True

    negation_contrast = bool(
        _window_contains(
            segments, pause_start, pause_end,
            _NEGATION_WORDS | _CONTRAST_WORDS, sentence_tolerance,
        )
    )

    # --- Strong standalone protections (each sufficient on its own) ---
    if strong_continuation and not after_boundary and not before_terminal:
        protected = True
        reasons.append(
            "pause precedes dependent word '%s' that continues the prior clause" % first_after
        )
        risk = "High - cutting would sever a dependent clause starting with '%s'" % first_after

    elif strong_fragment and not before_boundary:
        protected = True
        reasons.append(
            "preceding speech ends on dangling word '%s' (incomplete clause)" % last_before
        )
        risk = "High - preceding speech ends on dangling word '%s'" % last_before

    elif unnatural_transition:
        protected = True
        reasons.append(
            "removing the pause would join an incomplete fragment to a new sentence"
        )
        risk = "High - cut would leave an unnatural transition from an incomplete fragment to a new sentence"

    # --- Combination protections (mid-sentence or weak cues need a partner) ---
    elif mid_sentence and (weak_continuation or weak_fragment or emphasis_nearby or negation_contrast):
        protected = True
        parts = []
        if weak_continuation:
            parts.append("continues with '%s'" % first_after)
        if weak_fragment:
            parts.append("preceded by '%s'" % last_before)
        if emphasis_nearby:
            parts.append("emphatic or emotional speech nearby")
        if negation_contrast:
            parts.append("negation or contrast nearby")
        reasons.append("mid-sentence pause with " + "; ".join(parts))
        risk = "Medium - mid-sentence pause; cutting may harm natural delivery"

    # --- Annotation-only (no downgrade) ---
    elif mid_sentence:
        reasons.append("mid-sentence pause")
    elif strong_continuation:
        reasons.append("pause precedes '%s'" % first_after)
    elif strong_fragment:
        reasons.append("preceding speech ends on '%s'" % last_before)
    elif emphasis_nearby:
        reasons.append("emphatic or emotional speech nearby")
    elif negation_contrast:
        reasons.append("negation or contrast nearby")

    confidence_factor = _PROTECTION_CONFIDENCE_FACTOR if protected else 1.0

    return {
        "protected": protected,
        "reasons": reasons,
        "risk": risk,
        "confidence_factor": confidence_factor,
        "features": {
            "first_word_after": first_after,
            "last_word_before": last_before,
            "mid_sentence": mid_sentence,
            "strong_continuation": strong_continuation,
            "strong_fragment": strong_fragment,
            "weak_continuation": weak_continuation,
            "weak_fragment": weak_fragment,
            "unnatural_transition": unnatural_transition,
            "emphasis_nearby": emphasis_nearby,
            "negation_contrast": negation_contrast,
        },
    }


__all__ = ["assess_protection"]
