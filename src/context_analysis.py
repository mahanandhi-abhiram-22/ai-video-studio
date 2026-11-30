"""Context-aware enrichment for editing intelligence (Phase 5.3).

This module inspects the speech surrounding a pause (the words immediately
before and after it, sentence boundaries, and whether the following word is
grammatically dependent) and produces *enrichment* text for a pause
recommendation: a short reason note plus context-aware ``risk`` and
``uncertainty`` strings.

IMPORTANT
---------
- Enrichment ONLY. This module never changes a recommendation's
  ``classification`` or ``confidence`` and never emits recommendations of its
  own, so it cannot duplicate filler/repetition detection and cannot alter
  which spans are removal candidates.
- Pure and deterministic: output depends only on the inputs.
- Dependency-free: it imports nothing from the rest of the package, so there is
  no import cycle with ``editing_intelligence``.
- Analysis only: no media, EDL, or database access.
"""

import re

# Whole-word tokenizer (letters/apostrophes); lowercased for comparison.
_TOKEN_RE = re.compile(r"[a-z']+")

# Words that, when they appear immediately AFTER a pause, signal that the
# following clause is grammatically dependent on the preceding speech.
_COORDINATORS = frozenset({"and", "but", "or", "nor", "so", "yet"})
_SUBORDINATORS = frozenset({
    "because", "although", "though", "while", "if", "when", "unless",
    "since", "that", "which", "who", "whom", "whose", "where",
    "after", "before", "until", "as",
})
_PREPOSITIONS = frozenset({
    "to", "of", "for", "with", "about", "into", "onto", "from", "by",
    "at", "in", "on", "over", "under", "between", "through", "during",
    "without", "within", "upon",
})
_ARTICLES = frozenset({"a", "an", "the"})
_AUXILIARIES = frozenset({
    "is", "are", "was", "were", "be", "been", "being", "am",
    "have", "has", "had", "do", "does", "did",
    "will", "would", "can", "could", "should", "shall", "may", "might", "must",
})

# A pause followed by one of these words likely continues the prior clause.
CONTINUATION_WORDS = (
    _COORDINATORS | _SUBORDINATORS | _PREPOSITIONS | _ARTICLES | _AUXILIARIES
)

# A pause whose preceding speech ends on one of these words is likely an
# incomplete clause / fragment.
_DANGLING_WORDS = (
    _COORDINATORS | _SUBORDINATORS | _PREPOSITIONS | _ARTICLES | _AUXILIARIES
)


def _tokens(text: str) -> list[str]:
    """Return lowercase word tokens from *text*."""
    return _TOKEN_RE.findall(str(text).lower())


def _first_token_after(segments: list[dict], pause_end: float, tolerance: float) -> str | None:
    """Return the first word of the segment that starts at/after the pause."""
    candidates = [
        s for s in segments
        if isinstance(s, dict) and s.get("start", 0.0) >= pause_end - tolerance
    ]
    if not candidates:
        return None
    seg = min(candidates, key=lambda s: s.get("start", 0.0))
    toks = _tokens(seg.get("text", ""))
    return toks[0] if toks else None


def _last_token_before(segments: list[dict], pause_start: float, tolerance: float) -> str | None:
    """Return the last word of the segment that ends at/before the pause."""
    candidates = [
        s for s in segments
        if isinstance(s, dict) and s.get("end", 0.0) <= pause_start + tolerance
    ]
    if not candidates:
        return None
    seg = max(candidates, key=lambda s: s.get("end", 0.0))
    toks = _tokens(seg.get("text", ""))
    return toks[-1] if toks else None


def enrich_pause_context(
    segments: list[dict],
    pause_start: float,
    pause_end: float,
    boundary_before: bool,
    boundary_after: bool,
    sentence_tolerance: float = 0.5,
) -> dict:
    """Compute context enrichment for a pause.

    Args:
        segments: Transcript segments.
        pause_start: Pause start time (seconds).
        pause_end: Pause end time (seconds).
        boundary_before: Whether a sentence boundary precedes the pause.
        boundary_after: Whether a sentence boundary follows the pause.
        sentence_tolerance: Tolerance (seconds) for locating adjacent segments.

    Returns:
        A dict with:
          - ``note``: short reason suffix to append (may be empty).
          - ``risk``: context-aware risk string, or None to keep the original.
          - ``uncertainty``: context-aware uncertainty, or None to keep original.
          - ``features``: the extracted features (for tests/debugging).
    """
    first_after = _first_token_after(segments, pause_end, sentence_tolerance)
    last_before = _last_token_before(segments, pause_start, sentence_tolerance)

    continuation = first_after is not None and first_after in CONTINUATION_WORDS
    fragment = last_before is not None and last_before in _DANGLING_WORDS
    mid_sentence = (not boundary_before) and (not boundary_after)

    note = ""
    risk = None
    uncertainty = None

    if continuation:
        note = f" Context: pause precedes dependent word '{first_after}'."
        risk = f"High - following word '{first_after}' likely continues the prior clause"
        uncertainty = (
            "Confirm the next clause is not grammatically dependent on the "
            "preceding speech before cutting"
        )
    elif fragment:
        note = f" Context: preceding speech ends on '{last_before}' (incomplete)."
        risk = f"High - preceding speech ends on dangling word '{last_before}'"
        uncertainty = "The text before the pause may be an incomplete clause"
    elif mid_sentence:
        note = " Context: pause occurs mid-sentence."
        risk = "Medium - mid-sentence pause; cutting may sound unnatural"
        uncertainty = "Confirm the pause is not needed for natural flow"

    return {
        "note": note,
        "risk": risk,
        "uncertainty": uncertainty,
        "features": {
            "first_word_after": first_after,
            "last_word_before": last_before,
            "continuation_after": continuation,
            "fragment_before": fragment,
            "mid_sentence": mid_sentence,
        },
    }