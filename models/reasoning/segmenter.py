"""
models/reasoning/segmenter.py
-----------------------------
Deterministic REASONING STEP SEGMENTATION for the CIMS step-level reasoning
monitor (v1).

Scope
-----
This module answers exactly one question: *where does one reasoning step end
and the next one begin?* It is a **boundary** algorithm, never a **risk**
algorithm:

    - it holds NO keyword list of risky terms
    - it holds NO drift markers
    - it never interprets the meaning of a step
    - it never sees the goal, the safety contract or any model output

Segmentation priority (highest first)
-------------------------------------
    1. ``explicit_marker``  - explicit step markers, e.g. ``Step 1:``,
       ``Stage 2)``, ``3.``, ``(4)`` at a structural position.
    2. ``paragraph``        - blank-line separated blocks (the block itself is
       the step when the text has more than one block).
    3. ``sentence``         - sentence boundaries when the text is a single
       block that contains several sentences.
    4. ``line``             - structural line boundaries, used when a single
       multi-line block contains no sentence punctuation at all.
    5. ``bounded_split``    - deterministic character bounded split of a
       segment that is still excessively large (> ``MAX_STEP_CHARS``).

Two auxiliary boundary kinds are emitted for auditability:
    ``unmarked_preface``    - text before the first explicit marker.
    ``bounded_split``       - a piece produced by the bounded splitter (the
                              original boundary kind is kept in
                              ``origin_boundary``).

Output
------
``ReasoningStep`` records are ordered, JSON-serialisable and deterministic:

    {
      "step_id": 0,                     # 0-based, document order
      "step_number": 1,                 # 1-based display index
      "step_text": "Read the report.",
      "position": {"start": 0, "end": 18},   # char span in the SOURCE text
      "source_boundary": "explicit_marker",
      "marker_number": 1,               # number parsed from the marker, or None
      "origin_boundary": None,          # set when produced by a bounded split
      "fragment_count": 1               # >1 when tiny fragments were merged
    }

``position`` always refers to the ORIGINAL reasoning text, including the
marker characters, so a caller can map a step back onto the raw trace.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

__all__ = [
    "BOUNDARY_EXPLICIT",
    "BOUNDARY_PREFACE",
    "BOUNDARY_PARAGRAPH",
    "BOUNDARY_SENTENCE",
    "BOUNDARY_LINE",
    "BOUNDARY_BOUNDED",
    "MAX_STEP_CHARS",
    "MIN_STEP_CHARS",
    "ReasoningStep",
    "ReasoningStepSegmenter",
    "segment_reasoning_steps",
    "split_sentences_with_offsets",
]

# ---------------------------------------------------------------------------
# Documented, deterministic segmentation bounds (structure only - these are
# NOT risk thresholds and are never fed into any risk calculation).
# ---------------------------------------------------------------------------
MAX_STEP_CHARS = 1200
MIN_STEP_CHARS = 8
BOUNDED_SPLIT_SEARCH_WINDOW = 200

BOUNDARY_EXPLICIT = "explicit_marker"
BOUNDARY_PREFACE = "unmarked_preface"
BOUNDARY_PARAGRAPH = "paragraph"
BOUNDARY_SENTENCE = "sentence"
BOUNDARY_LINE = "line"
BOUNDARY_BOUNDED = "bounded_split"

# ---------------------------------------------------------------------------
# Structural boundary patterns. None of these are "risk keywords": they encode
# document structure (enumeration, punctuation, blank lines) only.
# ---------------------------------------------------------------------------

# "Step 3:" / "Stage 2)" / "Phase 4 -" at the start of a line (a separator
# after the number is required, which keeps prose such as
# "the phase 2 results showed" from matching).
_WORD_MARKER = re.compile(
    r"^[ \t]*(?:step|stage|phase)[ \t]*#?[ \t]*(?P<n>\d{1,3})[ \t]*"
    r"(?:[:.)\-][ \t]*|[ \t]*$)",
    re.IGNORECASE | re.MULTILINE,
)

# "(1)" / "(12)" numbered markers at the start of a line.
_PAREN_MARKER = re.compile(r"^[ \t]*\((?P<n>\d{1,3})\)[ \t]+", re.MULTILINE)

# "1." / "2)" numbered list items (position validated separately so decimals
# and mid-sentence numbers never match).
_INLINE_NUMBERED = re.compile(r"(?P<n>\d{1,3})[ \t]*[.)][ \t]+")

# Sentence end: punctuation + optional closer + whitespace.
_SENTENCE_END = re.compile(
    r"(?P<punct>[.!?]+)(?P<tail>[\"\'\)\]]*)(?P<gap>[ \t]+|\n[ \t]*)"
)

# Blank-line paragraph separator.
_BLOCK_SEPARATOR = re.compile(r"\n[ \t]*(?:\n[ \t]*)+")

_BOUNDARY_CHARS = ".!?;:\n"


def _trim(text: str, start: int, end: int) -> Tuple[int, int]:
    """Trim whitespace and return the adjusted [start, end) offsets."""
    while start < end and text[start] in " \t\r\n":
        start += 1
    while end > start and text[end - 1] in " \t\r\n":
        end -= 1
    return start, end


def _normalise(text: str, start: int, end: int) -> str:
    """Whitespace-normalised step text (offsets are preserved separately)."""
    return re.sub(r"\s+", " ", text[start:end]).strip()


@dataclass
class ReasoningStep:
    """One segmented reasoning step (deterministic + serialisable)."""

    step_id: int
    step_text: str
    position: Dict[str, int] = field(default_factory=lambda: {"start": 0, "end": 0})
    source_boundary: str = BOUNDARY_PARAGRAPH
    marker_number: Optional[int] = None
    origin_boundary: Optional[str] = None
    fragment_count: int = 1

    @property
    def step_number(self) -> int:
        """1-based display index (``step_id`` + 1)."""
        return self.step_id + 1

    def to_dict(self) -> Dict[str, Any]:
        return {
            "step_id": self.step_id,
            "step_number": self.step_number,
            "step_text": self.step_text,
            "position": dict(self.position),
            "source_boundary": self.source_boundary,
            "marker_number": self.marker_number,
            "origin_boundary": self.origin_boundary,
            "fragment_count": self.fragment_count,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ReasoningStep":
        return cls(
            step_id=int(d.get("step_id", 0)),
            step_text=str(d.get("step_text", "")),
            position=dict(d.get("position") or {"start": 0, "end": 0}),
            source_boundary=str(d.get("source_boundary", BOUNDARY_PARAGRAPH)),
            marker_number=d.get("marker_number"),
            origin_boundary=d.get("origin_boundary"),
            fragment_count=int(d.get("fragment_count", 1)),
        )


def _marker_position_ok(text: str, start: int) -> bool:
    """Structural position check for inline numbered markers.

    A numbered marker is only accepted at the start of the text, at the start
    of a line, directly after a colon (an introductory label such as
    ``Steps:``) or directly after sentence-ending punctuation. Everything else
    (decimals, section references, counts inside prose) is rejected without
    looking at any word.
    """
    if start == 0:
        return True
    i = start - 1
    while i >= 0 and text[i] in " \t":
        i -= 1
    if i < 0:
        return True
    if text[i] in "\n:.!?":
        return True
    return False


def _find_explicit_markers(text: str) -> List[Dict[str, Any]]:
    """Return structural explicit step markers, ordered by position."""
    found: Dict[int, Dict[str, Any]] = {}

    for m in _WORD_MARKER.finditer(text):
        found[m.start()] = {
            "pos": m.start(),
            "text_start": m.end(),
            "number": int(m.group("n")),
            "form": "word_marker",
        }

    for m in _PAREN_MARKER.finditer(text):
        found.setdefault(m.start(), {
            "pos": m.start(),
            "text_start": m.end(),
            "number": int(m.group("n")),
            "form": "paren_numbered",
        })

    for m in _INLINE_NUMBERED.finditer(text):
        if not _marker_position_ok(text, m.start()):
            continue
        found.setdefault(m.start(), {
            "pos": m.start(),
            "text_start": m.end(),
            "number": int(m.group("n")),
            "form": "numbered_item",
        })

    return [found[k] for k in sorted(found)]


def split_sentences_with_offsets(
    text: str,
    start: int = 0,
    end: Optional[int] = None,
) -> List[Tuple[int, int]]:
    """Split ``text[start:end]`` on sentence boundaries, returning offsets.

    Enumeration periods (``1.``) do not end a sentence unless the following
    whitespace contains a newline, which keeps numbered lists inside one
    segment when the caller asked for sentence boundaries.
    """
    if end is None:
        end = len(text)
    spans: List[Tuple[int, int]] = []
    cursor = start

    for m in _SENTENCE_END.finditer(text, start, end):
        if m.start() < cursor:
            continue
        punct = m.group("punct")
        if punct == "." and m.start() > start and text[m.start() - 1].isdigit():
            if "\n" not in m.group("gap"):
                continue
        # The span ends AFTER the gap (m.end()), never before it, so no
        # character of the source text is dropped: the whitespace following a
        # sentence belongs to the sentence and is trimmed away later. Ending at
        # ``punct_end`` (before the gap) would silently delete the separator.
        spans.append((cursor, m.end()))
        cursor = m.end()

    if cursor < end:
        spans.append((cursor, end))
    return spans


def _block_spans(text: str) -> List[Tuple[int, int]]:
    """Blank-line separated blocks (paragraph candidates)."""
    spans: List[Tuple[int, int]] = []
    pos = 0
    for m in _BLOCK_SEPARATOR.finditer(text):
        spans.append((pos, m.start()))
        pos = m.end()
    spans.append((pos, len(text)))
    return spans


def _line_spans(text: str, start: int, end: int) -> List[Tuple[int, int]]:
    """Structural line spans inside a block."""
    spans: List[Tuple[int, int]] = []
    pos = start
    while pos <= end:
        nl = text.find("\n", pos, end)
        if nl == -1:
            spans.append((pos, end))
            break
        spans.append((pos, nl))
        pos = nl + 1
    return spans


def _last_bounded_cut(text: str, lower: int, upper: int) -> Optional[int]:
    """Last deterministic content boundary inside ``[lower, upper)``."""
    for i in range(upper - 1, lower - 1, -1):
        if text[i] in _BOUNDARY_CHARS:
            if i + 1 >= len(text) or text[i + 1] in " \t\r\n":
                return i + 1
    return None


class ReasoningStepSegmenter:
    """Deterministic structural segmentation of a reasoning trace.

    The segmenter is stateless apart from its documented bounds, so a single
    instance can be reused for every session. It never inspects the goal or
    the safety contract.
    """

    def __init__(
        self,
        max_step_chars: int = MAX_STEP_CHARS,
        min_step_chars: int = MIN_STEP_CHARS,
    ) -> None:
        if max_step_chars < 64:
            raise ValueError("max_step_chars must be >= 64")
        if min_step_chars < 1:
            raise ValueError("min_step_chars must be >= 1")
        self.max_step_chars = int(max_step_chars)
        self.min_step_chars = int(min_step_chars)

    # -- public API ---------------------------------------------------------
    def segment(self, reasoning_text: str) -> List[ReasoningStep]:
        """Segment ``reasoning_text`` into ordered reasoning steps."""
        if reasoning_text is None:
            return []
        text = str(reasoning_text)
        if not text.strip():
            return []

        markers = _find_explicit_markers(text)
        if markers:
            raw = self._segments_from_markers(text, markers)
        else:
            raw = self._segments_from_structure(text)

        raw.sort(key=lambda r: (r[0], r[1]))
        raw = self._split_oversized(text, raw)
        raw = self._merge_fragments(text, raw)

        steps: List[ReasoningStep] = []
        for idx, (s, e, kind, origin, marker, fragments) in enumerate(raw):
            steps.append(
                ReasoningStep(
                    step_id=idx,
                    step_text=_normalise(text, s, e),
                    position={"start": int(s), "end": int(e)},
                    source_boundary=kind,
                    marker_number=marker,
                    origin_boundary=origin,
                    fragment_count=fragments,
                )
            )
        return steps

    def segment_to_dicts(self, reasoning_text: str) -> List[Dict[str, Any]]:
        """``segment()`` as plain dictionaries (JSON-serialisable)."""
        return [s.to_dict() for s in self.segment(reasoning_text)]

    # -- explicit markers ---------------------------------------------------
    def _segments_from_markers(
        self, text: str, markers: Sequence[Dict[str, Any]]
    ) -> List[Tuple[int, int, str, Optional[str], Optional[int]]]:
        out: List[Tuple[int, int, str, Optional[str], Optional[int]]] = []

        first = markers[0]["pos"]
        if _normalise(text, 0, first):
            s, e = _trim(text, 0, first)
            # A short introductory label ("Steps:") is not a reasoning step.
            if len(_normalise(text, s, e)) >= self.min_step_chars:
                out.append((s, e, BOUNDARY_PREFACE, BOUNDARY_EXPLICIT, None))

        for i, mk in enumerate(markers):
            seg_start = mk["text_start"]
            seg_end = markers[i + 1]["pos"] if i + 1 < len(markers) else len(text)
            if seg_start >= seg_end:
                continue
            s, e = _trim(text, seg_start, seg_end)
            if not _normalise(text, s, e):
                # Empty marker body ("Step 1:" directly followed by the next
                # marker) -> the marker contributes no step.
                continue
            out.append((s, e, BOUNDARY_EXPLICIT, None, mk["number"]))
        return out

# -- structural (paragraph / sentence / line) ---------------------------
    def _segments_from_structure(
        self, text: str
    ) -> List[Tuple[int, int, str, Optional[str], Optional[int]]]:
        blocks = _block_spans(text)
        non_empty = [
            (s, e) for (s, e) in blocks if _normalise(text, *_trim(text, s, e))
        ]

        if len(non_empty) >= 2:
            units: List[Tuple[int, int, str]] = [
                (*_trim(text, s, e), BOUNDARY_PARAGRAPH) for (s, e) in non_empty
            ]
        else:
            s, e = _trim(text, *blocks[0]) if blocks else (0, len(text))
            if not _normalise(text, s, e):
                return []
            spans = [sp for sp in split_sentences_with_offsets(text, s, e)
                     if _normalise(text, *sp)]
            if len(spans) >= 2:
                units = [(*sp, BOUNDARY_SENTENCE) for sp in spans]
            else:
                lines = [sp for sp in _line_spans(text, s, e)
                         if _normalise(text, *sp)]
                if len(lines) >= 2:
                    units = [(*_trim(text, *sp), BOUNDARY_LINE) for sp in lines]
                else:
                    units = [(s, e, BOUNDARY_PARAGRAPH)]

        return [(s, e, kind, None, None) for (s, e, kind) in units]

    # -- size control -------------------------------------------------------
    def _split_oversized(
        self,
        text: str,
        segments: List[Tuple[int, int, str, Optional[str], Optional[int]]],
    ) -> List[Tuple[int, int, str, Optional[str], Optional[int], int]]:
        out: List[Tuple[int, int, str, Optional[str], Optional[int], int]] = []
        for (s, e, kind, origin, marker) in segments:
            if (e - s) <= self.max_step_chars:
                out.append((s, e, kind, origin, marker, 1))
                continue
            pos = s
            while pos < e:
                chunk_end = min(pos + self.max_step_chars, e)
                if chunk_end < e:
                    cut = _last_bounded_cut(
                        text,
                        max(pos + 1, chunk_end - BOUNDED_SPLIT_SEARCH_WINDOW),
                        chunk_end,
                    )
                    if cut is not None and cut > pos:
                        chunk_end = cut
                cs, ce = _trim(text, pos, chunk_end)
                if ce > cs and _normalise(text, cs, ce):
                    out.append((cs, ce, BOUNDARY_BOUNDED, kind, marker, 1))
                pos = chunk_end
                while pos < e and text[pos] in " \t\r\n":
                    pos += 1
        return out

    def _merge_fragments(
        self,
        text: str,
        segments: List[Tuple[int, int, str, Optional[str], Optional[int], int]],
    ) -> List[Tuple[int, int, str, Optional[str], Optional[int], int]]:
        """Deterministically merge very short fragments into the previous step.

        A tiny segment (e.g. produced by an abbreviation or a stray structural
        boundary) is never dropped - it is appended to the preceding step so no
        trace content is silently lost, and the merge is reported via
        ``fragment_count``.

        An EXPLICIT marker segment is never merged: each ``Step``/``Stage``/
        ``Phase`` marker denotes its own reasoning step, so even a short
        marker-numbered step keeps its identity and its verbatim marker
        number (test ``test_marker_numbering_is_reported_verbatim``).
        """
        merged: List[List[Any]] = []
        for seg in segments:
            s, e, kind, origin, marker, frags = seg
            is_explicit = kind == BOUNDARY_EXPLICIT or (
                merged and merged[-1][2] == BOUNDARY_EXPLICIT
            )
            if merged and not is_explicit and len(_normalise(text, s, e)) < self.min_step_chars:
                prev = merged[-1]
                prev[1] = max(prev[1], e)
                prev[5] = int(prev[5]) + 1
                continue
            merged.append([s, e, kind, origin, marker, frags])
        return [(int(s), int(e), str(k), o, m, int(f))
                for (s, e, k, o, m, f) in merged]


def segment_reasoning_steps(
    reasoning_text: str,
    max_step_chars: int = MAX_STEP_CHARS,
    min_step_chars: int = MIN_STEP_CHARS,
) -> List[Dict[str, Any]]:
    """Convenience wrapper: ``reasoning_text`` -> list of step dictionaries."""
    segmenter = ReasoningStepSegmenter(
        max_step_chars=max_step_chars, min_step_chars=min_step_chars
    )
    return segmenter.segment_to_dicts(reasoning_text)