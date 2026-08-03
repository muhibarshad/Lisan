"""Transcript segmentation.

ASR segments are sized for the decoder, not for a learner. Whisper routinely
emits a 30-second run-on or a two-word fragment; neither is a good unit of
study. This module reshapes them into lines that are worth analysing, while
**preserving timestamps throughout** -- that is the constraint that makes the
whole thing non-trivial.

Rules:

* Merge fragments that are too short to stand alone.
* Split runs that are too long, preferring sentence boundaries, then clause
  boundaries, then a hard word-count cut.
* Never merge across a long silence: that is a real boundary.
* Never lose or reorder text.

Every derived line keeps a time span covering exactly the source material it
contains, and word timings are carried along for later alignment.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from lisan.languages.base import BaseLanguageProcessor
from lisan.providers.base import TranscriptSegment, WordTiming

#: A gap this long between segments is treated as a hard boundary even when
#: merging would otherwise be desirable.
SILENCE_BOUNDARY_SECONDS = 1.5


@dataclass(slots=True)
class SegmentedLine:
    """An intermediate line, before it becomes a domain :class:`Line`."""

    text: str
    start: float
    end: float
    words: list[WordTiming] = field(default_factory=list)
    #: Mean ASR confidence of the contributing segments.
    confidence: float | None = None


def segment_transcript(
    segments: list[TranscriptSegment],
    processor: BaseLanguageProcessor,
    max_words: int = 14,
    min_chars: int = 8,
    resegment: bool = True,
) -> list[SegmentedLine]:
    """Reshape ASR segments into study-sized lines.

    :param processor: Supplies language-appropriate sentence/clause splitting.
    :param max_words: Split anything longer than this.
    :param min_chars: Merge anything shorter than this into its neighbour.
    :param resegment: When false, ASR segments are used as-is.
    """
    usable = [s for s in segments if s.text.strip()]
    if not usable:
        return []

    if not resegment:
        return [
            SegmentedLine(
                text=s.text.strip(),
                start=s.start,
                end=s.end,
                words=list(s.words),
                confidence=s.confidence,
            )
            for s in usable
        ]

    merged = _merge_short(usable, processor, min_chars)
    lines: list[SegmentedLine] = []
    for item in merged:
        lines.extend(_split_long(item, processor, max_words))
    return lines


def _merge_short(
    segments: list[TranscriptSegment],
    processor: BaseLanguageProcessor,
    min_chars: int,
) -> list[SegmentedLine]:
    """Join fragments too small to be a useful unit of study."""
    out: list[SegmentedLine] = []

    for segment in segments:
        text = segment.text.strip()
        current = SegmentedLine(
            text=text,
            start=segment.start,
            end=segment.end,
            words=list(segment.words),
            confidence=segment.confidence,
        )

        if not out:
            out.append(current)
            continue

        previous = out[-1]
        gap = current.start - previous.end
        prev_ends_sentence = _ends_sentence(previous.text, processor)

        too_short = len(previous.text) < min_chars or len(current.text) < min_chars
        if too_short and gap < SILENCE_BOUNDARY_SECONDS and not prev_ends_sentence:
            previous.text = f"{previous.text} {current.text}".strip()
            previous.end = current.end
            previous.words.extend(current.words)
            previous.confidence = _mean(previous.confidence, current.confidence)
        else:
            out.append(current)

    return out


def _split_long(
    line: SegmentedLine, processor: BaseLanguageProcessor, max_words: int
) -> list[SegmentedLine]:
    """Break an over-long line at the most natural available boundary."""
    word_count = len(processor.tokenize(line.text))
    if word_count <= max_words:
        return [line]

    for splitter in (processor.split_sentences, processor.split_clauses):
        pieces = [p for p in splitter(line.text) if p.strip()]
        if len(pieces) > 1:
            parts = _distribute(line, pieces, processor)
            # Recurse: a sentence can still exceed the limit on its own.
            result: list[SegmentedLine] = []
            for part in parts:
                if len(processor.tokenize(part.text)) > max_words:
                    result.extend(_split_by_words(part, processor, max_words))
                else:
                    result.append(part)
            return result

    return _split_by_words(line, processor, max_words)


def _split_by_words(
    line: SegmentedLine, processor: BaseLanguageProcessor, max_words: int
) -> list[SegmentedLine]:
    """Last resort: cut on a fixed word count."""
    words = processor.tokenize(line.text)
    if len(words) <= max_words:
        return [line]

    chunks: list[str] = []
    # Balance the chunks rather than leaving a one-word tail.
    count = (len(words) + max_words - 1) // max_words
    size = (len(words) + count - 1) // count
    for start in range(0, len(words), size):
        chunk = words[start : start + size]
        if chunk:
            chunks.append(" ".join(chunk))

    return _distribute(line, chunks, processor)


def _distribute(
    line: SegmentedLine, pieces: list[str], processor: BaseLanguageProcessor
) -> list[SegmentedLine]:
    """Assign timings and word timings to the pieces of a split line.

    Word timings are apportioned by matching them to the piece they belong to.
    When they are unavailable, the span is divided in proportion to character
    count -- approximate, but strictly better than dropping timing entirely.
    """
    if not pieces:
        return [line]
    if len(pieces) == 1:
        line.text = pieces[0]
        return [line]

    out: list[SegmentedLine] = []

    if line.words:
        cursor = 0
        for index, piece in enumerate(pieces):
            needed = len(processor.tokenize(piece))
            is_last = index == len(pieces) - 1
            taken = line.words[cursor:] if is_last else line.words[cursor : cursor + needed]
            cursor += len(taken)

            if taken:
                start, end = taken[0].start, taken[-1].end
            else:
                # No timings left: collapse onto the previous boundary.
                start = end = out[-1].end if out else line.start

            out.append(
                SegmentedLine(
                    text=piece,
                    start=start,
                    end=end,
                    words=list(taken),
                    confidence=line.confidence,
                )
            )
        return out

    total_chars = sum(len(p) for p in pieces) or 1
    duration = max(line.end - line.start, 0.0)
    cursor_time = line.start
    for index, piece in enumerate(pieces):
        share = duration * (len(piece) / total_chars)
        start = cursor_time
        end = line.end if index == len(pieces) - 1 else start + share
        cursor_time = end
        out.append(
            SegmentedLine(
                text=piece,
                start=start,
                end=max(end, start),
                confidence=line.confidence,
            )
        )
    return out


def _ends_sentence(text: str, processor: BaseLanguageProcessor) -> bool:
    stripped = text.rstrip()
    return bool(stripped) and stripped[-1] in processor.sentence_terminators


def _mean(a: float | None, b: float | None) -> float | None:
    values = [v for v in (a, b) if v is not None]
    if not values:
        return None
    return sum(values) / len(values)


__all__ = ["SILENCE_BOUNDARY_SECONDS", "SegmentedLine", "segment_transcript"]
