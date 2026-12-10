"""Frame labels: aligned words -> per-frame targets, and model outputs -> segments.

Frames are 20 ms. Class 0 is non-speech, 1 Arabic, 2 English.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .align import AlignedWord, language_segments
from .annotation import Segment

FRAME = 0.02
CLASSES = (None, "ar", "en")
CLASS_ID = {"ar": 1, "en": 2}


def word_segments(words: pd.DataFrame, max_gap: float = 0.3) -> list[Segment]:
    """Language segments of one utterance from its rows in an alignment words table."""
    ws = [AlignedWord(r.word, r.lang, r.start, r.end, r.score) for r in words.itertuples()]
    return language_segments(ws, max_gap=max_gap)


def targets(segments: list[Segment], n: int) -> np.ndarray:
    """(n,) int64 class per frame; frames outside every segment are non-speech."""
    y = np.zeros(n, dtype=np.int64)
    for s in segments:
        a, b = int(round(s.start / FRAME)), int(round(s.end / FRAME))
        y[max(a, 0):min(b, n)] = CLASS_ID[s.label]
    return y


def to_segments(labels: np.ndarray, offset: float = 0.0) -> list[Segment]:
    """Runs of the same non-zero class become segments."""
    labels = np.asarray(labels)
    if labels.size == 0:
        return []
    change = np.flatnonzero(np.diff(labels)) + 1
    starts = np.concatenate(([0], change))
    ends = np.concatenate((change, [len(labels)]))
    return [Segment(round(float(offset + a * FRAME), 3), round(float(offset + b * FRAME), 3), CLASSES[labels[a]])
            for a, b in zip(starts, ends) if labels[a] != 0]
