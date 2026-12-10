"""Trivial systems that any real system has to beat."""

from __future__ import annotations

from .annotation import Corpus, Segment


def constant_on_reference_speech(ref: Corpus, label: str = "ar") -> Corpus:
    """Label every reference speech region with one language.

    It uses the reference's own speech regions, so it makes no speech-detection
    errors: its error rate is exactly the share of speech in the other language.
    """
    return {fid: [Segment(s.start, s.end, label) for s in segs] for fid, segs in ref.items()}


def constant_whole_file(durations: dict[str, float], label: str = "ar") -> Corpus:
    """Label each whole file, silence included, with one language."""
    return {fid: [Segment(0.0, d, label)] for fid, d in durations.items() if d > 0}
