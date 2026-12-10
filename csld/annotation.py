"""Language annotations: segments, label normalisation and file I/O (RTTM, Praat TextGrid).

An annotation is a sorted list of ``Segment``s, each labelled ``"ar"`` or ``"en"``.
Silence and noise are never labelled: time that no segment covers is non-speech.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

LANGUAGES = ("ar", "en")

_ALIASES = {
    "ar": "ar", "arabic": "ar", "arb": "ar", "arz": "ar",
    "en": "en", "english": "en", "eng": "en",
}

# Labels that mean "nobody is speaking"; they are dropped on reading.
NON_SPEECH = {"", "non-speech", "nonspeech", "non_speech", "sil", "silence", "noise", "<na>", "na"}

Annotation = list["Segment"]
Corpus = dict[str, Annotation]  # file id -> annotation


@dataclass(frozen=True)
class Segment:
    start: float
    end: float
    label: str  # "ar" or "en"

    @property
    def duration(self) -> float:
        return self.end - self.start


def normalize_label(raw: str) -> str | None:
    """Map a raw label to ``"ar"``/``"en"``; ``None`` for non-speech.

    Raises ``ValueError`` for any other label, so that an unexpected label
    (say ``"mixed"``) can't silently drop out of the scoring.
    """
    key = raw.strip().lower()
    if key in _ALIASES:
        return _ALIASES[key]
    if key in NON_SPEECH:
        return None
    raise ValueError(f"unknown language label {raw!r}")


def make_annotation(segments: Iterable[tuple[float, float, str] | Segment]) -> Annotation:
    """Normalise labels, drop non-speech and empty segments, sort by start time."""
    out = []
    for seg in segments:
        start, end, raw = (seg.start, seg.end, seg.label) if isinstance(seg, Segment) else seg
        label = normalize_label(raw)
        if label is None or end <= start:
            continue
        out.append(Segment(float(start), float(end), label))
    return sorted(out, key=lambda s: (s.start, s.end))


# ---------------------------------------------------------------- RTTM

def read_rttm(path: str | Path) -> Corpus:
    """Read an RTTM file. The language is the 8th field (the speaker name in speaker RTTMs)."""
    raw: dict[str, list] = defaultdict(list)
    for lineno, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        parts = line.split()
        if not parts or parts[0] != "SPEAKER":
            continue
        if len(parts) < 8:
            raise ValueError(f"{path}:{lineno}: malformed RTTM line")
        file_id, start, dur, label = parts[1], float(parts[3]), float(parts[4]), parts[7]
        raw[file_id].append((start, start + dur, label))
    return {fid: make_annotation(segs) for fid, segs in raw.items()}


def write_rttm(corpus: Corpus, path: str | Path) -> None:
    lines = []
    for fid in sorted(corpus):
        for s in corpus[fid]:
            lines.append(f"SPEAKER {fid} 1 {s.start:.3f} {s.duration:.3f} <NA> <NA> {s.label} <NA> <NA>")
    Path(path).write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


# ---------------------------------------------------------------- TextGrid

def read_textgrid(path: str | Path, tier: str = "union") -> Annotation:
    """Read one interval tier of a Praat TextGrid (needs the ``praat-textgrids`` package)."""
    import textgrids  # optional dependency

    tg = textgrids.TextGrid(str(path))
    if tier not in tg:
        raise KeyError(f"{path}: no tier {tier!r} (tiers: {list(tg)})")
    return make_annotation((iv.xmin, iv.xmax, iv.text) for iv in tg[tier])


# ---------------------------------------------------------------- folders

def load(path: str | Path, fmt: str | None = None, tier: str = "union") -> Corpus:
    """Load a file or a folder of ``.rttm`` / ``.TextGrid`` files into a corpus.

    For TextGrids the file id is the file name without its extension.
    """
    path = Path(path)
    files = sorted(path.iterdir()) if path.is_dir() else [path]
    corpus: Corpus = {}
    for f in files:
        kind = fmt or ("textgrid" if f.suffix.lower() == ".textgrid" else "rttm" if f.suffix.lower() == ".rttm" else None)
        if kind == "rttm":
            for fid, ann in read_rttm(f).items():
                if fid in corpus:
                    raise ValueError(f"file id {fid!r} appears in more than one RTTM")
                corpus[fid] = ann
        elif kind == "textgrid":
            corpus[f.stem] = read_textgrid(f, tier)
    return corpus
