"""Scoring for Arabic/English language diarization.

Main metric: the language error rate (LER), the share of reference speech time
that the system gets wrong, with labels held fixed:

    LER = (missed + false alarm + confusion) / reference speech time

This equals pyannote's ``IdentificationErrorRate``. It is *not* the diarization
error rate, which first re-maps hypothesis labels to whichever reference labels
fit best; that is right for anonymous speakers and wrong for languages.

Everything is computed on a fixed frame grid (10 ms by default) and pooled over
files: counts are summed across files before any ratio is taken.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, fields

import numpy as np

from .annotation import Annotation, Corpus, Segment

NONE, AR, EN, DONT_CARE = 0, 1, 2, -1
_CODE = {"ar": AR, "en": EN}


# ---------------------------------------------------------------- frames

def to_frames(segments: Annotation, n_frames: int, step: float) -> np.ndarray:
    """Label each frame by the segment covering its centre: 0 none, 1 ar, 2 en, -1 conflicting labels."""
    frames = np.zeros(n_frames, dtype=np.int8)
    for seg in segments:
        lo = max(0, math.ceil(seg.start / step - 0.5))  # first frame whose centre >= start
        hi = min(n_frames, math.ceil(seg.end / step - 0.5))  # first frame whose centre >= end
        if hi <= lo:
            continue
        code = _CODE[seg.label]
        block = frames[lo:hi]
        block[(block != NONE) & (block != code)] = DONT_CARE
        block[block == NONE] = code
    return frames


def collar_mask(ref: np.ndarray, collar: float, step: float) -> np.ndarray:
    """True for frames within ``collar`` seconds of any reference boundary."""
    mask = np.zeros(len(ref), dtype=bool)
    if collar <= 0 or len(ref) == 0:
        return mask
    width = int(round(collar / step))
    for b in np.flatnonzero(ref[1:] != ref[:-1]) + 1:  # boundary sits between frames b-1 and b
        mask[max(0, b - width): b + width] = True
    return mask


# ---------------------------------------------------------------- switch points

def switch_points(segments: Annotation) -> list[tuple[float, str, str]]:
    """Times where the language changes between consecutive speech segments.

    A switch across a pause is placed in the middle of the pause.
    Returns ``(time, from_label, to_label)`` tuples.
    """
    out = []
    for prev, cur in zip(segments, segments[1:]):
        if cur.label != prev.label:
            t = (prev.end + cur.start) / 2 if cur.start >= prev.end else cur.start
            out.append((t, prev.label, cur.label))
    return out


def match_switches(ref, hyp, tolerance: float) -> int:
    """Greedy one-to-one matching of switch points with the same direction, closest pairs first."""
    pairs = sorted(
        (abs(r[0] - h[0]), i, j)
        for i, r in enumerate(ref)
        for j, h in enumerate(hyp)
        if r[1:] == h[1:] and abs(r[0] - h[0]) <= tolerance
    )
    used_r, used_h, n = set(), set(), 0
    for _, i, j in pairs:
        if i not in used_r and j not in used_h:
            used_r.add(i)
            used_h.add(j)
            n += 1
    return n


# ---------------------------------------------------------------- counts

@dataclass
class Counts:
    """Additive counts for one file (seconds, except the switch counts)."""

    ref_speech: float = 0.0
    missed: float = 0.0
    false_alarm: float = 0.0
    confusion: float = 0.0
    ref_ar: float = 0.0
    ref_en: float = 0.0
    hyp_ar: float = 0.0
    hyp_en: float = 0.0
    hit_ar: float = 0.0
    hit_en: float = 0.0
    shared_ar: float = 0.0  # reference ar where the system detected some speech
    shared_en: float = 0.0
    ref_switches: int = 0
    hyp_switches: int = 0
    matched_switches: int = 0

    def __add__(self, other: "Counts") -> "Counts":
        return Counts(**{f.name: getattr(self, f.name) + getattr(other, f.name) for f in fields(self)})


def _ratio(num: float, den: float) -> float:
    return num / den if den > 0 else float("nan")


def _f1(p: float, r: float) -> float:
    return 2 * p * r / (p + r) if p + r > 0 else (float("nan") if math.isnan(p) or math.isnan(r) else 0.0)


def metrics(c: Counts) -> dict[str, float]:
    """Ratios derived from (pooled) counts."""
    m = {
        "ler": _ratio(c.missed + c.false_alarm + c.confusion, c.ref_speech),
        "missed": _ratio(c.missed, c.ref_speech),
        "false_alarm": _ratio(c.false_alarm, c.ref_speech),
        "confusion": _ratio(c.confusion, c.ref_speech),
        "en_share": _ratio(c.ref_en, c.ref_speech),
    }
    for lang in ("ar", "en"):
        p = _ratio(getattr(c, f"hit_{lang}"), getattr(c, f"hyp_{lang}"))
        r = _ratio(getattr(c, f"hit_{lang}"), getattr(c, f"ref_{lang}"))
        m[f"{lang}_precision"], m[f"{lang}_recall"], m[f"{lang}_f1"] = p, r, _f1(p, r)
    # Balanced accuracy of the language decision alone, on speech the system did detect.
    recalls = [x for x in (_ratio(c.hit_ar, c.shared_ar), _ratio(c.hit_en, c.shared_en)) if not math.isnan(x)]
    m["bac"] = float(np.mean(recalls)) if recalls else float("nan")
    sp, sr = _ratio(c.matched_switches, c.hyp_switches), _ratio(c.matched_switches, c.ref_switches)
    m["switch_precision"], m["switch_recall"], m["switch_f1"] = sp, sr, _f1(sp, sr)
    return m


def count_file(
    ref: Annotation,
    hyp: Annotation,
    *,
    step: float = 0.01,
    collar: float = 0.0,
    switch_tolerance: float = 0.2,
    duration: float | None = None,
) -> Counts:
    end = max([s.end for s in ref] + [s.end for s in hyp] + [duration or 0.0])
    n = math.ceil(end / step) + 1
    r, h = to_frames(ref, n, step), to_frames(hyp, n, step)
    keep = (r != DONT_CARE) & ~collar_mask(r, collar, step)
    h = np.where(h == DONT_CARE, NONE, h)  # an overlapping hypothesis gets no credit
    r, h = r[keep], h[keep]

    ref_sp, hyp_sp = r != NONE, h != NONE
    sec = lambda mask: float(np.count_nonzero(mask)) * step  # noqa: E731

    c = Counts(
        ref_speech=sec(ref_sp),
        missed=sec(ref_sp & ~hyp_sp),
        false_alarm=sec(~ref_sp & hyp_sp),
        confusion=sec(ref_sp & hyp_sp & (r != h)),
    )
    for name, code in (("ar", AR), ("en", EN)):
        setattr(c, f"ref_{name}", sec(r == code))
        setattr(c, f"hyp_{name}", sec(h == code))
        setattr(c, f"hit_{name}", sec((r == code) & (h == code)))
        setattr(c, f"shared_{name}", sec((r == code) & hyp_sp))

    rs, hs = switch_points(ref), switch_points(hyp)
    c.ref_switches, c.hyp_switches = len(rs), len(hs)
    c.matched_switches = match_switches(rs, hs, switch_tolerance)
    return c


# ---------------------------------------------------------------- corpus level

@dataclass
class Report:
    per_file: dict[str, Counts]
    missing_hyp: list[str] = field(default_factory=list)  # scored as all missed
    extra_hyp: list[str] = field(default_factory=list)  # ignored

    @property
    def total(self) -> Counts:
        return sum(self.per_file.values(), Counts())

    @property
    def metrics(self) -> dict[str, float]:
        return metrics(self.total)

    def bootstrap(self, metric: str = "ler", n: int = 1000, seed: int = 0, level: float = 0.95) -> tuple[float, float]:
        """Percentile bootstrap interval over files (files resampled with replacement)."""
        return bootstrap_ci(list(self.per_file.values()), metric, n=n, seed=seed, level=level)

    def summary(self, ci: bool = True) -> str:
        m, t = self.metrics, self.total
        lines = [f"files scored        {len(self.per_file)}" + (f"  ({len(self.missing_hyp)} with no system output)" if self.missing_hyp else ""),
                 f"reference speech    {t.ref_speech / 60:.1f} min, {100 * m['en_share']:.1f}% English"]
        ler = f"language error rate {100 * m['ler']:.2f}%"
        if ci and len(self.per_file) > 1:
            lo, hi = self.bootstrap("ler")
            ler += f"  (95% CI {100 * lo:.2f}-{100 * hi:.2f})"
        lines += [ler,
                  f"  missed speech     {100 * m['missed']:.2f}%",
                  f"  false alarm       {100 * m['false_alarm']:.2f}%",
                  f"  wrong language    {100 * m['confusion']:.2f}%",
                  f"English  P/R/F1     {m['en_precision']:.3f} / {m['en_recall']:.3f} / {m['en_f1']:.3f}",
                  f"Arabic   P/R/F1     {m['ar_precision']:.3f} / {m['ar_recall']:.3f} / {m['ar_f1']:.3f}",
                  f"balanced accuracy   {m['bac']:.3f}  (language only, on detected speech)",
                  f"switch points P/R/F1 {m['switch_precision']:.3f} / {m['switch_recall']:.3f} / {m['switch_f1']:.3f}"
                  f"  ({t.ref_switches} in reference)"]
        return "\n".join(lines)


def score(
    ref: Corpus,
    hyp: Corpus,
    *,
    step: float = 0.01,
    collar: float = 0.0,
    switch_tolerance: float = 0.2,
    durations: dict[str, float] | None = None,
) -> Report:
    """Score every reference file. A file the system didn't output counts as entirely missed."""
    per_file, missing = {}, []
    for fid in sorted(ref):
        if fid not in hyp:
            missing.append(fid)
        per_file[fid] = count_file(
            ref[fid], hyp.get(fid, []), step=step, collar=collar,
            switch_tolerance=switch_tolerance, duration=(durations or {}).get(fid),
        )
    return Report(per_file, missing, sorted(set(hyp) - set(ref)))


_FIELDS = [f.name for f in fields(Counts)]


def _matrix(per_file: list[Counts]) -> np.ndarray:
    return np.array([[getattr(c, f) for f in _FIELDS] for c in per_file], dtype=float)


def _resampled_metric(mat: np.ndarray, idx: np.ndarray, metric: str) -> float:
    return metrics(Counts(**dict(zip(_FIELDS, mat[idx].sum(axis=0)))))[metric]


def bootstrap_ci(per_file: list[Counts], metric: str = "ler", *, n: int = 1000, seed: int = 0, level: float = 0.95):
    rng = np.random.default_rng(seed)
    mat, k = _matrix(per_file), len(per_file)
    vals = [_resampled_metric(mat, rng.integers(0, k, k), metric) for _ in range(n)]
    q = (1 - level) / 2
    return float(np.nanquantile(vals, q)), float(np.nanquantile(vals, 1 - q))


def paired_bootstrap(a: Report, b: Report, metric: str = "ler", *, n: int = 1000, seed: int = 0, level: float = 0.95):
    """Compare two systems scored on the same files.

    Returns ``(difference, ci_low, ci_high, share_of_resamples_where_b_is_lower)``,
    with difference = b - a. For LER, a negative difference means b is better.
    """
    ids = sorted(a.per_file)
    if ids != sorted(b.per_file):
        raise ValueError("the two reports must cover the same files")
    ma, mb = _matrix([a.per_file[i] for i in ids]), _matrix([b.per_file[i] for i in ids])
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n):
        idx = rng.integers(0, len(ids), len(ids))
        diffs.append(_resampled_metric(mb, idx, metric) - _resampled_metric(ma, idx, metric))
    diffs = np.array(diffs)
    q = (1 - level) / 2
    point = b.metrics[metric] - a.metrics[metric]
    return point, float(np.nanquantile(diffs, q)), float(np.nanquantile(diffs, 1 - q)), float(np.mean(diffs < 0))
