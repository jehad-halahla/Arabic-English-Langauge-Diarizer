import math
import random

import pytest

from csld import baselines
from csld.annotation import Segment, load, make_annotation, normalize_label, read_rttm, write_rttm
from csld.scoring import count_file, metrics, paired_bootstrap, score, switch_points

AR_EN_AR = make_annotation([(0.0, 2.0, "ar"), (2.0, 3.0, "en"), (3.5, 5.5, "Arabic")])  # 5 s speech, 1 s English


def m(ref, hyp, **kw):
    return metrics(count_file(ref, hyp, **kw))


# ---------------------------------------------------------------- labels and I/O

def test_labels_are_normalised_and_non_speech_dropped():
    assert normalize_label("Arabic") == "ar" and normalize_label(" EN ") == "en"
    assert normalize_label("non-speech") is None and normalize_label("") is None
    with pytest.raises(ValueError):
        normalize_label("mixed")


def test_rttm_round_trip_drops_non_speech(tmp_path):
    p = tmp_path / "a.rttm"
    p.write_text(
        "SPEAKER f1 1 0.000 1.000 <NA> <NA> Arabic <NA> 1.0\n"
        "SPEAKER f1 1 1.000 0.500 <NA> <NA> non-speech <NA> 1.0\n"
        "SPEAKER f1 1 1.500 0.700 <NA> <NA> English <NA> 0.9\n"
    )
    corpus = read_rttm(p)
    assert corpus == {"f1": [Segment(0.0, 1.0, "ar"), Segment(1.5, 2.2, "en")]}
    write_rttm(corpus, tmp_path / "b.rttm")
    assert read_rttm(tmp_path / "b.rttm") == corpus


def test_textgrid_reading(tmp_path):
    pytest.importorskip("textgrids")
    intervals = [(0.0, 1.2, "ar"), (1.2, 1.5, ""), (1.5, 2.0, "en"), (2.0, 3.0, "ar")]
    body = "".join(
        f'        intervals [{i}]:\n            xmin = {a}\n            xmax = {b}\n            text = "{t}"\n'
        for i, (a, b, t) in enumerate(intervals, 1)
    )
    (tmp_path / "clip7.TextGrid").write_text(
        'File type = "ooTextFile"\nObject class = "TextGrid"\n\nxmin = 0\nxmax = 3\ntiers? <exists>\nsize = 1\nitem []:\n'
        '    item [1]:\n        class = "IntervalTier"\n        name = "union"\n        xmin = 0\n        xmax = 3\n'
        f"        intervals: size = {len(intervals)}\n{body}"
    )
    assert load(tmp_path) == {"clip7": [Segment(0.0, 1.2, "ar"), Segment(1.5, 2.0, "en"), Segment(2.0, 3.0, "ar")]}


# ---------------------------------------------------------------- error rate

def test_perfect_system():
    r = m(AR_EN_AR, AR_EN_AR)
    assert r["ler"] == pytest.approx(0) and r["en_f1"] == pytest.approx(1) and r["switch_f1"] == pytest.approx(1)


def test_all_arabic_baseline_error_equals_english_share():
    hyp = baselines.constant_on_reference_speech({"f": AR_EN_AR})["f"]
    r = m(AR_EN_AR, hyp)
    assert r["ler"] == pytest.approx(1 / 5, abs=1e-3)
    assert r["confusion"] == pytest.approx(1 / 5, abs=1e-3)
    assert r["en_recall"] == pytest.approx(0) and r["bac"] == pytest.approx(0.5)


def test_swapped_labels_are_all_wrong():
    swapped = [Segment(s.start, s.end, "en" if s.label == "ar" else "ar") for s in AR_EN_AR]
    assert m(AR_EN_AR, swapped)["ler"] == pytest.approx(1, abs=1e-3)


def test_old_metric_hides_swapped_labels():
    """pyannote's DER re-maps labels, so a system that swaps every label scores 0%."""
    pm = pytest.importorskip("pyannote.metrics.diarization")
    core = pytest.importorskip("pyannote.core")
    ref, hyp = core.Annotation(), core.Annotation()
    for s in AR_EN_AR:
        ref[core.Segment(s.start, s.end)] = s.label
        hyp[core.Segment(s.start, s.end)] = "en" if s.label == "ar" else "ar"
    assert pm.DiarizationErrorRate()(ref, hyp) == pytest.approx(0)


def test_missed_and_false_alarm():
    ref = make_annotation([(0, 2, "ar")])
    hyp = make_annotation([(1, 3, "ar")])  # misses 0-1, false alarm 2-3
    r = m(ref, hyp)
    assert r["missed"] == pytest.approx(0.5, abs=1e-2)
    assert r["false_alarm"] == pytest.approx(0.5, abs=1e-2)
    assert r["ler"] == pytest.approx(1.0, abs=1e-2)


def test_collar_forgives_boundary_errors():
    ref = make_annotation([(0, 2, "ar"), (2, 3, "en")])
    hyp = make_annotation([(0, 2.08, "ar"), (2.08, 3, "en")])  # switch 80 ms late
    assert m(ref, hyp)["ler"] == pytest.approx(0.08 / 3, abs=2e-3)
    assert m(ref, hyp, collar=0.1)["ler"] == pytest.approx(0, abs=1e-9)


def test_missing_system_file_counts_as_missed():
    rep = score({"a": AR_EN_AR, "b": AR_EN_AR}, {"a": AR_EN_AR})
    assert rep.missing_hyp == ["b"]
    assert rep.metrics["ler"] == pytest.approx(0.5, abs=1e-3)


# ---------------------------------------------------------------- switch points

def test_switch_points_across_pause_and_direction():
    assert switch_points(AR_EN_AR) == [(2.0, "ar", "en"), (3.25, "en", "ar")]
    late = make_annotation([(0, 2.15, "ar"), (2.15, 3, "en"), (3.5, 5.5, "ar")])
    assert m(AR_EN_AR, late)["switch_f1"] == pytest.approx(1)
    assert m(AR_EN_AR, late, switch_tolerance=0.1)["switch_recall"] == pytest.approx(0.5)
    wrong_direction = make_annotation([(0, 2, "en"), (2, 3, "ar")])
    r = m(make_annotation([(0, 2, "ar"), (2, 3, "en")]), wrong_direction)
    assert r["switch_precision"] == 0 and r["switch_recall"] == 0


# ---------------------------------------------------------------- agreement with pyannote

def _random_annotation(rng, end=30.0):
    t, segs = 0.0, []
    while True:
        t += rng.choice([0.0, rng.uniform(0.05, 1.0)])
        d = rng.uniform(0.1, 3.0)
        if t + d > end:
            return make_annotation(segs)
        segs.append((t, t + d, rng.choice(["ar", "ar", "en"])))
        t += d


def test_matches_pyannote_identification_error_rate():
    ident = pytest.importorskip("pyannote.metrics.identification")
    core = pytest.importorskip("pyannote.core")
    rng = random.Random(0)
    for _ in range(20):
        ref, hyp = _random_annotation(rng), _random_annotation(rng)
        pr, ph = core.Annotation(), core.Annotation()
        for s in ref:
            pr[core.Segment(s.start, s.end)] = s.label
        for s in hyp:
            ph[core.Segment(s.start, s.end)] = s.label
        expected = ident.IdentificationErrorRate()(pr, ph, uem=core.Timeline([core.Segment(0, 40)]))
        assert m(ref, hyp, step=0.001)["ler"] == pytest.approx(expected, abs=2e-3)


# ---------------------------------------------------------------- uncertainty

def test_bootstrap_interval_contains_estimate_and_is_reproducible():
    rng = random.Random(1)
    ref = {f"f{i}": _random_annotation(rng) for i in range(30)}
    hyp = {k: _random_annotation(rng) for k in ref}
    rep = score(ref, hyp)
    lo, hi = rep.bootstrap()
    assert lo <= rep.metrics["ler"] <= hi
    assert (lo, hi) == rep.bootstrap()


def test_paired_bootstrap_prefers_the_better_system():
    rng = random.Random(2)
    ref = {f"f{i}": _random_annotation(rng) for i in range(30)}
    bad = score(ref, baselines.constant_on_reference_speech(ref, "en"))
    good = score(ref, baselines.constant_on_reference_speech(ref, "ar"))
    diff, lo, hi, p_better = paired_bootstrap(bad, good)
    assert diff < 0 and hi < 0 and p_better == 1.0
    assert not math.isnan(diff)
