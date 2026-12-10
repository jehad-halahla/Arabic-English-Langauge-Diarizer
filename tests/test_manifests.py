"""Offline tests for the id rules that decide groups and splits (no network)."""

from csld.manifests import _ARZEN, _ESCWA_LINE, _YOUTUBE, _stem, v1_labeled_ids


def test_arzen_ids_give_the_speaker():
    assert _ARZEN.match("S10-C03-R10_015378-016145")["spk"] == "S10"
    assert _ARZEN.match("I01-C03-R33_039522-040517")["spk"] == "I01"
    assert _ARZEN.match("qMqPJIozZvc_214.862") is None


def test_youtube_ids_give_the_video_in_both_spellings():
    # MohamedRashad writes "<video>_<seconds>.<ms>", v1's TextGrids used "_" for the dot
    assert _YOUTUBE.match("Epa9CFnSqso_1042.251")["video"] == "Epa9CFnSqso"
    assert _YOUTUBE.match("Epa9CFnSqso_1042_251")["video"] == "Epa9CFnSqso"
    assert _YOUTUBE.match("-2is0rI_tow_1203_778")["video"] == "-2is0rI_tow"


def test_escwa_segment_lines():
    m = _ESCWA_LINE.match("1136.019_1150.015 اه أنا بس كان عندي سؤال")
    assert (float(m[1]), float(m[2]), m[3]) == (1136.019, 1150.015, "اه أنا بس كان عندي سؤال")


def test_stem_and_v1_list():
    assert _stem("a/b/S04-C03-R04_000953-001180.flac") == "S04-C03-R04_000953-001180"
    ids = v1_labeled_ids()
    assert len(ids) == 107 and "S10-C03-R10_015378-016145" in ids
