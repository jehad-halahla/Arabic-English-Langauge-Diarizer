"""How long are the language stretches in the aligned labels?

Stretch lengths decide how small a model's decision window must be: a model
that labels 2 s windows cannot mark a 0.4 s English word.

Usage: python experiments/label_stats.py ALIGNMENTS_DIR DATASET [--max-gap 0.3]
"""

import argparse

import numpy as np
import pandas as pd

from csld.align import AlignedWord, language_segments
from csld.sources import read_alignments


def main():
    p = argparse.ArgumentParser()
    p.add_argument("alignments")
    p.add_argument("dataset")
    p.add_argument("--max-gap", type=float, default=0.3)
    a = p.parse_args()

    utts, words = read_alignments(a.alignments, a.dataset)
    ok = utts[utts.status == "ok"]
    print(f"{a.dataset}: {len(utts)} utterances aligned; status counts:")
    print(utts.status.str.split(":").str[0].value_counts().to_string())

    words = words[words.utt_id.isin(set(ok.utt_id))]
    rows = []
    for utt, g in words.groupby("utt_id", sort=False):
        ws = [AlignedWord(r.word, r.lang, r.start, r.end, r.score) for r in g.itertuples()]
        segs = language_segments(ws, max_gap=a.max_gap)
        for k, s in enumerate(segs):
            switch = k > 0 and segs[k - 1].label != s.label
            rows.append(dict(utt=utt, lang=s.label, dur=s.end - s.start, switch=switch))
    seg = pd.DataFrame(rows)
    hours = ok.duration.sum() / 3600
    speech = seg.groupby("lang").dur.sum()
    print(f"\naudio {hours:.2f} h; labeled speech {speech.sum() / 3600:.2f} h; "
          f"English share of speech {100 * speech.get('en', 0) / speech.sum():.1f}%; "
          f"switches per minute of audio {seg.switch.sum() / (hours * 60):.1f}")
    q = [0.1, 0.25, 0.5, 0.75, 0.9]
    table = seg.groupby("lang").dur.quantile(q).unstack().round(2)
    table["n"] = seg.groupby("lang").size()
    for t in (0.5, 1.0, 2.0):
        table[f"<{t}s %"] = seg.groupby("lang").dur.apply(lambda d: 100 * np.mean(d < t)).round(1)
    print("\nstretch length (s) by language:")
    print(table.to_string())


if __name__ == "__main__":
    main()
