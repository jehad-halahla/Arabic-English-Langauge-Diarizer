"""Splice check for the aligner: does it put a language switch in the right place?

Without hand labels there is no ground truth for word timings. Splicing gives
one: join clip A, which ends in one language, to clip B, which starts in the
other. The true switch is at the join. Align A+B with the joined transcript and
check that A's words end before the join and B's words start after it.

Caveat: utterance boundaries usually fall at pauses, so these switches are
easier than switches mid-sentence.

Each clip is also aligned alone. Clips whose mean word score is below
--min-score are reported separately: a bad score usually means the transcript
does not match the audio, and such clips would be dropped from training.

Usage: python experiments/align_splice.py MANIFEST.parquet AUDIO_DIR [--pairs 40]
MANIFEST needs file_name and text columns; AUDIO_DIR holds the files.
"""

import argparse
import itertools
import random
import time

import numpy as np
import pandas as pd

from csld.align import Aligner, load_audio
from csld.text import resolve_neutral, tag_words


def main():
    p = argparse.ArgumentParser()
    p.add_argument("manifest")
    p.add_argument("audio_dir")
    p.add_argument("--pairs", type=int, default=40)
    p.add_argument("--tolerance", type=float, default=0.2)
    p.add_argument("--min-score", type=float, default=-3.0)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    m = pd.read_parquet(a.manifest)
    clips = {}
    for fn, text in zip(m.file_name, m.text):
        words = resolve_neutral(tag_words(text))
        if words and words[0].lang and words[-1].lang:
            clips[fn] = words
    pairs = [(x, y) for x, y in itertools.permutations(clips, 2) if clips[x][-1].lang != clips[y][0].lang]
    random.Random(a.seed).shuffle(pairs)
    pairs = pairs[: a.pairs]

    al = Aligner()
    audio = {fn: load_audio(f"{a.audio_dir}/{fn}") for fn in {f for pair in pairs for f in pair}}
    alone = {fn: al.align_emissions(al.emissions(x), clips[fn]) for fn, x in audio.items()}
    clip_score = {fn: np.mean([w.score for w in ws]) if ws else -np.inf for fn, ws in alone.items()}

    rows, audio_s, t0 = [], 0.0, time.time()
    for x, y in pairs:
        join = len(audio[x]) / 16000
        lp = al.emissions(np.concatenate([audio[x], audio[y]]))
        audio_s += join + len(audio[y]) / 16000
        n = len(clips[x])
        for fillers in (False, True):
            words = al.align_emissions(lp, clips[x] + clips[y], fillers=fillers)
            if words is None:
                continue
            a_over = max(0.0, words[n - 1].end - join)  # A's last word running past the join
            b_over = max(0.0, join - words[n].start)  # B's first word starting before it
            rows.append(dict(
                fillers=fillers, direction=f"{clips[x][-1].lang}>{clips[y][0].lang}",
                clean=min(clip_score[x], clip_score[y]) >= a.min_score,
                overshoot=max(a_over, b_over),
                wrong_side=sum(w.end > join + 0.02 for w in words[:n]) + sum(w.start < join - 0.02 for w in words[n:]),
                words=len(words)))
    r = pd.DataFrame(rows)
    r["placed"] = r.overshoot <= a.tolerance
    print(f"pairs {len(pairs)}  audio {audio_s:.0f}s  time {time.time() - t0:.0f}s  "
          f"clips below score {a.min_score}: {sum(s < a.min_score for s in clip_score.values())} of {len(clip_score)}")
    summary = r.groupby(["clean", "fillers"]).agg(
        pairs=("placed", "size"),
        placed_pct=("placed", lambda v: 100 * v.mean()),
        overshoot_median=("overshoot", "median"),
        overshoot_p90=("overshoot", lambda v: v.quantile(0.9)),
        wrong_side_words=("wrong_side", "sum"),
        words=("words", "sum"))
    print(summary.round(3).to_string())
    print(r[r.clean].groupby(["fillers", "direction"]).placed.mean().mul(100).round(1).to_string())


if __name__ == "__main__":
    main()
