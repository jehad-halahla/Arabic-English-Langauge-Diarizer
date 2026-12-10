"""Command line: ``python -m csld score --ref REF --hyp HYP`` and ``python -m csld manifests``.

REF and HYP are an RTTM file, a folder of RTTMs, or a folder of Praat TextGrids.
``--hyp all-ar`` / ``--hyp all-en`` score the constant baselines instead of a system.
``--compare OTHER_HYP`` adds a paired bootstrap comparison against a second system.
"""

from __future__ import annotations

import argparse
import json
import sys

from . import baselines
from .annotation import load
from .scoring import paired_bootstrap, score


def _hyp(arg: str, ref, fmt, tier):
    if arg in ("all-ar", "all-en"):
        return baselines.constant_on_reference_speech(ref, arg[-2:])
    return load(arg, fmt, tier)


def _manifests(a) -> int:
    from pathlib import Path

    from .manifests import build_all, summarize, write_splits

    frames = build_all(a.out)
    write_splits(frames, a.splits)
    summary = summarize(frames)
    summary.to_csv(Path(a.out) / "summary.csv", index=False)
    print(summary.to_string(index=False))
    return 0


def _align(a) -> int:
    from .sources import align_dataset

    for d in a.datasets:
        align_dataset(d, a.manifests, a.out, device=a.device, limit=a.limit, min_score=a.min_score,
                      cache_dir=a.cache_dir, log=lambda msg: print(msg, flush=True))
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m csld")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score", help="score system output against reference labels")
    s.add_argument("--ref", required=True)
    s.add_argument("--hyp", required=True, help="path, or all-ar / all-en for a baseline")
    s.add_argument("--compare", help="a second system to compare with --hyp")
    s.add_argument("--ref-format", choices=["rttm", "textgrid"])
    s.add_argument("--hyp-format", choices=["rttm", "textgrid"])
    s.add_argument("--tier", default="union", help="TextGrid tier with the language labels")
    s.add_argument("--collar", type=float, default=0.0, help="seconds ignored around each reference boundary")
    s.add_argument("--switch-tolerance", type=float, default=0.2)
    s.add_argument("--json", help="write per-file counts and metrics to this file")
    mf = sub.add_parser("manifests", help="build per-utterance manifests of all corpora (no audio download)")
    mf.add_argument("--out", default="data/manifests")
    mf.add_argument("--splits", default="splits", help="folder for the committed split lists")
    al = sub.add_parser("align", help="word timings with the MMS forced aligner (resumable)")
    al.add_argument("datasets", nargs="+", choices=["arzen", "rashad", "mixat", "escwa", "perle"])
    al.add_argument("--manifests", default="data/manifests")
    al.add_argument("--out", default="data/alignments")
    al.add_argument("--device", default="cpu", help="cpu, or cuda on a GPU machine")
    al.add_argument("--limit", type=int, help="align at most this many new utterances per dataset")
    al.add_argument("--min-score", type=float, default=-3.0, help="mean word score below this marks low_score")
    al.add_argument("--cache-dir", help="Hugging Face download cache")
    a = p.parse_args(argv)
    if a.cmd == "manifests":
        return _manifests(a)
    if a.cmd == "align":
        return _align(a)

    ref = load(a.ref, a.ref_format, a.tier)
    if not ref:
        print(f"no reference files found at {a.ref}", file=sys.stderr)
        return 1
    opts = dict(collar=a.collar, switch_tolerance=a.switch_tolerance)
    rep = score(ref, _hyp(a.hyp, ref, a.hyp_format, a.tier), **opts)
    print(f"== {a.hyp}\n{rep.summary()}")
    if rep.extra_hyp:
        print(f"(ignored {len(rep.extra_hyp)} system files with no reference)")

    if a.compare:
        other = score(ref, _hyp(a.compare, ref, a.hyp_format, a.tier), **opts)
        print(f"\n== {a.compare}\n{other.summary()}")
        d, lo, hi, p_better = paired_bootstrap(rep, other)
        print(f"\nLER difference ({a.compare} minus {a.hyp}): {100 * d:+.2f} points "
              f"(95% CI {100 * lo:+.2f} to {100 * hi:+.2f}); lower in {100 * p_better:.1f}% of resamples")

    if a.json:
        out = {"metrics": rep.metrics, "per_file": {k: vars(v) for k, v in rep.per_file.items()},
               "missing_hyp": rep.missing_hyp}
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
