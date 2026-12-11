"""Continuous-stream test: does a streaming model hold up over long audio and in silence?

Each dev recording's clips are joined in time order into one stream. Where the
recording has a gap between clips (the other speaker, cut material, or a dropped
low-score clip), a gap of up to --max-gap seconds is inserted and filled with
digital silence or pink noise at a fixed level, in rotation. Each fill is also
tested alone for --idle seconds, as an idle microphone. The model runs once over
each whole stream and carries its state, as the live API will.

  python experiments/stage3_stream.py b_wbs_la0 [more runs...]

Reports, per model:
  * clips: the usual scores on the clip parts of the streams (compare with the
    per-clip score in results/stage3/<name>.json);
  * gaps: share of gap time labelled speech, overall and away from the edges
    (0.5 s after speech, 0.25 s before it), and phantom speech bursts per minute;
  * idle: the same for the long fill-only streams.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from stage3_ab import _ok_rows, kind_window  # noqa: E402

from csld.annotation import Segment  # noqa: E402
from csld.features import WhisperEncoder, streaming_encoder_features  # noqa: E402
from csld.frames import FRAME, to_segments, word_segments  # noqa: E402
from csld.models import HeadB, run_in_chunks  # noqa: E402
from csld.scoring import score  # noqa: E402
from csld.sources import arzen as arzen_audio  # noqa: E402

SR = 16_000


def pink(n: int, rng) -> np.ndarray:
    """Unit-RMS pink (1/f) noise, a stand-in for room tone and fan hum."""
    spec = np.fft.rfft(rng.normal(size=n))
    f = np.arange(len(spec), dtype=float)
    f[0] = 1.0
    x = np.fft.irfft(spec / np.sqrt(f), n)
    return x / np.sqrt(np.mean(x ** 2))


def fill(kind: str, seconds: float, rng) -> np.ndarray:
    """``silence`` or ``pink-<dB>``: pink noise at -<dB> dBFS RMS."""
    n = int(round(seconds * SR))
    if kind == "silence":
        return np.zeros(n, np.float32)
    level = 10 ** (-float(kind.split("-", 1)[1]) / 20)
    return (pink(n, rng) * level).astype(np.float32)


def build_streams(rows, words, fills, max_gap, idle, seed=0):
    rng = np.random.default_rng(seed)
    audio = dict(arzen_audio(rows))
    segs = {u: word_segments(g) for u, g in words.groupby("utt_id", sort=False)}
    streams = {}
    for rec, g in rows.sort_values("start").groupby("recording", sort=True):
        parts, ref, gaps, clips, t, prev_end = [], [], [], [], 0.0, None
        for r in g.itertuples():
            if r.utt_id not in audio:
                continue
            if prev_end is not None and r.start - prev_end > 0.01:
                kind = fills[len(gaps) % len(fills)]
                x = fill(kind, min(r.start - prev_end, max_gap), rng)
                parts.append(x)
                gaps.append((t, t + len(x) / SR, kind))
                t += len(x) / SR
            a = audio[r.utt_id]
            ref += [Segment(s.start + t, s.end + t, s.label) for s in segs.get(r.utt_id, [])]
            clips.append((t, t + len(a) / SR, r.utt_id))
            parts.append(a)
            t += len(a) / SR
            prev_end = r.end
        streams[rec] = dict(audio=np.concatenate(parts), ref=ref, gaps=gaps, clips=clips)
    for kind in fills:
        x = fill(kind, idle, rng)
        streams[f"idle-{kind}"] = dict(audio=x, ref=[], gaps=[(0.0, idle, kind)], clips=[], idle=True)
    speech_db = [20 * np.log10(np.sqrt(np.mean(a ** 2)) + 1e-12) for a in audio.values()]
    return streams, segs, float(np.median(speech_db))


def gap_stats(pred: np.ndarray, spans, edge_after=0.5, edge_before=0.25):
    """Per fill kind: seconds of gap, seconds labelled speech, same away from edges, bursts away from edges."""
    out = {}
    for t0, t1, kind in spans:
        a, b = int(round(t0 / FRAME)), min(int(round(t1 / FRAME)), len(pred))
        ia, ib = a + int(round(edge_after / FRAME)), b - int(round(edge_before / FRAME))
        o = out.setdefault(kind, dict(seconds=0.0, speech=0.0, inner_seconds=0.0, inner_speech=0.0, inner_bursts=0))
        sp = pred[a:b] > 0
        o["seconds"] += (b - a) * FRAME
        o["speech"] += sp.sum() * FRAME
        if ib > ia:
            inner = pred[ia:ib] > 0
            o["inner_seconds"] += (ib - ia) * FRAME
            o["inner_speech"] += inner.sum() * FRAME
            o["inner_bursts"] += int(np.count_nonzero(np.diff(np.concatenate(([0], inner.astype(int)))) == 1))
    return out


def _merge(acc, new):
    for kind, o in new.items():
        a = acc.setdefault(kind, {k: 0 for k in o})
        for k, v in o.items():
            a[k] += v


def _gap_summary(acc):
    return {kind: dict(seconds=round(o["seconds"], 1),
                       speech_share=o["speech"] / max(o["seconds"], 1e-9),
                       inner_speech_share=o["inner_speech"] / max(o["inner_seconds"], 1e-9),
                       bursts_per_min=60 * o["inner_bursts"] / max(o["inner_seconds"], 1e-9))
            for kind, o in acc.items()}


def score_streams(preds: dict[str, np.ndarray], streams: dict, segs: dict):
    """Score one system's frame classes (stream -> (T,) array) on the streams.

    Returns (report on the clip parts, gap summary, idle summary)."""
    clip_ref, clip_hyp, clip_dur, gaps, idle = {}, {}, {}, {}, {}
    for rec, st in streams.items():
        pr = preds[rec]
        if st.get("idle"):
            _merge(idle, gap_stats(pr, st["gaps"], 0.0, 0.0))
            continue
        for t0, t1, u in st["clips"]:
            i0, i1 = int(round(t0 / FRAME)), int(round(t1 / FRAME))
            clip_ref[u], clip_hyp[u], clip_dur[u] = segs.get(u, []), to_segments(pr[i0:i1]), t1 - t0
        _merge(gaps, gap_stats(pr, st["gaps"]))
    return score(clip_ref, clip_hyp, durations=clip_dur), _gap_summary(gaps), _gap_summary(idle)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("names", nargs="+")
    p.add_argument("--split", default="dev")
    p.add_argument("--fills", nargs="+", default=["silence", "pink-60", "pink-45", "pink-35"])
    p.add_argument("--max-gap", type=float, default=10.0)
    p.add_argument("--idle", type=float, default=120.0)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--batch", type=int, default=16, help="encoder windows per batch (raise on a GPU, e.g. 64)")
    p.add_argument("--alignments", default="data/alignments")
    p.add_argument("--manifests", default="data/manifests")
    a = p.parse_args()
    torch.set_num_threads(a.threads)

    rows, words = _ok_rows(a, [a.split])
    words = words[words.utt_id.isin(set(rows.utt_id))]
    streams, segs, speech_db = build_streams(rows, words, a.fills, a.max_gap, a.idle)
    total = sum(len(s["audio"]) for s in streams.values()) / SR / 3600
    gap_h = sum(t1 - t0 for s in streams.values() if not s.get("idle") for t0, t1, _ in s["gaps"]) / 3600
    print(f"{len(streams)} streams, {total:.2f} h, of which {gap_h:.2f} h inserted gaps; "
          f"median clip level {speech_db:.1f} dBFS", flush=True)

    infos = {n: json.load(open(f"results/stage3/{n}.json")) for n in a.names}
    enc = WhisperEncoder(device=a.device)
    preds = {n: {} for n in a.names}
    for window in sorted({kind_window(i["features"]) for i in infos.values()}):
        names = [n for n, i in infos.items() if kind_window(i["features"]) == window]
        nets = {}
        for n in names:
            nets[n] = HeadB()
            nets[n].load_state_dict(torch.load(f"data/models/{n}.pt", map_location="cpu"))
            nets[n].to(a.device).eval()
        for rec, st in streams.items():
            feats = streaming_encoder_features(st["audio"], enc, window=window, batch=a.batch)
            feats = torch.from_numpy(feats)[None].to(a.device)
            with torch.inference_mode():
                for n in names:
                    preds[n][rec] = run_in_chunks(nets[n], feats)[0].argmax(-1).cpu().numpy()
            print(f"  window {window:g} s: {rec} done", flush=True)

    out = {}
    for n in a.names:
        rep, gaps, idle = score_streams(preds[n], streams, segs)
        res = dict(clips=rep.metrics, clips_ler_ci=rep.bootstrap("ler"), gaps=gaps,
                   idle=idle, speech_level_dbfs=speech_db, max_gap_s=a.max_gap, idle_s=a.idle)
        out[n] = res
        m = res["clips"]
        print(f"\n== {n}\n  clips in streams: LER {100 * m['ler']:.2f} (missed {100 * m['missed']:.2f}, false alarm "
              f"{100 * m['false_alarm']:.2f}, wrong language {100 * m['confusion']:.2f}), switch F1 {m['switch_f1']:.3f}"
              f"   [per clip: LER {100 * infos[n]['dev']['ler']:.2f}]")
        for label, g in (("gaps between clips", res["gaps"]), (f"idle {a.idle:g} s", res["idle"])):
            print(f"  {label}:")
            for kind, o in g.items():
                print(f"    {kind:9s} {o['seconds'] / 60:6.1f} min: labelled speech {100 * o['speech_share']:5.1f}% "
                      f"(away from edges {100 * o['inner_speech_share']:5.1f}%), "
                      f"{o['bursts_per_min']:.1f} phantom bursts/min")
        Path("results/stage3").mkdir(parents=True, exist_ok=True)
        json.dump(res, open(f"results/stage3/stream_{n}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
