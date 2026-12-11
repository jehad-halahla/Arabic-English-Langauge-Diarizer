"""Stage 3 follow-up: several encoder window lengths, merged per frame by confidence.

Each run named on the command line is a HeadB trained on one streaming window
length (e.g. b_wbs_la0 for 2 s, b_wbs4_la0 for 4 s, b_wbs6_la0 for 6 s). Every
run labels the same 20 ms frames of the continuous dev streams built by
stage3_stream.py (clips joined per recording, with silence and noise gaps, plus
idle fill-only streams). Each run's per-frame log-probabilities are cached, then
merged for every combination of two or more runs:

  avg      mean of the windows' probabilities (nothing fitted)
  maxprob  per frame, the window whose top class is most probable wins
  minent   per frame, the window with the lowest entropy wins
  learned  logistic regression over all windows' log-probabilities

maxprob and minent first calibrate each head with a temperature. Dev already
picks each head's best epoch, so the fitted parts (temperatures, the learned
layer) are never scored on the streams they were fitted on: the streams are
split into two halves, fitted on one and scored on the other, then swapped.

  python experiments/stage3_fusion.py b_wbs_la0 b_wbs4_la0 b_wbs6_la0 --batch 64

Reports, per system: the clip scores inside the streams, speech labelled in the
gaps and idle streams, the encoder cost per 0.24 s step, and a paired bootstrap
against the first run named. Results go to results/stage3/fusion.json.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
from stage3_ab import _ok_rows, kind_window  # noqa: E402
from stage3_stream import build_streams, score_streams  # noqa: E402

from csld.features import WhisperEncoder, streaming_encoder_features  # noqa: E402
from csld.frames import FRAME, targets  # noqa: E402
from csld.models import HeadB, run_in_chunks  # noqa: E402
from csld.scoring import paired_bootstrap  # noqa: E402

HOP = 0.24
# encoder time per 0.24 s step on 1 CPU thread, one window at a time (DESIGN.md, measured in
# the cloud container); the heads and the merge cost almost nothing, and costs add up
COST_1T_MS = {2.0: 52, 4.0: 85, 6.0: 126}
METHODS = ("avg", "maxprob", "minent", "learned")
LP_FLOOR = -20.0  # log-probabilities are clipped here before the learned merge


def log_softmax(x: np.ndarray) -> np.ndarray:
    x = x - x.max(-1, keepdims=True)
    return x - np.log(np.exp(x).sum(-1, keepdims=True))


# ---------------------------------------------------------------- per-run log-probabilities

def run_logprobs(names, infos, streams, device, batch, cache: Path, tag: str):
    """name -> stream -> (T, 3) float32 log-probabilities for each 20 ms frame, cached per run."""
    n_frames = {rec: int(np.ceil(len(st["audio"]) / 320)) for rec, st in streams.items()}
    out, todo = {}, []
    for n in names:
        f = cache / f"{n}_{tag}.npz"
        if f.exists():
            z = np.load(f)
            if set(z.files) == set(streams) and all(len(z[r]) == n_frames[r] for r in streams):
                out[n] = {r: z[r] for r in z.files}
                print(f"{n}: cached log-probabilities", flush=True)
                continue
        todo.append(n)
    if not todo:
        return out
    enc = WhisperEncoder(device=device)
    for window in sorted({kind_window(infos[n]["features"]) for n in todo}):
        group = [n for n in todo if kind_window(infos[n]["features"]) == window]
        nets = {}
        for n in group:
            nets[n] = HeadB()
            nets[n].load_state_dict(torch.load(f"data/models/{n}.pt", map_location="cpu"))
            nets[n].to(device).eval()
        for rec, st in streams.items():
            feats = streaming_encoder_features(st["audio"], enc, window=window, batch=batch)
            x = torch.from_numpy(feats)[None].to(device)
            with torch.inference_mode():
                for n in group:
                    k = int(round(infos[n]["lookahead_s"] / FRAME))
                    lp = F.log_softmax(run_in_chunks(nets[n], x)[0].float(), -1).cpu().numpy()
                    if k:  # the head emits frame t - k at output t: shift back, repeat the last row
                        lp = np.concatenate([lp[k:], np.repeat(lp[-1:], k, 0)])
                    out.setdefault(n, {})[rec] = lp.astype(np.float32)
            del x
            print(f"  window {window:g} s: {rec} done", flush=True)
        for n in group:
            np.savez(cache / f"{n}_{tag}.npz", **out[n])
    return out


# ---------------------------------------------------------------- merges

def fit_temperature(lp: np.ndarray, y: np.ndarray) -> float:
    """Temperature T minimizing the cross-entropy of softmax(lp / T) on frames with labels y."""
    x, t = torch.from_numpy(lp), torch.from_numpy(y)
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.5, max_iter=100, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(x / log_t.exp(), t)
        loss.backward()
        return loss

    opt.step(closure)
    return float(log_t.detach().exp())


def fit_learned(lps: list[np.ndarray], y: np.ndarray, l2: float = 1e-4) -> tuple[np.ndarray, np.ndarray]:
    """Logistic regression from all windows' log-probabilities to the class: (weight (3, 3W), bias (3,))."""
    x = torch.from_numpy(np.maximum(np.concatenate(lps, 1), LP_FLOOR))
    t = torch.from_numpy(y)
    lin = torch.nn.Linear(x.shape[1], 3)
    torch.nn.init.zeros_(lin.weight)
    torch.nn.init.zeros_(lin.bias)
    opt = torch.optim.LBFGS(lin.parameters(), max_iter=200, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(lin(x), t) + l2 * lin.weight.pow(2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return lin.weight.detach().numpy().copy(), lin.bias.detach().numpy().copy()


def merge(method: str, lps: list[np.ndarray], fit: dict | None = None) -> np.ndarray:
    """(T,) frame classes from the windows' (T, 3) log-probabilities."""
    if method == "single":
        return lps[0].argmax(-1)
    if method == "avg":
        return np.mean([np.exp(lp) for lp in lps], 0).argmax(-1)
    if method == "learned":
        w, b = fit["learned"]
        return (np.maximum(np.concatenate(lps, 1), LP_FLOOR) @ w.T + b).argmax(-1)
    cal = np.stack([log_softmax(lp / t) for lp, t in zip(lps, fit["temps"])])  # (W, T, 3)
    if method == "maxprob":
        pick = cal.max(-1).argmax(0)
    elif method == "minent":
        pick = (-(np.exp(cal) * cal).sum(-1)).argmin(0)
    else:
        raise ValueError(method)
    return cal[pick, np.arange(cal.shape[1])].argmax(-1)


def folds(streams: dict) -> list[list[str]]:
    """Two halves of the streams, balanced by length; idle streams alternate."""
    halves, size = [[], []], [0, 0]
    recs = sorted((r for r in streams if not streams[r].get("idle")), key=lambda r: -len(streams[r]["audio"]))
    for r in recs:
        i = int(size[1] < size[0])
        halves[i].append(r)
        size[i] += len(streams[r]["audio"])
    for i, r in enumerate(sorted(r for r in streams if streams[r].get("idle"))):
        halves[i % 2].append(r)
    return halves


# ---------------------------------------------------------------- main

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("names", nargs="+", help="runs, one per window length; the first is the reference for comparisons")
    p.add_argument("--split", default="dev")
    p.add_argument("--fills", nargs="+", default=["silence", "pink-60", "pink-45", "pink-35"])
    p.add_argument("--max-gap", type=float, default=10.0)
    p.add_argument("--idle", type=float, default=120.0)
    p.add_argument("--recordings", type=int, help="use only this many recordings (for a quick test)")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--batch", type=int, default=16, help="encoder windows per batch (raise on a GPU, e.g. 64)")
    p.add_argument("--cache", default="data/fusion_cache")
    p.add_argument("--alignments", default="data/alignments")
    p.add_argument("--manifests", default="data/manifests")
    p.add_argument("--out", default="results/stage3/fusion.json")
    a = p.parse_args()
    torch.set_num_threads(a.threads)

    rows, words = _ok_rows(a, [a.split])
    if a.recordings:
        rows = rows[rows.recording.isin(sorted(rows.recording.unique())[:a.recordings])]
    words = words[words.utt_id.isin(set(rows.utt_id))]
    streams, segs, speech_db = build_streams(rows, words, a.fills, a.max_gap, a.idle)
    print(f"{len(streams)} streams, {sum(len(s['audio']) for s in streams.values()) / 16000 / 3600:.2f} h", flush=True)

    infos = {n: json.load(open(f"results/stage3/{n}.json")) for n in a.names}
    windows = {n: kind_window(infos[n]["features"]) for n in a.names}
    tag = f"{a.split}-gap{a.max_gap:g}-idle{a.idle:g}-{'_'.join(a.fills)}" + (f"-rec{a.recordings}" if a.recordings else "")
    cache = Path(a.cache)
    cache.mkdir(parents=True, exist_ok=True)
    lps = run_logprobs(a.names, infos, streams, a.device, a.batch, cache, tag)
    labels = {rec: targets(st["ref"], len(lps[a.names[0]][rec])) for rec, st in streams.items()}

    halves = folds(streams)
    print(f"folds: {[len(h) for h in halves]} streams", flush=True)

    systems = [((n,), "single") for n in a.names]
    for size in range(2, len(a.names) + 1):
        for combo in itertools.combinations(a.names, size):
            systems += [(combo, m) for m in METHODS]

    # fitted parts, per fold: temperatures per run, learned merge per combination
    fits = []
    for half in halves:
        y = np.concatenate([labels[r] for r in half])
        temps = {n: fit_temperature(np.concatenate([lps[n][r] for r in half]), y) for n in a.names}
        learned = {combo: fit_learned([np.concatenate([lps[n][r] for r in half]) for n in combo], y)
                   for combo, m in systems if m == "learned"}
        fits.append(dict(temps=temps, learned=learned))
        print(f"temperatures on a half: " + ", ".join(f"{n} {t:.2f}" for n, t in temps.items()), flush=True)

    results, reports = [], {}
    for combo, method in systems:
        preds = {}
        for i, half in enumerate(halves):
            other = fits[1 - i]  # scored on this half, fitted on the other
            fit = dict(temps=[other["temps"][n] for n in combo], learned=other["learned"].get(combo))
            for r in half:
                preds[r] = merge(method, [lps[n][r] for n in combo], fit)
        rep, gaps, idle = score_streams(preds, streams, segs)
        key = "+".join(f"{windows[n]:g}s" for n in combo) + ("" if method == "single" else f" {method}")
        reports[key] = rep
        cost = sum(COST_1T_MS.get(windows[n], float("nan")) for n in combo)
        results.append(dict(system=key, runs=list(combo), windows_s=[windows[n] for n in combo], method=method,
                            clips=rep.metrics, clips_ler_ci=rep.bootstrap("ler"), gaps=gaps, idle=idle,
                            cost_ms_per_step_1thread=cost, rtf_1thread=cost / 1000 / HOP))

    ref_key = results[0]["system"]
    for res in results[1:]:
        res["vs_" + ref_key] = {m: dict(zip(("diff", "ci_low", "ci_high", "p_lower"),
                                            paired_bootstrap(reports[ref_key], reports[res["system"]], m)))
                                for m in ("ler", "confusion", "switch_f1")}

    print(f"\nclip scores inside the streams; 'gap speech' is the share of -35 dBFS noise gaps labelled speech away "
          f"from edges; d LER is the paired difference from {ref_key}\n")
    print(f"{'system':22s} {'LER (95% CI)':>20s} {'missed':>7s} {'f.a.':>6s} {'wrong':>6s} {'sw F1':>6s} "
          f"{'gap sp.':>8s} {'RTF 1t':>7s} {'d LER (95% CI)':>22s}")
    for res in results:
        m, (lo, hi) = res["clips"], res["clips_ler_ci"]
        gap = res["gaps"].get("pink-35", {}).get("inner_speech_share", float("nan"))
        d = res.get("vs_" + ref_key, {}).get("ler")
        dtxt = f"{100 * d['diff']:+.2f} ({100 * d['ci_low']:+.2f}, {100 * d['ci_high']:+.2f})" if d else ""
        print(f"{res['system']:22s} {100 * m['ler']:6.2f} ({100 * lo:5.2f}-{100 * hi:5.2f}) {100 * m['missed']:7.2f} "
              f"{100 * m['false_alarm']:6.2f} {100 * m['confusion']:6.2f} {m['switch_f1']:6.3f} {100 * gap:7.2f}% "
              f"{res['rtf_1thread']:7.2f} {dtxt:>22s}")

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(dict(streams=len(streams), folds=halves, speech_level_dbfs=speech_db, max_gap_s=a.max_gap, idle_s=a.idle,
                   temperatures=[f["temps"] for f in fits], systems=results), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
