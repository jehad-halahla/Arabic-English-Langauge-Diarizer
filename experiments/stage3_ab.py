"""Stage 3, first experiment: small streaming model (A) vs Whisper encoder + head (B).

Trained on ArzEn train and scored on ArzEn dev, against labels from the forced
aligner (silver labels; v1's hand labels are not available).

  # 1. features (needs data/alignments/arzen from `python -m csld align arzen`)
  python experiments/stage3_ab.py prep --kinds mel wb wbs

  # 2. train + score + time each variant
  python experiments/stage3_ab.py run --model a --lookahead 0.2
  python experiments/stage3_ab.py run --model b --features wbs

Kinds of features:
  mel  log-mel, for model A
  wb   Whisper-base encoder layers 2/4/6 over the whole utterance (offline: sees the future)
  wbs  the same, computed as a live stream would: 2 s windows every 0.24 s, 0.24 s lookahead
  wbsN the same with N-second windows (e.g. wbs4)

Results go to results/stage3/<name>.json, weights to data/models/<name>.pt.
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from csld import baselines
from csld.features import WhisperEncoder, log_mel, streaming_encoder_features
from csld.frames import FRAME, targets, word_segments
from csld.models import HeadB, StreamA, n_params
from csld.scoring import score
from csld.sources import arzen as arzen_audio, read_alignments
from csld.train import evaluate, load_examples, train


def kind_window(kind: str) -> float:
    """Encoder window in seconds of a streaming feature kind: wbs -> 2, wbs4 -> 4."""
    if not kind.startswith("wbs"):
        raise ValueError(f"{kind} is not a streaming encoder kind")
    return float(kind[3:] or 2)


def _ok_rows(a, splits):
    utts, words = read_alignments(a.alignments, "arzen")
    m = pd.read_parquet(Path(a.manifests) / "arzen.parquet")
    ok = utts[utts.status == "ok"][["utt_id", "duration"]].merge(m.drop(columns="duration"), on="utt_id")
    return ok[ok.split.isin(splits)], words


def prep(a):
    torch.set_num_threads(a.threads)
    rows, _ = _ok_rows(a, a.splits)
    store = Path(a.store)
    for k in a.kinds:
        (store / k).mkdir(parents=True, exist_ok=True)
    todo = rows[[not all((store / k / f"{u}.npy").exists() for k in a.kinds) for u in rows.utt_id]]
    if a.limit:
        todo = todo.groupby("split").head(a.limit)
    print(f"{len(todo)} utterances to prepare ({len(rows) - len(todo)} done)", flush=True)
    enc = WhisperEncoder(device=a.device) if any(k.startswith("wb") for k in a.kinds) else None
    t0, audio_s = time.time(), 0.0
    for i, (utt, audio) in enumerate(arzen_audio(todo)):
        audio_s += len(audio) / 16000
        feats = {}
        if "mel" in a.kinds:
            feats["mel"] = log_mel(audio)
        if "wb" in a.kinds:
            feats["wb"] = enc(log_mel(audio, whisper_clamp=True))
        for k in a.kinds:
            if k.startswith("wbs"):
                feats[k] = streaming_encoder_features(audio, enc, window=kind_window(k), batch=a.batch)
        for k, x in feats.items():
            np.save(store / k / f"{utt}.npy", x.astype(np.float16))
        if (i + 1) % 250 == 0:
            el = time.time() - t0
            print(f"{i + 1} done, {audio_s / 3600:.2f} h in {el / 60:.1f} min", flush=True)


# ---------------------------------------------------------------- speed of a live stream

def stream_speed_a(model, k, seconds=60.0, chunk=0.1, threads=1):
    torch.set_num_threads(threads)
    model.eval()
    audio = np.random.default_rng(0).normal(0, 0.05, int(seconds * 16000)).astype(np.float32)
    step = int(chunk * 16000)
    times, state = [], None
    with torch.inference_mode():
        for i in range(0, len(audio) - step + 1, step):
            t = time.perf_counter()
            mel = torch.from_numpy(log_mel(audio[i:i + step]))[None]
            _, state = model(mel, state)
            times.append(time.perf_counter() - t)
    times = np.array(times[5:])
    return dict(threads=threads, chunk_s=chunk, rtf=float(times.mean() / chunk),
                compute_p95_ms=float(1000 * np.quantile(times, 0.95)),
                latency_s=float(chunk + k * FRAME + np.quantile(times, 0.95)))


def stream_speed_b(head, enc, seconds=60.0, window=2.0, hop=0.24, lookahead=0.24, threads=1, device="cpu"):
    torch.set_num_threads(threads)
    head.to(device).eval()
    audio = np.random.default_rng(0).normal(0, 0.05, int(seconds * 16000)).astype(np.float32)
    w, h = int(window * 16000), int(hop * 16000)
    times, state = [], None
    with torch.inference_mode():
        for end in range(w, len(audio) + 1, h):
            t = time.perf_counter()
            f = enc(log_mel(audio[end - w:end], whisper_clamp=True))
            n = int(round(hop / FRAME))
            la = int(round(lookahead / FRAME))
            x = torch.from_numpy(f[len(f) - la - n:len(f) - la])[None].to(device)
            _, state = head(x, state)
            if device != "cpu":
                torch.cuda.synchronize()
            times.append(time.perf_counter() - t)
    times = np.array(times[2:])
    return dict(device=device, threads=threads, window_s=window, hop_s=hop, rtf=float(times.mean() / hop),
                compute_p95_ms=float(1000 * np.quantile(times, 0.95)),
                latency_s=float(hop + lookahead + np.quantile(times, 0.95)))


# ---------------------------------------------------------------- train + score

def run(a):
    torch.set_num_threads(a.threads)
    kind = "mel" if a.model == "a" else a.features
    k = int(round(a.lookahead / FRAME))
    name = a.name or (f"a_la{a.lookahead:g}" if a.model == "a" else f"b_{kind}_la{a.lookahead:g}")
    rows, words = _ok_rows(a, ["train", "dev"])
    have = {p.stem for p in (Path(a.store) / kind).glob("*.npy")}
    rows = rows[rows.utt_id.isin(have)]
    words = words[words.utt_id.isin(set(rows.utt_id))]
    segs = {u: word_segments(g) for u, g in words.groupby("utt_id", sort=False)}
    dur = dict(zip(rows.utt_id, rows.duration))
    labels = {u: targets(segs.get(u, []), math.ceil(d / FRAME) + 2) for u, d in dur.items()}
    refs = {u: segs.get(u, []) for u in dur}
    ids = {s: list(rows.utt_id[rows.split == s]) for s in ("train", "dev")}
    tr = load_examples(a.store, kind, ids["train"], labels, dur)
    dv = load_examples(a.store, kind, ids["dev"], labels, dur)
    print(f"{name}: train {len(tr)} utts ({sum(dur[u] for u in ids['train']) / 3600:.2f} h), "
          f"dev {len(dv)} utts ({sum(dur[u] for u in ids['dev']) / 3600:.2f} h)", flush=True)

    net = StreamA() if a.model == "a" else HeadB(n_layers=dv[0].x.shape[1], dim=dv[0].x.shape[2])
    print(f"trainable parameters: {n_params(net):,}", flush=True)
    t0 = time.time()
    state, hist = train(net, tr, dv, refs, kind, k, epochs=a.epochs, lr=a.lr, budget=a.budget, device=a.device,
                        log=lambda s: print(s, flush=True))
    train_min = (time.time() - t0) / 60
    net.load_state_dict(state)
    rep = evaluate(net, dv, refs, kind, k, a.device)
    base = score({u: refs[u] for u in ids["dev"]}, baselines.constant_on_reference_speech(
        {u: refs[u] for u in ids["dev"]}, "ar"), durations={u: dur[u] for u in ids["dev"]})
    print(f"\n== {name} on ArzEn dev (silver labels)\n{rep.summary()}")
    print(f"\n== all-Arabic baseline\n{base.summary(ci=False)}")

    # speed is always measured on the CPU (the deployment floor), and also on the GPU when there is one
    net.to("cpu")
    if a.model == "a":
        speed = [stream_speed_a(net, k, threads=t) for t in (1, 4)]
    else:
        window = kind_window(kind) if kind.startswith("wbs") else 2.0
        enc = WhisperEncoder()
        speed = [stream_speed_b(net, enc, window=window, threads=t) for t in (1, 4)]
        if a.device != "cpu":
            speed.append(stream_speed_b(net, WhisperEncoder(device=a.device), window=window, device=a.device))
    for s in speed:
        print(f"stream speed: {s}")

    out = Path("results/stage3")
    out.mkdir(parents=True, exist_ok=True)
    lo, hi = rep.bootstrap("ler")
    weights = (torch.softmax(net.layer_weights, 0).tolist() if a.model == "b" else None)
    json.dump(dict(name=name, model=a.model, features=kind, lookahead_s=a.lookahead, params=n_params(net),
                   epochs=a.epochs, train_minutes=round(train_min, 1), dev=rep.metrics, dev_ler_ci=[lo, hi],
                   baseline_all_ar=base.metrics, speed=speed, layer_weights=weights, history=hist),
              open(out / f"{name}.json", "w"), indent=1)
    Path("data/models").mkdir(parents=True, exist_ok=True)
    torch.save(state, f"data/models/{name}.pt")


def compare(a):
    """Paired bootstrap between saved runs, on the same dev clips."""
    from csld.scoring import paired_bootstrap

    torch.set_num_threads(a.threads)
    rows, words = _ok_rows(a, ["dev"])
    words = words[words.utt_id.isin(set(rows.utt_id))]
    segs = {u: word_segments(g) for u, g in words.groupby("utt_id", sort=False)}
    dur = dict(zip(rows.utt_id, rows.duration))
    labels = {u: targets(segs.get(u, []), math.ceil(d / FRAME) + 2) for u, d in dur.items()}
    refs = {u: segs.get(u, []) for u in dur}
    reports = {}
    for name in a.names:
        info = json.load(open(f"results/stage3/{name}.json"))
        kind, k = info["features"], int(round(info["lookahead_s"] / FRAME))
        ex = load_examples(a.store, kind, list(rows.utt_id), labels, dur)
        net = StreamA() if info["model"] == "a" else HeadB(n_layers=ex[0].x.shape[1], dim=ex[0].x.shape[2])
        net.load_state_dict(torch.load(f"data/models/{name}.pt", map_location="cpu"))
        net.to(a.device)
        reports[name] = evaluate(net, ex, refs, kind, k, a.device)
        for c in a.collars:
            m = evaluate(net, ex, refs, kind, k, a.device, collar=c).metrics
            print(f"{name}  collar {c:.2f} s: LER {100 * m['ler']:.2f}  missed {100 * m['missed']:.2f}  "
                  f"false alarm {100 * m['false_alarm']:.2f}  wrong language {100 * m['confusion']:.2f}")
    for i, x in enumerate(a.names):
        for y in a.names[i + 1:]:
            for metric in ("ler", "confusion", "en_f1", "switch_f1"):
                d, lo, hi, p_lower = paired_bootstrap(reports[x], reports[y], metric)
                print(f"{y} minus {x}  {metric:10s} {100 * d:+6.2f} points  (95% CI {100 * lo:+.2f} to {100 * hi:+.2f})")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--alignments", default="data/alignments")
    p.add_argument("--manifests", default="data/manifests")
    p.add_argument("--store", default="data/features")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu",
                   help="cuda or cpu (default: cuda when available)")
    sub = p.add_subparsers(dest="cmd", required=True)
    pr = sub.add_parser("prep")
    pr.add_argument("--kinds", nargs="+", default=["mel", "wb", "wbs"])
    pr.add_argument("--splits", nargs="+", default=["train", "dev"])
    pr.add_argument("--limit", type=int, help="at most this many utterances per split (for a quick test)")
    pr.add_argument("--threads", type=int, default=4)
    pr.add_argument("--batch", type=int, default=16, help="encoder windows per batch (raise on a GPU, e.g. 64)")
    r = sub.add_parser("run")
    r.add_argument("--model", choices=["a", "b"], required=True)
    r.add_argument("--features", default="wbs", help="for model b: wb (offline) or wbs (streaming)")
    r.add_argument("--lookahead", type=float, default=0.0, help="seconds the model may wait for future audio")
    r.add_argument("--epochs", type=int, default=15)
    r.add_argument("--lr", type=float, default=2e-3)
    r.add_argument("--budget", type=int, default=20_000, help="padded label frames per batch")
    r.add_argument("--threads", type=int, default=4)
    r.add_argument("--name")
    c = sub.add_parser("compare")
    c.add_argument("names", nargs="+", help="run names, as in results/stage3/<name>.json")
    c.add_argument("--threads", type=int, default=4)
    c.add_argument("--collars", type=float, nargs="*", default=[],
                   help="also score ignoring frames this close (s) to a reference boundary")
    a = p.parse_args()
    {"prep": prep, "run": run, "compare": compare}[a.cmd](a)


if __name__ == "__main__":
    main()
