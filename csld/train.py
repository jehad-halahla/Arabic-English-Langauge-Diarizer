"""Training and evaluation for the stage 3 models (CPU or GPU).

Features live in a store, one ``.npy`` file per utterance and kind:
``<store>/<kind>/<utt_id>.npy``. Kinds: ``mel`` (T10 x 80 log-mel, for
``StreamA``) and encoder features (T20 x layers x dim, for ``HeadB``).
Labels come from the alignment tables (``csld.frames``).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .frames import to_segments
from .scoring import Report, score

MEL_PAD = -1.5  # log-mel value of digital silence after Whisper scaling: (log10(1e-10) + 4) / 4


@dataclass
class Example:
    utt: str
    x: np.ndarray  # features (memory-mapped)
    y: np.ndarray  # (T20,) int64 frame classes
    duration: float


def load_examples(store: str | Path, kind: str, utts: list[str], labels: dict[str, np.ndarray],
                  durations: dict[str, float]) -> list[Example]:
    out = []
    for u in utts:
        x = np.load(Path(store) / kind / f"{u}.npy", mmap_mode="r")
        n20 = (len(x) + 1) // 2 if kind == "mel" else len(x)
        y = labels[u]
        y = np.pad(y, (0, max(0, n20 - len(y))))[:n20]
        out.append(Example(u, x, y, durations[u]))
    return out


def _batches(examples: list[Example], budget: int, rng: np.random.Generator | None) -> list[list[int]]:
    """Group utterances of similar length; each batch has at most ``budget`` padded label frames."""
    lens = np.array([len(e.y) for e in examples], dtype=float)
    if rng is not None:
        lens = lens * rng.uniform(0.9, 1.1, len(lens))
    order = np.argsort(lens)
    batches, cur, longest = [], [], 0
    for i in order:
        n = len(examples[i].y)
        if cur and max(longest, n) * (len(cur) + 1) > budget:
            batches.append(cur)
            cur, longest = [], 0
        cur.append(int(i))
        longest = max(longest, n)
    if cur:
        batches.append(cur)
    if rng is not None:
        rng.shuffle(batches)
    return batches


def _collate(examples: list[Example], kind: str, k: int):
    """Pad a batch. Inputs get k extra frames at the end so the model can emit
    the last k labels (it lags k frames behind the audio)."""
    n20 = max(len(e.y) for e in examples)
    Y = torch.full((len(examples), n20), -100, dtype=torch.long)
    for i, e in enumerate(examples):
        Y[i, :len(e.y)] = torch.from_numpy(e.y)
    if kind == "mel":
        T = 2 * (n20 + k)
        X = torch.full((len(examples), T, examples[0].x.shape[1]), MEL_PAD)
        for i, e in enumerate(examples):
            X[i, :len(e.x)] = torch.from_numpy(np.asarray(e.x, dtype=np.float32))
    else:
        T = n20 + k
        X = torch.zeros((len(examples), T) + tuple(examples[0].x.shape[1:]))
        for i, e in enumerate(examples):
            X[i, :len(e.x)] = torch.from_numpy(np.asarray(e.x, dtype=np.float32))
    return X, Y


def _logits(model, X, k: int, n20: int):
    out = model(X)[0]
    return out[:, k:k + n20]


def predict(model, examples: list[Example], kind: str, k: int, device: str = "cpu",
            budget: int = 40_000) -> dict[str, np.ndarray]:
    model.eval()
    preds = {}
    with torch.inference_mode():
        for b in _batches(examples, budget, None):
            ex = [examples[i] for i in b]
            X, Y = _collate(ex, kind, k)
            lab = _logits(model, X.to(device), k, Y.shape[1]).argmax(-1).cpu().numpy()
            for e, row in zip(ex, lab):
                preds[e.utt] = row[:len(e.y)]
    return preds


def evaluate(model, examples: list[Example], refs: dict, kind: str, k: int, device: str = "cpu",
             collar: float = 0.0) -> Report:
    preds = predict(model, examples, kind, k, device)
    hyp = {u: to_segments(p) for u, p in preds.items()}
    return score({e.utt: refs[e.utt] for e in examples}, hyp, durations={e.utt: e.duration for e in examples},
                 collar=collar)


def train(model, train_ex: list[Example], dev_ex: list[Example], dev_refs: dict, kind: str, k: int, *,
          epochs: int = 15, lr: float = 1e-3, budget: int = 20_000, device: str = "cpu", seed: int = 0,
          log=print) -> tuple[dict, list[dict]]:
    """Train with AdamW and a one-cycle schedule; keep the epoch with the lowest dev LER."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    # batching is shuffled per epoch, so the batch count varies: plan every epoch up front
    plan = [_batches(train_ex, budget, rng) for _ in range(epochs)]
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=sum(map(len, plan)), pct_start=0.1)
    best, best_state, history = np.inf, None, []
    for ep in range(epochs):
        model.train()
        t0, total, count = time.time(), 0.0, 0
        for b in plan[ep]:
            X, Y = _collate([train_ex[i] for i in b], kind, k)
            X, Y = X.to(device), Y.to(device)
            logits = _logits(model, X, k, Y.shape[1])
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), Y.reshape(-1), ignore_index=-100)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            n = int((Y != -100).sum())
            total, count = total + loss.item() * n, count + n
        m = evaluate(model, dev_ex, dev_refs, kind, k, device).metrics
        history.append(dict(epoch=ep + 1, loss=total / count, **{key: m[key] for key in
                       ("ler", "missed", "false_alarm", "confusion", "bac", "en_f1", "switch_f1")}))
        log(f"epoch {ep + 1:2d}  loss {total / count:.4f}  dev LER {100 * m['ler']:.2f}  "
            f"conf {100 * m['confusion']:.2f}  en F1 {100 * m['en_f1']:.1f}  switch F1 {100 * m['switch_f1']:.1f}  "
            f"({time.time() - t0:.0f}s)")
        if m["ler"] < best:
            best = m["ler"]
            best_state = {key: v.detach().cpu().clone() for key, v in model.state_dict().items()}
    return best_state, history
