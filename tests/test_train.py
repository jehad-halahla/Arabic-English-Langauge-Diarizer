"""A tiny end-to-end training run, to catch schedule and shape bugs."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from csld.annotation import Segment  # noqa: E402
from csld.models import HeadB, StreamA  # noqa: E402
from csld.train import Example, train  # noqa: E402


def _examples(kind, n=60, seed=0):
    rng = np.random.default_rng(seed)
    out, refs = [], {}
    for i in range(n):
        n20 = int(rng.integers(20, 60))
        y = np.zeros(n20, dtype=np.int64)
        y[5:n20 // 2] = 1
        y[n20 // 2:n20 - 3] = 2
        x = rng.normal(size=(2 * n20, 8) if kind == "mel" else (n20, 2, 8)).astype(np.float16)
        out.append(Example(f"u{i}", x, y, n20 * 0.02))
        refs[f"u{i}"] = [Segment(0.1, n20 // 2 * 0.02, "ar"), Segment(n20 // 2 * 0.02, (n20 - 3) * 0.02, "en")]
    return out, refs


@pytest.mark.parametrize("kind", ["mel", "feat"])
def test_train_runs_every_epoch(kind):
    ex, refs = _examples(kind)
    net = StreamA(n_mels=8, d=16) if kind == "mel" else HeadB(n_layers=2, dim=8, d=16)
    # a small budget makes many batches whose count varies with the per-epoch shuffle
    state, hist = train(net, ex, ex, refs, kind, k=2, epochs=6, budget=130, log=lambda s: None)
    assert len(hist) == 6 and state is not None
