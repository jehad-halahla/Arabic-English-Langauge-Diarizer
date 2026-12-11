"""Frame labels and stage 3 models."""

import numpy as np
import pytest

from csld.annotation import Segment
from csld.frames import targets, to_segments


def test_targets_and_segments_round_trip():
    segs = [Segment(0.2, 0.6, "en"), Segment(0.6, 1.5, "ar"), Segment(2.0, 2.4, "en")]
    y = targets(segs, 130)
    assert y[:10].tolist() == [0] * 10
    assert y[10:30].tolist() == [2] * 20
    assert set(y[30:75]) == {1}
    assert to_segments(y) == segs


def test_to_segments_empty_and_offset():
    assert to_segments(np.zeros(5, dtype=int)) == []
    assert to_segments(np.array([1, 1, 0, 2]), offset=10) == [Segment(10.0, 10.04, "ar"), Segment(10.06, 10.08, "en")]


def test_stream_a_chunked_equals_whole():
    """The streaming model gives the same output fed in chunks as in one go."""
    torch = pytest.importorskip("torch")
    from csld.models import StreamA

    torch.manual_seed(0)
    net = StreamA(d=32).eval()
    mel = torch.randn(1, 200, 80)
    with torch.no_grad():
        whole, _ = net(mel)
        parts, state = [], None
        for i in range(0, 200, 20):  # 0.2 s chunks
            out, state = net(mel[:, i:i + 20], state)
            parts.append(out)
    assert torch.allclose(whole, torch.cat(parts, 1), atol=1e-5)


def test_run_in_chunks_equals_whole():
    """Feeding HeadB a long stream in chunks, state carried over, gives the output of one call."""
    torch = pytest.importorskip("torch")
    from csld.models import HeadB, run_in_chunks

    torch.manual_seed(0)
    head = HeadB(n_layers=3, dim=16, d=8).eval()
    x = torch.randn(1, 103, 3, 16)
    with torch.no_grad():
        whole, _ = head(x)
        assert torch.allclose(whole, run_in_chunks(head, x, chunk=10), atol=1e-5)


def test_head_b_shapes():
    torch = pytest.importorskip("torch")
    from csld.models import HeadB

    head = HeadB(n_layers=3, dim=16, d=8)
    out, h = head(torch.randn(2, 7, 3, 16))
    assert out.shape == (2, 7, 3)
