"""Tests for the CTC aligner's pure-numpy parts (no model needed)."""

import itertools

import numpy as np
import pytest

from csld.align import AlignedWord, ctc_align, language_segments, word_tokens


def _collapse(symbols, blank=0):
    out, prev = [], None
    for s in symbols:
        if s != prev and s != blank:
            out.append(s)
        prev = s
    return out


def _allowed(tokens, optional):
    """Every token sequence a path may spell: optional tokens kept or dropped."""
    seqs = set()
    for keep in itertools.product(*[(True, False) if o else (True,) for o in optional]):
        seqs.add(tuple(t for t, k in zip(tokens, keep) if k))
    return seqs


def _brute_best(lp, tokens, optional, blank=0):
    allowed = _allowed(tokens, optional)
    best = -np.inf
    for seq in itertools.product(range(lp.shape[1]), repeat=lp.shape[0]):
        if tuple(_collapse(seq, blank)) in allowed:
            best = max(best, lp[np.arange(len(seq)), seq].sum())
    return best


def _check_path(path, tokens, optional):
    """The path visits tokens in order, never skips a required one, and
    separates repeated symbols with a blank."""
    order = [k for k, g in itertools.groupby(path) if k >= 0]
    assert order == sorted(set(order))
    assert {i for i, o in enumerate(optional) if not o} <= set(order)
    for t in range(1, len(path)):
        a, b = path[t - 1], path[t]
        if a >= 0 and b >= 0 and a != b:
            assert tokens[a] != tokens[b]


@pytest.mark.parametrize("seed", range(60))
def test_viterbi_matches_brute_force(seed):
    rng = np.random.default_rng(seed)
    T, V = 7, 3
    L = int(rng.integers(1, 5))
    tokens = list(rng.integers(1, V, size=L))
    optional = [bool(rng.random() < 0.4) for _ in range(L)]
    for i in range(1, L):  # no two adjacent optional tokens
        if optional[i] and optional[i - 1]:
            optional[i] = False
    lp = np.log(rng.dirichlet(np.ones(V), size=T))
    best = _brute_best(lp, tokens, optional)
    path = ctc_align(lp, tokens, 0, optional)
    if not np.isfinite(best):
        assert path is None
        return
    assert path is not None
    _check_path(path, tokens, optional)
    syms = np.where(path >= 0, np.asarray(tokens)[np.maximum(path, 0)], 0)
    assert lp[np.arange(T), syms].sum() == pytest.approx(best)


def test_too_short_audio():
    lp = np.log(np.full((2, 3), 1 / 3))
    assert ctc_align(lp, [1, 1], 0) is None  # needs at least 3 frames: 1, blank, 1


def test_optional_token_is_skipped_when_unlikely():
    # frames: a a blank b b ; the optional wildcard (id 3) is never likely
    p = np.full((5, 4), 0.01)
    for t, s in enumerate([1, 1, 0, 2, 2]):
        p[t, s] = 0.97
    lp = np.log(p)
    path = ctc_align(lp, [1, 3, 2], 0, [False, True, False])
    assert list(path) == [0, 0, -1, 2, 2]


def test_word_tokens_wildcards():
    vocab = {"a": 4, "b": 5}
    assert word_tokens("ab", vocab, 9) == [4, 5]
    assert word_tokens("a12b", vocab, 9) == [4, 9, 5]  # a run of unknowns is one wildcard
    assert word_tokens("2020", vocab, 9) == [9]


def test_language_segments():
    w = [AlignedWord("x", "ar", 0.0, 0.5, 0), AlignedWord("y", "ar", 0.6, 1.0, 0),
         AlignedWord("z", "en", 1.0, 1.4, 0), AlignedWord("q", "en", 2.0, 2.2, 0),
         AlignedWord("1", None, 2.3, 2.4, 0)]
    segs = language_segments(w, offset=10)
    assert [(s.start, s.end, s.label) for s in segs] == [
        (10.0, 11.0, "ar"), (11.0, 11.4, "en"), (12.0, 12.2, "en")]
