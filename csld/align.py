"""Word timings for code-switched transcripts with the MMS multilingual forced aligner.

This runs offline, once, to turn (audio, transcript) pairs into frame labels for
training and testing. It is not part of the deployed model.

Pipeline for one utterance:
1. ``csld.text.tag_words`` splits the transcript into words, each tagged ar / en
   by its script.
2. Each word is romanized with uroman (Arabic script -> Latin letters), the input
   the MMS aligner was trained on, so Arabic and English words align in one pass.
3. The wav2vec2 CTC model gives per-frame letter log-probabilities (20 ms frames).
4. ``ctc_align`` (Viterbi over the CTC graph, numpy) finds each word's frames.
5. ``language_segments`` merges words into ar / en segments.

Characters the model has no letter for (digits, symbols) become a wildcard
token that matches any letter, so a word is never dropped.

Needs the ``align`` extra: torch, transformers, soundfile, uroman.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .annotation import Segment
from .text import Word, resolve_neutral, tag_words

MODEL_ID = "MahmoudAshraf/mms-300m-1130-forced-aligner"
SAMPLE_RATE = 16_000
FRAME = 0.02  # seconds per model output frame (wav2vec2 stride 320 samples)


@dataclass(frozen=True)
class AlignedWord:
    text: str
    lang: str | None
    start: float
    end: float
    score: float  # mean per-frame log-probability of the word's letters (0 is best)


# ---------------------------------------------------------------- CTC Viterbi

def ctc_align(log_probs: np.ndarray, tokens: list[int], blank: int = 0,
              optional: list[bool] | None = None) -> np.ndarray | None:
    """Best CTC path for ``tokens`` through ``log_probs`` (T x V).

    ``optional`` marks tokens the path may skip (used for wildcard "filler"
    tokens between words); two optional tokens must not be adjacent.
    Returns, for each frame, the index into ``tokens`` it emits, or -1 for blank.
    Returns None if the audio is too short for the token sequence.
    """
    T = log_probs.shape[0]
    L = len(tokens)
    if L == 0:
        return np.full(T, -1)
    tok = np.asarray(tokens)
    opt = np.zeros(L, bool) if optional is None else np.asarray(optional, bool)
    S = 2 * L + 1
    ext = np.full(S, blank)
    ext[1::2] = tok
    states = np.arange(S)
    # predecessor offsets: 0 stay, 1 next state, 2-4 skips
    m2 = np.zeros(S, bool)
    m2[3::2] = tok[1:] != tok[:-1]  # token after a different token, no blank between
    m2[2::2] = opt  # blank after an optional token, from the blank before it
    m3 = np.zeros(S, bool)
    m3[2::2] = opt  # blank after an optional token, from the token before it
    m3[3::2] = opt[:-1]  # token after an optional token, from the blank before it
    m4 = np.zeros(S, bool)
    if L >= 3:
        m4[5::2] = opt[1:-1] & (tok[2:] != tok[:-2])  # token to token over a skipped optional one
    masks = [None, None, m2, m3, m4]

    neg = -np.inf
    alpha = np.full(S, neg)
    first = [0, 1] + ([2] if opt[0] else []) + ([3] if opt[0] and L > 1 else [])
    alpha[first] = log_probs[0, ext[first]]
    back = np.zeros((T, S), dtype=np.int8)
    cand = np.full((5, S), neg)
    for t in range(1, T):
        cand[0] = alpha
        for d in range(1, 5):
            cand[d, d:] = alpha[:-d]
            if masks[d] is not None:
                cand[d, ~masks[d]] = neg
        choice = cand.argmax(0)
        alpha = cand[choice, states] + log_probs[t, ext]
        back[t] = choice

    last = [S - 1, S - 2] + ([S - 3] if opt[-1] else []) + ([S - 4] if opt[-1] and L > 1 else [])
    end = max(last, key=lambda s: alpha[s])
    if not np.isfinite(alpha[end]):
        return None
    path = np.empty(T, dtype=np.int64)
    s = end
    for t in range(T - 1, -1, -1):
        path[t] = s
        s -= int(back[t, s])
    return np.where(path % 2 == 1, path // 2, -1)


# ---------------------------------------------------------------- text -> tokens

class Romanizer:
    def __init__(self):
        import uroman

        self._u = uroman.Uroman()

    def __call__(self, word: str) -> str:
        return self._u.romanize_string(word, lcode="ara").lower()


def word_tokens(romanized: str, vocab: dict[str, int], wildcard: int) -> list[int]:
    """Letter ids for one romanized word; runs of unknown characters become one wildcard."""
    out: list[int] = []
    for ch in romanized.replace("’", "'"):
        if ch in vocab:
            out.append(vocab[ch])
        elif not ch.isspace() and (not out or out[-1] != wildcard):
            out.append(wildcard)
    return out or [wildcard]


# ---------------------------------------------------------------- the aligner

class Aligner:
    """Holds the model; ``align(audio, transcript)`` returns ``AlignedWord``s."""

    def __init__(self, device: str = "cpu", model_id: str = MODEL_ID, dtype=None):
        import torch
        from transformers import AutoTokenizer, Wav2Vec2ForCTC

        self.torch = torch
        self.device = device
        self.model = Wav2Vec2ForCTC.from_pretrained(model_id, torch_dtype=dtype).to(device).eval()
        vocab = AutoTokenizer.from_pretrained(model_id).get_vocab()
        self.letters = {k: v for k, v in vocab.items() if len(k) == 1}
        self.blank = vocab["<blank>"]
        self.wildcard = max(vocab.values()) + 1  # an extra column: best letter score
        self.romanize = Romanizer()

    def emissions(self, audio: np.ndarray, chunk_s: float = 30.0) -> np.ndarray:
        """Frame log-probabilities (T x V+1), the last column being the wildcard."""
        torch = self.torch
        x = torch.from_numpy(np.asarray(audio, dtype=np.float32))
        x = (x - x.mean()) / (x.std() + 1e-7)
        step = int(chunk_s * SAMPLE_RATE)
        parts = []
        with torch.inference_mode():
            for i in range(0, len(x), step):
                piece = x[i:i + step]
                if len(piece) < 400:  # shorter than one frame
                    break
                logits = self.model(piece[None].to(self.device, self.model.dtype)).logits[0]
                parts.append(torch.log_softmax(logits.float(), -1).cpu().numpy())
        lp = np.concatenate(parts)
        letters = sorted(self.letters.values())
        return np.concatenate([lp, lp[:, letters].max(1, keepdims=True)], axis=1)

    def align(self, audio: np.ndarray, transcript: str, fillers: bool = True) -> list[AlignedWord] | None:
        words = resolve_neutral(tag_words(transcript))
        if not words:
            return []
        return self.align_emissions(self.emissions(audio), words, fillers)

    def align_emissions(self, lp: np.ndarray, words: list[Word], fillers: bool = True) -> list[AlignedWord] | None:
        return align_words(lp, words, self.romanize, self.letters, self.blank, self.wildcard, fillers)


def align_words(lp, words: list[Word], romanize, letters, blank, wildcard,
                fillers: bool = True) -> list[AlignedWord] | None:
    """Align tagged words to frame log-probabilities ``lp`` (from ``Aligner.emissions``).

    With ``fillers``, an optional wildcard token sits between words and at both
    ends, so untranscribed sounds (fillers, breaths, crosstalk) are not
    absorbed into the neighbouring words.
    """
    tokens: list[int] = []
    owner: list[int] = []  # word index per token, -1 for fillers
    optional: list[bool] = []

    def add_filler():
        tokens.append(wildcard)
        owner.append(-1)
        optional.append(True)

    for i, w in enumerate(words):
        if fillers:
            add_filler()
        toks = word_tokens(romanize(w.text), letters, wildcard)
        tokens += toks
        owner += [i] * len(toks)
        optional += [False] * len(toks)
    if fillers:
        add_filler()
    path = ctc_align(lp, tokens, blank, optional)
    if path is None:
        return None
    tokens_a, owner_a = np.asarray(tokens), np.asarray(owner)
    frames = np.flatnonzero(path >= 0)
    word_of_frame = owner_a[path[frames]]
    out = []
    for i, w in enumerate(words):
        f = frames[word_of_frame == i]
        out.append(AlignedWord(
            w.text, w.lang,
            round(float(f[0]) * FRAME, 3), round(float(f[-1] + 1) * FRAME, 3),
            round(float(lp[f, tokens_a[path[f]]].mean()), 3),
        ))
    return out


# ---------------------------------------------------------------- words -> segments

def language_segments(words: list[AlignedWord], offset: float = 0.0, max_gap: float = 0.3) -> list[Segment]:
    """Merge aligned words into language segments.

    Neighbouring words of the same language are joined when the pause between
    them is at most ``max_gap`` seconds; longer pauses are left unlabeled
    (treated as non-speech). Words with no language are skipped.
    """
    segs: list[Segment] = []
    for w in words:
        if w.lang is None:
            continue
        start, end = w.start + offset, w.end + offset
        if segs and segs[-1].label == w.lang and start - segs[-1].end <= max_gap:
            segs[-1] = Segment(segs[-1].start, end, w.lang)
        else:
            segs.append(Segment(start, end, w.lang))
    return segs


def load_audio(path_or_bytes) -> np.ndarray:
    """Mono 16 kHz float32 audio from a path, file-like object or bytes."""
    import io

    import soundfile as sf

    src = io.BytesIO(path_or_bytes) if isinstance(path_or_bytes, bytes) else path_or_bytes
    audio, sr = sf.read(src, dtype="float32", always_2d=True)
    audio = audio.mean(1)
    if sr != SAMPLE_RATE:
        n = int(round(len(audio) * SAMPLE_RATE / sr))
        audio = np.interp(np.linspace(0, len(audio) - 1, n), np.arange(len(audio)), audio).astype(np.float32)
    return audio
