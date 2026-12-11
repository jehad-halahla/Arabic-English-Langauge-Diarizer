"""Audio features for the stage 3 models.

* ``log_mel``: Whisper-compatible 80-bin log-mel at 10 ms (25 ms window).
* ``WhisperEncoder``: a frozen Whisper encoder run on inputs of any length up to
  30 s (Whisper itself pads every input to 30 s; here the positional embeddings
  are sliced instead). Returns selected hidden layers at 20 ms per frame.
* ``streaming_encoder_features``: the same features computed the way a live
  stream would see them, from a sliding window that ends ``lookahead`` seconds
  after the frames it emits.

Needs torch and transformers (the ``align`` extra).
"""

from __future__ import annotations

import numpy as np

SAMPLE_RATE = 16_000
HOP = 160  # 10 ms
N_FFT = 400  # 25 ms
N_MELS = 80

_FILTERS = None


def _mel_filters() -> np.ndarray:
    global _FILTERS
    if _FILTERS is None:
        from transformers.audio_utils import mel_filter_bank

        _FILTERS = mel_filter_bank(num_frequency_bins=N_FFT // 2 + 1, num_mel_filters=N_MELS, min_frequency=0.0,
                                   max_frequency=SAMPLE_RATE / 2, sampling_rate=SAMPLE_RATE, norm="slaney",
                                   mel_scale="slaney").astype(np.float32)
    return _FILTERS


def log_mel(audio: np.ndarray, whisper_clamp: bool = False) -> np.ndarray:
    """(frames, 80) log10 mel energies, scaled as Whisper does: (x + 4) / 4.

    ``whisper_clamp`` also floors values at (max - 8), Whisper's per-input
    normalization. It depends on the loudest frame, so the streaming model
    (A) leaves it off; the Whisper encoder expects it.
    """
    import torch

    x = torch.from_numpy(np.asarray(audio, dtype=np.float32))
    if len(x) < N_FFT:
        x = torch.nn.functional.pad(x, (0, N_FFT - len(x)))
    spec = torch.stft(x, N_FFT, HOP, window=torch.hann_window(N_FFT), return_complex=True)
    power = spec[:, :-1].abs() ** 2  # Whisper drops the last frame
    mel = torch.from_numpy(_mel_filters()).T @ power
    logm = torch.clamp(mel, min=1e-10).log10()
    if whisper_clamp:
        logm = torch.maximum(logm, logm.max() - 8.0)
    return ((logm + 4.0) / 4.0).T.numpy()


class WhisperEncoder:
    """Frozen Whisper encoder; ``__call__(mel)`` -> (frames_20ms, len(layers), d_model) float32."""

    def __init__(self, model_id: str = "openai/whisper-base", layers: tuple[int, ...] = (2, 4, 6),
                 device: str = "cpu"):
        import torch
        from transformers import WhisperModel

        self.torch = torch
        self.enc = WhisperModel.from_pretrained(model_id).encoder.to(device).eval()
        for p in self.enc.parameters():
            p.requires_grad_(False)
        self.layers = layers
        self.device = device
        self.dim = self.enc.config.d_model
        self.max_frames = self.enc.embed_positions.weight.shape[0]  # 1500 = 30 s

    def __call__(self, mel: np.ndarray) -> np.ndarray:
        n_out = (len(mel) + 1) // 2
        step = 2 * self.max_frames
        out = [self.batch(mel[None, i:i + step])[0] for i in range(0, len(mel), step)]
        return np.concatenate(out)[:n_out]

    def batch(self, mels: np.ndarray) -> np.ndarray:
        """Encode equal-length inputs at once: (B, frames_10ms <= 3000, 80) -> (B, frames_20ms, layers, d)."""
        torch = self.torch
        F = torch.nn.functional
        with torch.inference_mode():
            x = torch.from_numpy(np.ascontiguousarray(mels.transpose(0, 2, 1), dtype=np.float32)).to(self.device)
            h = F.gelu(self.enc.conv1(x))
            h = F.gelu(self.enc.conv2(h)).transpose(1, 2)
            h = h + self.enc.embed_positions.weight[: h.shape[1]]
            states = [h]
            for layer in self.enc.layers:
                r = layer(h, attention_mask=None)
                h = r[0] if isinstance(r, tuple) else r
                states.append(h)
            states[-1] = self.enc.layer_norm(h)
            return torch.stack([states[k] for k in self.layers], 2).float().cpu().numpy()


def streaming_encoder_features(audio: np.ndarray, enc: WhisperEncoder, window: float = 2.0, hop: float = 0.24,
                               lookahead: float = 0.24, batch: int = 16) -> np.ndarray:
    """Encoder features as a live stream would get them.

    Every ``hop`` seconds the encoder sees the last ``window`` seconds of audio
    and emits features for the ``hop`` seconds of frames that end ``lookahead``
    seconds before the newest audio. So each frame uses at most ``lookahead``
    seconds of future audio, and waits at most hop + lookahead + compute.
    Times are rounded to whole 20 ms frames.

    Offline, windows of equal length are encoded ``batch`` at a time; the result
    is the same as one at a time, up to float rounding.
    """
    fs = 320  # samples per 20 ms frame
    n = int(np.ceil(len(audio) / fs))
    W, H, LA = (max(1, int(round(v / 0.02))) for v in (window, hop, lookahead))
    if W < H + LA:
        raise ValueError("window must cover hop + lookahead")
    out = np.zeros((n, len(enc.layers), enc.dim), dtype=np.float32)
    groups: dict[int, list[tuple[int, int, int]]] = {}  # window length in samples -> [(a, b, start)]
    for a in range(0, n, H):
        b = min(a + H, n)
        end = b + LA  # newest audio available, in frames (exclusive)
        start = max(0, end - W)
        size = min(end * fs, len(audio)) - start * fs
        groups.setdefault(size, []).append((a, b, start))
    for size, jobs in groups.items():
        for i in range(0, len(jobs), batch):
            part = jobs[i:i + batch]
            mels = np.stack([log_mel(audio[s * fs:s * fs + size], whisper_clamp=True) for _, _, s in part])
            feats = enc.batch(mels)
            for (a, b, s), f in zip(part, feats):
                take = f[a - s:b - s]
                out[a:a + len(take)] = take
    return out
