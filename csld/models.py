"""Stage 3 candidate models. Both output 3 classes (non-speech, ar, en) every 20 ms.

* ``StreamA``: small streaming network from scratch on log-mel features. Two
  10 ms frames are stacked into one 20 ms frame, then a linear layer, a causal
  convolution and a one-directional GRU. Everything looks only backwards, so it
  can run on a live stream chunk by chunk (``forward`` takes and returns state).
* ``HeadB``: a light head on frozen Whisper encoder features: a learned
  weighting of the encoder layers, then a linear layer and a one-directional GRU.

Lookahead: both models are trained to output the label of frame t - k at frame t
(``k`` = lookahead in frames), so they may use k frames of future audio.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

N_CLASSES = 3


class StreamA(nn.Module):
    def __init__(self, n_mels: int = 80, d: int = 256, layers: int = 2, kernel: int = 5):
        super().__init__()
        self.n_mels, self.d, self.kernel = n_mels, d, kernel
        self.inp = nn.Sequential(nn.LayerNorm(2 * n_mels), nn.Linear(2 * n_mels, d), nn.GELU())
        self.conv = nn.Conv1d(d, d, kernel)
        self.gru = nn.GRU(d, d, layers, batch_first=True)
        self.out = nn.Linear(d, N_CLASSES)

    def forward(self, mel: torch.Tensor, state: dict | None = None):
        """mel: (B, T10, n_mels) with T10 even -> logits (B, T10/2, 3), new state."""
        B, T, M = mel.shape
        x = self.inp(mel.reshape(B, T // 2, 2 * M)).transpose(1, 2)
        ctx = state["conv"] if state else x.new_zeros(B, self.d, self.kernel - 1)
        x = torch.cat([ctx, x], 2)
        new_ctx = x[:, :, -(self.kernel - 1):]
        x = F.gelu(self.conv(x)).transpose(1, 2)
        x, h = self.gru(x, state["gru"] if state else None)
        return self.out(x), {"conv": new_ctx, "gru": h}


class HeadB(nn.Module):
    def __init__(self, n_layers: int = 3, dim: int = 512, d: int = 256):
        super().__init__()
        self.layer_weights = nn.Parameter(torch.zeros(n_layers))
        self.norm = nn.LayerNorm(dim)
        self.inp = nn.Sequential(nn.Linear(dim, d), nn.GELU())
        self.gru = nn.GRU(d, d, 1, batch_first=True)
        self.out = nn.Linear(d, N_CLASSES)

    def forward(self, feats: torch.Tensor, state: torch.Tensor | None = None):
        """feats: (B, T, n_layers, dim) -> logits (B, T, 3), new state."""
        w = torch.softmax(self.layer_weights, 0)
        x = (feats * w[None, None, :, None]).sum(2)
        x, h = self.gru(self.inp(self.norm(x)), state)
        return self.out(x), h


def run_in_chunks(model: nn.Module, x: torch.Tensor, chunk: int = 5_000) -> torch.Tensor:
    """Logits of a streaming model over a long input, fed ``chunk`` frames at a time with its state
    carried over, as a live stream would. Same output as one call; cuDNN's GRU rejects very long inputs."""
    outs, state = [], None
    for i in range(0, x.shape[1], chunk):
        out, state = model(x[:, i:i + chunk], state)
        outs.append(out)
    return torch.cat(outs, 1)


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
