import numpy as np
import pytest

pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from csld.features import WhisperEncoder, log_mel, streaming_encoder_features  # noqa: E402


@pytest.fixture(scope="module")
def enc(tmp_path_factory):
    """A tiny random Whisper, saved locally, so the test needs no download."""
    import torch

    torch.manual_seed(0)
    cfg = transformers.WhisperConfig(d_model=32, encoder_layers=2, encoder_attention_heads=2, encoder_ffn_dim=64,
                                     decoder_layers=1, decoder_attention_heads=2, decoder_ffn_dim=64,
                                     vocab_size=100, max_source_positions=1500, num_mel_bins=80,
                                     pad_token_id=0, bos_token_id=1, eos_token_id=2, decoder_start_token_id=1)
    path = tmp_path_factory.mktemp("whisper")
    transformers.WhisperModel(cfg).save_pretrained(path)
    return WhisperEncoder(str(path), layers=(1, 2))


def _unbatched(audio, enc, window, hop, lookahead):
    """The original one-window-at-a-time loop."""
    fs, n = 320, int(np.ceil(len(audio) / 320))
    W, H, LA = (max(1, int(round(v / 0.02))) for v in (window, hop, lookahead))
    out = np.zeros((n, len(enc.layers), enc.dim), dtype=np.float32)
    a = 0
    while a < n:
        b = min(a + H, n)
        end = b + LA
        start = max(0, end - W)
        f = enc(log_mel(audio[start * fs:end * fs], whisper_clamp=True))[a - start:b - start]
        out[a:a + len(f)] = f
        a = b
    return out


@pytest.mark.parametrize("seconds", [0.3, 1.7, 7.33])
@pytest.mark.parametrize("window", [2.0, 4.0])
def test_batched_streaming_matches_one_at_a_time(enc, seconds, window):
    audio = np.random.default_rng(1).normal(0, 0.1, int(seconds * 16000)).astype(np.float32)
    got = streaming_encoder_features(audio, enc, window=window, batch=5)
    want = _unbatched(audio, enc, window, 0.24, 0.24)
    assert got.shape == want.shape
    np.testing.assert_allclose(got, want, atol=1e-4)


def test_call_matches_batch(enc):
    mel = log_mel(np.random.default_rng(2).normal(0, 0.1, 16000 * 3).astype(np.float32), whisper_clamp=True)
    np.testing.assert_allclose(enc(mel), enc.batch(mel[None])[0][:(len(mel) + 1) // 2], atol=1e-5)
