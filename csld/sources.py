"""Audio for manifest rows, streamed from Hugging Face.

``iter_audio(dataset, rows)`` yields ``(utt_id, audio)`` for the manifest rows
given (16 kHz mono float32), downloading only what those rows need.

Where each corpus keeps its audio:
* arzen: ``packed/{split}.zip`` of FLAC clips (official split).
* rashad: WAV bytes inside the auto-converted parquet, matched by row number.
* mixat: WAV bytes inside the parquet, matched by file name.
* escwa: one WAV per meeting inside the parquet; segments are cut by start/end.
* perle: MP3 files in the repo, referenced from the parquet.
"""

from __future__ import annotations

import zipfile
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd

from .align import SAMPLE_RATE, load_audio
from .manifests import _fs, _stem

ALIGNABLE = ("arzen", "rashad", "mixat", "escwa", "perle")


def _parquet_rows(repo: str, split: str, columns: list[str]) -> Iterator[dict]:
    import pyarrow.parquet as pq

    fs = _fs()
    for path in sorted(fs.glob(f"datasets/{repo}@~parquet/default/{split}/*.parquet")):
        with fs.open(path, block_size=2**24) as f:
            pf = pq.ParquetFile(f)
            for g in range(pf.num_row_groups):
                yield from pf.read_row_group(g, columns=columns).to_pylist()


def arzen(rows: pd.DataFrame, cache_dir: str | None = None) -> Iterator[tuple[str, np.ndarray]]:
    from huggingface_hub import hf_hub_download

    for split, part in rows.groupby("official_split", sort=False):
        zpath = hf_hub_download("marioraafat10/arzen-clean", f"packed/{split}.zip", repo_type="dataset",
                                cache_dir=cache_dir)
        with zipfile.ZipFile(zpath) as z:
            members = {_stem(n): n for n in z.namelist() if not n.endswith("/")}
            for utt in part.utt_id:
                if utt in members:
                    yield utt, load_audio(z.read(members[utt]))


def rashad(rows: pd.DataFrame, cache_dir=None) -> Iterator[tuple[str, np.ndarray]]:
    wanted = dict(zip(rows["row"], rows.utt_id))
    last = max(wanted)
    for i, r in enumerate(_parquet_rows("MohamedRashad/arabic-english-code-switching", "train", ["audio"])):
        if i in wanted:
            yield wanted[i], load_audio(r["audio"]["bytes"])
        if i >= last:
            return


def mixat(rows: pd.DataFrame, cache_dir=None) -> Iterator[tuple[str, np.ndarray]]:
    wanted = set(rows.utt_id)
    for r in _parquet_rows("sqrk/mixat-tri", "test", ["audio"]):
        utt = _stem(r["audio"]["path"])
        if utt in wanted:
            yield utt, load_audio(r["audio"]["bytes"])


def escwa(rows: pd.DataFrame, cache_dir=None) -> Iterator[tuple[str, np.ndarray]]:
    by_rec = {rec: part for rec, part in rows.groupby("recording")}
    for i, r in enumerate(_parquet_rows("arbml/ESCWA", "train", ["audio"])):
        a = r["audio"]
        rec = _stem(a["path"]) if a.get("path") else f"escwa{i:02d}"
        if rec not in by_rec:
            continue
        audio = load_audio(a["bytes"])
        for utt, start, end in zip(by_rec[rec].utt_id, by_rec[rec].start, by_rec[rec].end):
            yield utt, audio[int(start * SAMPLE_RATE):int(end * SAMPLE_RATE)]


def perle(rows: pd.DataFrame, cache_dir=None) -> Iterator[tuple[str, np.ndarray]]:
    fs, wanted = _fs(), set(rows.utt_id)
    for r in _parquet_rows("Perle-ai/ASR_Code_Switch", "train", ["audio_file", "audio"]):
        utt = _stem(r["audio_file"])
        if utt in wanted:
            path = r["audio"]["path"].removeprefix("hf://")
            with fs.open(path) as f:
                yield utt, load_audio(f.read())


def iter_audio(dataset: str, rows: pd.DataFrame, cache_dir: str | None = None):
    if dataset not in ALIGNABLE:
        raise ValueError(f"no audio source for {dataset!r}; choose from {ALIGNABLE}")
    return globals()[dataset](rows, cache_dir)


def manifest_path(manifest_dir: str | Path, dataset: str) -> Path:
    return Path(manifest_dir) / f"{dataset}.parquet"


# ---------------------------------------------------------------- batch alignment

USE_SPLITS = ("train", "dev", "test", "test_v1")


def align_dataset(dataset: str, manifest_dir: str | Path, out_dir: str | Path, device: str = "cpu",
                  limit: int | None = None, shard: int = 500, min_score: float = -3.0,
                  cache_dir: str | None = None, log=print) -> None:
    """Align every usable utterance of a dataset; resumable.

    Writes ``out_dir/<dataset>/utts-NNNNN.parquet`` (one row per utterance:
    status, duration, word count, mean word score) and ``words-NNNNN.parquet``
    (one row per word: language, start, end, score; times relative to the
    utterance). Utterances already in ``utts-*`` files are skipped, so an
    interrupted run continues where it stopped.

    Status is ``ok``, ``low_score`` (mean word score below ``min_score``: the
    transcript probably does not match the audio), ``too_short`` (fewer frames
    than letters), ``no_words``, ``no_audio`` or ``error: ...``.
    """
    import time

    from .align import Aligner
    from .text import resolve_neutral, tag_words

    m = pd.read_parquet(manifest_path(manifest_dir, dataset))
    rows = m[m.split.isin(USE_SPLITS)]
    out = Path(out_dir) / dataset
    out.mkdir(parents=True, exist_ok=True)
    done_files = sorted(out.glob("utts-*.parquet"))
    done = set().union(*(set(pd.read_parquet(f, columns=["utt_id"]).utt_id) for f in done_files))
    rows = rows[~rows.utt_id.isin(done)]
    if limit:
        rows = rows.head(limit)
    log(f"{dataset}: {len(rows)} utterances to align ({len(done)} already done)")
    if rows.empty:
        return

    dtype = None
    if device.startswith("cuda"):
        import torch

        dtype = torch.float16
    al = Aligner(device, dtype=dtype)
    text = dict(zip(rows.utt_id, rows.text))
    part = len(done_files)
    words: list[dict] = []
    utts: list[dict] = []
    t0, audio_s, n = time.time(), 0.0, 0

    def flush():
        nonlocal part, words, utts
        if utts:
            pd.DataFrame(utts).to_parquet(out / f"utts-{part:05d}.parquet")
            pd.DataFrame(words, columns=["utt_id", "i", "word", "lang", "start", "end", "score"]).to_parquet(
                out / f"words-{part:05d}.parquet")
            part += 1
            words, utts = [], []
            el = time.time() - t0
            log(f"{dataset}: {n} done, {audio_s / 3600:.2f} h audio in {el / 60:.1f} min (RTF {el / max(audio_s, 1e-9):.3f})")

    for utt, audio in iter_audio(dataset, rows, cache_dir):
        dur = len(audio) / SAMPLE_RATE
        audio_s += dur
        n += 1
        tagged = resolve_neutral(tag_words(text[utt]))
        res, status = None, "ok"
        try:
            if not tagged:
                status = "no_words"
            elif dur < 0.1:
                status = "no_audio"
            else:
                res = al.align_emissions(al.emissions(audio), tagged)
                if res is None:
                    status = "too_short"
        except Exception as e:  # keep going; the status records it
            status = f"error: {type(e).__name__}: {e}"[:200]
        score = float(np.mean([w.score for w in res])) if res else float("nan")
        if res and score < min_score:
            status = "low_score"
        utts.append(dict(utt_id=utt, status=status, duration=round(dur, 3), n_words=len(tagged), score=score))
        words += [dict(utt_id=utt, i=i, word=w.text, lang=w.lang, start=w.start, end=w.end, score=w.score)
                  for i, w in enumerate(res or [])]
        if len(utts) >= shard:
            flush()
    flush()


def read_alignments(out_dir: str | Path, dataset: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(utterances, words) tables written by ``align_dataset``."""
    d = Path(out_dir) / dataset
    utts = pd.concat([pd.read_parquet(f) for f in sorted(d.glob("utts-*.parquet"))], ignore_index=True)
    words = pd.concat([pd.read_parquet(f) for f in sorted(d.glob("words-*.parquet"))], ignore_index=True)
    return utts, words
