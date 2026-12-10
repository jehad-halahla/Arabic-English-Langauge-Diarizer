"""Manifests: one row per utterance for every corpus in DESIGN.md, built without downloading audio.

Columns: dataset, utt_id, group (speaker / video / recording: what splits must keep
apart), split (our use: train / dev / test / unused), duration (seconds, where
known), text, plus dataset-specific extras (recording, start, end, ...).

Splitting rules (stage 2, option B):
* ArzEn: official speaker-separated splits ("official_split"). The interviewers I01/I02 only occur in train.
* v1's 107 hand-labeled clips get the split "test_v1" wherever they are, so they are never trained on.
* MohamedRashad: its ArzEn rows duplicate ArzEn and are dropped; its YouTube rows
  train, except the videos of v1's labeled YouTube clips.
* Seif-Eldeen-Sameh: rows whose transcript also appears in MohamedRashad are dropped
  (that set is included in this one); the rest train. It has no clip ids.
* Mixat test, ESCWA, Perle (Egyptian + Saudi): out-of-domain test sets. Mixat train is unused.

Needs the ``data`` extra: pyarrow, pandas, huggingface_hub.
"""

from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

V1_LABELED = Path(__file__).with_name("v1_labeled_ids.json")
_YOUTUBE = re.compile(r"^(?P<video>[A-Za-z0-9_-]{11})_(?P<t>\d+(?:[._]\d+)?)$")
_ARZEN = re.compile(r"^(?P<spk>[SI]\d\d)-C\d\d-R\d\d_\d+-\d+$")


def _fs():
    from huggingface_hub import HfFileSystem

    return HfFileSystem()


def _read_parquet(repo: str, split: str, columns: list[str], workers: int = 4) -> list[pd.DataFrame]:
    """Read some columns of every auto-converted parquet file of a split, in file order."""
    import pyarrow.parquet as pq

    fs = _fs()
    files = sorted(fs.glob(f"datasets/{repo}@~parquet/default/{split}/*.parquet"))

    def read(path):
        with fs.open(path, block_size=2**20) as f:
            return pq.ParquetFile(f).read(columns=columns).to_pandas()

    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(read, files))


def _stem(path: str) -> str:
    return re.sub(r"\.(wav|flac|mp3)$", "", Path(path).name)


def v1_labeled_ids() -> set[str]:
    return set(json.loads(V1_LABELED.read_text()))


def _norm(text: str) -> str:
    return " ".join(str(text).split())


# ---------------------------------------------------------------- corpora

def arzen() -> pd.DataFrame:
    fs, frames = _fs(), []
    for split in ("train", "dev", "test"):
        with fs.open(f"datasets/marioraafat10/arzen-clean/{split}/metadata.csv") as f:
            frames.append(pd.read_csv(f).assign(split=split))
    df = pd.concat(frames, ignore_index=True)
    labeled = df.utt_id.isin(v1_labeled_ids())
    return pd.DataFrame({
        "dataset": "arzen", "utt_id": df.utt_id, "group": df.speaker,
        "split": df.split.where(~labeled, "test_v1"), "official_split": df.split,
        "duration": df.duration, "text": df.text_raw.map(_norm),
        "role": df.role, "recording": df.recording, "start": df.start, "end": df.end,
        "file_name": df.split + "/" + df.file_name,
        "v1_labeled": labeled,
    })


def rashad() -> pd.DataFrame:
    df = pd.concat(_read_parquet("MohamedRashad/arabic-english-code-switching", "train",
                                 ["audio.path", "sentence"]), ignore_index=True)
    ids = df["audio"].map(lambda a: _stem(a["path"]))
    labeled = v1_labeled_ids()
    labeled_videos = {m["video"] for i in labeled if (m := _YOUTUBE.match(i))}
    rows = []
    for row_idx, (utt, text) in enumerate(zip(ids, df.sentence)):
        if _ARZEN.match(utt):
            group, split = _ARZEN.match(utt)["spk"], "duplicate"  # use the ArzEn copy
        elif m := _YOUTUBE.match(utt):
            group = m["video"]
            split = "test_v1" if group in labeled_videos else "train"
        else:
            group, split = "unknown", "train"
        rows.append(("rashad", utt, group, split, None, _norm(text), row_idx,
                     utt.replace(".", "_") in labeled))
    return pd.DataFrame(rows, columns=["dataset", "utt_id", "group", "split", "duration", "text", "row", "v1_labeled"])


def seif(rashad_texts: set[str]) -> pd.DataFrame:
    parts = _read_parquet("Seif-Eldeen-Sameh/asr_codeswitched_dataset", "train", ["transcript"])
    rows = []
    for file_idx, part in enumerate(parts):
        for row_idx, text in enumerate(part.transcript):
            t = _norm(text)
            split = "duplicate" if t in rashad_texts else "train"
            rows.append(("seif", f"seif-{file_idx:02d}-{row_idx:04d}", f"seif-{file_idx:02d}", split, None, t))
    return pd.DataFrame(rows, columns=["dataset", "utt_id", "group", "split", "duration", "text"])


def mixat() -> pd.DataFrame:
    frames = []
    for split, use in (("train", "unused"), ("test", "test")):
        cols = ["audio.path", "transcript", "language", "duration_ms"]
        df = pd.concat(_read_parquet("sqrk/mixat-tri", split, cols), ignore_index=True)
        ids = df["audio"].map(lambda a: _stem(a["path"]))
        frames.append(pd.DataFrame({
            "dataset": "mixat", "utt_id": ids,
            "group": ids.map(lambda s: "_".join(s.split("_")[:2])),  # podcast_episode
            "split": use, "duration": df.duration_ms / 1000, "text": df.transcript.map(_norm),
            "utt_language": df.language,
        }))
    return pd.concat(frames, ignore_index=True)


_ESCWA_LINE = re.compile(r"^\s*(\d+(?:\.\d+)?)_(\d+(?:\.\d+)?)\s+(.*)$")


def escwa() -> pd.DataFrame:
    df = pd.concat(_read_parquet("arbml/ESCWA", "train", ["audio.path", "transcription"]), ignore_index=True)
    rows = []
    for rec_idx, (audio, trans) in enumerate(zip(df["audio"], df.transcription)):
        rec = _stem(audio["path"]) if audio and audio.get("path") else f"escwa{rec_idx:02d}"
        for line in str(trans).splitlines():
            if m := _ESCWA_LINE.match(line):
                start, end = float(m[1]), float(m[2])
                if end > start and m[3].strip():
                    rows.append(("escwa", f"{rec}_{start:09.3f}", rec, "test", end - start, _norm(m[3]), rec, start, end))
    return pd.DataFrame(rows, columns=["dataset", "utt_id", "group", "split", "duration", "text", "recording", "start", "end"])


def perle() -> pd.DataFrame:
    df = pd.concat(_read_parquet("Perle-ai/ASR_Code_Switch", "train", ["audio_file", "transcript", "language_pair"]),
                   ignore_index=True)
    df = df[df.language_pair.str.contains("Arabic")]
    variety = df.language_pair.map(lambda p: "egyptian" if "Egypt" in p else "saudi")
    return pd.DataFrame({
        "dataset": "perle_" + variety, "utt_id": df.audio_file.map(_stem), "group": variety,
        "split": "test", "duration": None, "text": df.transcript.map(_norm),
    })


def build_all(out_dir: str | Path, log=print) -> dict[str, pd.DataFrame]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    result = {}
    for name, fn in (("arzen", arzen), ("rashad", rashad), ("mixat", mixat), ("escwa", escwa), ("perle", perle)):
        log(f"reading {name} ...")
        result[name] = fn()
    log("reading seif ...")
    result["seif"] = seif(set(result["rashad"].text))
    for name, df in result.items():
        df.to_parquet(out / f"{name}.parquet", index=False)
    return result


def write_splits(frames: dict[str, pd.DataFrame], out_dir: str | Path) -> None:
    """Write the committed split lists (ids, groups and splits; no transcripts).

    Seif-Eldeen-Sameh has no clip ids, so it has no list: its rule is in ``seif``.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, df in frames.items():
        if name != "seif":
            df[["dataset", "utt_id", "group", "split"]].sort_values(["dataset", "utt_id"]).to_csv(
                out / f"{name}.csv", index=False)


def summarize(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Per dataset and split: utterances, hours, and how much English the transcripts contain."""
    from .text import switch_count, tag_words

    rows = []
    for name, df in frames.items():
        for (dataset, split), g in df.groupby(["dataset", "split"]):
            tagged = g.text.map(tag_words)
            n_en = tagged.map(lambda ws: sum(w.lang == "en" for w in ws))
            n_tag = tagged.map(lambda ws: sum(w.lang is not None for w in ws))
            dur = pd.to_numeric(g.duration, errors="coerce")
            rows.append({
                "dataset": dataset, "split": split, "utterances": len(g),
                "hours": round(dur.sum() / 3600, 2) if dur.notna().all() else None,
                "groups": g.group.nunique(),
                "with_english_%": round(100 * (n_en > 0).mean(), 1),
                "english_words_%": round(100 * n_en.sum() / max(1, n_tag.sum()), 1),
                "switches_per_utt": round(tagged.map(switch_count).mean(), 2),
            })
    return pd.DataFrame(rows)
