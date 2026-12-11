# Arabic–English language diarizer (v2)

This project labels live audio of Egyptian Arabic–English code-switched speech as non-speech, Arabic or English, every 20 ms, as it streams in. It will sit behind an API that other applications call.

- **Branch `v2`** is the rebuild. `main` holds v1, the graduation project, unchanged.
- **`DESIGN.md` is the design log.** Read it first: the stage table at the top shows where the work stands, and each stage section records its options, decision and numbers. Stage 3 is done: 4 s and 6 s encoder windows, averaged. The next task is stage 4 (training and evaluation): lay out its options with the owner.

## How we work

- **One pipeline stage at a time, together with the owner.** For each stage:
  - lay out the options with their trade-offs;
  - recommend one;
  - let the owner decide;
  - run a small experiment;
  - record the decision and its numbers in `DESIGN.md`, and keep the stage table current.
- **Requirements:**
  - under 1 s from speech to label;
  - runs on a CPU and on a GPU;
  - one audio stream at a time.
  - Every option is judged on accuracy, speed (real-time factor on 1 and 4 CPU threads, and on a GPU) and latency.
- **Licences:** prefer models that allow commercial use. mHuBERT-147 (CC-BY-NC-SA) was rejected for that reason. The MMS forced aligner is CC-BY-NC; it is used only offline, to make training labels, never in the API.
- **Honest numbers:**
  - Scores are against silver labels from the forced aligner; v1's hand labels are unavailable.
  - Dev also picks the best epoch.
  - Report confidence intervals, and use a paired bootstrap (`stage3_ab.py compare`) when comparing models.

## Layout

- `csld/`, the package:
  - `scoring`: the LER metric and the bootstrap;
  - `manifests`: datasets and splits;
  - `align`: the forced aligner;
  - `sources`: audio readers;
  - `features`: log-mel, the Whisper encoder and the streaming windows;
  - `frames`: 20 ms labels;
  - `models`: StreamA and HeadB;
  - `train`.
- `experiments/`:
  - `stage3_ab.py`: prep, run and compare;
  - `stage3_stream.py`: continuous streams, silence and noise gaps;
  - `stage3_fusion.py`: several window lengths on the streams, merged per frame;
  - `align_splice.py`, `label_stats.py`.
- `data/`:
  - Tracked in git: `manifests/` (fixed splits), `alignments/` (word timings) and `models/` (trained weights).
  - Not tracked: `features/` (rebuilt with `stage3_ab.py prep`, about 4.3 GB per window length; `--store` puts them elsewhere, e.g. outside a synced folder) and `fusion_cache/`.
  - ArzEn audio downloads itself from Hugging Face (`marioraafat10/arzen-clean`) when needed.
- `results/stage3/*.json` holds every run's scores and speeds.
- `tests/`: run with `pytest -q`. All 102 pass.

## Setup

```
python -m venv .venv
# activate it: .venv\Scripts\activate on Windows, source .venv/bin/activate elsewhere
# on a GPU machine, first install the CUDA build of PyTorch with the command from pytorch.org
pip install -e ".[align,dev]"
pytest -q
```

- The experiment scripts use the GPU when `torch.cuda.is_available()`; force it with `--device cuda` or `--device cpu`.
- Speeds are always also measured on the CPU, because the CPU is the deployment floor.
- Setting `HF_TOKEN` avoids Hugging Face rate limits.

## Conventions

- Work on `v2`; commit and push trained weights (`data/models/`) and result files (`results/`) along with the code that made them.
- When a run changes a decision, update `DESIGN.md` in the same commit.
