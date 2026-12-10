# v2 design log

**Goal:** the same task as the graduation project: mark which language, Egyptian Arabic or English, is spoken when in code-switched speech. This time it's done carefully enough that the numbers can be trusted.

**Compute:** Google Colab (GPU) for transcription, alignment and training. The `csld` package (scoring and data tools) runs anywhere on a CPU.

**How we work:** one stage at a time. For each stage we lay out the options, pick one, run a small experiment, and record the decision and its numbers here.

| # | Stage | Status |
|---|---|---|
| 1 | Task definition and scoring | Done: `csld.scoring`, 14 tests |
| 2 | Data: test sets, training data, labels | Options listed below; decision pending |
| 3 | Speech detection | – |
| 4 | Audio features (pretrained encoders, MFCCs, ready-made language detectors) | – |
| 5 | Classifier | – |
| 6 | Smoothing / decoding | – |
| 7 | Text evidence from speech recognition (optional) | – |
| 8 | Packaging | – |

---

## Stage 1: task and scoring

**Decisions**

- **Labels:** `ar` and `en` only. Non-speech is time no segment covers, never a label. Any other label is an error, so a stray label can't silently drop out of the score.
- **Mixed words** (Arabic clitics on an English stem, e.g. "بالـmeeting"): labeled by the stem's language, here `en`. This matters once labels come from transcripts in stage 2.
- **Output format:** RTTM segments with the language in the speaker field, scored on a 10 ms frame grid.
- **Main metric: language error rate (LER)** = (missed speech + false alarm + wrong language) / reference speech time.
  - Labels are held fixed. This equals pyannote's `IdentificationErrorRate`, and a test checks the two agree to within 0.2 points.
  - Counts are pooled over all files before dividing.
  - No collar (forgiveness window around boundaries) by default; `--collar` is available.
- **Secondary metrics:**
  - English and Arabic precision, recall and F1, measured in time.
  - Balanced accuracy of the language decision on the speech the system did detect, which separates language ID from speech detection.
  - Switch-point precision, recall and F1: a detected switch must be within ±0.2 s of a reference switch and go in the same direction.
- **Uncertainty:** a 95% bootstrap interval over files; a paired bootstrap when comparing two systems.
- **Baseline:** "all Arabic" on the reference speech. Its LER equals the share of speech that is English, so any useful system has to beat that.

**Why v1's metric was replaced:**
- pyannote's `DiarizationErrorRate` re-maps labels before scoring; `test_old_metric_hides_swapped_labels` shows a system with every label swapped scoring 0%.
- v1 also scored silence as a third "language".
- v1 reported missed/false-alarm/confusion in seconds next to a percentage.

**Still to do:** re-score v1's two systems and the all-Arabic baseline on the 101 hand-labeled clips. This needs `textGrids.zip`, `rttm_outputs_vox/` and `rttm_output_custom/` from Google Drive.

```bash
pip install -e ".[dev]"
python -m pytest
python -m csld score --ref textGrids/ --hyp all-ar --compare rttm_outputs_vox/
```

---

## Stage 2: data (options; decision pending)

### What exists (checked Dec 2026 from dataset cards and sample rows on Hugging Face)

| Dataset | Size | Arabic variety | English in transcripts | License | Notes |
|---|---|---|---|---|---|
| `marioraafat10/arzen-clean` (ArzEn v1.0) | 6,208 utterances, ~11.4 h | Egyptian | Latin script; Arabic clitics joined with `+` | CC BY-SA 4.0 | Official speaker-separated train/dev/test splits. Each utterance's start/end in the original interview is given, so interviews can be stitched back into long recordings. |
| `MohamedRashad/arabic-english-code-switching` (v1's data) | 12,480 clips | Mostly Egyptian, some Levantine | Latin script | GPL | ArzEn utterances plus YouTube clips. v1's 101 test clips come from here. |
| `Seif-Eldeen-Sameh/asr_codeswitched_dataset` | 45,189 clips, 34.1 h | Egyptian | Latin script | MIT | Contains the 12,480 clips above plus about 32,700 recorded lecture-style clips. |
| `sqrk/mixat-tri` (Mixat) | 5,312 utterances, ~15 h; train 3,727 / test 1,585 | Emirati | Latin script inside `[brackets]`, plus a transliteration column | CC BY-NC-SA 4.0 | Podcasts; English spans are explicitly marked. |
| `arbml/ESCWA` | 2.8 h in 24 long recordings | Several dialects and Modern Standard Arabic; some French | Latin script | Not stated | UN meetings with segment timestamps; a test of long recordings. |
| `Perle-ai/ASR_Code_Switch` | 300 Egyptian + 300 Saudi utterances | Egyptian, Saudi | Latin script | MIT | Small benchmark (2026). |
| ZAEBUC-Spoken | 12 h Zoom meetings | Gulf, Egyptian, Modern Standard Arabic | Latin script; loanwords written by how they're pronounced | Paper says public via zaebuc.org (download not checked) | Not on Hugging Face. |

### Key finding: labels can come free from transcripts

Every set above writes English words in Latin script, so each word's language can be read from its script. Only the word timings are missing. A forced aligner that handles both scripts (e.g. an MMS-based aligner, which romanizes the text) can supply them, giving word-level "silver" labels for tens of hours of real code-switched speech.

How good those labels are can be measured directly: score them against the 101 hand-labeled clips with `csld score`.

### Leakage to avoid

v1's test clips have ArzEn IDs (e.g. `S10-C03-R10_015378-016145`). Training on the rest of the same dataset could therefore include the test speakers. The plan:

1. Map the 101 clips to ArzEn's official splits.
2. Split everything else by speaker (ArzEn) or by video (YouTube).
3. Never train on a test speaker or video.

### Options

- **A. Egyptian only.**
  - Train: ArzEn train + the extra lecture clips + the YouTube part of v1's data.
  - Dev: ArzEn dev.
  - Test: ArzEn test + v1's 101 hand-labeled clips.
- **B. A, plus test sets in other varieties** *(recommended)*: Mixat (Emirati), Saudi from Perle, and ESCWA (long meetings). This tests the dialect generalization that v1 claimed but never measured.
- **C. B, plus training on Mixat too:** a model trained on several dialects.
- **D. Add spliced synthetic code-switching** (as in SAGE, arXiv 2506.22143) only if the silver labels turn out too noisy or too scarce.
