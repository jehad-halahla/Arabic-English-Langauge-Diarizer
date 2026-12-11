# v2 design log

**Goal:** the same task as the graduation project: mark which language, Egyptian Arabic or English, is spoken when in code-switched speech. This time it's done carefully enough that the numbers can be trusted.

**Deployment (requirement added during stage 2):** the model will sit behind an API that other applications call, and it must label audio on the fly, as it streams in. So from stage 3 on, every option is judged on speed and latency as well as accuracy, on CPU as well as GPU. Tools that run only once, offline, to make training labels (such as the forced aligner) are exempt: they never run when the API serves a request.

**Compute:**
- Stages 1–3 ran in a cloud container with a 4-core CPU.
- From the stage 3 follow-ups on, the work moves to the owner's own computer, which has a GPU, in a local Claude Code session.
- Google Colab stays an option for aligning the other corpora (`notebooks/align_colab.ipynb`).
- The `csld` package (scoring and data tools) runs anywhere on a CPU.

**How we work:** one stage at a time. For each stage we lay out the options, pick one, run a small experiment, and record the decision and its numbers here.

| # | Stage | Status |
|---|---|---|
| 1 | Task definition and scoring | Done: `csld.scoring`, 14 tests |
| 2 | Data: test sets, training data, labels | Done: option B; manifests and splits (`python -m csld manifests`); word timings with the MMS aligner (`python -m csld align`) |
| 3 | Streaming model: one network for speech detection, features and classifier | Done: B streaming (Whisper-base encoder + head), LER 23.3% on ArzEn dev, 0.5 s latency, RTF 0.23 on 1 CPU thread. Then 4 s + 6 s windows, averaged (chosen): 21.7% on the dev streams (−1.5 points), RTF about 0.85 on 1 CPU thread and 0.40 on 4, under 0.7 s latency |
| 4 | Training and evaluation | **Next** |
| 5 | Streaming decoding: smoothing with limited lookahead | – |
| 6 | Text evidence from speech recognition (optional) | – |
| 7 | API: streaming service | – |

*Stages 3–8 were regrouped into 3–7 during stage 2, once the streaming requirement was set. A streaming model has to detect speech, extract features and classify inside one latency budget, so those choices are made together.*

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

## Stage 2: data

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

### Decision: option B

| Role | Data |
|---|---|
| Train | ArzEn train; the YouTube part of MohamedRashad; the lecture part of Seif-Eldeen-Sameh |
| Dev | ArzEn dev |
| Test, in domain | ArzEn test; v1's hand-labeled clips (if the TextGrids are recovered) |
| Test, other varieties | Mixat test (Emirati), Perle Egyptian and Saudi, ESCWA (long meetings) |

**Split rules** (in `csld/manifests.py`; split lists in `splits/`):

1. **ArzEn** keeps its official speaker-separated splits.
2. **MohamedRashad's ArzEn rows** duplicate ArzEn utterances (same IDs), so they're dropped.
3. **MohamedRashad's YouTube rows** go to training, except the videos of v1's labeled YouTube clips.
4. **Seif-Eldeen-Sameh** stores no clip IDs. Rows whose transcript also appears in MohamedRashad are dropped; the rest are training only.
5. **Mixat** train is unused in option B.

**Findings while building the splits:**

- **v1's labeled clips are mostly ArzEn training data.** All 101 labeled interview clips are ArzEn utterances: 74 in ArzEn train (58 spoken by the two interviewers, who appear throughout train), 13 in dev and 14 in test.
  - These clips are never trained on. Their scores will be reported separately for speakers seen in training and unseen speakers (27 clips).
- **v1 dropped six labeled clips from its evaluation.** v1 labeled 107 clips but scored only 101. The six YouTube clips' TextGrids use `_` where the outputs use `.` (`Epa9CFnSqso_1042_251` vs `Epa9CFnSqso_1042.251`), so they never matched.
- **The hand labels aren't on Google Drive.** The shared "text grids" folder is empty from Jehad's account. Until the TextGrids are recovered, the in-domain test relies on ArzEn test with labels derived from its transcripts.

### What the manifests contain

Built with `python -m csld manifests` in about 3.5 minutes, reading only ID and transcript columns. English figures come from each word's script; hours are shown where the corpus gives durations.

| Data | Split | Utterances | Hours | Utterances with English | English words | Switches per utterance |
|---|---|---:|---:|---:|---:|---:|
| ArzEn | train | 3,263 | 5.42 | 72% | 16.4% | 2.50 |
| ArzEn | dev | 1,388 | 2.85 | 73% | 15.2% | 2.67 |
| ArzEn | test | 1,456 | 2.83 | 71% | 17.4% | 2.54 |
| ArzEn | v1 labeled (`test_v1`) | 101 | 0.27 | 82% | 14.1% | 4.10 |
| MohamedRashad YouTube | train | 6,138 | ? | 100% | 22.8% | 1.49 |
| MohamedRashad YouTube | v1 labeled videos (`test_v1`) | 377 | ? | 100% | 19.7% | 1.52 |
| Seif-Eldeen-Sameh lectures | train | 32,674 | ? | 5% | 1.1% | 0.08 |
| Mixat | test | 1,585 | 5.94 | 52% | 6.1% | 1.44 |
| ESCWA | test | 580 | 1.92 | 100% | 20.3% | 2.95 |
| Perle Egyptian | test | 300 | ? | 100% | 30.6% | 5.66 |
| Perle Saudi | test | 300 | ? | 100% | 25.4% | 9.84 |

**What the numbers show:**

- **The lecture set is barely code-switched.** Only 5% of its 32,674 non-duplicate clips contain English. Its card suggests otherwise. It's mostly monolingual Arabic, so it's optional, low-priority training data.
- **MohamedRashad's YouTube part is the best extra training data:** 455 videos, English in every clip.
- **ESCWA's transcripts cover only 1.92 of its 2.8 hours,** and every transcribed segment contains English. It looks like only the code-switched stretches were transcribed, so long-form scoring must be limited to the transcribed regions.
- **The bar to beat:** about 16% of ArzEn's words are English, so labeling everything Arabic is wrong for roughly that share of speech. The exact share by time will come from the word timings.

### Word timings: decision

The transcripts say which words are English; a forced aligner says when each word is spoken. Together they give frame labels.

**Options:**

1. **A multilingual forced aligner (MMS).** One wav2vec2 CTC model handles Arabic and Latin text in the same utterance after romanization. **Chosen.**
2. **Two single-language aligners, as WhisperX does.** Each utterance must pick one, so English words in Arabic utterances align badly. This was v1's weakness.
3. **Word timestamps from a code-switching Whisper model.** Less precise and much slower: Whisper decodes token by token.
4. **Montreal Forced Aligner.** Needs Egyptian Arabic pronunciation dictionaries; the most work.

**Why option 1:** it is the most accurate of the four for mixed utterances, and also the fastest: one forward pass per utterance, plus a cheap Viterbi search. Speed matters less than it might seem, though: the aligner runs once, offline, to make labels, and is not part of the API.

**Implementation** (`csld/align.py`, `csld/sources.py`):

- **Model:** `MahmoudAshraf/mms-300m-1130-forced-aligner`, a Hugging Face port of torchaudio's MMS_FA.
  - Its license is CC-BY-NC 4.0 (non-commercial). It is only used to make labels. If the project ever goes commercial, check whether labels made with it are acceptable.
- **Text:** words are tagged by script (`csld.text`), then romanized with uroman. Characters with no model letter (digits, symbols) become a wildcard token that matches any letter.
- **Alignment:** CTC Viterbi in numpy (`ctc_align`), tested against brute-force search on small random cases. This avoids torchaudio's `forced_align`, which recent versions deprecated.
- **Fillers:** an optional wildcard token sits between words and at both ends. Untranscribed sounds (fillers, breaths, crosstalk) then land on it instead of stretching the neighbouring words.
- **Quality flag:** an utterance whose mean word score (log-probability) is below −3 is marked `low_score`.
  - Clear transcript/audio mismatches score below −5. Examples: 15 words against 1.15 s of audio, or 25 words against 3.8 s. By speaking rate (>6 words/s), only 6 of 6,208 ArzEn clips look like this.
  - Scores from −3 to −4 are mostly 1–3-word clips with laughter ("[LAUGHTER] Okay"). In the first 500 ArzEn clips, 22 (4.4%) fall below −3.
  - Scores are stored, so the cutoff can be changed when training data is selected; nothing needs re-aligning. Test sets keep every clip.
- **Known limitation:** Latin script means English, so the rare French word ("Merci") is labeled English.
- **Speed:** RTF 0.16 on this 4-core CPU: 217 s of audio in 34 s, of which the Viterbi step took 0.3 s. ArzEn (11 h) takes about 2 h on CPU and a few minutes on a GPU.
- **Command:** `python -m csld align arzen rashad mixat escwa perle [--device cuda]`. It streams audio from Hugging Face and is resumable. Output goes to `data/alignments/<dataset>/`: `utts-*.parquet` (status and score per utterance) and `words-*.parquet` (language, start, end and score per word).

**Experiment: splice check** (`experiments/align_splice.py`)

- **Method:** with no hand labels, splicing gives a known switch time. Take clip A, which ends in one language, and clip B, which starts in the other. Align A+B with the joined transcript, and count the switch as placed if A's last word ends, and B's first word starts, within 0.2 s of the join.
- **Data:** 40 pairs from 40 random ArzEn dev clips.

| Pairs | Fillers | Placed within ±0.2 s | Median overshoot | 90th percentile | Words on the wrong side |
|---|---|---|---|---|---|
| 36 clean | no | 77.8% | 0.00 s | 0.28 s | 15 / 944 |
| 36 clean | **yes** | **83.3%** | 0.00 s | 0.28 s | 13 / 944 |
| 4 with a `low_score` clip | yes | 25% | 0.72 s | 0.80 s | 25 / 97 |

- **By direction** (clean pairs, with fillers): Arabic→English 90.0%, English→Arabic 75.0%.
- **Reading the results:**
  - Clean clips align well: most switches land exactly, and the misses are usually 0.2–0.3 s off.
  - The score flag removes most of the bad cases.
  - Splice joins fall at pauses, which is easier than a switch mid-sentence. The true accuracy on real switches can only be measured against hand labels.
- **Pending:** v1's hand-labeled TextGrids. With them, `csld score` can grade these labels directly.

**Status:** ArzEn (all 6,208 clips) is aligned; the tables are in `data/alignments/arzen/`, committed. It took about 2.3 h on CPU, slowed by other jobs sharing it. The other datasets are about 60 h of audio, mostly MohamedRashad's 8 GB of YouTube clips, so they go to Colab (`notebooks/align_colab.ipynb`).

### Options considered

- **A. Egyptian only.**
  - Train: ArzEn train + the extra lecture clips + the YouTube part of v1's data.
  - Dev: ArzEn dev.
  - Test: ArzEn test + v1's 101 hand-labeled clips.
- **B. A, plus test sets in other varieties** *(recommended)*: Mixat (Emirati), Saudi from Perle, and ESCWA (long meetings). This tests the dialect generalization that v1 claimed but never measured.
- **C. B, plus training on Mixat too:** a model trained on several dialects.
- **D. Add spliced synthetic code-switching** (as in SAGE, arXiv 2506.22143) only if the silver labels turn out too noisy or too scarce.

---

## Stage 3: the streaming model

### What the labels say about the task

These numbers come from the aligned ArzEn clips (`experiments/label_stats.py`; neighbouring words of one language with pauses ≤0.3 s are merged).

All 6,208 ArzEn clips: 11.2 h of audio, 5,999 with status `ok` and 209 (3.4%) `low_score`. By split, `low_score` clips are 105 train, 53 dev, 49 test and 2 test_v1.

| | 10% | 25% | median | 75% | 90% | under 0.5 s | under 1 s | under 2 s |
|---|---|---|---|---|---|---|---|---|
| English stretch (s) | 0.22 | 0.32 | **0.46** | 0.70 | 1.14 | 54% | **87%** | 98% |
| Arabic stretch (s) | 0.16 | 0.34 | 0.78 | 1.50 | 2.46 | 35% | 59% | 84% |

- **Language switches:** 23 per minute of audio.
- **English share:** 21% of labeled speech (7.7 h of labeled speech in 11.2 h of audio).
- **Compared with the first 1,000 clips** (one interviewer, I01), English stretches are a little longer: median 0.46 s instead of 0.38 s.

So the model has to decide every 20–100 ms. Anything that labels 1–2 s windows will blur most English words away; that covers v1's approach and most ready-made language-ID models.

### What "on the fly" costs

- **Latency** is the audio chunk the client sends, plus the lookahead the model waits for, plus compute time.
- **Lookahead:** a model that only looks backward can label each 20 ms frame at once, but it has to guess where a word starts. Waiting 0.2–0.5 s, about one English word, usually recovers most of the accuracy.
- **Measured for every option:**
  - LER (the stage 1 metric) on ArzEn dev.
  - Real-time factor (RTF: compute time divided by audio time) on one CPU core, on 4 cores, and on a GPU.
  - Latency.

### Options

- **A. A small streaming network trained from scratch.**
  - Log-mel features, then a few convolution layers, then a small one-directional GRU (or a conformer with limited lookahead).
  - Outputs one label every 20–40 ms: non-speech, Arabic or English. Speech detection is built in.
  - About 1–3 M parameters. Estimated RTF about 0.01 on one CPU core and 0.2–0.5 s latency.
  - Risk: the least accurate option. 11–60 h of labels is little for learning accented-English cues from scratch.
- **B. A pretrained speech encoder with a light head, on short overlapping windows.**
  - A base-size multilingual self-supervised model (e.g. mHuBERT-147, 95 M parameters) or a small Whisper encoder, with a frame classifier on top, fine-tuned on our labels.
  - Likely the most accurate, because pretraining already separates English sounds from Arabic ones.
  - Heavier: an estimated RTF of 0.05–0.1 per stream on a 4-core CPU (the 300 M aligner measured 0.16), and light work for a GPU.
  - Latency 0.5–1 s, because these encoders want context on both sides.
- **C. B teaches A (distillation).**
  - Train B, then train A to reproduce B's frame outputs on all available audio, including hours with no usable transcript (Seif lecture clips, Mixat train).
  - Gets A's speed with much of B's accuracy, at the cost of a second training round.
- **D. Ready-made parts: a voice-activity detector plus a window-level language-ID model** (e.g. Silero VAD + VoxLingua107).
  - No training needed, but 1–2 s windows can't see 0.4 s English words. Useful as a baseline only.

**Recommendation (before the experiment; see "Decision" below):** C, reached in steps.
- First experiment: train A and B on ArzEn train and compare them on ArzEn dev for LER, speed and latency.
- If A alone comes close to B, ship A and skip distillation.

### Budget (decided)

- **Latency:** under 1 s from speech to label, ideally.
- **Hardware:** must run on a CPU and on a GPU.
- **Streams:** one audio stream at a time.

Under this budget all of A, B and C are viable for a single stream on CPU, so accuracy at a given latency decides.

### First experiment: A vs B on ArzEn

`experiments/stage3_ab.py`, run on the 4-core CPU of the development container.

- **Training data:** ArzEn train, clips with alignment status `ok`.
- **Scoring:** ArzEn dev, against the aligner's labels. These are silver labels, since v1's hand labels are unavailable, and dev is also used to pick the best epoch.
- **A:** `StreamA`, 1.2 M parameters.
  - Two 10 ms log-mel frames are stacked into one 20 ms frame, then a linear layer, a causal convolution (5 frames) and a 2-layer one-directional GRU (256 units).
  - A test checks that feeding audio in chunks gives exactly the output of the whole input, i.e. that it really streams.
  - Lookahead is given by training it to output frame t−k at frame t.
- **B:** a frozen `openai/whisper-base` encoder (Apache-2.0, 20.6 M parameters) with `HeadB` on top: a learned mix of encoder layers 2, 4 and 6, then a linear layer and a 1-layer GRU.
  - Whisper normally pads every input to 30 s; here its positional embeddings are cut to the input length instead.
  - Measured on 2 shared CPU threads: 32 ms to encode a 2 s window.
  - **B offline (`wb`):** the encoder sees the whole clip, including the future. This is the accuracy ceiling.
  - **B streaming (`wbs`):** every 0.24 s the encoder sees the last 2 s of audio and emits the frames that end 0.24 s before the newest audio, so latency is about 0.5 s. Streaming features differ noticeably from offline ones (cosine similarity 0.61 on the last layer), so B is trained on streaming features directly.
  - **Why Whisper rather than mHuBERT-147** (named in the options): mHuBERT-147 is CC-BY-NC-SA, which bars commercial use; Whisper is Apache-2.0 and smaller.
- **Speed:** measured as a live stream on 1 and 4 CPU threads: RTF, 95th-percentile compute per step, and latency (chunk or hop + lookahead + compute).

### Results (ArzEn dev, 1,335 clips, 2.8 h; trained on 3,158 clips, 5.4 h)

Error rates are percent of reference speech. "Wrong language" is speech labelled with the other language.

| | LER (95% CI) | Missed | False alarm | Wrong language | English F1 | Switch F1 | RTF, 1 thread / 4 | Latency |
|---|---|---|---|---|---|---|---|---|
| All-Arabic baseline (given the true speech regions) | 20.8 | 0 | 0 | 20.8 | – | – | – | – |
| A, lookahead 0.2 s | 32.5 (31.3–33.5) | 9.1 | 10.3 | 13.1 | 0.42 | 0.31 | 0.018 / 0.011 | 0.30 s |
| **B streaming** | **23.3 (22.4–24.1)** | 11.2 | 5.3 | 6.8 | 0.64 | 0.50 | 0.23 / 0.10 | 0.54 s / 0.51 s |
| B offline (ceiling, not streamable) | 21.0 (20.2–21.8) | 9.6 | 6.0 | 5.4 | 0.70 | 0.57 | – | – |

- **B beats A by a wide margin.** Paired bootstrap on the same clips, B streaming minus A:
  - LER −9.2 points (95% CI −9.9 to −8.5).
  - Wrong language −6.3 points.
  - English F1 +22 points.
  - Switch F1 +18 points.

  A is 13 times cheaper, but B already fits the budget on one CPU thread, so A's speed buys nothing here.
- **Streaming costs B about 2 points.** Offline minus streaming: LER −2.3 points (CI −2.7 to −1.8), wrong language −1.4 points, switch F1 +7 points.
- **LER is not comparable with the baseline's 20.8.** The baseline is handed the true speech regions; the models must find speech themselves.
  - On the part the baseline does, choosing the language, B streaming is three times better: 6.8% wrong against 20.8%.
  - Speech detection (missed plus false alarm, 16.5 points) is now most of B's error.
- **Most false alarms are boundary jitter. Missed speech is not.**
  - With a 0.1 s forgiveness collar around reference boundaries, B streaming scores LER 17.6: missed 10.8, false alarm 1.6, wrong language 5.1.
  - With a 0.25 s collar it scores 16.4: missed 12.0, false alarm 0.8, wrong language 3.7.
- **Where missed speech is.**
  - 9.5 of the 11.2 points are inside aligned words; only 1.7 are in the short gaps between words that the labels fill in as speech.
  - Shifting the speech/non-speech decision threshold does not help: 0 is already the best setting.
  - Missed speech is spread across recordings, from 7% to 18% per recording.
  - It rises as alignment quality falls: 19% in the quarter of clips with the worst alignment scores, against 7% in the best quarter.
  - So part of it is probably label error (words placed over silence or noise) and part is hard audio. Without hand labels the two can't be separated.
- **Other observations:**
  - B makes too many switches: switch precision 0.41 against recall 0.63. Smoothing at decoding time (stage 5) targets exactly this.
  - B's learned layer weights stay near uniform (0.32, 0.34, 0.34), so all three encoder depths are used.
  - All models overfit after epoch 6–7 of 12; the best dev epoch is kept.
  - GPU speed was not measured, since the container has no GPU. A 20 M-parameter encoder on a 2 s window is light work for any GPU.

Reproduce with `python experiments/stage3_ab.py run ...`; compare saved runs with `python experiments/stage3_ab.py compare a_la0.2 b_wbs_la0 b_wb_la0 --collars 0.1 0.25`. Results are in `results/stage3/`, weights in `data/models/`.

### Decision

**Model B streaming, with a frozen Whisper-base encoder and a small head, is the stage 3 model.**
- It fits the budget on one CPU thread: RTF 0.23, about 0.5 s latency.
- Distillation into A (option C) is not needed for speed, so it is set aside.
- Open levers for B, to try against this result:
  - a longer encoder window (3–4 s): done, see "Several window lengths, merged by confidence" below;
  - more lookahead (up to about 0.5 s, still under 1 s total);
  - fine-tuning the top encoder layers;
  - more training data from the Colab notebook.

### Silence and long streams

`experiments/stage3_stream.py`, run on the chosen model (`b_wbs_la0`).

**Setup:**
- Each dev recording's clips are joined in time order into one continuous stream: 13 streams, 4 h in all.
- Where the recording has a gap, up to 10 s of filler is inserted, 1 h in all. The filler is digital silence or pink noise at −60, −45 or −35 dBFS. Speech in these clips has a median level of −24 dBFS, so −35 dBFS noise is only about 11 dB below the speech.
- Each filler is also run alone for 2 minutes, like an idle microphone.
- The model runs once over each whole stream and keeps its state, as the API will.

| Filler | Gap time | Labelled speech | Away from edges¹ | Phantom bursts per minute¹ | Idle 2 min |
|---|---|---|---|---|---|
| silence | 15.6 min | 0.0% | 0.0% | 0.0 | 0.0% |
| pink noise −60 dBFS | 15.0 min | 0.2% | 0.0% | 0.6 | 0.0% |
| pink noise −45 dBFS | 15.2 min | 0.2% | 0.0% | 0.1 | 0.0% |
| pink noise −35 dBFS | 14.9 min | 0.8% | 0.4% | 2.3 | 0.0% |

¹ More than 0.5 s after speech ends and 0.25 s before it starts again.

- **Silence and steady noise are handled well.** Almost nothing in the gaps is labelled speech. Long idle stretches produce no false speech at all.
- The few phantom bursts at −35 dBFS are very short. Stage 5 smoothing with a minimum segment length should remove them.
- **Running for a long time does no harm.** On the clip parts of the streams, LER is 23.26%, against 23.28% when each clip is scored on its own. The state carried over 15-minute streams does not drift.
- **Not tested yet:**
  - non-speech sounds that are not steady: music, typing, a TV, laughter, coughs;
  - noise close to speech level.

  These need a real noise set, for example MUSAN (CC-BY 4.0).

### Several window lengths, merged by confidence

**Idea (from the owner):**
- Run the encoder on more than one window length, for example 2, 4 and 6 s, each with its own head.
- Every window labels the same 20 ms frames, so lining them up is exact.
- Merge the windows' opinions per frame, using how confident each one is.

**Cost per 0.24 s step:** encoder only, one window at a time as in live use, measured in the cloud container. The heads and the merge cost almost nothing.

| Windows | 1 CPU thread | RTF, 1 thread | RTF, 4 threads |
|---|---|---|---|
| 2 s (current) | 52 ms | 0.22 | 0.09 |
| 4 s | 85 ms | 0.36 | 0.13 |
| 6 s | 126 ms | 0.52 | 0.19 |
| 2 + 4 s | 137 ms | 0.57 | 0.22 |
| 2 + 6 s | 178 ms | 0.74 | 0.28 |
| 2 + 4 + 6 s | 263 ms | 1.10 (falls behind) | 0.40 |

- Latency stays at about 0.5–0.6 s on 4 threads.
- Three windows need at least about 2 CPU cores or a GPU. Two windows still fit on one thread.

**Merge methods to compare:**
1. **Average the probabilities.** The robust default.
2. **Most confident window wins** per frame (highest probability, or lowest entropy). Calibrate each head with temperature scaling first, because networks tend to be overconfident.
3. **Learned merge.** Either a small layer over the windows' log-probabilities, or one head trained on all windows' features together.

The fitted parts of methods 2 and 3 (temperatures, merge layer) must not be scored on the clips they were fitted on, because dev already chooses the best epoch. Fit on half of the dev recordings, score on the other half, then swap.

**Expected gain: modest.**
- The whole-clip (offline) model is only 2.3 points of LER better than the 2 s streaming one, which bounds what longer context can recover.
- Merging usually adds up to about a point more.
- The largest error, missed speech (11%), tracks label quality and won't move much.

**How to evaluate:**
- Use the continuous streams of `experiments/stage3_stream.py`, not single clips.
- ArzEn dev clips have a median length of 5.7 s, so a 6 s window is full for only 40% of dev audio. Per-clip scores therefore undersell long windows.
- Training clips have the same problem. If long windows look promising, also train on joined training clips (consecutive clips of a recording, with silence or noise gaps), the way the streams are built.

**What was run** (on the owner's laptop: RTX 5060 Laptop GPU, 8 GB):

```
python experiments/stage3_ab.py --store <features dir> prep --kinds wbs wbs4 wbs6 --batch 64
python experiments/stage3_ab.py --store <features dir> run --model b --features wbs4 --epochs 12
python experiments/stage3_ab.py --store <features dir> run --model b --features wbs6 --epochs 12
python experiments/stage3_ab.py --store <features dir> compare b_wbs_la0 b_wbs4_la0 b_wbs6_la0
python experiments/stage3_fusion.py b_wbs_la0 b_wbs4_la0 b_wbs6_la0 --batch 64
```

- **Features** for the three window lengths on ArzEn train and dev (4,493 clips, 8.2 h): 27 minutes on the GPU, about 4.3 GB per window length.
- **Same features as before:** the 2 s model, re-scored on features made with newer `transformers` on the GPU, gives LER 23.28%, as in the cloud container.
- **Training:** each head trains in 3–4 minutes on the GPU. Like the 2 s head, both are best at epoch 4 of 12.
- **`experiments/stage3_fusion.py`:**
  - runs every head over the continuous dev streams of `stage3_stream.py`: 13 recordings plus 4 idle streams, 3.95 h;
  - caches each head's per-frame probabilities;
  - scores every single window and every merge of two or three;
  - fits the fitted merges on one half of the streams and scores them on the other, then swaps the halves.
- **Long streams on a GPU:** cuDNN's GRU rejects a whole 15-minute stream in one call. The heads now run over long streams in chunks with their state carried over (`csld.models.run_in_chunks`); a test checks this equals one call.

**Results per clip** (1,335 dev clips):

| | LER (95% CI) | Missed | False alarm | Wrong language | English F1 | LER vs 2 s (95% CI) |
|---|---|---|---|---|---|---|
| 2 s | 23.28 (22.4–24.1) | 11.24 | 5.25 | 6.78 | 0.64 | – |
| 4 s | 22.78 (21.9–23.7) | 10.83 | 5.40 | 6.55 | 0.64 | −0.50 (−0.74 to −0.24) |
| 6 s | 22.71 (21.9–23.6) | 10.82 | 5.38 | 6.51 | 0.66 | −0.57 (−0.84 to −0.32) |

**Results in continuous streams** (clip parts of the dev streams; RTF from the cost table above):

| | LER (95% CI) | Missed | False alarm | Wrong language | Switch F1 | Speech in −35 dBFS gaps¹ | RTF, 1 thread | LER vs 2 s (95% CI) |
|---|---|---|---|---|---|---|---|---|
| 2 s | 23.26 (22.4–24.1) | 11.11 | 5.47 | 6.69 | 0.50 | 0.45% | 0.22 | – |
| 4 s | 22.18 (21.3–23.0) | 10.72 | 5.37 | 6.09 | 0.51 | 0.75% | 0.35 | −1.08 (−1.33 to −0.79) |
| 6 s | 22.25 (21.5–23.1) | 10.75 | 5.40 | 6.09 | 0.52 | 0.03% | 0.53 | −1.02 (−1.32 to −0.71) |
| 2 + 4 s, average | 22.13 (21.3–23.0) | 10.73 | 5.35 | 6.05 | 0.53 | 0.45% | 0.57 | −1.13 (−1.30 to −0.97) |
| 2 + 6 s, average | 21.90 (21.1–22.7) | 10.76 | 5.32 | 5.82 | 0.54 | 0.10% | 0.74 | −1.36 (−1.55 to −1.17) |
| **4 + 6 s, average** | **21.72 (20.9–22.6)** | 10.60 | 5.33 | 5.79 | 0.54 | 0.09% | 0.88 | **−1.54 (−1.80 to −1.25)** |
| 2 + 4 + 6 s, average | 21.71 (20.9–22.6) | 10.63 | 5.31 | 5.77 | 0.54 | 0.14% | 1.10 | −1.55 (−1.74 to −1.34) |

¹ Away from edges, as in the silence table above.
- Digital silence and −60 dBFS noise stay at or below 0.05% for every system.
- At −45 dBFS, only 4 s alone goes above 0.05%, with 0.25%.
- The 2-minute idle streams get no speech at all from any system.

**Merge methods** (on 4 + 6 s; the other combinations rank the same way):

| Method | LER | Missed | False alarm | Wrong language |
|---|---|---|---|---|
| Average | 21.72 | 10.60 | 5.33 | 5.79 |
| Most confident window (highest probability) | 21.73 | 10.55 | 5.37 | 5.81 |
| Most confident window (lowest entropy) | 21.73 | 10.44 | 5.46 | 5.83 |
| Learned (logistic regression over log-probabilities) | 21.97 | 11.36 | 4.85 | 5.76 |

**Paired comparisons in the streams:**
- 6 s minus 4 s: LER +0.06 (−0.17 to +0.30). A tie.
- 4 + 6 s average minus 4 s: LER −0.47 (−0.60 to −0.33); wrong language −0.31; switch F1 +2.4 points (+1.5 to +3.3).
- 2 + 4 + 6 s minus 4 + 6 s: LER −0.01 (−0.12 to +0.10). The 2 s window adds nothing.

**What the results show:**
- **Longer windows help, and per-clip scores undersell them, as expected.** The gain over 2 s is about 0.5 points per clip and about 1 point in streams, where long windows are full.
- **4 s and 6 s alone are equally good.**
  - 6 s finds more English: English F1 0.68 against 0.66 in the streams.
  - 6 s makes almost no phantom speech in noise; 4 s makes the most of the three.
- **Merging two windows adds about half a point** on top of the better one, mostly in the language decision (wrong language 5.8% against 6.1%) and in switch placement.
- **Averaging is enough.**
  - Picking the most confident window gives the same LER.
  - The learned merge trades missed speech for false alarms and loses 0.25 points.
  - The heads are slightly underconfident, not overconfident: fitted temperatures are 0.88–0.94.
- **The gain matches the expected bound.** The offline (whole-clip) model was 2.3 points better than 2 s streaming; 4 + 6 s recovers 1.5 of them.
- **Missed speech barely moves** (11.1% to 10.6%), as expected: it tracks label quality.

**Speed on the owner's laptop** (`stage3_ab.py run`; a live stream, one window alone):

| Window | RTF, 1 CPU thread | RTF, 4 threads | RTF, GPU | Latency, 1 thread |
|---|---|---|---|---|
| 4 s | 0.33 | 0.17 | 0.032 | 0.56 s |
| 6 s | 0.49 | 0.23 | 0.038 | 0.61 s |

Both windows together cost the sum: RTF about 0.82 on 1 thread, 0.40 on 4 threads and 0.07 on the GPU. Latency stays under about 0.7 s, since the lookahead is unchanged.

**Options:**
1. **4 + 6 s, averaged.** The best: −1.5 points against 2 s. Runs comfortably on 2 or more CPU cores or a GPU; on 1 thread it uses about 85% of real time.
2. **4 s alone.** Two thirds of the gain (−1.1 points) at RTF 0.35 on 1 thread.
3. **Keep 2 s.**

**Recommendation:** option 1, with option 2 as the fallback on a single-core machine. The 4 s head is part of the pair, so the fallback only switches off the 6 s window; there is no second model to maintain.

**Decision (owner): option 1.**
- The stage 3 model is now two streaming heads on the frozen Whisper-base encoder, one on a 4 s window (`b_wbs4_la0`) and one on a 6 s window (`b_wbs6_la0`), with their probabilities averaged per 20 ms frame.
- On a single-core machine, only the 4 s head runs.
