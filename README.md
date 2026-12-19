<div align="center">

# 🎙️ Multilingual ASR Dataset Curation Pipeline

**From raw, unlabelled call audio to a training-ready speech dataset, with every quality check measured.**

![Python](https://img.shields.io/badge/python-3.11-3776AB?logo=python&logoColor=white)
![Languages](https://img.shields.io/badge/languages-hi%20%C2%B7%20bn%20%C2%B7%20gu%20%C2%B7%20ta%20%C2%B7%20kn-orange)
![Tests](https://img.shields.io/badge/tests-50%20passing-brightgreen)
![Yield](https://img.shields.io/badge/yield-44.2%20min%20%2F%20hour-blue)
![Speaker error](https://img.shields.io/badge/speaker%20confusion-0.7%25-success)

*Gnani.ai assignment · Data + Solutions role*
*Sanoer Soni · B.Tech ECE (AI/ML), MIT World Peace University, Pune*

</div>

---

## ✨ At a glance

5.5 hours of real call audio in five Indian languages went in. Out came **1,944 single-speaker clips (243.6 min)**, each with a checked transcript, a language label and 90+ metadata fields, ready for NeMo or Kaldi.

<table>
<tr>
<td align="center"><h3>243.6 min</h3>training-ready audio</td>
<td align="center"><h3>44.2 min/h</h3>yield per hour of raw audio</td>
<td align="center"><h3>0.7%</h3>speaker confusion</td>
<td align="center"><h3>496 / 585</h3>injected errors caught</td>
<td align="center"><h3>99.77%</h3>speech coverage</td>
</tr>
</table>

| Outcome | Clips | Minutes |
|---|---:|---:|
| ✅ Accepted for training | 1,944 | **243.6** (Tier A: 210.9) |
| 👀 Sent for human review | 596 | 74.7 |
| ❌ Rejected | 95 | 2.3 |

> [!NOTE]
> **The rule behind every stage:** a check is trusted only after it has been measured on this data. Checks that could not show they catch real problems were changed or removed.

---

## 🧭 How it works

```mermaid
flowchart LR
    A[🎧 Raw call audio<br/>5 languages] --> S1
    S1[1 · Segmentation<br/>Prisma diarization + Silero VAD] --> S2
    S2[2 · Language ID<br/>script + IndicConformer + VoxLingua] --> S3
    S3[3 · Transcription<br/>Prisma + 2 second opinions] --> S4
    S4[4 · Accuracy<br/>CTC word-level fit, tiers] --> S5
    S5[5 · Error detection<br/>hallucinations, negations, numbers] --> S6
    S6[6 · Conflicts<br/>measured flag strength] --> S7
    S7[7 · Metadata<br/>split, fingerprints, exports] --> D
    D[(📦 Dataset<br/>accept · review · reject)]
```

Each of the assignment's seven questions maps to one stage. Click a stage to expand it.

<details>
<summary><b>1 · Segmentation</b>: one speaker, one utterance per clip</summary>

- **Diarization** with Gnani's Prisma v3.0 batch API gives the speaker turns.
- **Silero VAD** marks speech and pauses at 32 ms resolution. Turns over 30 s are re-cut at natural pauses.
- **Stereo recordings** carry one speaker per channel, so the channel itself is an exact speaker label.
- **Noise gate vs dropout.** Phones often mute the line between words. A 12 dB edge-energy rule separates that harmless silence from real dropouts: 147 suspects became 2.
- **Zero-gap speaker switches** go to review. In a listening audit, 56% of flagged clips had a speaker problem, against 4.6% of unflagged ones.

**Measured against ground truth.** The stereo files were mixed to mono and diarized. Since each channel is one known person, this gives exact labels for free:

| Measure | Result |
|---|---|
| Speaker confusion | **0.7%** (0.0% with 0.25 s collar) |
| Missed speech | 0.7% |
| Clips with a second speaker | 2.7% |

</details>

<details>
<summary><b>2 · Language identification</b>: even for one-word turns</summary>

- **Script** gives the first guess; **two acoustic models** confirm it: IndicConformer's language head, and VoxLingua107 (ECAPA) for clips of 3 s or more.
- **Trust is measured per language.** IndicConformer held for only 26% of Gujarati clips, so Gujarati uses VoxLingua instead (79%, rising to 88% on longer clips).
- **Short turns** ("ok", "haan") inherit the conversation's language, with English recorded as secondary.
- Forced-script text never counts as proof on its own.

**93.5%** of accepted minutes carry HIGH confidence, and HIGH always requires audio or human evidence.

</details>

<details>
<summary><b>3 · Transcription</b>: one main model, two independent second opinions</summary>

| Model | Role |
|---|---|
| Gnani Prisma v3.0 | Training transcript |
| AI4Bharat IndicConformer-600M | Second opinion + acoustic judge (CTC, so it can be aligned to audio) |
| Whisper large-v3-turbo | Second opinion with independent errors |

- **Full provenance** on every clip: every candidate text, the selected one, model versions, parameters, Prisma request ID.
- **Negations and numbers are extracted before cleaning**, so normalisation can never drop a "नहीं".
- Every shortcut was A/B tested. Context passing changed no negations or numbers.

</details>

<details>
<summary><b>4 · Accuracy for training</b>: word-by-word against the audio</summary>

- **CTC forced alignment** scores every word against the audio. A word below -8 was most likely never spoken.
- **Missing-word check**: words IndicConformer hears clearly that the transcript lacks.
- **Consonant-skeleton comparison**: vowels removed after romanisation, so "कलर", "color" and "kalar" all become `klr` and spelling stops counting as disagreement.
- **Tiers**: A = independently confirmed (1,637 clips, 210.9 min), B = lighter evidence (307 clips).
- **Injection testing**: correct transcripts damaged on purpose to measure how often the checks notice.

Tier A scored **9.7% character error rate** on clips matching a FLEURS human reference.

</details>

<details>
<summary><b>5 · Error detection</b>: incorrect, incomplete, hallucinated</summary>

- Repetition loops, text over silence, wrong script, abnormal speaking rate.
- **Negation rules per language**: Kannada/Tamil verb suffixes ("ಮಾಡಲ್ಲ"), Hindi "है ना?" as a question tag, Kannada "ಇವೆಲ್ಲ" ("all of these") excluded.
- Number mismatches between models.
- Nothing is auto-corrected: the pipeline flags, a human decides.

**496 of 585** injected errors caught with **1 false alarm in 277**. Single-word errors: **56-78%** caught, against 0-5% with Whisper agreement alone.

</details>

<details>
<summary><b>6 · Conflicting signals</b>: each flag trusted as much as it has earned</summary>

| Flag | Strength (likelihood ratio) |
|---|---|
| Missing negation | 55× |
| Whisper disagreement | 49× |
| Speaker switch (human audit) | 12× |
| Low word fit | 6.7× |

- **One model, one vote**: IndicConformer's three signals overlap up to 71%, so they count once.
- **"Close enough" per language**: cutoffs from 0.23 (Kannada) to 0.45 (Tamil, Gujarati), measured on clean clips.
- **Matched-speaker validation** for flags without an injection test.
- **Ranked review queue**: about 1.8× more real problems in the first quarter of review time.
- **Decision trace** on every clip.

</details>

<details>
<summary><b>7 · Metadata</b>: ready to train on, not just to store</summary>

- **90+ fields** in seven groups, every one documented in [`docs/FIELDS.md`](docs/FIELDS.md); a test fails the build if one is undocumented.
- **SHA-1 fingerprint** for every clip.
- **Leak-free train/dev/test split by recording**: no voice or conversation in two splits.
- **NeMo manifests** and **Kaldi directories** (`wav.scp`, `text`, `utt2spk`, `spk2utt`, `utt2lang`, `utt2dur`).
- **SNR per clip**, with noise-gated audio (71%) marked `gated` instead of given a misleading value.

</details>

---

## 📁 Repository layout

One folder per stage, each with its own README listing its nodes, what they read and what they write.

```
core/                    shared library: utilities, CTC alignment, decision rules, negation rules
stage1_segmentation/     diarization, VAD, segmenting, speaker checks, DER on stereo ground truth
stage2_language/         script + IndicConformer + VoxLingua107 language ID
stage3_transcription/    second-opinion transcripts, context A/B test, provenance
stage4_accuracy/         CTC word fit, tiers, judge, decision trace, audio export
stage5_error_detection/  negation / number checks, error-injection tests
stage6_conflicts/        flag strength, matched-speaker validation, ranked review
stage7_metadata/         fingerprints, SNR, split, schema, NeMo + Kaldi exports
tests/                   50-check suite, conflict scenarios, SHA-1 freeze
docs/FIELDS.md           every metadata field explained
run_pipeline.sh          the whole pipeline in order
```

> [!IMPORTANT]
> The dataset (audio, manifests, exports) is **not in this repository** because the source audio is confidential. It has been shared privately with Gnani on Google Drive.

---

## 🚀 Running it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Add a Gnani API key (`GNANI_API_KEY`) and a Hugging Face token (`HF_TOKEN`, IndicConformer is gated) to `.env`, put the audio in `data/combined_audio/`, then:

```bash
./run_pipeline.sh
```

Every step also runs on its own, e.g. `python stage4_accuracy/stage4_decide.py --sr16`. All API responses and model outputs are cached, so re-runs are fast and reproducible.

| | |
|---|---|
| 💰 **Cost** | ~₹0.33 per audio minute on Prisma: ~₹110 for this dataset, ~₹20,000 per 1,000 hours. Everything else runs locally. |
| 📈 **Scale** | Each recording is processed independently, so the pipeline parallelises across machines. Whisper is optional at scale. |
| 🔒 **Reproducible** | Rules and outputs frozen with SHA-1 fingerprints; 50 automated checks on every build. |

---

## 🔭 Next steps

1. Boundary refinement so final syllables are never trimmed by early segment ends.
2. Native-speaker spot checks for Bengali, Gujarati, Tamil and Kannada, matching the Hindi audit.
3. Speaker embeddings to link the same person across recordings for a fully speaker-disjoint split.

<div align="center"><sub>Built by Sanoer Soni · December 2026</sub></div>
