# Stage 3: Transcription

Collects independent second-opinion transcripts and records full provenance for the training text.

| Node | What it does | Reads | Writes |
|---|---|---|---|
| `stage3_whisper.py` | Whisper large-v3-turbo transcripts (mlx, Apple Silicon) | segments_stage2 | whisper_stage3.jsonl |
| `stage3b_indicconformer.py` | IndicConformer transcripts and cached CTC log-probs for alignment | segments_stage2 | ic_stage3b.jsonl, outputs/ic_lp |
| `context_test.py` | A/B test of passing the previous sentence to Prisma as context | segments_stage2 | context_test.jsonl |
| `stage3c_transcripts.py` | Provenance per clip, critical tokens extracted before normalisation, repair verification | all of the above | transcript_provenance.jsonl |

Run from the repository root, for example `python stage3_transcription/stage3_whisper.py`.
