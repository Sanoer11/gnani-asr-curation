# Stage 1: Segmentation

Turns long multi-speaker recordings into single-speaker utterance clips, and measures how accurate the speaker labels are.

| Node | What it does | Reads | Writes |
|---|---|---|---|
| `run_prisma_batch_all.py` | Uploads every channel to Prisma v3.0 batch with diarization | data/combined_audio | outputs/prisma_batch |
| `fetch_prisma_batch_all.py` | Downloads the batch transcripts and speaker turns | batch job | outputs/prisma_batch |
| `dump_vad.py` | Runs Silero VAD once per channel and caches 32 ms speech probabilities | audio | outputs/pipeline/vad |
| `stage1_segments.py` | Builds segments from Prisma turns; stereo channel = speaker; gate-vs-dropout check; junk filters | prisma_batch, vad | segments_stage1.jsonl |
| `stage2_repair.py` | Re-cuts turns over 30 s at pauses and re-transcribes the pieces (Prisma REST) | segments_stage1 | segments_stage2.jsonl |
| `stage1b_speaker_boundary.py` | Speaker-source labels, zero-gap speaker-switch flag, overlap, queued boundary repairs | segments_stage1/2 | stage1b_annotations.jsonl |
| `stage1b_coverage.py` | Duration reconciliation: source vs channel vs VAD speech vs covered | segments_stage2, vad | duration_reconciliation.json |
| `der_stereo.py` | Diarization error rate on mono mixes of the stereo files, scored against the channels (`submit`, `fetch`, `score`) | stereo audio | diarization_der.json |

Run from the repository root, for example `python stage1_segmentation/run_prisma_batch_all.py`.
