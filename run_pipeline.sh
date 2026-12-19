#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python stage1_segmentation/run_prisma_batch_all.py
python stage1_segmentation/fetch_prisma_batch_all.py
python stage1_segmentation/dump_vad.py
python stage1_segmentation/stage1_segments.py
python stage1_segmentation/stage2_repair.py
python stage1_segmentation/stage1b_speaker_boundary.py
python stage1_segmentation/stage1b_coverage.py
python stage2_language/acoustic_lid.py
python stage2_language/voxlingua_lid.py
python stage2_language/stage2b_language.py
python stage3_transcription/stage3_whisper.py
python stage3_transcription/stage3b_indicconformer.py
python stage4_accuracy/stage4_decide.py --sr16
python stage3_transcription/stage3c_transcripts.py
python stage5_error_detection/stage5c_detect.py
python stage4_accuracy/stage4_decide.py --sr16
python stage6_conflicts/stage6b_reliability.py
python stage6_conflicts/stage6c_flag_proxy.py
python stage7_metadata/stage7_metadata.py
python tests/test_stage1.py
python tests/freeze_rules.py
