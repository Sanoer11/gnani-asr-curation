import sys, pathlib; _root = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(_root / "core"), str(_root / "stage5_error_detection")]
import hashlib, json, time
from pathlib import Path

files = ["core/rules.py", "stage4_accuracy/stage4_decide.py", "core/ic_core.py", "core/langid.py", "stage2_language/stage2b_language.py",
         "stage1_segmentation/stage1b_speaker_boundary.py", "stage3_transcription/stage3c_transcripts.py", "core/common.py",
         "stage6_conflicts/stage6b_reliability.py", "stage7_metadata/stage7_metadata.py", "outputs/final/metadata_schema.json", "outputs/final/judge_cutoffs.json", "outputs/final/flag_reliability.json", "outputs/final/calibration.json", "outputs/final/manifest_accepted.jsonl", "outputs/final/review_queue.jsonl", "outputs/final/rejected.jsonl"]
rec = {"frozen_at": time.strftime("%Y-%m-%d %H:%M:%S %z"), "purpose": "decision rules frozen before the blind Hindi evaluation",
       "sha1": {f: hashlib.sha1(Path(f).read_bytes()).hexdigest() for f in files}}
Path("outputs/final/frozen_rules.json").write_text(json.dumps(rec, indent=1))
print("frozen:", rec["frozen_at"])
for f, h in rec["sha1"].items():
    print(f"  {h[:12]}  {f}")
