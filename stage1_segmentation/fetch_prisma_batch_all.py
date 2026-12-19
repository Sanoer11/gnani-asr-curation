import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "core"))
import json, os, sys
from collections import Counter
from pathlib import Path
import requests
from dotenv import load_dotenv

load_dotenv()
H = {"X-API-Key-ID": os.environ["GNANI_API_KEY"]}
BASE = "https://api.vachana.ai/stt/v3/batch/jobs"
OUT = Path("outputs/prisma_batch")
job = sys.argv[1] if len(sys.argv) > 1 else (OUT / "job_id.txt").read_text().strip()
files = requests.get(f"{BASE}/{job}/files", headers=H, timeout=60).json()
(OUT / f"files_{job}.json").write_text(json.dumps(files, ensure_ascii=False, indent=2))
items = files.get("data", [])
if not items:
    print(json.dumps(files, ensure_ascii=False, indent=2)[:1500])
print(f"items {len(items)} | pagination {files.get('pagination')}")
for it in items:
    url = it.get("transcript_url")
    if not url:
        print("no url:", {k: it.get(k) for k in ("file_name", "original_path", "status", "error")})
        continue
    doc = requests.get(url, timeout=120).json()
    name = Path(doc.get("original_path", it.get("file_name", "unknown"))).stem
    (OUT / f"{name}_transcript.json").write_text(json.dumps(doc, ensure_ascii=False, indent=2))
    segs = doc.get("segments", [])
    durs = [float(s["end_time"]) - float(s["start_time"]) for s in segs] or [0]
    langs = Counter(s.get("language_detected") for s in segs)
    top = langs.most_common(1)[0] if langs else ("-", 0)
    print(f"{name:16} dur {doc.get('duration_seconds', 0):7.1f}s | segs {len(segs):4} | "
          f"spk {dict(Counter(s.get('speaker_id') for s in segs))} | med {sorted(durs)[len(durs) // 2]:.1f}s "
          f"max {max(durs):.1f}s | lang {top[0]} {top[1]}/{len(segs)} off-lang {len(segs) - top[1]}")
