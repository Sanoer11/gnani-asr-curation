import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "core"))
import json, os, subprocess, sys, time
from collections import Counter
from pathlib import Path
import requests
import soundfile as sf
from dotenv import load_dotenv

load_dotenv()
H = {"X-API-Key-ID": os.environ["GNANI_API_KEY"]}
BASE = "https://api.vachana.ai/stt/v3/batch/jobs"
AUDIO = Path("data/combined_audio")
OUT = Path("outputs/prisma_batch")
ENC = OUT / "encoded"
ENC.mkdir(parents=True, exist_ok=True)
DONE = {"audio_033_ch0"}

todo = []
for p in sorted(AUDIO.glob("*.wav")):
    info = sf.info(str(p))
    if info.duration <= 60:
        continue
    for ch in range(info.channels):
        name = f"{p.stem}_ch{ch}"
        if name in DONE:
            continue
        enc = ENC / f"{name}.ogg"
        if not enc.exists():
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(p), "-af", f"pan=mono|c0=c{ch}",
                            "-ar", "16000", "-c:a", "libopus", "-b:a", "24k", str(enc)], check=True)
        mb = enc.stat().st_size / 1e6
        if mb >= 10:
            sys.exit(f"{enc.name} is {mb:.1f} MB, over the 10 MB direct-upload limit")
        todo.append(enc)
        print(f"ready {enc.name} {mb:.2f} MB")

cfg = {"model": "prisma-v3.0", "language_code": "indic-auto", "mode": "transcribe",
       "format": "codemix", "with_diarization": True, "num_speakers": 4}
handles = [("files", (e.name, e.open("rb"), "audio/ogg")) for e in todo]
r = requests.post(BASE, headers=H, timeout=900,
                  files=[("config", (None, json.dumps(cfg), "application/json"))] + handles)
for _, (_, fh, _) in handles:
    fh.close()
print("create:", r.status_code, r.text[:300])
r.raise_for_status()
job = r.json()["job_id"]
(OUT / "job_id.txt").write_text(job)
print("start:", requests.post(f"{BASE}/{job}/start", headers=H, timeout=60).status_code)
t0 = time.time()
while True:
    st = requests.get(f"{BASE}/{job}", headers=H, timeout=60).json().get("status")
    print(f"{time.time() - t0:5.0f}s status={st}")
    if st in ("COMPLETED", "PARTIAL_FAILURE", "FAILED", "START_FAILED", "CANCELLED"):
        break
    time.sleep(20)
