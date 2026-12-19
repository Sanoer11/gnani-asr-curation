import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "core"))
import json, sys, time
from collections import defaultdict
from pathlib import Path
import mlx_whisper
from common import load16

REPO = "mlx-community/whisper-large-v3-turbo"
AUDIO = Path("data/combined_audio")
IN = Path("outputs/pipeline/segments_stage2.jsonl")
OUT = Path("outputs/pipeline/whisper_stage3.jsonl")
CACHE = Path("outputs/whisper_cache")
CACHE.mkdir(parents=True, exist_ok=True)
LANGS = {"hi", "bn", "gu", "ta", "kn"}

rows = [json.loads(l) for l in IN.open()]
todo = [r for r in rows if (r["final_text"] or "").strip() and r["dur_s"] >= 1.0 and r["dur_s"] <= 30.0
        and r["rec_lang"] in LANGS and "NON_LEXICAL" not in r["flags"]]
limit = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else None
if limit:
    todo = todo[:limit]
mins = sum(r["dur_s"] for r in todo) / 60
print(f"whisper on {len(todo)} segments, {mins:.1f} min audio, about {mins / 11.5 + len(todo) * 0.25 / 60:.0f} min wall time")

units = defaultdict(list)
for r in todo:
    units[(r["source_file"], r["channel"])].append(r)
done, t0 = 0, time.time()
with OUT.open("w") as f:
    for (file, ch), rs in units.items():
        x = None
        for r in rs:
            cf = CACHE / f"{r['seg_id']}.json"
            if cf.exists():
                rec = json.loads(cf.read_text())
            else:
                if x is None:
                    x = load16(AUDIO / file, ch)
                seg = x[int(r["start_s"] * 16000):int(r["end_s"] * 16000)]
                w = mlx_whisper.transcribe(seg, path_or_hf_repo=REPO, language=r["rec_lang"], temperature=0.0,
                                           condition_on_previous_text=False, verbose=None)
                ss = w.get("segments") or []
                rec = {"seg_id": r["seg_id"], "whisper_text": (w.get("text") or "").strip(),
                       "w_avg_logprob": round(sum(s["avg_logprob"] for s in ss) / len(ss), 3) if ss else None,
                       "w_no_speech_prob": round(max(s["no_speech_prob"] for s in ss), 3) if ss else None,
                       "w_lang": r["rec_lang"], "w_model": REPO}
                cf.write_text(json.dumps(rec, ensure_ascii=False))
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            done += 1
            if done % 100 == 0:
                el = time.time() - t0
                print(f"  {done}/{len(todo)}  {el / 60:.1f} min elapsed")
print(f"done {done} -> {OUT}")
