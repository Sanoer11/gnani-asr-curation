import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "core"))
import json, sys, time
from collections import defaultdict
from pathlib import Path
import numpy as np
from common import load16
from ctc_score import Scorer
from ic_core import LP_DIR, Vocab, analyze

AUDIO = Path("data/combined_audio")
IN = Path("outputs/pipeline/segments_stage2.jsonl")
OUT = Path("outputs/pipeline/ic_stage3b.jsonl")
LANGS = {"hi", "bn", "gu", "ta", "kn"}
LP_DIR.mkdir(parents=True, exist_ok=True)

sc = Scorer()
vf = LP_DIR / "vocab.json"
if not vf.exists():
    vf.write_text(json.dumps({l: sc.m.vocab[l] for l in LANGS}, ensure_ascii=False))
vocab = Vocab(vf)
rows = [json.loads(l) for l in IN.open()]
todo = [r for r in rows if (r["final_text"] or "").strip() and 1.0 <= r["dur_s"] <= 30.0 and r["rec_lang"] in LANGS
        and "NON_LEXICAL" not in r["flags"]]
print(f"IndicConformer on {len(todo)} segments, {sum(r['dur_s'] for r in todo) / 60:.1f} min")
units = defaultdict(list)
for r in todo:
    units[(r["source_file"], r["channel"])].append(r)
t0, done = time.time(), 0
with OUT.open("w") as f:
    for (file, ch), rs in units.items():
        x = None
        for r in rs:
            lpf = LP_DIR / f"{r['seg_id']}.npz"
            if lpf.exists():
                lp = np.load(lpf)["lp"]
            else:
                if x is None:
                    x = load16(AUDIO / file, ch)
                enc, lens = sc.logprobs(x[int(r["start_s"] * 16000):int(r["end_s"] * 16000)].copy())
                lp = sc.lang_lp(enc, lens, r["rec_lang"]).numpy().astype(np.float16)
                np.savez_compressed(lpf, lp=lp)
            rec = {"seg_id": r["seg_id"], "final": analyze(lp, r["rec_lang"], r["final_text"], vocab)}
            if (r["prisma_text"] or "").strip() and r["prisma_text"] != r["final_text"]:
                rec["prisma"] = analyze(lp, r["rec_lang"], r["prisma_text"], vocab)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            done += 1
            if done % 200 == 0:
                print(f"  {done}/{len(todo)}  {(time.time() - t0) / 60:.1f} min")
print(f"done {done} -> {OUT}")
