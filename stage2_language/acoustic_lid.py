import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "core"))
import json, time
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from common import load16
from ctc_score import Scorer

AUDIO = Path("data/combined_audio")
OUT = Path("outputs/pipeline/acoustic_lid.jsonl")
LANGS = ["hi", "bn", "gu", "ta", "kn", "mr", "pa", "te", "ml", "or", "as", "ur"]
sc = Scorer()
masks = {}
for l in LANGS:
    if l in sc.m.language_masks:
        m = np.asarray(sc.m.language_masks[l])
        masks[l] = np.flatnonzero(m) if m.dtype == bool or set(np.unique(m)) <= {0, 1} and len(m) > 300 else m.astype(int)
print("tokens per language:", {l: len(m) for l, m in masks.items()})
blank_full = {l: int(m[sc.blank]) for l, m in masks.items()}
print("blank index per language (full vocab):", sorted(set(blank_full.values())))
rows = [json.loads(l) for l in open("outputs/pipeline/segments_stage2.jsonl")]
todo = [r for r in rows if r["dur_s"] >= 0.3]
units = defaultdict(list)
for r in todo:
    units[(r["source_file"], r["channel"])].append(r)
print(f"acoustic language scoring on {len(todo)} segments")
t0, n = time.time(), 0
with OUT.open("w") as f:
    for (file, ch), rs in units.items():
        x = load16(AUDIO / file, ch)
        for r in rs:
            seg = x[int(r["start_s"] * 16000):int(r["end_s"] * 16000)].copy()
            enc, lens = sc.logprobs(seg)
            raw = sc.m.models["ctc_decoder"].run(["logprobs"], {"encoder_output": enc})[0][0][: int(lens[0])]
            full = torch.from_numpy(raw).double().log_softmax(-1).numpy()
            pb = np.exp(full[:, sorted(set(blank_full.values()))]).sum(1)
            speech = pb < 0.5
            scores = {}
            for l, m in masks.items():
                tok = np.delete(m, sc.blank)
                mass = np.logaddexp.reduce(full[:, tok], axis=1)
                scores[l] = float(mass[speech].mean()) if speech.sum() else None
            valid = {l: v for l, v in scores.items() if v is not None}
            ranked = sorted(valid, key=lambda l: -valid[l])
            rec = {"seg_id": r["seg_id"], "speech_frames": int(speech.sum()), "scores": {l: round(v, 3) for l, v in valid.items()},
                   "acoustic_lang": ranked[0] if ranked else None,
                   "margin": round(valid[ranked[0]] - valid[ranked[1]], 3) if len(ranked) > 1 else None}
            f.write(json.dumps(rec) + "\n")
            n += 1
            if n % 300 == 0:
                print(f"  {n}/{len(todo)} {(time.time() - t0) / 60:.1f} min")
print(f"done {n} -> {OUT}")
recs = {j["seg_id"]: j for j in map(json.loads, OUT.open())}
read = [r for r in rows if r["source_kind"] == "short_rest" and r["rec_lang"] in ("hi", "bn", "gu", "ta", "kn")]
ok = sum(1 for r in read if recs.get(r["seg_id"], {}).get("acoustic_lang") == r["rec_lang"])
print(f"sanity: acoustic language matches the recording language on {ok}/{len(read)} short read clips")
