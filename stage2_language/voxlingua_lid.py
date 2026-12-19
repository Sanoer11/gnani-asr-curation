import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "core"))
import json, time
from collections import defaultdict
from pathlib import Path
import torch
from speechbrain.inference.classifiers import EncoderClassifier
from common import load16

AUDIO = Path("data/combined_audio")
OUT = Path("outputs/pipeline/voxlingua_lid.jsonl")
KEEP = ["hi", "ur", "pa", "mr", "gu", "bn", "as", "or", "ta", "kn", "te", "ml", "en", "ne", "sa"]
clf = EncoderClassifier.from_hparams(source="speechbrain/lang-id-voxlingua107-ecapa", savedir="outputs/models/voxlingua107",
                                     run_opts={"device": "cpu"})
labels = [clf.hparams.label_encoder.decode_ndim(i) for i in range(len(clf.hparams.label_encoder))]
codes = [l.split(":")[0].strip() for l in labels]
print("classes:", len(codes), "| ours present:", [c for c in KEEP if c in codes])
rows = [json.loads(l) for l in open("outputs/pipeline/segments_stage2.jsonl")]
todo = [r for r in rows if r["dur_s"] >= 0.3]
units = defaultdict(list)
for r in todo:
    units[(r["source_file"], r["channel"])].append(r)
t0, n = time.time(), 0
with OUT.open("w") as f, torch.no_grad():
    for (file, ch), rs in units.items():
        x = load16(AUDIO / file, ch)
        for r in rs:
            seg = torch.from_numpy(x[int(r["start_s"] * 16000):int(r["end_s"] * 16000)].copy()).unsqueeze(0)
            out_prob = clf.classify_batch(seg)[0][0]
            lp = torch.log_softmax(out_prob, -1)
            top = torch.topk(lp, 5)
            rec = {"seg_id": r["seg_id"], "top5": [(codes[i], round(float(v), 3)) for v, i in zip(top.values, top.indices)],
                   "scores": {c: round(float(lp[codes.index(c)]), 3) for c in KEEP if c in codes}}
            f.write(json.dumps(rec) + "\n")
            n += 1
            if n % 300 == 0:
                print(f"  {n}/{len(todo)} {(time.time() - t0) / 60:.1f} min")
print(f"done {n} -> {OUT}")
recs = {j["seg_id"]: j for j in map(json.loads, OUT.open())}
read = [r for r in rows if r["source_kind"] == "short_rest" and r["rec_lang"] in ("hi", "bn", "gu", "ta", "kn")]
ok = sum(1 for r in read if recs[r["seg_id"]]["top5"][0][0] == r["rec_lang"])
print(f"sanity: top language matches recording language on {ok}/{len(read)} short read clips")
