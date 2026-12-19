import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "core"))
import json
from collections import defaultdict
from pathlib import Path
import soundfile as sf

AUDIO = Path("data/combined_audio")
VAD = Path("outputs/pipeline/vad")
vidx = json.loads((VAD / "index.json").read_text())
rows = [json.loads(l) for l in open("outputs/pipeline/segments_stage2.jsonl")]
dec = {}
for name in ("manifest_accepted", "review_queue", "rejected"):
    for l in open(f"outputs/final/{name}.jsonl"):
        j = json.loads(l)
        dec[j["seg_id"]] = j["decision"]


def union(iv):
    out = []
    for a, b in sorted(iv):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def total(iv):
    return sum(b - a for a, b in iv)


def inter(x, y):
    i = j = 0
    out = 0.0
    while i < len(x) and j < len(y):
        out += max(0.0, min(x[i][1], y[j][1]) - max(x[i][0], y[j][0]))
        if x[i][1] < y[j][1]:
            i += 1
        else:
            j += 1
    return out


src = sum(sf.info(str(p)).duration for p in AUDIO.glob("*.wav"))
by_unit = defaultdict(list)
for r in rows:
    by_unit[f"{Path(r['source_file']).stem}_ch{r['channel']}"].append(r)
T = defaultdict(float)
per_unit = []
for u, info in sorted(vidx.items()):
    rs = by_unit.get(u, [])
    seg_iv = [(r["start_s"], r["end_s"]) for r in rs]
    su = union(seg_iv)
    sp = union([tuple(x) for x in info["regions_300ms"]])
    cov = inter(sp, su)
    unc_big = 0.0
    for a, b in sp:
        g = (b - a) - inter([[a, b]], su)
        if g >= 1.0:
            unc_big += g
    d = {"unit": u, "channel_s": info["dur_s"], "vad_speech_s": total(sp), "covered_speech_s": cov,
         "uncovered_speech_s": total(sp) - cov, "uncovered_ge1s_regions_s": unc_big,
         "segment_sum_s": sum(b - a for a, b in seg_iv), "segment_union_s": total(su)}
    d["duplicate_s"] = d["segment_sum_s"] - d["segment_union_s"]
    d["coverage"] = cov / total(sp) if total(sp) else None
    for k in ("channel_s", "vad_speech_s", "covered_speech_s", "uncovered_speech_s", "uncovered_ge1s_regions_s", "segment_sum_s", "segment_union_s", "duplicate_s"):
        T[k] += d[k]
    per_unit.append(d)
for r in rows:
    T["dec_" + dec.get(r["seg_id"], "MISSING")] += r["dur_s"]
m = lambda s: f"{s / 60:8.2f} min"
lines = [
    ("Original source duration (82 files)", src),
    ("Channel duration after stereo split (87 channels)", T["channel_s"]),
    ("  of which added by splitting the 5 stereo files", T["channel_s"] - src),
    ("VAD-detected speech (per channel, Silero, 300 ms gaps)", T["vad_speech_s"]),
    ("Speech covered by segments (intersection)", T["covered_speech_s"]),
    ("Speech NOT covered (all gaps)", T["uncovered_speech_s"]),
    ("  only gaps inside a region totalling >= 1 s (old 0.3 min metric)", T["uncovered_ge1s_regions_s"]),
    ("Sum of segment durations", T["segment_sum_s"]),
    ("Union of segment intervals (unique channel time)", T["segment_union_s"]),
    ("Duplicate time (same-channel overlapping segments)", T["duplicate_s"]),
    ("Channel time outside any segment (silence/noise removed)", T["channel_s"] - T["segment_union_s"]),
    ("Accepted", T["dec_ACCEPT"]),
    ("Review", T["dec_REVIEW"]),
    ("Rejected", T["dec_REJECT"]),
    ("Segments missing a decision", T["dec_MISSING"]),
]
print("DURATION RECONCILIATION")
for k, v in lines:
    print(f"  {k:62s} {m(v)}")
print(f"  speech coverage = {T['covered_speech_s'] / T['vad_speech_s']:.4f}")
print(f"  check: accepted+review+rejected = {m(T['dec_ACCEPT'] + T['dec_REVIEW'] + T['dec_REJECT'])} vs segment sum {m(T['segment_sum_s'])}")
worst = sorted([d for d in per_unit if d["coverage"] is not None], key=lambda d: d["coverage"])[:6]
print("lowest per-channel coverage:")
for d in worst:
    print(f"  {d['unit']:15s} coverage {d['coverage']:.3f} | uncovered {d['uncovered_speech_s']:.1f} s of {d['vad_speech_s']:.1f} s speech")
Path("outputs/final/duration_reconciliation.json").write_text(json.dumps({"totals_s": {k: round(v, 2) for k, v in lines}, "per_channel": per_unit}, indent=1, ensure_ascii=False))
print("-> outputs/final/duration_reconciliation.json")
