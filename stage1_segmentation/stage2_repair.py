import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "core"))
import json, re, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import torch
from silero_vad import load_silero_vad, get_speech_timestamps
from common import LANG_SCRIPT, cer, is_filler, load16, off_script, prisma_rest, script_counts, to_latin

AUDIO = Path("data/combined_audio")
IN = Path("outputs/pipeline/segments_stage1.jsonl")
OUT = Path("outputs/pipeline/segments_stage2.jsonl")
segs = [json.loads(l) for l in IN.open()]
vad = load_silero_vad(onnx=True)
def skeleton(t):
    toks = [w for w in t.split() if w != "n"]
    return re.sub(r"(.)\1+", r"\1", re.sub(r"[aeiouèò]", "", "".join(toks)))


for s in segs:
    s["stage1_flags"] = list(s["flags"])
    s.setdefault("final_text", s["prisma_text"])
    s.setdefault("text_source", "prisma_batch" if s["source_kind"] == "long_batch" else "prisma_rest")
    s.setdefault("repairs", [])

fix = [s for s in segs if s["rec_lang"] in LANG_SCRIPT and "TOO_LONG" not in s["flags"]
       and ("OFF_SCRIPT" in s["flags"] or ("EMPTY_TEXT" in s["flags"] and s["speech_cov"] >= 0.3))]
long_ = [s for s in segs if "TOO_LONG" in s["flags"] and s["rec_lang"] in LANG_SCRIPT]
m_fix = sum(s["dur_s"] for s in fix) / 60
m_long = sum(s["dur_s"] for s in long_) / 60
print(f"plan: forced-language re-run {len(fix)} segs ({m_fix:.1f} min) | re-cut {len(long_)} long segs ({m_long:.1f} min)")
print(f"estimated Prisma audio {m_fix + m_long:.1f} min (about Rs {0.33 * (m_fix + m_long):.0f} at the batch rate; REST rate unknown)")
if "--yes" not in sys.argv:
    if input("proceed? [y/N] ").strip().lower() != "y":
        sys.exit("stopped before any API call")

audio_cache = {}


def chan(file, ch):
    k = (file, ch)
    if k not in audio_cache:
        audio_cache.clear()
        audio_cache[k] = load16(AUDIO / file, ch)
    return audio_cache[k]


for s in segs:
    if "EMPTY_TEXT" in s["flags"] and s["speech_cov"] < 0.3:
        s["repairs"].append({"type": "none", "outcome": "NO_SPEECH_CONFIRMED_BY_VAD"})

calls = 0
probe = sorted(fix, key=lambda z: (z["source_file"], z["channel"], z["start_s"]))[0]
xb = chan(probe["source_file"], probe["channel"])[int(probe["start_s"] * 16000):int(probe["end_s"] * 16000)]
pb, _ = prisma_rest(xb, f"{probe['rec_lang']}-IN,en-IN")
if pb.get("_http") != 200:
    sys.exit(f"probe call failed, nothing else sent: {json.dumps(pb, ensure_ascii=False)[:400]}")
print("probe ok:", probe["seg_id"], (pb.get("transcript") or "")[:80])
for s in sorted(fix, key=lambda z: (z["source_file"], z["channel"], z["start_s"])):
    x = chan(s["source_file"], s["channel"])[int(s["start_s"] * 16000):int(s["end_s"] * 16000)]
    lc = f"{s['rec_lang']}-IN,en-IN"
    body, cached = prisma_rest(x, lc)
    calls += 0 if cached else 1
    new = (body.get("transcript") or "").strip()
    old = s["prisma_text"]
    lo, ln = to_latin(old), to_latin(new)
    c = cer(lo, ln)
    short = max(len(lo.replace(" ", "")), len(ln.replace(" ", ""))) <= 12
    if body.get("_http") != 200:
        outcome = "API_ERROR"
    elif not old.strip():
        outcome = "EMPTY_FILLED" if new else "EMPTY_CONFIRMED"
    elif off_script(new, s["rec_lang"]):
        outcome = "STILL_OFF_SCRIPT"
    elif short:
        same = skeleton(lo) == skeleton(ln) or (is_filler(old) and is_filler(new))
        outcome = "SCRIPT_REPAIRED_SHORT" if same else "SHORT_DISAGREE"
    elif c <= 0.2:
        outcome = "SCRIPT_REPAIRED"
    else:
        outcome = "CONTENT_CHANGED"
    if outcome in ("SCRIPT_REPAIRED", "SCRIPT_REPAIRED_SHORT", "EMPTY_FILLED", "CONTENT_CHANGED", "SHORT_DISAGREE"):
        s["final_text"] = new
        s["text_source"] = "prisma_rest_forced"
    s["repairs"].append({"type": "forced_language", "language_code": lc, "outcome": outcome,
                         "old_vs_new_cer_latin": round(c, 3), "new_text": new,
                         "request_id": body.get("request_id"), "truncated": body.get("truncated", False)})


def plan_cuts(x, dur):
    sp = [(t["start"], t["end"]) for t in get_speech_timestamps(
        torch.from_numpy(x.copy()), vad, sampling_rate=16000, return_seconds=True, min_silence_duration_ms=150)]
    cands = [((a1 + b0) / 2, b0 - a1) for (a0, a1), (b0, b1) in zip(sp, sp[1:]) if b0 - a1 >= 0.15]
    pts = [(0.0, 0.0)] + cands + [(dur, 0.0)]
    n = len(pts)
    best, prev = [float("inf")] * n, [-1] * n
    best[0] = 0.0
    for j in range(1, n):
        for i in range(j):
            L = pts[j][0] - pts[i][0]
            pc = 0.0 if 4 <= L <= 20 else (5 * (4 - L) if L < 4 else 50 * (L - 20))
            c = best[i] + pc - 2 * pts[j][1]
            if c < best[j]:
                best[j], prev[j] = c, i
    idx, j = [], n - 1
    while j > 0:
        idx.append(j)
        j = prev[j]
    bounds = [0.0] + sorted(pts[k][0] for k in idx)
    pieces, hard = [], []
    for a, b in zip(bounds, bounds[1:]):
        while b - a > 20:
            lo, hi = a + 15, min(a + 20, b - 4)
            if hi <= lo:
                break
            fr = x[int(lo * 16000):int(hi * 16000)]
            n25 = 400
            e = [float(np.mean(fr[k:k + n25] ** 2)) for k in range(0, max(len(fr) - n25, 1), n25)]
            cut = lo + (int(np.argmin(e)) * n25 + n25 / 2) / 16000
            pieces.append((a, cut))
            hard.append(len(pieces) - 1)
            a = cut
        pieces.append((a, b))
    return pieces, hard, sp


new_rows = []
for s in sorted(long_, key=lambda z: (z["source_file"], z["channel"], z["start_s"])):
    full = chan(s["source_file"], s["channel"])
    x = full[int(s["start_s"] * 16000):int(s["end_s"] * 16000)]
    pieces, hard, sp = plan_cuts(x, len(x) / 16000)
    lc = f"{s['rec_lang']}-IN,en-IN"
    prev_text, texts = None, []
    for k, (a, b) in enumerate(pieces):
        xp = x[int(a * 16000):int(b * 16000)]
        body, cached = prisma_rest(xp, lc, previous_text=prev_text)
        calls += 0 if cached else 1
        t = (body.get("transcript") or "").strip()
        texts.append(t)
        prev_text = t or prev_text
        d = b - a
        cov = sum(max(0.0, min(b, e1) - max(a, e0)) for e0, e1 in sp) / max(d, 1e-6)
        fl = [f for f in s["flags"] if f in ("CLIPPING", "DROPOUT")]
        if k in hard:
            fl.append("HARD_CUT")
        if not t:
            fl.append("EMPTY_TEXT")
        if off_script(t, s["rec_lang"]):
            fl.append("OFF_SCRIPT")
        if cov < 0.3:
            fl.append("LOW_SPEECH")
        if d < 1.0:
            fl.append("SHORT")
        if t and is_filler(t):
            fl.append("NON_LEXICAL")
        row = dict(s)
        row.update({"seg_id": f"{s['seg_id']}_p{k:02d}", "parent_seg_id": s["seg_id"],
                    "start_s": round(s["start_s"] + a, 3), "end_s": round(s["start_s"] + b, 3), "dur_s": round(d, 3),
                    "prisma_text": t, "final_text": t, "text_source": "prisma_rest_recut",
                    "scripts": script_counts(t), "speech_cov": round(cov, 3), "flags": fl,
                    "repairs": [{"type": "recut", "language_code": lc, "request_id": body.get("request_id"),
                                 "truncated": body.get("truncated", False), "http": body.get("_http")}]})
        new_rows.append(row)
    rc = cer(to_latin(s["prisma_text"]), to_latin(" ".join(texts)))
    for row in new_rows[-len(pieces):]:
        row["recut_parent_cer_latin"] = round(rc, 3)
        if rc > 0.15:
            row["flags"].append("RECUT_MISMATCH")
    s["superseded_by"] = [r["seg_id"] for r in new_rows[-len(pieces):]]
    print(f"recut {s['seg_id']} {s['dur_s']:.0f}s -> {len(pieces)} pieces, hard {len(hard)}, parent CER {rc:.2f}")

rows = [s for s in segs if "superseded_by" not in s] + new_rows
by_unit = defaultdict(list)
for r in rows:
    by_unit[(r["source_file"], r["channel"])].append(r)
for (f, ch), rs in by_unit.items():
    rs.sort(key=lambda r: r["start_s"])
    for i, r in enumerate(rs):
        if r["speaker"] is not None:
            continue
        if r["orig_channels"] == 2:
            r["speaker"] = f"{Path(f).stem}_ch{ch}_spk1"
            r["flags"].append("SPK_FROM_CHANNEL")
        elif 0 < i < len(rs) - 1:
            p, n = rs[i - 1], rs[i + 1]
            if p["speaker"] and p["speaker"] == n["speaker"] and r["start_s"] - p["end_s"] < 0.5 and n["start_s"] - r["end_s"] < 0.5:
                r["speaker"] = p["speaker"]
                r["flags"].append("SPK_SANDWICH")
        if r["speaker"] is None and (rs[i - 1]["end_s"] > r["start_s"] if i > 0 else False):
            r["flags"].append("OVERLAP")

TEXT_FLAGS = {"EMPTY_TEXT", "OFF_SCRIPT", "NON_LEXICAL", "SPK_UNASSIGNED"}
for r in rows:
    t = r["final_text"] or ""
    fl = [f for f in r["flags"] if f not in TEXT_FLAGS]
    if not t.strip():
        fl.append("EMPTY_TEXT")
    elif is_filler(t):
        fl.append("NON_LEXICAL")
    if t.strip() and off_script(t, r["rec_lang"]):
        fl.append("OFF_SCRIPT")
    if r["speaker"] is None:
        fl.append("SPK_UNASSIGNED")
    r["flags"] = fl
    r["scripts"] = script_counts(t)

with OUT.open("w") as f:
    for r in sorted(rows, key=lambda r: (r["source_file"], r["channel"], r["start_s"])):
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
oc = Counter(rp["outcome"] for r in rows for rp in r["repairs"] if rp.get("outcome"))
print(f"\nnew API calls {calls} | rows out {len(rows)} | from re-cut {len(new_rows)}")
print("repair outcomes:", dict(oc))
print("flags now:", dict(Counter(f for r in rows for f in r["flags"]).most_common()))
print("re-cut parent CER > 0.15:", sum(1 for s in segs if "superseded_by" in s and
                                       next(r for r in new_rows if r["seg_id"] == s["superseded_by"][0])["recut_parent_cer_latin"] > 0.15), "of", len(long_))
