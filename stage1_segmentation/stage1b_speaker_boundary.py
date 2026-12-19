import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "core"))
import json
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import soundfile as sf

AUDIO = Path("data/combined_audio")
VAD = Path("outputs/pipeline/vad")
OUT = Path("outputs/pipeline/stage1b_annotations.jsonl")
QUEUE = Path("outputs/pipeline/reprocess_queue.jsonl")
EDGE = 0.20
VERIFIED = [("audio_033_ch0", 0.0, 60.0, "user listened 2026-12-19: 7 boundaries correct, 13.3-23.4 s one speaker")]

s1 = {json.loads(l)["seg_id"]: json.loads(l) for l in open("outputs/pipeline/segments_stage1.jsonl")}
rows = [json.loads(l) for l in open("outputs/pipeline/segments_stage2.jsonl")]
vidx = json.loads((VAD / "index.json").read_text())
probs = {}


def unit(r):
    return f"{Path(r['source_file']).stem}_ch{r['channel']}"


def p_at(u, t0, t1):
    if u not in probs:
        probs[u] = np.load(VAD / f"{u}.npz")["probs"].astype(np.float32)
    fs = vidx[u]["frame_s"]
    a, b = max(0, int(t0 / fs)), max(0, int(np.ceil(t1 / fs)))
    return probs[u][a:b]


def ov(a0, a1, b0, b1):
    return max(0.0, min(a1, b1) - max(a0, b0))


by_unit = defaultdict(list)
for r in rows:
    by_unit[unit(r)].append(r)
for rs in by_unit.values():
    rs.sort(key=lambda r: (r["start_s"], r["end_s"]))

stereo_one_spk = {}
for u, rs in by_unit.items():
    if rs[0]["orig_channels"] == 2:
        spk = {s1[r.get("parent_seg_id") or r["seg_id"]]["speaker"] for r in rs if s1.get(r.get("parent_seg_id") or r["seg_id"])}
        spk.discard(None)
        stereo_one_spk[u] = len(spk) == 1

audio_cache = {}


def edge_db(r, t0, t1):
    f, ch = r["source_file"], r["channel"]
    if f not in audio_cache:
        audio_cache.clear()
        audio_cache[f] = sf.read(AUDIO / f, dtype="float32", always_2d=True)
    x, sr = audio_cache[f]
    seg = x[max(0, int(t0 * sr)):max(0, int(t1 * sr)), ch].astype(np.float64)
    return 20 * np.log10(np.sqrt(np.mean(seg ** 2)) + 1e-9) if len(seg) else -200.0


out, queue = [], []
for u, rs in by_unit.items():
    dur = vidx[u]["dur_s"]
    for i, r in enumerate(rs):
        pid = r.get("parent_seg_id") or r["seg_id"]
        orig = s1.get(pid, {}).get("speaker")
        flags = r["flags"]
        a = {"seg_id": r["seg_id"], "unit": u, "channel_id": r["channel"], "original_speaker_id": orig,
             "speaker_id": r["speaker"], "flags_added": [], "evidence": []}
        if r["source_kind"] == "short_rest":
            a["speaker_source"] = "SINGLE_CLIP_ASSUMED"
            a["evidence"].append("short read clip, one REST call, no diarization")
        elif "SPK_FROM_CHANNEL" in flags:
            a["speaker_source"] = "CHANNEL_INFERRED"
            a["evidence"].append("Prisma speaker -1; only one diarized speaker on this stereo channel")
        elif "SPK_SANDWICH" in flags:
            a["speaker_source"] = "NEIGHBOR_INFERRED"
            a["evidence"].append("Prisma speaker -1; same speaker on both sides with gaps < 0.5 s")
        elif r["speaker"] is None:
            a["speaker_source"] = "UNRESOLVED"
        else:
            a["speaker_source"] = "DIARIZATION"
            if u in stereo_one_spk:
                a["evidence"].append("stereo channel; diarization found one speaker on it" if stereo_one_spk[u] else "stereo channel; diarization found several speakers")
        a["speaker_inferred"] = a["speaker_source"] in ("CHANNEL_INFERRED", "NEIGHBOR_INFERRED")
        ver = next((v for v in VERIFIED if v[0] == u and r["start_s"] >= v[1] and r["end_s"] <= v[2]), None)
        a["speaker_verification_status"] = "HUMAN_SPOT_CHECKED" if ver else "UNVERIFIED"
        if ver:
            a["evidence"].append(ver[3])
        same = [o for j, o in enumerate(rs) if j != i and ov(r["start_s"], r["end_s"], o["start_s"], o["end_s"]) > 0.1]
        diff_spk = [o for o in same if o["speaker"] != r["speaker"] or o["speaker"] is None]
        dup = [o for o in same if o["speaker"] == r["speaker"] and o["speaker"] is not None]
        a["same_channel_overlap_s"] = round(sum(ov(r["start_s"], r["end_s"], o["start_s"], o["end_s"]) for o in diff_spk), 3)
        a["overlap_detected"] = a["same_channel_overlap_s"] > 0.1
        if a["overlap_detected"]:
            a["flags_added"].append("SAME_CHANNEL_OVERLAP")
        if dup:
            a["flags_added"].append("DUPLICATED_AUDIO")
            a["evidence"].append("overlaps same-speaker segment(s): " + ",".join(o["seg_id"] for o in dup))
        if r["orig_channels"] == 2:
            other = [o for o in by_unit.get(f"{Path(r['source_file']).stem}_ch{1 - r['channel']}", [])]
            a["other_channel_overlap_s"] = round(sum(ov(r["start_s"], r["end_s"], o["start_s"], o["end_s"]) for o in other), 3)
        s0, e0 = r["start_s"], r["end_s"]
        prev = rs[i - 1] if i > 0 else None
        nxt = rs[i + 1] if i + 1 < len(rs) else None
        pin_s, pout_s = p_at(u, s0, s0 + EDGE), p_at(u, s0 - EDGE, s0)
        pin_e, pout_e = p_at(u, e0 - EDGE, e0), p_at(u, e0, e0 + EDGE)
        a["vad_edge"] = {"start_out": round(float(pout_s.mean()), 2) if len(pout_s) else None, "start_in": round(float(pin_s.mean()), 2) if len(pin_s) else None,
                         "end_in": round(float(pin_e.mean()), 2) if len(pin_e) else None, "end_out": round(float(pout_e.mean()), 2) if len(pout_e) else None}
        st_risk = s0 > 0.05 and len(pout_s) and len(pin_s) and pout_s[-3:].min() > 0.5 and pin_s[:3].min() > 0.5
        en_risk = e0 < dur - 0.05 and len(pout_e) and len(pin_e) and pout_e[:3].min() > 0.5 and pin_e[-3:].min() > 0.5
        seg_db = edge_db(r, s0, e0)
        if st_risk:
            a["start_edge_db"] = round(edge_db(r, s0, s0 + 0.05) - seg_db, 1)
            a["flags_added"].append("START_BOUNDARY_RISK")
        if en_risk:
            a["end_edge_db"] = round(edge_db(r, e0 - 0.05, e0) - seg_db, 1)
            a["flags_added"].append("END_BOUNDARY_RISK")
        for side, nb, risk in (("start", prev, st_risk), ("end", nxt, en_risk)):
            if nb is None or not risk:
                continue
            gap = (s0 - nb["end_s"]) if side == "start" else (nb["start_s"] - e0)
            if gap < 0.15 and nb["speaker"] != r["speaker"] and r["orig_channels"] == 1:
                a["flags_added"].append("SPEAKER_BOUNDARY_CONFLICT")
                a["evidence"].append(f"{side}: continuous speech into a different speaker's segment {nb['seg_id']} (gap {gap:.2f} s)")
        if r["source_kind"] == "short_rest" and (st_risk or en_risk):
            a["flags_added"] = [f for f in a["flags_added"] if f not in ("START_BOUNDARY_RISK", "END_BOUNDARY_RISK")] + ["SOURCE_EDGE_SPEECH"]
        rev = None
        if st_risk and prev is not None and prev["speaker"] == r["speaker"] and s0 - prev["end_s"] < 0.05:
            rev = None
        elif st_risk and (prev is None or s0 - prev["end_s"] > EDGE + 0.1) and r["source_kind"] != "short_rest":
            rev = ("start", round(max(0.0, s0 - EDGE), 3))
        if rev:
            a["revised_start_s"] = rev[1]
            a["flags_added"].append("BOUNDARY_REPAIR_PROPOSED")
        if en_risk and (nxt is None or nxt["start_s"] - e0 > EDGE + 0.1) and r["source_kind"] != "short_rest":
            a["revised_end_s"] = round(min(dur, e0 + EDGE), 3)
            if "BOUNDARY_REPAIR_PROPOSED" not in a["flags_added"]:
                a["flags_added"].append("BOUNDARY_REPAIR_PROPOSED")
        if "BOUNDARY_REPAIR_PROPOSED" in a["flags_added"]:
            queue.append({"seg_id": r["seg_id"], "original": [s0, e0], "revised": [a.get("revised_start_s", s0), a.get("revised_end_s", e0)],
                          "reason": "speech continues past boundary into unsegmented audio; transcript must be regenerated before use",
                          "transcript_status": "STALE_IF_APPLIED"})
        a["speaker_review_required"] = a["speaker_source"] in ("UNRESOLVED", "NEIGHBOR_INFERRED") or a["overlap_detected"] or "SPEAKER_BOUNDARY_CONFLICT" in a["flags_added"]
        out.append(a)

with OUT.open("w") as f:
    for a in out:
        f.write(json.dumps(a, ensure_ascii=False) + "\n")
with QUEUE.open("w") as f:
    for q in queue:
        f.write(json.dumps(q) + "\n")
print(f"annotated {len(out)} segments -> {OUT}")
print("speaker_source:", dict(Counter(a["speaker_source"] for a in out)))
print("verification:", dict(Counter(a["speaker_verification_status"] for a in out)))
print("flags added:", dict(Counter(f for a in out for f in a["flags_added"])))
print("speaker_review_required:", sum(a["speaker_review_required"] for a in out))
print(f"repair proposals queued (audio NOT changed): {len(queue)} -> {QUEUE}")
for u in sorted(stereo_one_spk):
    print(f"  stereo {u}: one diarized speaker on channel = {stereo_one_spk[u]}")
