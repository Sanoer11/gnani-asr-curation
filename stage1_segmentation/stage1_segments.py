import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "core"))
import json, subprocess
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
from silero_vad import load_silero_vad, get_speech_timestamps

AUDIO = Path("data/combined_audio")
BATCH = Path("outputs/prisma_batch")
REST = Path("outputs/checks/prisma_lid")
OUT = Path("outputs/pipeline")
OUT.mkdir(parents=True, exist_ok=True)
RANGES = [(0x0900, 0x097F, "deva"), (0x0980, 0x09FF, "beng"), (0x0A00, 0x0A7F, "guru"),
          (0x0A80, 0x0AFF, "gujr"), (0x0B80, 0x0BFF, "taml"), (0x0C00, 0x0C7F, "telu"),
          (0x0C80, 0x0CFF, "knda"), (0x0D00, 0x0D7F, "mlym"), (0x0600, 0x06FF, "arab")]
LANG_SCRIPT = {"hi": "deva", "mr": "deva", "bn": "beng", "gu": "gujr", "ta": "taml",
               "kn": "knda", "pa": "guru", "te": "telu", "ml": "mlym"}
SCRIPT_LANG = {"deva": "hi", "beng": "bn", "gujr": "gu", "taml": "ta", "knda": "kn"}
vad = load_silero_vad(onnx=True)


def script_counts(text):
    c = Counter()
    for ch in text:
        o = ord(ch)
        if o in (0x0964, 0x0965):
            continue
        hit = next((s for lo, hi, s in RANGES if lo <= o <= hi), None)
        if hit:
            c[hit] += 1
        elif ch.isascii() and ch.isalpha():
            c["latn"] += 1
    return c


def load16(path, ch):
    cmd = ["ffmpeg", "-v", "error", "-i", str(path), "-af", f"pan=mono|c0=c{ch}",
           "-ar", "16000", "-f", "f32le", "-"]
    return np.frombuffer(subprocess.run(cmd, capture_output=True, check=True).stdout, np.float32)


def overlap(a0, a1, regions):
    return sum(max(0.0, min(a1, r1) - max(a0, r0)) for r0, r1 in regions)


def longest_zero_run(part, sr):
    z = (part == 0).astype(np.int8)
    if not z.any():
        return 0.0, 0
    d = np.diff(np.r_[0, z, 0])
    st = np.flatnonzero(d == 1)
    en = np.flatnonzero(d == -1)
    k = int((en - st).argmax())
    return float((en[k] - st[k]) / sr), int(st[k])


segments, uncovered, chan_stats = [], [], []
batch_docs = {p.name.replace("_transcript.json", ""): json.loads(p.read_text())
              for p in BATCH.glob("*_transcript.json")}
units = []
for p in sorted(AUDIO.glob("*.wav")):
    info = sf.info(str(p))
    for ch in range(info.channels):
        units.append((p, ch, info))

for p, ch, info in units:
    key = f"{p.stem}_ch{ch}"
    raw, sr = sf.read(str(p), dtype="int32", always_2d=True)
    chan = raw[:, ch].astype(np.int64)
    x = load16(p, ch)
    speech = [(t["start"], t["end"]) for t in get_speech_timestamps(
        torch.from_numpy(x.copy()), vad, sampling_rate=16000, return_seconds=True, min_silence_duration_ms=300)]
    sp_sec = sum(e - s for s, e in speech)
    if key in batch_docs:
        doc = batch_docs[key]
        segs = [(float(s["start_time"]), float(s["end_time"]), s.get("speaker_id"), s.get("text", ""),
                 (s.get("language_detected") or "").split("-")[0]) for s in doc.get("segments", [])]
        langs = Counter(l for *_, l in segs if l)
        rec_lang = langs.most_common(1)[0][0] if langs else "und"
        src_kind = "long_batch"
    else:
        rj = REST / f"{p.stem}_ch{ch}_0.json"
        body = json.loads(rj.read_text()) if rj.exists() else {}
        text = body.get("transcript", "")
        sc = script_counts(text)
        indic = [(n, s) for s, n in sc.items() if s in SCRIPT_LANG]
        rec_lang = SCRIPT_LANG[max(indic)[1]] if indic else ("en" if sc.get("latn") else "und")
        segs = [(0.0, info.duration, 1, text, (body.get("detected_language_code") or "").split("-")[0])]
        src_kind = "short_rest"
    chan_stats.append({"unit": key, "dur_s": round(info.duration, 1), "speech_s": round(sp_sec, 1),
                       "n_segments": len(segs), "rec_lang": rec_lang})
    covered = []
    for s, e, spk, text, seg_lang in segs:
        d = max(e - s, 1e-6)
        i0, i1 = int(s * info.samplerate), int(e * info.samplerate)
        part = chan[i0:i1]
        zero_frac = float((part == 0).mean()) if part.size else 1.0
        clip_frac = float((np.abs(part) >= int(0.999 * 2**31)).mean()) if part.size else 0.0
        seg16 = x[int(s * 16000):int(e * 16000)]
        rms = float(20 * np.log10(np.sqrt(np.mean(seg16 ** 2)) + 1e-9)) if seg16.size else -200.0
        cov = overlap(s, e, speech) / d
        sc = script_counts(text)
        exp = LANG_SCRIPT.get(rec_lang)
        foreign = {k: v for k, v in sc.items() if k not in ("latn", exp) and v >= 2}
        flags = []
        if not text.strip():
            flags.append("EMPTY_TEXT")
        if foreign:
            flags.append("OFF_SCRIPT")
        if spk in (-1, None):
            flags.append("SPK_UNASSIGNED")
        if d > 30:
            flags.append("TOO_LONG")
        if d < 1.0:
            flags.append("SHORT")
        if cov < 0.3:
            flags.append("LOW_SPEECH")
        zr, zi = longest_zero_run(part, info.samplerate)
        if zr >= 0.3:
            r0 = s + zi / info.samplerate
            r1 = r0 + zr
            if overlap(r0 - 0.5, r0, speech) > 0.1 and overlap(r1, r1 + 0.5, speech) > 0.1:
                w = int(0.02 * info.samplerate)
                zn = int(zr * info.samplerate)
                pf = part.astype(np.float64)
                _db = lambda a: 20 * np.log10(np.sqrt(np.mean(a ** 2)) + 1e-12) if len(a) else -400.0
                seg_db = _db(pf[pf != 0])
                edge_db = max(_db(pf[max(0, zi - w):zi]), _db(pf[zi + zn:zi + zn + w]))
                flags.append("DROPOUT" if edge_db > seg_db - 12 else "GATED_SILENCE")
        if clip_frac > 0.001:
            flags.append("CLIPPING")
        segments.append({
            "seg_id": f"{key}_{int(round(s * 1000)):08d}", "source_file": p.name, "channel": ch,
            "source_kind": src_kind, "start_s": round(s, 3), "end_s": round(e, 3), "dur_s": round(d, 3),
            "orig_sr": info.samplerate, "orig_subtype": info.subtype, "orig_channels": info.channels,
            "speaker": None if spk in (-1, None) else f"{key}_spk{spk}", "rec_lang": rec_lang,
            "prisma_seg_lang": seg_lang, "prisma_text": text, "scripts": dict(sc),
            "speech_cov": round(cov, 3), "zero_frac": round(zero_frac, 4), "longest_zero_run_s": round(zr, 3), "clip_frac": round(clip_frac, 5),
            "rms_dbfs": round(rms, 1), "flags": flags})
        covered.append((s, e))
    covered.sort()
    for s0, e0 in speech:
        gap = (e0 - s0) - overlap(s0, e0, covered)
        if gap >= 1.0:
            uncovered.append({"unit": key, "start_s": round(s0, 2), "end_s": round(e0, 2), "uncovered_s": round(gap, 2)})
    print(f"{key:15} {src_kind:10} lang={rec_lang} segs={len(segs):4} speech={sp_sec / 60:5.1f}min")

with (OUT / "segments_stage1.jsonl").open("w") as f:
    for s in segments:
        f.write(json.dumps(s, ensure_ascii=False) + "\n")
(OUT / "uncovered_speech.json").write_text(json.dumps(uncovered, indent=2))
(OUT / "channel_stats.json").write_text(json.dumps(chan_stats, indent=2))

fl = Counter(f for s in segments for f in s["flags"])
by_lang = defaultdict(lambda: [0, 0.0])
for s in segments:
    by_lang[s["rec_lang"]][0] += 1
    by_lang[s["rec_lang"]][1] += s["dur_s"]
print(f"\nsegments {len(segments)} | segment audio {sum(s['dur_s'] for s in segments) / 3600:.2f} h")
print("flags:", dict(fl.most_common()))
print("clean (no flags):", sum(1 for s in segments if not s["flags"]))
print("by language:", {k: (v[0], round(v[1] / 60, 1)) for k, v in by_lang.items()})
print(f"uncovered speech regions >=1s: {len(uncovered)}, total {sum(u['uncovered_s'] for u in uncovered) / 60:.1f} min")
for u in sorted(uncovered, key=lambda u: -u["uncovered_s"])[:8]:
    print("  ", u)

both = sum(1 for x in segments if "EMPTY_TEXT" in x["flags"] and "SPK_UNASSIGNED" in x["flags"])
print(f"EMPTY_TEXT and SPK_UNASSIGNED together: {both}")
for x in [x for x in segments if "DROPOUT" in x["flags"]][:10]:
    print("  DROPOUT", x["seg_id"], x["longest_zero_run_s"], "s")
