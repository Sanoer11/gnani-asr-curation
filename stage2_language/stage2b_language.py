import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "core"))
import json
from collections import Counter, defaultdict
from pathlib import Path
from langid import STRONG_LETTERS, text_language

TARGET = {"hi", "bn", "gu", "ta", "kn"}
MIN_FRAMES = 12
rows = {json.loads(l)["seg_id"]: json.loads(l) for l in open("outputs/pipeline/segments_stage2.jsonl")}
final = {}
for n in ("manifest_accepted", "review_queue", "rejected"):
    for l in open(f"outputs/final/{n}.jsonl"):
        j = json.loads(l)
        final[j["seg_id"]] = j
ap = Path("outputs/pipeline/acoustic_lid.jsonl")
aco = {j["seg_id"]: j for j in map(json.loads, ap.open())} if ap.exists() else {}
vp = Path("outputs/pipeline/voxlingua_lid.jsonl")
vox = {}
if vp.exists():
    for j in map(json.loads, vp.open()):
        sc = {}
        for l, v in j["scores"].items():
            k = {"ur": "hi", "as": "bn"}.get(l, l)
            if k in ("hi", "bn", "gu", "ta", "kn"):
                sc[k] = max(sc.get(k, -1e9), v)
        rk = sorted(sc, key=lambda l: -sc[l])
        vox[j["seg_id"]] = {"lang": rk[0], "margin": round(sc[rk[0]] - sc[rk[1]], 2), "top_any": j["top5"][0][0]}
VOX_MIN_DUR, VOX_CONFIRM, VOX_CONFLICT = 3.0, 1.0, 3.0
human = {"audio_075_ch0_00000000": ("en", "user listened 2026-12-20: 'Hello'")}
kp = Path("outputs/refs/listening_key.json")
if kp.exists():
    for k in json.loads(kp.read_text()):
        human[k["seg_id"]] = ("hi", "user listened in Hindi listening test 2026-12-19")
for s, r in rows.items():
    if r["source_file"] == "audio_033.wav" and r["end_s"] <= 60.0:
        human.setdefault(s, ("hi", "user listened to 033 0:00-1:00 on 2026-12-19"))

EQUIV = {"ur": "hi", "as": "bn"}
for j in aco.values():
    sc = {}
    for l, v in j["scores"].items():
        k = EQUIV.get(l, l)
        sc[k] = max(sc.get(k, -1e9), v)
    rk = sorted(sc, key=lambda l: -sc[l])
    j["acoustic_lang"] = rk[0] if rk else None
    j["margin"] = round(sc[rk[0]] - sc[rk[1]], 3) if len(rk) > 1 else None
margins = sorted(a["margin"] for s, a in aco.items() if a.get("margin") is not None and a["speech_frames"] >= MIN_FRAMES
                 and rows[s]["source_kind"] == "short_rest" and a["acoustic_lang"] == rows[s]["rec_lang"])
MIN_MARGIN = 0.5
CONFLICT_FRAMES = 25
TRUST_MIN = 0.8
trust = {}
for L in sorted(TARGET):
    ref = [s for s, r in rows.items() if s in aco and aco[s]["speech_frames"] >= MIN_FRAMES and r["source_kind"] in ("long_batch", "short_rest")
           and "forced" not in (final.get(s, {}).get("text_source") or "") and "recut" not in (final.get(s, {}).get("text_source") or "")]
    ref = [s for s in ref if text_language(final[s]["text"] if s in final else rows[s]["final_text"])["text_lang"] == L
           and text_language(final[s]["text"] if s in final else rows[s]["final_text"])["letters_main"] >= STRONG_LETTERS]
    trust[L] = (sum(aco[s]["acoustic_lang"] == L for s in ref) / len(ref)) if ref else 0.0
    print(f"acoustic trust {L}: {trust[L]:.1%} of {len(ref)} unforced script-observed segments ({'ON' if trust[L] >= TRUST_MIN else 'OFF - audio check disabled for this language'})")
print(f"acoustic results: {len(aco)} | reliability rule: >= {MIN_FRAMES} speech frames and margin >= {MIN_MARGIN}")

text = {}
for s, r in rows.items():
    t = final[s]["text"] if s in final else r.get("final_text")
    text[s] = text_language(t)
    text[s]["forced"] = "forced" in (final.get(s, {}).get("text_source") or "") or "recut" in (final.get(s, {}).get("text_source") or "")
    text[s]["strong"] = text[s]["letters_main"] >= STRONG_LETTERS and not (r["dur_s"] < 2.0 and text[s]["letters_main"] < 10)

by_unit = defaultdict(list)
for s, r in rows.items():
    by_unit[(r["source_file"], r["channel"])].append(r)
for rs in by_unit.values():
    rs.sort(key=lambda r: r["start_s"])


def context(r):
    rs = by_unit[(r["source_file"], r["channel"])]
    i = next(k for k, x in enumerate(rs) if x["seg_id"] == r["seg_id"])
    spk = r["speaker"]
    if spk is None:
        return []
    rel = lambda x: x["speaker"] == spk and text[x["seg_id"]]["strong"] and text[x["seg_id"]]["text_lang"] in TARGET
    before = [x for x in reversed(rs[:i]) if rel(x)][:2]
    after = [x for x in rs[i + 1:] if rel(x)][:2]
    return [text[x["seg_id"]]["text_lang"] for x in before + after]


out = []
for s, r in rows.items():
    t = text[s]
    a = aco.get(s)
    ev, reasons = [], []
    rec = r["rec_lang"]
    lang, source, conf = t["text_lang"], None, None
    if t["text_lang"] and t["strong"]:
        source = "FORCED_SCRIPT" if t["forced"] else "SCRIPT_OBSERVED"
        reasons.append(f"{t['letters_main']} letters in {t['text_lang']} script" + (" (transcript produced with language forced)" if t["forced"] else ""))
    else:
        ctx = context(r)
        if ctx and len(set(ctx)) == 1 and (t["text_lang"] in (None, ctx[0]) or t["letters_main"] < 3):
            lang, source = ctx[0], "CONTEXT_INFERRED"
            reasons.append(f"short/weak text ({t['letters_main']} letters); {len(ctx)} nearest same-speaker turns all {ctx[0]}")
        elif ctx and len(set(ctx)) == 1 and t["text_lang"] == "en":
            lang, source = ctx[0], "CONTEXT_INFERRED"
            t["secondary"] = ["en"]
            t["code_mixed"] = "isolated_english_token"
            reasons.append(f"short English-only turn inside a {ctx[0]} conversation ({len(ctx)} same-speaker turns); English kept as secondary")
        elif t["text_lang"]:
            source = "SCRIPT_OBSERVED_WEAK"
            reasons.append(f"only {t['letters_main']} letters in {t['text_lang']} script" + (f"; neighbours {ctx}" if ctx else "; no same-speaker context"))
        else:
            lang, source = None, "UNDETERMINED"
            reasons.append("no letters in transcript" + (f"; neighbours disagree {ctx}" if ctx else ""))
    ac_lang = a["acoustic_lang"] if a else None
    trusted = lang in TARGET and trust.get(lang, 0) >= TRUST_MIN
    ac_confirm = bool(trusted and a and a["speech_frames"] >= MIN_FRAMES and a["acoustic_lang"] == lang and (a.get("margin") or 0) >= 0.1)
    ac_conflict = bool(trusted and a and a["speech_frames"] >= CONFLICT_FRAMES and a["acoustic_lang"] != lang and (a.get("margin") or 0) >= MIN_MARGIN)
    v = vox.get(s)
    v_use = bool(v and r["dur_s"] >= VOX_MIN_DUR and lang in TARGET)
    v_confirm = v_use and v["lang"] == lang and v["margin"] >= VOX_CONFIRM
    v_conflict = v_use and v["lang"] != lang and v["margin"] >= VOX_CONFLICT
    ic_confirm, ic_conflict = ac_confirm, ac_conflict
    ac_confirm = ic_confirm or v_confirm
    ac_conflict = (v_conflict and not ic_confirm) or (ic_conflict and not v_confirm)
    if ac_conflict:
        ac_lang = v["lang"] if v_conflict else ac_lang
    ac_ok = ac_confirm or ac_conflict
    audio_ev = [n for n, ok in (("AUDIO_VOXLINGUA", v_confirm), ("AUDIO_INDICCONFORMER", ic_confirm)) if ok]
    flags = []
    if s in human:
        lang, source, conf = human[s][0], "HUMAN_VERIFIED", "HIGH"
        reasons.append(human[s][1])
    elif lang in TARGET and ac_ok:
        if ac_confirm:
            conf = "HIGH" if source in ("SCRIPT_OBSERVED", "FORCED_SCRIPT", "CONTEXT_INFERRED") else "MEDIUM"
            reasons.append("audio agrees: " + ", ".join(audio_ev))
        else:
            flags.append("LANGUAGE_CONFLICT")
            conf = "LOW"
            reasons.append(f"audio fits {ac_lang} better" + (f" (VoxLingua margin {v['margin']})" if v_conflict else f" (IndicConformer margin {a['margin']})"))
    else:
        conf = {"SCRIPT_OBSERVED": "MEDIUM", "CONTEXT_INFERRED": "MEDIUM" if len(context(r)) >= 2 else "LOW",
                "FORCED_SCRIPT": "LOW", "SCRIPT_OBSERVED_WEAK": "LOW", "UNDETERMINED": None}.get(source)
        if lang == "en":
            reasons.append("English: the acoustic model has no English, so no audio check")
        elif lang in TARGET and not trusted and not v_use:
            reasons.append(f"audio language check not trusted for {lang} (measured agreement {trust.get(lang, 0):.0%})")
        elif a:
            reasons.append(f"audio check inconclusive ({a['speech_frames']} speech frames, best {a['acoustic_lang']}, margin {a.get('margin')})")
    if lang in TARGET and rec in TARGET and lang != rec and source != "HUMAN_VERIFIED":
        if trust.get(lang, 0) >= TRUST_MIN and a and a["speech_frames"] >= CONFLICT_FRAMES and ac_lang == lang and (a.get("margin") or 0) >= MIN_MARGIN:
            flags.append("LANGUAGE_SWITCH")
            reasons.append(f"differs from recording language {rec}, audio supports the switch")
        elif trust.get(rec, 0) >= TRUST_MIN and a and a["speech_frames"] >= CONFLICT_FRAMES and ac_lang == rec and (a.get("margin") or 0) >= MIN_MARGIN:
            flags.append("SUSPECTED_WRONG_SCRIPT")
            reasons.append(f"text in {lang} script but audio fits recording language {rec}")
        else:
            flags.append("UNCONFIRMED_SWITCH")
    if lang and lang not in TARGET | {"en"}:
        flags.append("OUT_OF_SCOPE_SCRIPT")
    if t["code_mixed"].startswith("indic_indic"):
        flags.append("INDIC_INDIC_MIXED")
    if source == "UNDETERMINED":
        flags.append("LANGUAGE_UNDETERMINED")
    review = any(f in flags for f in ("LANGUAGE_CONFLICT", "SUSPECTED_WRONG_SCRIPT", "UNCONFIRMED_SWITCH", "OUT_OF_SCOPE_SCRIPT", "INDIC_INDIC_MIXED"))
    out.append({"seg_id": s, "primary_language": lang, "secondary_languages": t["secondary"], "language_source": source,
                "language_confidence_level": conf, "script_distribution": t["script_distribution"], "code_mixed": t["code_mixed"],
                "transcript_script_language": t["text_lang"], "recording_language": rec, "acoustic_language": ac_lang,
                "acoustic_margin": a.get("margin") if a else None, "voxlingua_language": v["lang"] if v else None,
                "voxlingua_margin": v["margin"] if v else None, "audio_evidence": audio_ev, "acoustic_reliable": ac_ok, "language_flags": flags,
                "language_review_required": review, "language_reason": "; ".join(reasons)})

Path("outputs/pipeline/language_annotations.jsonl").write_text("\n".join(json.dumps(o, ensure_ascii=False) for o in out) + "\n")
D = {o["seg_id"]: o for o in out}
mins = lambda ids: round(sum(rows[i]["dur_s"] for i in ids) / 60, 1)
print("\nBEFORE (recording language on every segment):")
b = defaultdict(list)
for s, r in rows.items():
    b[r["rec_lang"]].append(s)
print("  ", {k: (len(v), mins(v)) for k, v in sorted(b.items())})
print("AFTER (per-segment primary_language):")
a2 = defaultdict(list)
for o in out:
    a2[str(o["primary_language"])].append(o["seg_id"])
print("  ", {k: (len(v), mins(v)) for k, v in sorted(a2.items())})
print("language_source:", dict(Counter(o["language_source"] for o in out)))
print("confidence:", dict(Counter(str(o["language_confidence_level"]) for o in out)))
print("code_mixed:", dict(Counter(o["code_mixed"] for o in out)))
print("flags:", dict(Counter(f for o in out for f in o["language_flags"])))
print("audio evidence:", dict(Counter("+".join(o["audio_evidence"]) or "none" for o in out)))
for k in ("hi", "bn", "gu", "ta", "kn"):
    x = [o for o in out if o["primary_language"] == k and o["language_source"] != "HUMAN_VERIFIED"]
    conf = sum(bool(o["audio_evidence"]) for o in x)
    con = sum("LANGUAGE_CONFLICT" in o["language_flags"] for o in x)
    print(f"   {k}: {len(x)} segs | audio confirms {conf} ({conf / max(1, len(x)):.0%}) | audio conflicts {con} | no decisive audio {len(x) - conf - con}")
ctx = [o for o in out if o["language_source"] == "CONTEXT_INFERRED"]
print(f"context-inferred short utterances: {len(ctx)}")
diff = [o for o in out if o["primary_language"] and o["primary_language"] != o["recording_language"]]
print(f"segments where the recording-level label would be different: {len(diff)}")
for o in diff[:8]:
    print(f"   {o['seg_id']} rec={o['recording_language']} -> {o['primary_language']} [{o['language_source']}] {o['language_reason'][:110]}")
acc = [o for o in out if final.get(o["seg_id"], {}).get("decision") == "ACCEPT"]
mv = [o for o in acc if o["language_review_required"]]
print(f"\nDECISION IMPACT (if adopted): {len(mv)} accepted segments ({mins([o['seg_id'] for o in mv])} min) would move to review: {dict(Counter(f for o in mv for f in o['language_flags'] if f not in ('LANGUAGE_SWITCH',)))}")
print(f"HIGH-confidence share of accepted minutes: {round(100 * sum(rows[o['seg_id']]['dur_s'] for o in acc if o['language_confidence_level'] == 'HIGH') / max(1, sum(rows[o['seg_id']]['dur_s'] for o in acc)), 1)}%")
for o in [o for o in out if o["seg_id"].startswith("audio_075")]:
    print("audio_075:", o["primary_language"], o["language_source"], o["language_confidence_level"], "| decision", final[o["seg_id"]]["decision"])
