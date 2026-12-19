import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "core"))
import csv, hashlib, json, re, shutil, subprocess, sys, zlib
import statistics as st
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import soundfile as sf
from common import cer, off_script, to_latin
import unicodedata


def _norm(t):
    t = unicodedata.normalize("NFC", t or "")
    t = "".join(ch if unicodedata.category(ch)[0] in "LMNZ" else " " for ch in t)
    return re.sub(r"\s+", " ", t).strip().lower()


from rules import GROUP, checker_status, decide, featurize, grade, judge, primary_reason

AUDIO = Path("data/combined_audio")
OUT = Path("outputs/final")
VERSION = "gnani-asr-curation v7 (stage6b: per-language measured judge cutoff, priorities, decision trace)"
SOURCE_SECONDS = 19827.27
SR16 = "--sr16" in sys.argv
NO_AUDIO = "--no-audio" in sys.argv

rows = [json.loads(l) for l in open("outputs/pipeline/segments_stage2.jsonl")]
wmap = {}
wp = Path("outputs/pipeline/whisper_stage3.jsonl")
if wp.exists():
    wmap = {j["seg_id"]: j for j in map(json.loads, wp.open())}
icmap = {}
ip = Path("outputs/pipeline/ic_stage3b.jsonl")
if ip.exists():
    icmap = {j["seg_id"]: j for j in map(json.loads, ip.open())}
print(f"rows {len(rows)} | whisper results {len(wmap)} | IndicConformer results {len(icmap)}")


s1b = {}
sp = Path("outputs/pipeline/stage1b_annotations.jsonl")
if sp.exists():
    s1b = {j["seg_id"]: j for j in map(json.loads, sp.open())}
print(f"stage1b speaker/boundary annotations {len(s1b)}")
lang = {}
lp_ = Path("outputs/pipeline/language_annotations.jsonl")
if lp_.exists():
    lang = {j["seg_id"]: j for j in map(json.loads, lp_.open())}
print(f"language annotations {len(lang)}")
prov = {}
pp_ = Path("outputs/pipeline/transcript_provenance.jsonl")
if pp_.exists():
    prov = {j["seg_id"]: j for j in map(json.loads, pp_.open())}
print(f"transcript provenance {len(prov)}")
s5 = {}
s5p = Path("outputs/pipeline/stage5_annotations.jsonl")
if s5p.exists():
    s5 = {j["seg_id"]: j for j in map(json.loads, s5p.open())}
print(f"stage5 critical-error annotations {len(s5)}")
S5_REVIEW = ("NEGATION_MISSING", "REPAIR_NEGATION_CHANGE", "NUMBER_CONFLICT")
LANG_REVIEW = ("LANGUAGE_CONFLICT", "SUSPECTED_WRONG_SCRIPT", "UNCONFIRMED_SWITCH", "OUT_OF_SCOPE_SCRIPT", "INDIC_INDIC_MIXED")
for r in rows:
    a = s1b.get(r["seg_id"], {})
    r["speaker_source"] = a.get("speaker_source")
    r["lang_review_flags"] = [x for x in lang.get(r["seg_id"], {}).get("language_flags", []) if x in LANG_REVIEW]
    r["lang_review_flags"] = r["lang_review_flags"] + [x for x in s5.get(r["seg_id"], {}).get("stage5_flags", []) if x in S5_REVIEW]
    if "PARENT_CRITICAL_TOKEN_CHANGE" in prov.get(r["seg_id"], {}).get("repair_checks", []):
        r["lang_review_flags"] = r["lang_review_flags"] + ["PARENT_CRITICAL_TOKEN_CHANGE"]
    if "SPEAKER_BOUNDARY_CONFLICT" in a.get("flags_added", []) and "SPEAKER_BOUNDARY_CONFLICT" not in r["flags"]:
        r["flags"].append("SPEAKER_BOUNDARY_CONFLICT")
    featurize(r, wmap.get(r["seg_id"]), (icmap.get(r["seg_id"]) or {}).get("final"))

INFO = {"GATED_SILENCE", "SPK_SANDWICH", "SPK_FROM_CHANNEL", "SPEAKER_BOUNDARY_CONFLICT"}
base = [r for r in rows if not (set(r["flags"]) - INFO) and r["whisper_usable"]]


def stats(key):
    g = defaultdict(list)
    for r in base:
        g[key(r)].append(r)
    return g


cal = {}
cps_base = [r for r in rows if not (set(r["flags"]) - INFO) and r["speech_cov"] >= 0.5 and r["_lat"]]
cps_lk, cps_l = defaultdict(list), defaultdict(list)
for r in cps_base:
    cps_lk[(r["rec_lang"], r["kind"])].append(r)
    cps_l[r["rec_lang"]].append(r)
by_lk, by_l = stats(lambda r: (r["rec_lang"], r["kind"])), stats(lambda r: r["rec_lang"])
allc = [r["skel_cer_vs_whisper"] for r in base]
for r in rows:
    k = (r["rec_lang"], r["kind"])
    grp = by_lk.get(k) if len(by_lk.get(k, [])) >= 30 else by_l.get(r["rec_lang"], base)
    if k not in cal:
        c = [x["skel_cer_vs_whisper"] for x in grp] or allc or [0.5]
        g2 = cps_lk.get(k) if len(cps_lk.get(k, [])) >= 10 else cps_l.get(r["rec_lang"], [])
        cp = [x["chars_per_sec"] for x in g2] or [12.0]
        med_cps = st.median(cp)
        mad = st.median([abs(v - med_cps) for v in cp]) or 1.0
        q = st.quantiles(c, n=20) if len(c) >= 20 else [max(c)] * 19
        cal[k] = {"n": len(grp), "skel_median": round(st.median(c), 3), "skel_p95": round(q[18], 3),
                  "cps_median": round(med_cps, 2), "cps_mad": round(mad, 2)}

ic_base = [r for r in rows if not (set(r["flags"]) - INFO) and r["ic_usable"]]
for k in cal:
    g = [x["ic_skel"] for x in ic_base if (x["rec_lang"], x["kind"]) == k]
    if len(g) < 30:
        g = [x["ic_skel"] for x in ic_base if x["rec_lang"] == k[0]]
    cal[k]["ic_skel_median"] = round(st.median(g), 3) if g else None
    cal[k]["ic_skel_p95"] = round(st.quantiles(g, n=20)[18], 3) if len(g) >= 20 else 0.5
    wf = [sc for x in ic_base if x["rec_lang"] == k[0] for _, sc in icmap[x["seg_id"]]["final"]["word_fit"]]
    cal[k]["word_fit_thr"] = -8.0
    cal[k]["word_fit_p0_5"] = round(float(np.percentile(wf, 0.5)), 2) if wf else None

for r in rows:
    rp = next((x for x in r["repairs"] if x.get("type") == "forced_language"), None)
    if rp and rp["outcome"] in ("CONTENT_CHANGED", "SHORT_DISAGREE"):
        ref_text = r["ic_text"] if r["ic_text"] else (r["whisper_text"] if r["cer_vs_whisper"] is not None and not r["whisper_loop"] else None)
        r["tiebreak_judge"] = "indicconformer" if r["ic_text"] else ("whisper" if ref_text else None)
        verdict, d_old, d_new = judge(r["prisma_text"], r["final_text"], ref_text, r["rec_lang"])
        r["tiebreak"], r["tiebreak_dist_old"], r["tiebreak_dist_new"] = verdict, d_old, d_new
        if verdict == "OLD_WINS":
            r["final_text"] = r["prisma_text"]
            r["text_source"] = r["text_source"].replace("_forced", "") + "_kept_after_tiebreak"
            featurize(r, wmap.get(r["seg_id"]), (icmap.get(r["seg_id"]) or {}).get("prisma"))
            r["flags"] = [f for f in r["flags"] if f != "OFF_SCRIPT"] + (["OFF_SCRIPT"] if off_script(r["final_text"], r["rec_lang"]) else [])
        r["tiebreak_detail"] = rp["outcome"]


src_hash = {}
def _prev(path):
    m = {}
    for n in ("manifest_accepted", "review_queue", "rejected"):
        f = Path(path) / f"{n}.jsonl"
        if f.exists():
            for l in f.open():
                j = json.loads(l)
                m[j["seg_id"]] = j["decision"] + (f"/{j['tier']}" if j.get("tier") else "")
    return m


first_dec, prev_dec = _prev("backup/stage1_v1/outputs/final"), _prev("backup/stage6_v1/outputs/final")
for r in rows:
    r["decision"], r["reasons"] = decide(r, cal[(r["rec_lang"], r["kind"])])
    grade(r)
    r["primary_reason"], pr = primary_reason(r["reasons"])
    r["review_priority"] = pr if r["decision"] == "REVIEW" else None
    r["checker_status"] = checker_status(r)
    r["failed_gate_groups"] = sorted({GROUP.get(x, "other") for x in r["reasons"]})
    conf = [k for k, v in r["checker_status"].items() if v == "CONFIRMED"]
    r["conflicting_signals"] = [f"{k} confirmed text but {x} ({GROUP.get(x, 'other')})" for k in conf for x in r["reasons"]
                                if GROUP.get(x) in ("E_acoustic_compatibility", "F_critical_tokens", "C_language", "B_speaker_segmentation")]

OUT.mkdir(parents=True, exist_ok=True)
if not NO_AUDIO and (OUT / "audio").exists():
    shutil.rmtree(OUT / "audio")
bytes_out = 0
for r in rows:
    if r["source_file"] not in src_hash:
        src_hash[r["source_file"]] = hashlib.sha1((AUDIO / r["source_file"]).read_bytes()).hexdigest()[:12]
    r["audio_path"] = None
    if r["decision"] in ("ACCEPT", "REVIEW") and not NO_AUDIO:
        sr = r["orig_sr"]
        spk = r["speaker"] or "unknown"
        p = OUT / "audio" / r["decision"].lower() / r["rec_lang"] / spk / f"{r['seg_id']}.wav"
        p.parent.mkdir(parents=True, exist_ok=True)
        if SR16:
            out_sr, sub = 16000, "PCM_16"
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{r['start_s']:.3f}", "-i", str(AUDIO / r["source_file"]),
                            "-t", f"{r['dur_s']:.3f}",
                            "-af", f"pan=mono|c0=c{r['channel']}", "-ar", "16000", "-c:a", "pcm_s16le", str(p)], check=True)
        else:
            x, _ = sf.read(AUDIO / r["source_file"], start=int(round(r["start_s"] * sr)), stop=int(round(r["end_s"] * sr)),
                           dtype="float32", always_2d=True)
            out_sr = sr
            sub = r["orig_subtype"] if r["orig_subtype"] in ("PCM_16", "PCM_24") else "PCM_16"
            sf.write(p, x[:, r["channel"]], out_sr, subtype=sub)
        bytes_out += p.stat().st_size
        r["audio_path"] = str(p.relative_to(OUT))
        r["out_sr"], r["out_subtype"] = out_sr, sub


def meta(r):
    return {"seg_id": r["seg_id"], "audio_path": r["audio_path"], "decision": r["decision"], "tier": r["tier"],
            "reasons": r["reasons"], "language": r["rec_lang"], "text": r["final_text"], "text_source": r["text_source"],
            "speaker_id": r["speaker"], "source_file": r["source_file"], "source_sha1": src_hash[r["source_file"]],
            "channel": r["channel"], "start_s": r["start_s"], "end_s": r["end_s"], "duration_s": r["dur_s"],
            "orig_sample_rate": r["orig_sr"], "orig_subtype": r["orig_subtype"], "orig_channels": r["orig_channels"],
            "out_sample_rate": r.get("out_sr"), "speech_kind": r["kind"], "confidence": r["confidence"],
            "evidence": r["evidence"], "whisper_text": r["whisper_text"], "heuristic_quality_score": r["confidence"], "heuristic_quality_score_note": "rule-based 0-1 score from model agreement; NOT a calibrated probability of correctness",
            "acoustic_fit_viterbi_gap_per_frame": (icmap.get(r["seg_id"]) or {}).get("final", {}).get("gap"),
            "cer_vs_whisper": r["cer_vs_whisper"], "ic_text": r["ic_text"], "skel_cer_vs_ic": r["ic_skel"], "ic_gap_per_frame": r["ic_gap"],
            "min_word_fit": r["min_word_fit"], "worst_fit_word": r["worst_word"], "possible_missing_words": r["missing_words"],
            "tiebreak_judge": r.get("tiebreak_judge"), "skel_cer_vs_whisper": r["skel_cer_vs_whisper"], "whisper_usable": r["whisper_usable"],
            "whisper_loop": r["whisper_loop"], "chars_per_sec": r["chars_per_sec"], "speech_coverage": r["speech_cov"],
            "rms_dbfs": r["rms_dbfs"], "clip_frac": r["clip_frac"], "zero_frac": r["zero_frac"],
            "flags": r["flags"], "stage1_flags": r.get("stage1_flags"), "tiebreak": r.get("tiebreak"),
            "parent_seg_id": r.get("parent_seg_id"),
            "speaker_source": s1b.get(r["seg_id"], {}).get("speaker_source"),
            "speaker_verification_status": s1b.get(r["seg_id"], {}).get("speaker_verification_status"),
            "original_speaker_id": s1b.get(r["seg_id"], {}).get("original_speaker_id"),
            "speaker_inferred": s1b.get(r["seg_id"], {}).get("speaker_inferred"),
            "speaker_evidence": s1b.get(r["seg_id"], {}).get("evidence"),
            "same_channel_overlap_s": s1b.get(r["seg_id"], {}).get("same_channel_overlap_s"),
            "other_channel_overlap_s": s1b.get(r["seg_id"], {}).get("other_channel_overlap_s"),
            "boundary_info_flags": [x for x in s1b.get(r["seg_id"], {}).get("flags_added", []) if x != "SPEAKER_BOUNDARY_CONFLICT"],
            **{k: lang.get(r["seg_id"], {}).get(k) for k in ("primary_language", "secondary_languages", "language_source", "language_confidence_level",
                "script_distribution", "code_mixed", "language_review_required", "language_reason", "language_flags",
                "audio_evidence", "voxlingua_language", "acoustic_language", "transcript_script_language")},
**{k: prov.get(r["seg_id"], {}).get(k) for k in ("primary_transcript", "alternative_transcripts", "selected_transcript",
                "normalized_transcript", "romanized_transcript", "critical_tokens", "critical_token_changes", "context_used",
                "repair_type", "repair_checks", "model_version", "transcription_parameters", "cache_identity")},
"selected_transcript": r["final_text"], "normalized_transcript": _norm(r["final_text"]), "romanized_transcript": to_latin(r["final_text"]),
"selected_at_stage3": prov.get(r["seg_id"], {}).get("selected_transcript"),
"selection_changed_by_tiebreak": prov.get(r["seg_id"], {}).get("selected_transcript") != r["final_text"],
"critical_error_flags": s5.get(r["seg_id"], {}).get("stage5_flags"), "critical_error_info": s5.get(r["seg_id"], {}).get("stage5_info"),
"decision_trace": {"first_pipeline_decision": first_dec.get(r["seg_id"]), "previous_decision": prev_dec.get(r["seg_id"]),
                               "final_decision": r["decision"] + (f"/{r['tier']}" if r["tier"] else ""), "primary_reason": r["primary_reason"],
                               "all_reasons": r["reasons"], "failed_gate_groups": r["failed_gate_groups"], "checker_status": r["checker_status"],
                               "conflicting_signals": r["conflicting_signals"], "selected_transcript_source": r["text_source"],
                               "repair_attempted": [x.get("type") for x in r["repairs"] if x.get("type") in ("forced_language", "recut")],
                               "repair_outcome": [x.get("outcome") for x in r["repairs"] if x.get("outcome")] or ([f"recut parent CER {r.get('recut_parent_cer_latin')}"] if r.get("parent_seg_id") else []),
                               "tiebreak": r.get("tiebreak"), "tiebreak_dist_old_new": [r.get("tiebreak_dist_old"), r.get("tiebreak_dist_new")],
                               "rule_version": VERSION, "human_review_priority": r["review_priority"]},
            "proposed_revised_bounds": [s1b[r["seg_id"]].get("revised_start_s", r["start_s"]), s1b[r["seg_id"]].get("revised_end_s", r["end_s"])] if "BOUNDARY_REPAIR_PROPOSED" in s1b.get(r["seg_id"], {}).get("flags_added", []) else None,
            "repairs": [{k: v for k, v in x.items() if k != "new_text"} for x in r["repairs"]],
            "pipeline_version": VERSION}


files = {"ACCEPT": "manifest_accepted.jsonl", "REVIEW": "review_queue.jsonl", "REJECT": "rejected.jsonl"}
handles = {k: (OUT / v).open("w") for k, v in files.items()}
for r in sorted(rows, key=lambda r: (r["source_file"], r["channel"], r["start_s"])):
    handles[r["decision"]].write(json.dumps(meta(r), ensure_ascii=False) + "\n")
for h in handles.values():
    h.close()
with (OUT / "audit.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["seg_id", "decision", "tier", "reasons", "language", "speaker_id", "duration_s", "confidence", "cer_vs_whisper", "chars_per_sec", "text"])
    for r in rows:
        w.writerow([r["seg_id"], r["decision"], r["tier"], "|".join(r["reasons"]), r["rec_lang"], r["speaker"], r["dur_s"], r["confidence"], r["cer_vs_whisper"], r["chars_per_sec"], r["final_text"]])
(OUT / "calibration.json").write_text(json.dumps({f"{k[0]}_{k[1]}": v for k, v in cal.items()}, indent=1))

mins = defaultdict(float)
for r in rows:
    mins[(r["decision"], r["rec_lang"])] += r["dur_s"] / 60
print("\nminutes by decision x language")
for d in ("ACCEPT", "REVIEW", "REJECT"):
    print(f"  {d:7s}", {l: round(mins[(d, l)], 1) for l in ("kn", "bn", "gu", "ta", "hi", "en")})
dec = Counter(r["decision"] for r in rows)
print("segments:", dict(dec), "| tiers:", dict(Counter(r["tier"] for r in rows if r["tier"])))
print("evidence (accepted):", dict(Counter(r["evidence"] for r in rows if r["decision"] == "ACCEPT")))
print("review reasons:", dict(Counter(x for r in rows if r["decision"] == "REVIEW" for x in r["reasons"]).most_common()))
print("reject reasons:", dict(Counter(x for r in rows if r["decision"] == "REJECT" for x in r["reasons"]).most_common()))
print("tiebreaks:", dict(Counter(r.get("tiebreak") for r in rows if r.get("tiebreak"))))
print("review priority (1 = critical meaning ... 5 = low-risk disagreement):", dict(sorted(Counter(r["review_priority"] for r in rows if r["review_priority"]).items())))
print("primary review reasons:", dict(Counter(r["primary_reason"] for r in rows if r["decision"] == "REVIEW").most_common(8)))
tr = Counter((prev_dec.get(r["seg_id"], "?").split("/")[0], r["decision"]) for r in rows)
print("transitions vs previous version:", {f"{a}->{b}": n for (a, b), n in tr.items() if a != b})
acc = sum(r["dur_s"] for r in rows if r["decision"] == "ACCEPT") / 60
accA = sum(r["dur_s"] for r in rows if r["tier"] == "A") / 60
print(f"YIELD: {acc / (SOURCE_SECONDS / 3600):.1f} accepted min per source hour ({acc:.1f} min of {SOURCE_SECONDS / 60:.1f}); tier A {accA:.1f} min")
print("calibration (whisper skel p95, IC skel median/p95, word-fit thr):", json.dumps({f"{k[0]}_{k[1]}": (v["skel_p95"], v.get("ic_skel_median"), v["ic_skel_p95"], v["word_fit_thr"]) for k, v in sorted(cal.items())}))
print(f"audio written {bytes_out / 1e6:.0f} MB -> {OUT}")
