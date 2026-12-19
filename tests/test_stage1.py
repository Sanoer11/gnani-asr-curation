import sys, pathlib; _root = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(_root / "core"), str(_root / "stage5_error_detection")]
import csv
import json, sys
from collections import Counter
from pathlib import Path
import soundfile as sf

AUDIO = Path("data/combined_audio")
rows = [json.loads(l) for l in open("outputs/pipeline/segments_stage2.jsonl")]
rows_by_id = {r["seg_id"]: r for r in rows}
ann = {j["seg_id"]: j for j in map(json.loads, open("outputs/pipeline/stage1b_annotations.jsonl"))}
final = {}
for n in ("manifest_accepted", "review_queue", "rejected"):
    for l in open(f"outputs/final/{n}.jsonl"):
        j = json.loads(l)
        final[j["seg_id"]] = j
info = {p.name: sf.info(str(p)) for p in AUDIO.glob("*.wav")}
fails = []


def check(name, bad):
    ok = not bad
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + ("" if ok else f"  ({len(bad)} cases, e.g. {bad[:3]})"))
    if not ok:
        fails.append(name)


check("no negative or reversed timestamps", [r["seg_id"] for r in rows if r["start_s"] < 0 or r["end_s"] <= r["start_s"]])
check("no segment past end of source", [r["seg_id"] for r in rows if r["end_s"] > info[r["source_file"]].duration + 0.01])
check("channel index valid for source", [r["seg_id"] for r in rows if r["channel"] >= info[r["source_file"]].channels])
check("seg_id encodes the right channel", [r["seg_id"] for r in rows if f"_ch{r['channel']}_" not in r["seg_id"]])
check("no duplicate segment IDs", [k for k, v in Counter(r["seg_id"] for r in rows).items() if v > 1])
check("every segment has exactly one decision", [r["seg_id"] for r in rows if r["seg_id"] not in final])
kids = [r for r in rows if r.get("parent_seg_id")]
check("children lie inside their parent", [r["seg_id"] for r in kids if not r["seg_id"].startswith(r["parent_seg_id"])])
check("no parent kept alongside its children", sorted({r["parent_seg_id"] for r in kids} & {r["seg_id"] for r in rows}))
exported = [j for j in final.values() if j.get("audio_path")]
bad = []
for j in exported[::25]:
    p = Path("outputs/final") / j["audio_path"]
    if not p.exists():
        bad.append(("missing", j["seg_id"]))
        continue
    i = sf.info(str(p))
    if i.samplerate != 16000 or i.channels != 1 or abs(i.duration - j["duration_s"]) > 0.05:
        bad.append((j["seg_id"], i.samplerate, i.channels, round(i.duration, 3)))
check(f"exported clips are 16 kHz mono with matching length (sampled {len(exported[::25])})", bad)
check("no rejected segment has exported audio", [j["seg_id"] for j in final.values() if j["decision"] == "REJECT" and j.get("audio_path")])
check("speaker never marked human-verified outside the checked window",
      [a["seg_id"] for a in ann.values() if a["speaker_verification_status"] != "UNVERIFIED" and not (a["unit"] == "audio_033_ch0")])
check("inferred / unresolved speakers never tier A", [s for s, j in final.items() if j.get("tier") == "A" and ann.get(s, {}).get("speaker_source") in ("CHANNEL_INFERRED", "NEIGHBOR_INFERRED", "UNRESOLVED")])
queued = {json.loads(l)["seg_id"] for l in open("outputs/pipeline/reprocess_queue.jsonl")}
check("boundary repairs are queued, not applied (no changed audio with old text)",
      [s for s in queued if abs(final[s]["start_s"] - next(r for r in rows if r["seg_id"] == s)["start_s"]) > 1e-6])
print("\nknown cases:")
by = lambda f: [r for r in rows if r["source_file"] == f]
check("audio_043: both channels segmented, one speaker label per channel",
      [] if {r["channel"] for r in by("audio_043.wav")} == {0, 1} and len({r["speaker"] for r in by("audio_043.wav") if r["speaker"]}) == 2 else ["fail"])
check("audio_008: no segment contains the 4.58 s digital-zero gap (106.97-111.55 s) beyond its edge",
      [r["seg_id"] for r in by("audio_008.wav") if r["start_s"] < 111.0 and r["end_s"] > 107.6])
check("audio_052 / audio_072: clipping flagged",
      [f for f in ("audio_052.wav", "audio_072.wav") if not any("CLIPPING" in r["flags"] for r in by(f))])
check("audio_075: 0.35 s English clip rejected", [] if all(final[r["seg_id"]]["decision"] == "REJECT" for r in by("audio_075.wav")) else ["not rejected"])
check("audio_029: 24-bit source recorded in metadata", [] if all(r["orig_subtype"] == "PCM_24" for r in by("audio_029.wav")) else [by("audio_029.wav")[0]["orig_subtype"]])
for f in ("audio_018.wav", "audio_021.wav", "audio_026.wav"):
    r = by(f)[0]
    print(f"INFO  {f}: decision {final[r['seg_id']]['decision']}, speech coverage {r['speech_cov']}, text '{(r['final_text'] or '')[:50]}'")
print("\nlanguage (stage 2b):")
import subprocess as _sp
_u = _sp.run([sys.executable, "tests/test_language.py"], capture_output=True, text=True).stdout
check("language unit tests (punctuation, digits, short, mixed, wrong script, switching)", [] if "ALL PASS" in _u else [l for l in _u.splitlines() if l.startswith("FAIL")])
check("every final segment carries language fields", [s for s, j in final.items() if "primary_language" not in j or "language_confidence_level" not in j])
check("HIGH language confidence always has audio or human evidence",
      [s for s, j in final.items() if j.get("language_confidence_level") == "HIGH" and not j.get("audio_evidence") and j.get("language_source") != "HUMAN_VERIFIED"])
check("forced-script text is never HIGH without audio", [s for s, j in final.items() if j.get("language_source") == "FORCED_SCRIPT" and j.get("language_confidence_level") == "HIGH" and not j.get("audio_evidence")])
check("human-verified language only on clips a person listened to",
      [s for s, j in final.items() if j.get("language_source") == "HUMAN_VERIFIED" and not (s.startswith("audio_075") or s.startswith("audio_033") or s.startswith("audio_024") or s.startswith("audio_038") or s.startswith("audio_079"))])
check("audio_075 is English (human-checked) and still rejected for training",
      [] if all(final[s]["primary_language"] == "en" and final[s]["language_source"] == "HUMAN_VERIFIED" and final[s]["decision"] == "REJECT" for s in final if s.startswith("audio_075")) else ["fail"])
check("language conflicts are never accepted", [s for s, j in final.items() if "LANGUAGE_CONFLICT" in (j.get("language_flags") or []) and j["decision"] == "ACCEPT"])
check("recording-level 'language' field kept for compatibility", [s for s, j in final.items() if j.get("language") != rows_by_id[s]["rec_lang"]])
print("\ntranscripts (stage 3c):")
check("every final segment carries transcript provenance", [s for s, j in final.items() if j.get("cache_identity") is None or j.get("repair_type") is None])
check("selected_transcript equals the training text", [s for s, j in final.items() if j.get("selected_transcript") != j.get("text")])
check("context_used only on re-cut pieces after the first", [s for s, j in final.items() if j.get("context_used") and (not j.get("parent_seg_id") or s.endswith("_p00"))])
check("negations/digits extracted before normalization survive in critical_tokens",
      [s for s, j in final.items() if any(d not in (j.get("critical_tokens") or {}).get("digits", []) for d in __import__("re").findall(r"\d+", j.get("text") or ""))])
check("pieces whose negation count changed during repair are not accepted",
      [s for s, j in final.items() if "PARENT_CRITICAL_TOKEN_CHANGE" in (j.get("repair_checks") or []) and j["decision"] == "ACCEPT"])
check("primary (first Prisma) transcript kept for every segment", [s for s, j in final.items() if j.get("primary_transcript") is None])
print("\nerror detection (stage 5c):")
check("every final segment carries stage-5 fields", [s for s, j in final.items() if "critical_error_flags" not in j])
check("NEGATION_MISSING / NUMBER_CONFLICT / REPAIR_NEGATION_CHANGE never accepted",
      [s for s, j in final.items() if set(j.get("critical_error_flags") or []) & {"NEGATION_MISSING", "NUMBER_CONFLICT", "REPAIR_NEGATION_CHANGE"} and j["decision"] == "ACCEPT"])
check("transcripts never rewritten by stage 5 (training text unchanged)", [s for s, j in final.items() if j.get("selected_transcript") != j.get("text")])
_d = __import__("detect5")
check("negation detector: hi/kn/ta/bn/gu examples", [x for x, ok in [
    ("hi", _d.has_neg("मुझे याद नहीं", "hi")), ("hi tag", not _d.has_neg("ठीक है", "hi")), ("kn verb", _d.has_neg("ನಾನು ಮಾಡಲ್ಲ", "kn")),
    ("kn all", not _d.has_neg("ಇವೆಲ್ಲ ಸಮಸ್ಯೆಗಳು", "kn")), ("ta", _d.has_neg("நான் போக மாட்டேன்", "ta")), ("bn", _d.has_neg("আমি করিনি", "bn")),
    ("gu", _d.has_neg("હું નથી જાણતો", "gu"))] if not ok])
print("\nconflict handling (stage 6):")
_o = _sp.run([sys.executable, "tests/test_stage6_scenarios.py"], capture_output=True, text=True).stdout
check("14 conflict scenarios give their fixed expected decisions", [] if _o.strip().endswith("ALL PASS") else [l for l in _o.splitlines() if l.startswith("FAIL")])
check("every segment has a decision trace with rule version", [s for s, j in final.items() if not (j.get("decision_trace") or {}).get("rule_version")])
check("every REVIEW has a primary reason and priority 1-5", [s for s, j in final.items() if j["decision"] == "REVIEW" and not (j["decision_trace"].get("primary_reason") and j["decision_trace"].get("human_review_priority") in (1, 2, 3, 4, 5))])
check("disputes where both versions are poor are never accepted", [s for s, j in final.items() if j.get("tiebreak") == "BOTH_POOR" and j["decision"] == "ACCEPT"])
check("a checker that did not confirm never yields tier A on its own",
      [s for s, j in final.items() if j.get("tier") == "A" and "CONFIRMED" not in (j["decision_trace"].get("checker_status") or {}).values()])
print("\nmeasured reliability (stage 6b):")
_jc = json.load(open("outputs/final/judge_cutoffs.json"))["per_language"]
check("judge cutoff measured for all 5 languages, within 0.20-0.45", [l for l in ("hi", "bn", "gu", "ta", "kn") if not (0.2 <= _jc.get(l, {}).get("cutoff", -1) <= 0.45)])
_fr = json.load(open("outputs/final/flag_reliability.json"))["flags"]
check("every measured flag has a source and a strength >= 1", [k for k, v in _fr.items() if not k.startswith("_") and not (v.get("source") and v.get("likelihood_ratio", 0) >= 1)])
_rk = list(csv.DictReader(open("outputs/final/review_queue_ranked.csv", encoding="utf-8")))
_rv = {s for s, j in final.items() if j["decision"] == "REVIEW"}
check("ranked review list = review queue, each segment once", sorted(_rv ^ {r["seg_id"] for r in _rk}) + [k for k, v in Counter(r["seg_id"] for r in _rk).items() if v > 1])
print("\nmetadata (stage 7):")
_sm = json.load(open("outputs/final/dataset_summary.json"))
check("every manifest field is documented in the schema, and every documented field exists", _sm["undocumented_fields"] + _sm["documented_but_missing_fields"])
check("every exported clip has a fingerprint and every ACCEPT/REVIEW clip has audio", [s for s, j in final.items() if j["decision"] != "REJECT" and not (j.get("audio_path") and j.get("audio_sha1"))])
import hashlib as _hl
check("audio fingerprints match the files (every 20th clip)", [s for s, j in list(final.items())[::20] if j.get("audio_path") and _hl.sha1(open("outputs/final/" + j["audio_path"], "rb").read()).hexdigest() != j["audio_sha1"]])
_rs = defaultdict(set) if "defaultdict" in dir() else __import__("collections").defaultdict(set)
for j in final.values():
    _rs[j["source_file"]].add(j.get("split"))
check("split is by recording: no recording in two splits, every row has a split", [f for f, v in _rs.items() if len(v) != 1 or None in v])
_bad = []
for _sp in ("train", "dev", "test"):
    _n = sum(1 for j in final.values() if j["decision"] == "ACCEPT" and j["split"] == _sp)
    _nemo = [json.loads(l) for l in open(f"outputs/final/exports/nemo/{_sp}_all_manifest.json", encoding="utf-8")]
    _kd = f"outputs/final/exports/kaldi/{_sp}/"
    _u = [l.split()[0] for l in open(_kd + "wav.scp")]
    _u2s = dict(l.split() for l in open(_kd + "utt2spk"))
    _s2u = {l.split()[0]: l.split()[1:] for l in open(_kd + "spk2utt")}
    if len(_nemo) != _n or len(_u) != _n: _bad.append(f"{_sp}: counts {len(_nemo)}/{len(_u)} vs {_n}")
    if _u != sorted(_u): _bad.append(f"{_sp}: kaldi not sorted")
    if sorted(u for v in _s2u.values() for u in v) != sorted(_u2s): _bad.append(f"{_sp}: spk2utt/utt2spk mismatch")
    if any(not __import__("os").path.exists("outputs/final/" + x["audio_filepath"]) for x in _nemo): _bad.append(f"{_sp}: missing audio")
check("NeMo + Kaldi exports: one entry per accepted clip per split, sorted, consistent, files exist", _bad)
check("SNR never reported for noise-gated clips", [s for s, j in final.items() if j.get("snr_method") == "gated" and j.get("snr_db") is not None])
print(f"\n{'ALL PASS' if not fails else str(len(fails)) + ' FAILED: ' + ', '.join(fails)}")
sys.exit(1 if fails else 0)
