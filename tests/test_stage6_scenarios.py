import sys, pathlib; _root = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(_root / "core"), str(_root / "stage5_error_detection")]
import sys
from rules import checker_status, decide, grade, judge, primary_reason, skel_text, sym_dist
from common import to_latin, skeleton_cer
from detect5 import has_neg

C = {"skel_p95": 0.46, "ic_skel_p95": 0.23, "word_fit_thr": -8.0, "cps_median": 13.7, "cps_mad": 1.6}
fails = 0


def row(**kw):
    r = {"seg_id": "t", "flags": [], "final_text": "मुझे लगता है कि यह ठीक है", "rec_lang": "hi", "kind": "conv", "dur_s": 3.0,
         "speech_cov": 0.9, "rep3": 1, "zlib_ratio": 0.0, "repairs": [], "tiebreak": None, "chars_per_sec": 13.0,
         "whisper_text": "मुझे लगता है कि यह ठीक है", "whisper_loop": False, "whisper_usable": True, "skel_cer_vs_whisper": 0.05,
         "ic_text": "मुझे लगता है कि यह ठीक है", "ic_usable": True, "ic_skel": 0.03, "min_word_fit": -1.0, "missing_words": [],
         "lang_review_flags": [], "speaker_source": "DIARIZATION"}
    r.update(kw)
    return r


def run(name, r, exp_dec, exp_reason=None, exp_tier="any", extra=None):
    global fails
    d, why = decide(r, C)
    r["decision"], r["reasons"] = d, why
    grade(r)
    pr, _ = primary_reason(why)
    ok = d == exp_dec and (exp_reason is None or pr == exp_reason) and (exp_tier == "any" or r["tier"] == exp_tier) and (extra is None or extra(r))
    fails += not ok
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {d}{'/' + r['tier'] if r['tier'] else ''} primary={pr}" + ("" if ok else f"  (expected {exp_dec} {exp_reason} tier {exp_tier})"))


run("both models agree but audio has no speech", row(speech_cov=0.05), "REJECT", "TEXT_OVER_SILENCE") if False else None
r = row(speech_cov=0.05)
d, why = decide(r, C)
print(("PASS" if d == "REJECT" and why == ["TEXT_OVER_SILENCE"] else "FAIL") + f"  both models agree but audio has no speech: {d} {why}")
fails += not (d == "REJECT" and why == ["TEXT_OVER_SILENCE"])
run("both models agree but a word is missing", row(missing_words=["नहीं"]), "REVIEW", "POSSIBLE_MISSING_WORD")
run("high confidence but numbers conflict", row(lang_review_flags=["NUMBER_CONFLICT"]), "REVIEW", "NUMBER_CONFLICT",
    extra=lambda r: primary_reason(r["reasons"])[1] == 1)
run("high confidence but negation missing", row(lang_review_flags=["NEGATION_MISSING"], min_word_fit=-0.5), "REVIEW", "NEGATION_MISSING",
    extra=lambda r: primary_reason(r["reasons"])[1] == 1)
v, do, dn = judge("ಇದು ಬೇರೆ ಏನೋ ಮಾತು ಇತ್ತು", "ನಾನು ಮನೆಗೆ ಹೋಗ್ತೀನಿ", "ನಾನು ಮನೆಗೆ ಹೋಗ್ತೀನಿ ಅಂತ ಹೇಳಿದೆ ಅವರಿಗೆ ಎಲ್ಲರಿಗೂ")
ok = v == "BOTH_POOR"
fails += not ok
print(f"{'PASS' if ok else 'FAIL'}  two poor transcripts, one less poor: judge -> {v} (dist old {do}, new {dn})")
run("two poor transcripts -> dispute goes to review", row(tiebreak="BOTH_POOR"), "REVIEW", "TEXT_DISPUTE_BOTH_POOR")
v2, _, _ = judge("ये बहुत गलत है", "मुझे लगता है कि यह ठीक है", "मुझे लगता है कि यह ठीक है")
fails += v2 != "NEW_WINS"
print(f"{'PASS' if v2 == 'NEW_WINS' else 'FAIL'}  clearly better and close enough: judge -> {v2}")
import stage5c_detect as s5
r5 = {"rec_lang": "hi", "source_file": "x.wav", "channel": 0, "start_s": 0, "dur_s": 1, "source_kind": "long_batch"}
nums_ok = not (set(s5.numbers("कीमत 15 हज़ार", "hi")) - s5.ONE and set(s5.numbers("कीमत पंद्रह हज़ार", "hi")) - s5.ONE and
               (set(s5.numbers("कीमत 15 हज़ार", "hi")) - s5.ONE) - (set(s5.numbers("कीमत पंद्रह हज़ार", "hi")) - s5.ONE) and
               (set(s5.numbers("कीमत पंद्रह हज़ार", "hi")) - s5.ONE) - (set(s5.numbers("कीमत 15 हज़ार", "hi")) - s5.ONE))
fails += not nums_ok
print(f"{'PASS' if nums_ok else 'FAIL'}  equivalent number forms ('15 हज़ार' vs 'पंद्रह हज़ार') do not raise NUMBER_CONFLICT")
tr = skeleton_cer(to_latin("उसका color अच्छा आता है"), to_latin("उसका कलर अच्छा आता है"))
fails += not tr <= 0.25
print(f"{'PASS' if tr <= 0.25 else 'FAIL'}  equivalent transliteration (color/कलर) still counts as agreement: skeleton CER {tr:.2f}")
run("unresolved speaker", row(flags=["SPK_UNASSIGNED"], speaker_source="UNRESOLVED"), "REVIEW", "SPK_UNASSIGNED")
run("missing model responses never confirm", row(whisper_text=None, whisper_usable=False, skel_cer_vs_whisper=None, ic_text=None, ic_usable=False,
                                                ic_skel=None, min_word_fit=None), "ACCEPT", None, "B",
    extra=lambda r: checker_status(r) == {"indicconformer": "NOT_RUN", "whisper": "NOT_RUN"} and r["evidence"] == "prisma_only")
run("repaired segment still failing", row(repairs=[{"type": "forced_language", "outcome": "CONTENT_CHANGED"}], min_word_fit=-11.0), "REVIEW", "LOW_FIT_WORD")
base = row(whisper_usable=False, skel_cer_vs_whisper=None, whisper_text=None)
run("several IndicConformer signals agree -> still ONE confirmation", base, "ACCEPT", None, "A",
    extra=lambda r: r["evidence"] == "ic_confirms" and r["confidence"] == round(1 - 0.03 / 0.5, 3))
run("genuine repetition is not a loop", row(final_text="नहीं नहीं, मुझे बहुत बहुत अच्छा लगा", rep3=1), "ACCEPT", None, "A")
run("inferred speaker never tier A", row(speaker_source="NEIGHBOR_INFERRED"), "ACCEPT", None, "B")
print("ALL PASS" if not fails else f"{fails} FAILED")
sys.exit(1 if fails else 0)
