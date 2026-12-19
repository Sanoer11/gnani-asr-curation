import zlib
from collections import Counter
import numpy as np
from common import CHAR_LOOP, cer, is_filler, off_script, skeleton_cer, to_latin

LANGS = ("hi", "bn", "gu", "ta", "kn")
TEXT_FLAGS = {"EMPTY_TEXT", "OFF_SCRIPT", "NON_LEXICAL"}


def rep_stats(lat):
    toks = lat.split()
    grams = Counter(tuple(toks[i:i + 3]) for i in range(len(toks) - 2))
    top = max(grams.values()) if grams else 0
    b = lat.encode()
    zr = len(b) / len(zlib.compress(b)) if len(b) >= 40 else 0.0
    return top, zr


def text_flags(r):
    t = r["final_text"] or ""
    fl = [f for f in r["flags"] if f not in TEXT_FLAGS]
    if not t.strip():
        fl.append("EMPTY_TEXT")
    elif is_filler(t):
        fl.append("NON_LEXICAL")
    if t.strip() and off_script(t, r["rec_lang"]):
        fl.append("OFF_SCRIPT")
    return fl


def featurize(r, w, ic=None):
    r["kind"] = "read" if r["source_kind"] == "short_rest" else "conv"
    lat = to_latin(r["final_text"] or "")
    r["_lat"] = lat
    r["whisper_text"] = w["whisper_text"] if w else None
    r["whisper_loop"] = False
    r["whisper_usable"] = False
    r["cer_vs_whisper"] = None
    r["skel_cer_vs_whisper"] = None
    if w:
        wl = to_latin(w["whisper_text"])
        top, zr = rep_stats(wl)
        r["whisper_loop"] = top >= 4 or zr > 2.4 or bool(CHAR_LOOP.search(wl.replace(" ", "")))
        r["cer_vs_whisper"] = round(cer(lat, wl), 3)
        r["skel_cer_vs_whisper"] = round(skeleton_cer(lat, wl), 3)
        n_p, n_w = len(lat.replace(" ", "")), len(wl.replace(" ", ""))
        r["whisper_usable"] = not r["whisper_loop"] and n_p > 12 and n_w <= 3 * max(n_p, 1)
        r["_wl"] = wl
    speech_s = max(r["speech_cov"] * r["dur_s"], 0.3)
    r["chars_per_sec"] = round(len(lat.replace(" ", "")) / speech_s, 2)
    r["rep3"], r["zlib_ratio"] = rep_stats(lat)
    r["ic_text"], r["ic_usable"], r["ic_skel"], r["ic_gap"] = None, False, None, None
    r["min_word_fit"], r["worst_word"], r["missing_words"] = None, None, []
    if ic:
        il = to_latin(ic["ic_text"] or "")
        r["ic_text"] = ic["ic_text"]
        top, zr = rep_stats(il)
        loop = top >= 4 or zr > 2.4 or bool(CHAR_LOOP.search(il.replace(" ", "")))
        n_p, n_i = len(lat.replace(" ", "")), len(il.replace(" ", ""))
        r["ic_skel"] = round(skeleton_cer(lat, il), 3) if il else None
        r["ic_usable"] = bool(il) and not loop and n_p > 12 and n_i <= 3 * max(n_p, 1)
        r["ic_gap"] = ic.get("gap")
        r["min_word_fit"], r["worst_word"] = ic.get("min_word_fit"), ic.get("worst_word")
        r["missing_words"] = [m[0] for m in ic.get("missing", [])]
        r["_il"] = il
    return r


def decide(r, c):
    f, t = set(r["flags"]), (r["final_text"] or "").strip()
    if r["rec_lang"] not in LANGS:
        return "REJECT", ["LANG_OUT_OF_SCOPE"]
    if not t:
        return "REJECT", ["NO_SPEECH" if r["speech_cov"] < 0.3 else "UNTRANSCRIBED_SPEECH"]
    if r["dur_s"] < 1.0:
        return "REJECT", ["TOO_SHORT"]
    if "NON_LEXICAL" in f:
        return "REJECT", ["FILLER_ONLY"]
    if r["speech_cov"] < 0.1:
        return "REJECT", ["TEXT_OVER_SILENCE"]
    if r["rep3"] >= 4 or r["zlib_ratio"] > 2.4:
        return "REJECT", ["REPETITION_LOOP"]
    if "OVERLAP" in f:
        return "REJECT", ["OVERLAPPING_SPEECH"]
    why = [x for x in ("DROPOUT", "CLIPPING", "OFF_SCRIPT", "SPK_UNASSIGNED", "RECUT_MISMATCH", "LOW_SPEECH") if x in f]
    if (r.get("tiebreak") or "").startswith("UNRESOLVED"):
        why.append("TEXT_DISPUTE")
    if r.get("tiebreak") == "BOTH_POOR":
        why.append("TEXT_DISPUTE_BOTH_POOR")
    if any(x.get("outcome") == "API_ERROR" for x in r["repairs"]):
        why.append("API_ERROR")
    cps = r["chars_per_sec"]
    if r["speech_cov"] >= 0.5 and cps > c["cps_median"] + 4 * c["cps_mad"]:
        why.append("TOO_MUCH_TEXT_FOR_AUDIO")
    if r["speech_cov"] >= 0.5 and cps < max(1.0, c["cps_median"] - 4 * c["cps_mad"]):
        why.append("TOO_LITTLE_TEXT_FOR_AUDIO")
    ic_ok = r["ic_usable"] and r["ic_skel"] is not None and r["ic_skel"] <= 0.3
    if r["whisper_usable"] and r["skel_cer_vs_whisper"] > max(c["skel_p95"], 0.6) and not ic_ok:
        why.append("WHISPER_STRONG_DISAGREE")
    if r["ic_usable"] and r["ic_skel"] > max(c.get("ic_skel_p95", 0.5), 0.5):
        why.append("IC_STRONG_DISAGREE")
    if r["min_word_fit"] is not None and "word_fit_thr" in c and r["min_word_fit"] < c["word_fit_thr"]:
        why.append("LOW_FIT_WORD")
    if r["missing_words"]:
        why.append("POSSIBLE_MISSING_WORD")
    if "SPEAKER_BOUNDARY_CONFLICT" in f:
        why.append("SPEAKER_BOUNDARY_CONFLICT")
    why += [x for x in r.get("lang_review_flags", []) if x not in why]
    return ("REVIEW", why) if why else ("ACCEPT", [])


def grade(r):
    w_conf = r["whisper_usable"] and r["skel_cer_vs_whisper"] <= 0.3
    i_conf = r["ic_usable"] and r["ic_skel"] <= 0.25
    confs = []
    if r["whisper_usable"]:
        confs.append(float(np.clip(1 - r["skel_cer_vs_whisper"] / 0.6, 0, 1)))
    if r["ic_usable"]:
        confs.append(float(np.clip(1 - r["ic_skel"] / 0.5, 0, 1)))
    r["confidence"] = round(max(confs), 3) if confs else 0.5
    r["evidence"] = ("both_confirm" if w_conf and i_conf else "ic_confirms" if i_conf else "whisper_confirms" if w_conf
                     else "prisma_only")
    weak_spk = r.get("speaker_source") in ("CHANNEL_INFERRED", "NEIGHBOR_INFERRED", "UNRESOLVED")
    if r["decision"] == "ACCEPT" and (w_conf or i_conf) and "HARD_CUT" not in r["flags"] and not weak_spk:
        r["tier"] = "A"
    elif r["decision"] == "ACCEPT":
        r["tier"] = "B"
    else:
        r["tier"] = None
    return r


JUDGE_ABS, JUDGE_MARGIN = 0.25, 0.10


def _load_judge_cutoffs():
    import json as _json, os as _os
    fp = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "..", "outputs", "final", "judge_cutoffs.json")
    try:
        return {k: v["cutoff"] for k, v in _json.load(open(fp))["per_language"].items()}
    except Exception:
        return {}


JUDGE_ABS_BY_LANG = _load_judge_cutoffs()
PRIORITY = {
    1: ("NEGATION_MISSING", "NUMBER_CONFLICT", "REPAIR_NEGATION_CHANGE", "PARENT_CRITICAL_TOKEN_CHANGE"),
    2: ("SPEAKER_BOUNDARY_CONFLICT", "SPK_UNASSIGNED", "OVERLAPPING_SPEECH"),
    3: ("POSSIBLE_MISSING_WORD", "TOO_LITTLE_TEXT_FOR_AUDIO", "RECUT_MISMATCH", "DROPOUT"),
    4: ("LOW_FIT_WORD", "CLIPPING", "LOW_SPEECH", "TOO_MUCH_TEXT_FOR_AUDIO"),
    5: ("LANGUAGE_CONFLICT", "UNCONFIRMED_SWITCH", "OUT_OF_SCOPE_SCRIPT", "OFF_SCRIPT", "INDIC_INDIC_MIXED",
        "SUSPECTED_WRONG_SCRIPT", "IC_STRONG_DISAGREE", "WHISPER_STRONG_DISAGREE", "TEXT_DISPUTE", "TEXT_DISPUTE_BOTH_POOR", "API_ERROR"),
}
GROUP = {"NEGATION_MISSING": "F_critical_tokens", "NUMBER_CONFLICT": "F_critical_tokens", "REPAIR_NEGATION_CHANGE": "F_critical_tokens",
         "PARENT_CRITICAL_TOKEN_CHANGE": "F_critical_tokens", "SPEAKER_BOUNDARY_CONFLICT": "B_speaker_segmentation",
         "SPK_UNASSIGNED": "B_speaker_segmentation", "OVERLAPPING_SPEECH": "B_speaker_segmentation", "RECUT_MISMATCH": "B_speaker_segmentation",
         "DROPOUT": "A_audio_integrity", "CLIPPING": "A_audio_integrity", "LOW_SPEECH": "A_audio_integrity", "NO_SPEECH": "A_audio_integrity",
         "TEXT_OVER_SILENCE": "A_audio_integrity", "TOO_SHORT": "A_audio_integrity", "FILLER_ONLY": "A_audio_integrity",
         "UNTRANSCRIBED_SPEECH": "A_audio_integrity", "REPETITION_LOOP": "D_transcript_agreement",
         "LANGUAGE_CONFLICT": "C_language", "UNCONFIRMED_SWITCH": "C_language", "OUT_OF_SCOPE_SCRIPT": "C_language", "OFF_SCRIPT": "C_language",
         "INDIC_INDIC_MIXED": "C_language", "SUSPECTED_WRONG_SCRIPT": "C_language", "LANG_OUT_OF_SCOPE": "C_language",
         "LOW_FIT_WORD": "E_acoustic_compatibility", "POSSIBLE_MISSING_WORD": "E_acoustic_compatibility",
         "TOO_LITTLE_TEXT_FOR_AUDIO": "E_acoustic_compatibility", "TOO_MUCH_TEXT_FOR_AUDIO": "E_acoustic_compatibility",
         "IC_STRONG_DISAGREE": "D_transcript_agreement", "WHISPER_STRONG_DISAGREE": "D_transcript_agreement",
         "TEXT_DISPUTE": "D_transcript_agreement", "TEXT_DISPUTE_BOTH_POOR": "D_transcript_agreement", "API_ERROR": "D_transcript_agreement"}


def sym_dist(a, b):
    import jiwer
    if not a and not b:
        return 0.0
    if not a or not b:
        return 1.0
    o = jiwer.process_characters(a, b)
    return (o.substitutions + o.deletions + o.insertions) / max(len(a), len(b), 1)


def skel_text(lat):
    import re as _re
    return _re.sub(r"\s+", " ", _re.sub(r"(.)\1+", r"\1", _re.sub(r"[aeiou]", "", lat))).strip()


def judge(cand_old, cand_new, ref_text, lang=None):
    """Pick between two transcripts of the same audio using an independent reference.
    Requires BOTH a relative margin and an absolute agreement (symmetric skeleton distance)."""
    if not ref_text:
        return "UNRESOLVED_NO_JUDGE", None, None
    abs_cut = JUDGE_ABS_BY_LANG.get(lang, JUDGE_ABS)
    r = skel_text(to_latin(ref_text))
    d_old, d_new = sym_dist(skel_text(to_latin(cand_old)), r), sym_dist(skel_text(to_latin(cand_new)), r)
    if d_new + JUDGE_MARGIN <= d_old:
        return ("NEW_WINS" if d_new <= abs_cut else "BOTH_POOR"), round(d_old, 3), round(d_new, 3)
    if d_old + JUDGE_MARGIN <= d_new:
        return ("OLD_WINS" if d_old <= abs_cut else "BOTH_POOR"), round(d_old, 3), round(d_new, 3)
    return "UNRESOLVED", round(d_old, 3), round(d_new, 3)


def primary_reason(reasons):
    for pr in sorted(PRIORITY):
        for x in PRIORITY[pr]:
            if x in reasons:
                return x, pr
    return (reasons[0], 5) if reasons else (None, None)


def checker_status(r):
    st = {}
    if r["rec_lang"] not in LANGS:
        st["indicconformer"] = st["whisper"] = "UNSUPPORTED_LANGUAGE"
        return st
    if r.get("ic_text") is None:
        st["indicconformer"] = "NOT_RUN"
    elif not (r.get("ic_text") or "").strip():
        st["indicconformer"] = "EMPTY_OUTPUT"
    elif not r["ic_usable"]:
        st["indicconformer"] = "NOT_DECISIVE"
    elif r["ic_skel"] <= 0.25:
        st["indicconformer"] = "CONFIRMED"
    else:
        st["indicconformer"] = "DISAGREED"
    if r.get("whisper_text") is None:
        st["whisper"] = "NOT_RUN"
    elif not (r.get("whisper_text") or "").strip():
        st["whisper"] = "EMPTY_OUTPUT"
    elif r.get("whisper_loop"):
        st["whisper"] = "FAILED_LOOP"
    elif not r["whisper_usable"]:
        st["whisper"] = "NOT_DECISIVE"
    elif r["skel_cer_vs_whisper"] <= 0.3:
        st["whisper"] = "CONFIRMED"
    else:
        st["whisper"] = "DISAGREED"
    return st
