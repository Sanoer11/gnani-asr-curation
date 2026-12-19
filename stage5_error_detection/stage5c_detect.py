import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "core"))
import csv, json, random, re, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from detect5 import has_neg, masked_word_pairs, negations, speech_coverage, vowel_norm
from common import to_latin
from ic_core import Vocab, analyze, load_lp
from rules import decide, featurize, grade, text_flags

NUMW = {
    "hi": "एक दो तीन चार पांच पाँच छह छः सात आठ नौ दस बीस तीस चालीस पचास साठ सत्तर अस्सी नब्बे सौ हज़ार हजार लाख करोड़",
    "bn": "এক দুই তিন চার পাঁচ ছয় সাত আট দশ বিশ ত্রিশ চল্লিশ পঞ্চাশ একশ হাজার লাখ",
    "gu": "એક બે ત્રણ ચાર પાંચ છ સાત આઠ નવ દસ વીસ ત્રીસ ચાલીસ પચાસ સો હજાર લાખ",
    "ta": "ஒன்று ஒண்ணு இரண்டு ரெண்டு மூன்று மூணு நான்கு நாலு ஐந்து அஞ்சு ஆறு ஏழு எட்டு ஒன்பது பத்து இருபது ஐம்பது நூறு ஆயிரம் லட்சம்",
    "kn": "ಒಂದು ಎರಡು ಮೂರು ನಾಲ್ಕು ಐದು ಆರು ಏಳು ಎಂಟು ಒಂಬತ್ತು ಹತ್ತು ಇಪ್ಪತ್ತು ಐವತ್ತು ನೂರು ಸಾವಿರ ಲಕ್ಷ",
}
NUMW = {k: set(v.split()) for k, v in NUMW.items()}
EDGE_S, INTERNAL_S = 1.0, 2.0
REVIEW_FLAGS = ("NEGATION_MISSING", "REPAIR_NEGATION_CHANGE", "NUMBER_CONFLICT")
INFO_FLAGS = ("NUMBER_MISSING", "UNCOVERED_SPEECH_EDGE", "UNCOVERED_SPEECH_INTERNAL")
ONE = {"एक", "এক", "એક", "ஒன்று", "ஒண்ணு", "ஒரு", "ಒಂದು"}
vidx = json.loads(Path("outputs/pipeline/vad/index.json").read_text())
_vp = {}


def vad(unit):
    if unit not in _vp:
        _vp[unit] = np.load(f"outputs/pipeline/vad/{unit}.npz")["probs"].astype(np.float32)
    return _vp[unit]


def clean_words(t):
    return [re.sub(r"[^\w\u0900-\u0DFF]", "", w) for w in (t or "").split()]


def numbers(t, lang):
    return [w for w in clean_words(t) if w in NUMW.get(lang, ())] + re.findall(r"\d+", t or "")


def stage5_flags(row, text, ic, primary=None, skel_ic=None):
    L = row["rec_lang"]
    flags, info = [], {}
    if L not in NUMW:
        return flags, info
    ic_text = (ic or {}).get("ic_text") or ""
    agree = skel_ic is not None and skel_ic <= 0.35
    p_neg, i_neg = has_neg(text, L), has_neg(ic_text, L)
    info["negations_text"] = negations(text, L)
    info["negations_ic"] = negations(ic_text, L)
    if ic and agree and i_neg and not p_neg:
        flags.append("NEGATION_MISSING")
    elif ic and agree and p_neg and not i_neg:
        info["negation_unconfirmed"] = True
    if primary is not None and has_neg(primary, L) != p_neg:
        flags.append("REPAIR_NEGATION_CHANGE")
    pn, inn = numbers(text, L), numbers(ic_text, L)
    info["numbers_text"], info["numbers_ic"] = pn, inn
    ps, iss = set(pn) - ONE, set(inn) - ONE
    if ic and agree and (ps - iss) and (iss - ps):
        flags.append("NUMBER_CONFLICT")
    elif ic and agree and (iss - ps) and not (ps - iss):
        flags.append("NUMBER_MISSING")
    mp = masked_word_pairs(text, ic_text) if ic else []
    crit_lat = {vowel_norm(to_latin(w)) for w in info["negations_text"] + [w for w in pn if not w.isdigit()]}
    crit_pairs = [p for p in mp if p[0] in crit_lat]
    info["vowel_masked_pairs"] = len(mp)
    if crit_pairs:
        info["critical_vowel_pairs"] = crit_pairs
        info["critical_vowel_note"] = "information only: measured mostly spelling variants (e.g. otheni/utheni)"
    unit = f"{Path(row['source_file']).stem}_ch{row['channel']}"
    cov = speech_coverage((ic or {}).get("word_spans") or [], vad(unit), vidx[unit]["frame_s"], row["start_s"], row["dur_s"])
    if cov and (ic or {}).get("unscored_latin", 0):
        info.update(cov)
        info["coverage_note"] = "not used: English words could not be aligned, so their speech looks uncovered"
        cov = None
    if cov:
        info.update(cov)
        if row["source_kind"] != "short_rest" and max(cov["speech_before_first_word_s"], cov["speech_after_last_word_s"]) > EDGE_S:
            flags.append("UNCOVERED_SPEECH_EDGE")
        if cov["max_speech_between_two_words_s"] > INTERNAL_S:
            flags.append("UNCOVERED_SPEECH_INTERNAL")
        if cov["words_on_silence"]:
            info["words_on_silence_note"] = "information only: CTC spikes on quiet onsets make this unreliable"
    return flags, info


def annotate():
    rows = {json.loads(l)["seg_id"]: json.loads(l) for l in open("outputs/pipeline/segments_stage2.jsonl")}
    final = {}
    for n in ("manifest_accepted", "review_queue", "rejected"):
        for l in open(f"outputs/final/{n}.jsonl"):
            j = json.loads(l)
            final[j["seg_id"]] = j
    icm = {json.loads(l)["seg_id"]: json.loads(l)["final"] for l in open("outputs/pipeline/ic_stage3b.jsonl")}
    out, cnt, acc_cnt, acc_min = [], Counter(), Counter(), defaultdict(float)
    for s, r in rows.items():
        f = final[s]
        fl, info = stage5_flags(r, f["text"], icm.get(s), f.get("primary_transcript"), f.get("skel_cer_vs_ic"))
        out.append({"seg_id": s, "stage5_flags": fl, "stage5_info": info})
        for x in fl:
            cnt[x] += 1
            if f["decision"] == "ACCEPT":
                acc_cnt[x] += 1
                acc_min[x] += f["duration_s"] / 60
    Path("outputs/pipeline/stage5_annotations.jsonl").write_text("\n".join(json.dumps(o, ensure_ascii=False) for o in out) + "\n")
    newly = [o for o in out if set(o["stage5_flags"]) & set(REVIEW_FLAGS) and final[o["seg_id"]]["decision"] == "ACCEPT"]
    print("flags on all segments:", dict(cnt))
    print("of which currently ACCEPTED (would move to review):", dict(acc_cnt), {k: round(v, 1) for k, v in acc_min.items()})
    print(f"accepted segments affected: {len(newly)} ({sum(final[o['seg_id']]['duration_s'] for o in newly) / 60:.1f} min)")
    ex = defaultdict(list)
    for o in newly:
        for x in o["stage5_flags"]:
            if len(ex[x]) < 2:
                ex[x].append((o["seg_id"], final[o["seg_id"]]["text"][:70], {k: v for k, v in o["stage5_info"].items() if k in ("negations_text", "negations_ic", "numbers_text", "numbers_ic", "critical_vowel_pairs", "speech_before_first_word_s", "speech_after_last_word_s", "max_speech_between_two_words_s")}))
    for k, v in ex.items():
        for e in v:
            print(f"  e.g. {k}: {e}")


def inject():
    rng = random.Random(7)
    rows = {json.loads(l)["seg_id"]: json.loads(l) for l in open("outputs/pipeline/segments_stage2.jsonl")}
    final = {}
    for n in ("manifest_accepted", "review_queue", "rejected"):
        for l in open(f"outputs/final/{n}.jsonl"):
            j = json.loads(l)
            final[j["seg_id"]] = j
    wmap = {j["seg_id"]: j for j in map(json.loads, open("outputs/pipeline/whisper_stage3.jsonl"))}
    cal = json.load(open("outputs/final/calibration.json"))
    vocab = Vocab()
    base = list(csv.DictReader(open("outputs/final/injection_results.csv", encoding="utf-8")))
    clips = {}
    for v in base:
        if v["kind"] == "CONTROL_SAME":
            clips[v["seg_id"]] = (v["tier_of_clip"], v["text"])
    variants = [(v["seg_id"], v["tier_of_clip"], v["kind"], v["text"]) for v in base if v["kind"] != "TEXT_OVER_SILENCE"]
    for sid, (tier, text) in clips.items():
        w = text.split()
        L = rows[sid]["rec_lang"]
        if len(w) >= 8:
            i = rng.randrange(2, len(w) - 5)
            variants.append((sid, tier, "INTERNAL_PHRASE_DELETE_3W", " ".join(w[:i] + w[i + 3:])))
        idx = [k for k, x in enumerate(clean_words(text)) if x in NUMW[L]]
        if idx:
            k = idx[0]
            alt = rng.choice(sorted(NUMW[L] - {clean_words(text)[k]}))
            variants.append((sid, tier, "NUMBER_SUBSTITUTE", " ".join(w[:k] + [alt] + w[k + 1:])))
    rep = [s for s, f in final.items() if f["decision"] == "ACCEPT" and any(a == b and a for a, b in zip(clean_words(f["text"]), clean_words(f["text"])[1:]))]
    for s in rng.sample(rep, min(40, len(rep))):
        variants.append((s, final[s]["tier"], "CONTROL_GENUINE_REPETITION", final[s]["text"]))
    res = []
    for sid, tier, kind, text in variants:
        r = dict(rows[sid])
        r["flags"] = list(r["flags"])
        r["final_text"] = text
        r["tiebreak"] = None
        lp = load_lp(sid)
        ic = analyze(lp, r["rec_lang"], text, vocab) if lp is not None else None
        r["flags"] = text_flags(r)
        featurize(r, wmap.get(sid), ic)
        c = cal[f"{r['rec_lang']}_{r['kind']}"]
        d0, why0 = decide(r, c)
        f5, _ = stage5_flags(r, text, ic, None, r["ic_skel"])
        before = d0 != "ACCEPT"
        after = before or bool(set(f5) & set(REVIEW_FLAGS))
        res.append({"seg_id": sid, "tier": tier, "kind": kind, "before": before, "after": after, "new_flags": "|".join(f5)})
    kinds = sorted({x["kind"] for x in res}, key=lambda k: (k.startswith("CONTROL"), k))
    print(f"{'kind':30s} {'tier A before->after':>22s} {'tier B before->after':>22s}  new flags that fired")
    for k in kinds:
        line = f"{k:30s}"
        for t in ("A", "B"):
            x = [r for r in res if r["kind"] == k and r["tier"] == t]
            b, a = sum(r["before"] for r in x), sum(r["after"] for r in x)
            line += f" {b:3d}->{a:3d}/{len(x):<3d}".rjust(22) if x else " " * 22
        fired = Counter(f for r in res if r["kind"] == k for f in r["new_flags"].split("|") if f)
        print(line, " ", dict(fired.most_common(3)))
    err = [r for r in res if not r["kind"].startswith("CONTROL")]
    ctl = [r for r in res if r["kind"].startswith("CONTROL")]
    print(f"\nerrors caught: before {sum(r['before'] for r in err)}/{len(err)} -> after {sum(r['after'] for r in err)}/{len(err)}")
    print(f"controls wrongly flagged: before {sum(r['before'] for r in ctl)}/{len(ctl)} -> after {sum(r['after'] for r in ctl)}/{len(ctl)}")
    uniq = Counter()
    for r in err:
        if r["after"] and not r["before"]:
            for f in r["new_flags"].split("|"):
                if f in REVIEW_FLAGS:
                    uniq[f] += 1
    print("errors caught ONLY thanks to a new rule:", dict(uniq))
    with open("outputs/final/injection_results_stage5.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(res[0].keys()))
        w.writeheader()
        w.writerows(res)


if __name__ == "__main__":
    inject() if "--inject" in sys.argv else annotate()
