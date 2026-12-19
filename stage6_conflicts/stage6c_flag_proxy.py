"""Stage 6c: measure flags that have no injection test or human check, using matched speakers.
For each target flag: every flagged clip is compared with clips of the SAME speaker (same recording + channel)
that do not carry the flag - chosen regardless of their decision, so the control group is not pre-filtered.
Outcome = fails an independent check that the flag itself does not use.
Strength = Mantel-Haenszel risk ratio across speakers (SPK_UNASSIGNED: matched by recording+channel), with a bootstrap 95% interval (resampling speakers)."""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "core"))
import json, random
from collections import defaultdict

OUT = "outputs/final"
cal = json.load(open(f"{OUT}/calibration.json"))
rows = []
for n in ("manifest_accepted", "review_queue", "rejected"):
    rows += [json.loads(l) for l in open(f"{OUT}/{n}.jsonl", encoding="utf-8")]
for r in rows:
    r["_f"] = set(r.get("flags") or []) | set(r.get("reasons") or [])
    r["_cal"] = cal.get(f"{r['language']}_{r.get('speech_kind')}", {})


def ic_fail(r):
    s, p = r.get("skel_cer_vs_ic"), r["_cal"].get("ic_skel_p95")
    if s is None or p is None:
        return None
    return s > p or bool(r.get("possible_missing_words")) or (r.get("min_word_fit") is not None and r["min_word_fit"] < -8)


def wh_fail(r):
    s, p = r.get("skel_cer_vs_whisper"), r["_cal"].get("skel_p95")
    if s is None or p is None or not r.get("whisper_usable"):
        return None
    return s > p


def any_fail(r):
    a, b = ic_fail(r), wh_fail(r)
    if a is None and b is None:
        return None
    return bool(a) or bool(b)


TARGETS = {"CLIPPING": any_fail, "LOW_SPEECH": any_fail, "UNCONFIRMED_SWITCH": any_fail, "OFF_SCRIPT": any_fail,
           "SPK_UNASSIGNED": any_fail, "PARENT_CRITICAL_TOKEN_CHANGE": any_fail, "REPAIR_NEGATION_CHANGE": any_fail,
           "LANGUAGE_CONFLICT": any_fail, "RECUT_MISMATCH": any_fail,
           "TEXT_DISPUTE": wh_fail, "TEXT_DISPUTE_BOTH_POOR": wh_fail}
OUTCOME_NAME = {any_fail: "IndicConformer or Whisper check fails", wh_fail: "Whisper check fails (judge used IndicConformer, so IC excluded)"}

by_spk, by_chan = defaultdict(list), defaultdict(list)
for r in rows:
    by_spk[r["speaker_id"]].append(r)
    by_chan[(r["source_file"], r["channel"])].append(r)


def mh(strata):
    num = den = 0.0
    for a, n1, c, n0 in strata:
        N = n1 + n0
        num += a * n0 / N
        den += c * n1 / N
    return num / den if den > 0 else (float("inf") if num > 0 else None)


res = {}
for flag, fn in TARGETS.items():
    strata, raw = [], [0, 0, 0, 0]
    groups = by_chan if flag == "SPK_UNASSIGNED" else by_spk
    for spk, rs in groups.items():
        f = [x for x in (fn(r) for r in rs if flag in r["_f"]) if x is not None]
        c = [x for x in (fn(r) for r in rs if flag not in r["_f"]) if x is not None]
        if f and c:
            strata.append((sum(f), len(f), sum(c), len(c)))
            raw = [raw[0] + sum(f), raw[1] + len(f), raw[2] + sum(c), raw[3] + len(c)]
    n_flag_total = sum(flag in r["_f"] for r in rows)
    if not strata or raw[1] < 5 or len(strata) < 3:
        res[flag] = {"flagged_total": n_flag_total, "matched": raw[1], "speakers": len(strata), "verdict": "CANNOT_MEASURE (fewer than 5 matched clips or 3 speakers)"}
        continue
    if False:
        res[flag] = {"flagged_total": n_flag_total, "matched": 0, "verdict": "CANNOT_MEASURE"}
        continue
    rr = mh(strata)
    boots = []
    rnd = random.Random(7)
    for _ in range(2000):
        s = [strata[rnd.randrange(len(strata))] for _ in strata]
        v = mh(s)
        if v is not None and v != float("inf"):
            boots.append(v)
    boots.sort()
    lo, hi = (boots[int(0.025 * len(boots))], boots[int(0.975 * len(boots)) - 1]) if len(boots) > 50 else (None, None)
    if lo is not None and lo > 1.2:
        verdict = "PREDICTS_PROBLEMS"
    elif hi is not None and hi < 1.2:
        verdict = "NO_EVIDENCE_IT_HELPS"
    else:
        verdict = "UNCLEAR (too few clips)"
    res[flag] = {"flagged_total": n_flag_total, "matched_flagged": raw[1], "speakers": len(strata),
                 "fail_rate_flagged": round(raw[0] / raw[1], 3), "fail_rate_same_speaker_unflagged": round(raw[2] / raw[3], 3),
                 "risk_ratio_mh": round(rr, 2) if rr not in (None, float("inf")) else rr,
                 "ci95": [round(lo, 2), round(hi, 2)] if lo is not None else None,
                 "outcome": OUTCOME_NAME[fn], "verdict": verdict}

json.dump({"method": __doc__, "flags": res}, open(f"{OUT}/flag_proxy_strength.json", "w"), indent=1)
print(f"{'flag':30s} {'flagged':>7s} {'matched':>7s} {'spk':>4s} {'fail|flag':>9s} {'fail|same spk':>13s} {'ratio':>6s}  95% range     verdict")
for k, v in sorted(res.items(), key=lambda kv: -(kv[1].get("risk_ratio_mh") or 0) if isinstance(kv[1].get("risk_ratio_mh"), (int, float)) else 0):
    if "matched" in v:
        print(f"{k:30s} {v['flagged_total']:7d} {v['matched']:7d} {v['speakers']:4d}  -> {v['verdict']}")
        continue
    print(f"{k:30s} {v['flagged_total']:7d} {v['matched_flagged']:7d} {v['speakers']:4d} {v['fail_rate_flagged']:9.2f} {v['fail_rate_same_speaker_unflagged']:13.2f} {str(v['risk_ratio_mh']):>6s}  {str(v['ci95']):13s} {v['verdict']}")
