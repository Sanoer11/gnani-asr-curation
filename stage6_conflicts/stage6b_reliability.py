"""Stage 6b: settle conflicts and order the review queue by MEASURED reliability.
Inputs: injection tests (stage 4/5), human speaker audit, Hindi listening, final manifests.
Outputs (outputs/final): flag_reliability.json, signal_overlap.csv, review_queue_ranked.csv, review_ranking_gain.json"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "core"))
import csv, json, math, random, statistics as st
from collections import Counter, defaultdict

OUT = "outputs/final"
CONTENT = {"DROP_ONE_WORD", "SUBSTITUTE_WORD", "TRUNCATE_END_40PCT", "SWAP_TRANSCRIPT", "DROP_NEGATION"}
SMOOTH = 0.5


def split(s):
    return [x.split(":")[0] for x in s.split("|") if x] if s else []


inj = list(csv.DictReader(open(f"{OUT}/injection_results.csv", encoding="utf-8")))
err = [r for r in inj if r["control"] == "False" and r["kind"] in CONTENT]
ctl = [r for r in inj if r["control"] == "True"]
flags_err = [set(split(r["reasons"])) for r in err]
flags_ctl = [set(split(r["reasons"])) for r in ctl]

rel = {}


def add(flag, tp, n_pos, fp, n_neg, source, note=""):
    tpr, fpr = tp / n_pos, (fp + SMOOTH) / (n_neg + SMOOTH)
    rel[flag] = {"fires_on_errors": f"{tp}/{n_pos}", "fires_on_correct": f"{fp}/{n_neg}",
                 "likelihood_ratio": round(max(tpr / fpr, 1.0), 2), "source": source, "note": note}


ALL = []
for n in ("manifest_accepted", "review_queue", "rejected"):
    for l in open(f"{OUT}/{n}.jsonl", encoding="utf-8"):
        j = json.loads(l)
        rs = j.get("reasons") or []
        ALL.append(set(split("|".join(rs)) if isinstance(rs, list) else split(rs)) | set(j.get("flags") or []))
fire_all = lambda f: sum(f in s for s in ALL)


def add_real(flag, tp, n_pos, source):
    tpr = tp / n_pos
    fa = fire_all(flag)
    fpr_ub = (fa + SMOOTH) / (len(ALL) + SMOOTH)
    rel[flag] = {"fires_on_errors": f"{tp}/{n_pos}", "fires_on_whole_dataset": f"{fa}/{len(ALL)}",
                 "fires_on_untouched_controls": None,
                 "likelihood_ratio": round(max(tpr / fpr_ub, 1.0), 2), "source": source,
                 "note": "false-alarm rate taken as how often the flag fires on the whole dataset (upper bound, since most clips are correct) "
                         "-> likelihood ratio is a LOWER bound. Controls were picked from unflagged clips, so their 0 false alarms prove nothing."}


for f in ("LOW_FIT_WORD", "POSSIBLE_MISSING_WORD", "IC_STRONG_DISAGREE", "WHISPER_STRONG_DISAGREE",
          "TOO_LITTLE_TEXT_FOR_AUDIO", "TOO_MUCH_TEXT_FOR_AUDIO"):
    add_real(f, sum(f in s for s in flags_err), len(err), "injection catch rate / whole-dataset fire rate")
    rel[f]["fires_on_untouched_controls"] = f"{sum(f in s for s in flags_ctl)}/{len(ctl)}"

s5 = list(csv.DictReader(open(f"{OUT}/injection_results_stage5.csv", encoding="utf-8")))
s5c = [r for r in s5 if r["kind"].startswith("CONTROL")]
for f, kinds in (("NEGATION_MISSING", {"DROP_NEGATION"}), ("NUMBER_CONFLICT", {"NUMBER_SUBSTITUTE"})):
    pos = [r for r in s5 if r["kind"] in kinds]
    add_real(f, sum(f in r["new_flags"].split("|") for r in pos), len(pos), "stage 5 injection catch rate / whole-dataset fire rate")
    rel[f]["fires_on_untouched_controls"] = f"{sum(f in r['new_flags'].split('|') for r in s5c)}/{len(s5c)}"

aud = [r for r in csv.DictReader(open("audit/speaker/speaker_audit_filled.csv", encoding="utf-8-sig")) if r["single_speaker"].strip()]
bad = lambda r: r["single_speaker"].strip().lower() == "n" or r["overlap"].strip().lower() == "y" or r["missed_transition"].strip().lower() == "y"
fl = [r for r in aud if "SPEAKER_BOUNDARY_CONFLICT" in r["auto_flags"]]
nf = [r for r in aud if "SPEAKER_BOUNDARY_CONFLICT" not in r["auto_flags"]]
tp, fn = sum(map(bad, fl)), sum(map(bad, nf))
add("SPEAKER_BOUNDARY_CONFLICT", tp, tp + fn, len(fl) - tp, len(aud) - tp - fn,
    "human speaker audit (your listening, 117 clips)", f"{tp}/{len(fl)} flagged clips had a speaker problem vs {fn}/{len(nf)} unflagged")

lis = json.load(open("outputs/refs/listening_hi_results.json"))
human = {}
for k in ("LOW_FIT_WORD", "POSSIBLE_MISSING_WORD", "CONTROL"):
    g = [x for x in lis if x["kind"] == k and x["verdict"] != "unsure"]
    human[k] = f"{sum(x['real_error'] for x in g)}/{len(g)} real errors (Hindi listening)"
for k in ("LOW_FIT_WORD", "POSSIBLE_MISSING_WORD"):
    rel[k]["human_check"] = human[k]
rel["_unflagged_controls_human_check"] = human["CONTROL"]

measured = [v["likelihood_ratio"] for k, v in rel.items() if not k.startswith("_")]
DEFAULT_LR = round(min(measured), 2)

GROUPS = {"IC_acoustic": {"LOW_FIT_WORD", "POSSIBLE_MISSING_WORD", "IC_STRONG_DISAGREE"},
          "speed": {"TOO_LITTLE_TEXT_FOR_AUDIO", "TOO_MUCH_TEXT_FOR_AUDIO"},
          "whisper": {"WHISPER_STRONG_DISAGREE"},
          "critical": {"NEGATION_MISSING", "NUMBER_CONFLICT", "REPAIR_NEGATION_CHANGE", "PARENT_CRITICAL_TOKEN_CHANGE"},
          "speaker": {"SPEAKER_BOUNDARY_CONFLICT", "SPK_UNASSIGNED", "OVERLAPPING_SPEECH", "RECUT_MISMATCH"}}
group_of = {f: g for g, fs in GROUPS.items() for f in fs}

ov_flags = ["LOW_FIT_WORD", "POSSIBLE_MISSING_WORD", "IC_STRONG_DISAGREE", "WHISPER_STRONG_DISAGREE", "TOO_LITTLE_TEXT_FOR_AUDIO"]
with open(f"{OUT}/signal_overlap.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["when_this_fires"] + [f"P({b} also fires)" for b in ov_flags] + ["fires_on_n_errors"])
    print("\nOverlap on injected content errors: P(column also fires | row fires)")
    for a in ov_flags:
        A = [s for s in flags_err if a in s]
        row = [round(sum(b in s for s in A) / len(A), 2) if A else "" for b in ov_flags]
        w.writerow([a] + row + [len(A)])
        print(f"  {a:26s} n={len(A):3d}  " + "  ".join(f"{x:>4}" for x in row))
    ic_any = sum(bool(s & GROUPS["IC_acoustic"]) for s in flags_err)
    ic_one = sum(len(s & GROUPS["IC_acoustic"]) == 1 for s in flags_err)
    w.writerow([]); w.writerow(["errors caught by >=1 IC signal", ic_any, "caught by exactly one IC signal", ic_one])
print(f"  errors caught by any IndicConformer signal: {ic_any}; by exactly one of the three: {ic_one}")


def log_lr(reasons):
    best = defaultdict(float)
    used = []
    for f in reasons:
        lr = rel.get(f, {}).get("likelihood_ratio", DEFAULT_LR)
        g = group_of.get(f, "other:" + f)
        if math.log(lr) > best[g]:
            best[g] = math.log(lr)
        used.append(f if f in rel else f + "(unmeasured)")
    return sum(best.values()), used


def post(ll, prior):
    o = prior / (1 - prior) * math.exp(ll)
    return o / (1 + o)


rq = [json.loads(l) for l in open(f"{OUT}/review_queue.jsonl", encoding="utf-8")]
for r in rq:
    r["_ll"], r["_used"] = log_lr(split("|".join(r.get("reasons") or [])) if isinstance(r.get("reasons"), list) else split(r.get("reasons") or ""))
rq.sort(key=lambda r: (-r["_ll"], r["duration_s"]))

PRIORS = (0.05, 0.10, 0.20)
gain = {}
tot_min = sum(r["duration_s"] for r in rq) / 60
for p in PRIORS:
    probs = [post(r["_ll"], p) for r in rq]
    total = sum(probs)
    res = {}
    for frac in (0.25, 0.5):
        lim, acc, got = frac * tot_min * 60, 0, 0
        for r, pr in zip(rq, probs):
            if acc + r["duration_s"] > lim:
                break
            acc += r["duration_s"]; got += pr
        rnd = []
        for seed in range(200):
            sh = list(zip(rq, probs)); random.Random(seed).shuffle(sh)
            a = g = 0
            for r, pr in sh:
                if a + r["duration_s"] > lim:
                    break
                a += r["duration_s"]; g += pr
            rnd.append(g)
        res[f"first_{int(frac*100)}pct_of_review_audio"] = {"ranked_expected_errors": round(got, 1),
                                                            "random_expected_errors": round(st.mean(rnd), 1),
                                                            "share_of_all_expected_errors": round(got / total, 3)}
    gain[f"prior_{p}"] = {"expected_real_errors_in_queue": round(total, 1), **res}

with open(f"{OUT}/review_queue_ranked.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh)
    w.writerow(["rank", "seg_id", "language", "duration_s", "evidence_strength_log_lr", "p_real_error_if_10pct_prior",
                "reasons_used", "audio_path", "text"])
    for i, r in enumerate(rq, 1):
        w.writerow([i, r["seg_id"], r["language"], r["duration_s"], round(r["_ll"], 2), round(post(r["_ll"], 0.10), 3),
                    "|".join(r["_used"]), r["audio_path"], r["text"]])

json.dump({"method": "likelihood ratio per flag = (fires on real errors) / (fires on correct text), +0.5 smoothing; "
                     "flags from the same evidence source count once (strongest wins); sources combined by naive Bayes; "
                     "ranking does not depend on the prior, expected counts do (shown for 5/10/20%)",
           "default_lr_for_unmeasured_flags": DEFAULT_LR, "flags": rel}, open(f"{OUT}/flag_reliability.json", "w"), indent=1, ensure_ascii=False)
json.dump({"review_minutes": round(tot_min, 1), "segments": len(rq), "by_prior": gain}, open(f"{OUT}/review_ranking_gain.json", "w"), indent=1)

print(f"\nFlag strength (likelihood ratio; >1 = flag means more likely a real error). Unmeasured flags use {DEFAULT_LR}")
for k, v in sorted(rel.items(), key=lambda kv: -kv[1].get("likelihood_ratio", 0) if not kv[0].startswith("_") else 0):
    if k.startswith("_"):
        continue
    print(f"  {k:26s} LR {v['likelihood_ratio']:6.2f}  errors {v['fires_on_errors']:>8s}  false-alarm basis {v.get('fires_on_whole_dataset') or v.get('fires_on_correct'):>9s}  {v.get('human_check','')}  [{v['source'][:28]}]")
print(f"  unflagged controls: {human['CONTROL']}")
print(f"\nReview queue: {len(rq)} segments, {tot_min:.1f} min")
for p, g in gain.items():
    a, b = g["first_25pct_of_review_audio"], g["first_50pct_of_review_audio"]
    print(f"  {p}: expected real errors {g['expected_real_errors_in_queue']}; first 25% of review time -> ranked {a['ranked_expected_errors']} vs random {a['random_expected_errors']} ({a['share_of_all_expected_errors']*100:.0f}%); first 50% -> {b['share_of_all_expected_errors']*100:.0f}%")
unm = Counter(u for r in rq for u in r["_used"] if u.endswith("(unmeasured)"))
print(f"\nUnmeasured flags in queue (use default strength): {dict(unm.most_common(8))}")
