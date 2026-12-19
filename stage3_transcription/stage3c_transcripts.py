import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "core"))
import csv, json, re, unicodedata
from collections import Counter, defaultdict
from pathlib import Path
import jiwer
from common import to_latin
from ic_core import Vocab, analyze, load_lp
from rules import featurize, text_flags

NEG = {"नहीं", "नही", "ना", "मत", "না", "নাই", "নেই", "નહીં", "નથી", "ના", "இல்லை", "இல்ல", "ಇಲ್ಲ", "ಬೇಡ", "ಇಲ್ಲಾ"}
JOBS = {"audio_033_ch0": "01a28b1c-d132-73a1-92c9-7ecaf655d298"}
JOB_DEFAULT = "01a28c9c-cc77-7537-b63f-8a873715b5a6"
rows = [json.loads(l) for l in open("outputs/pipeline/segments_stage2.jsonl")]
R = {r["seg_id"]: r for r in rows}
s1 = {json.loads(l)["seg_id"]: json.loads(l) for l in open("outputs/pipeline/segments_stage1.jsonl")}
final = {}
for n in ("manifest_accepted", "review_queue", "rejected"):
    for l in open(f"outputs/final/{n}.jsonl"):
        j = json.loads(l)
        final[j["seg_id"]] = j
wmap = {j["seg_id"]: j for j in map(json.loads, open("outputs/pipeline/whisper_stage3.jsonl"))}
icmap = {j["seg_id"]: j for j in map(json.loads, open("outputs/pipeline/ic_stage3b.jsonl"))}
cal = json.load(open("outputs/final/calibration.json"))


def words(t):
    return [w for w in (unicodedata.normalize("NFC", t or "")).split()]


def clean(w):
    return "".join(ch for ch in w if unicodedata.category(ch)[0] in "LMN")


def critical(t):
    ws = [clean(w) for w in words(t)]
    reps = [ws[i] for i in range(1, len(ws)) if ws[i] and ws[i] == ws[i - 1]]
    return {"digits": re.findall(r"\d+", t or ""), "negations": [w for w in ws if w in NEG], "repetitions": reps}


def normalized(t):
    t = unicodedata.normalize("NFC", t or "")
    t = "".join(ch if unicodedata.category(ch)[0] in "LMNZ" else " " for ch in t)
    return re.sub(r"\s+", " ", t).strip().lower()


print("== 1. REPAIR VERIFICATION (re-cut long segments) ==")
kids = defaultdict(list)
for r in rows:
    if r.get("parent_seg_id"):
        kids[r["parent_seg_id"]].append(r)
rep_out, child_flags = [], defaultdict(list)
tot = Counter()
for pid, ks in kids.items():
    ks.sort(key=lambda r: r["start_s"])
    parent = s1[pid]["prisma_text"]
    pl = to_latin(parent)
    pieces = [to_latin(k["prisma_text"]) for k in ks]
    joined = " ".join(p for p in pieces if p)
    bounds, c = [], 0
    for p in pieces[:-1]:
        c += len(p.split())
        bounds.append(c)
    o = jiwer.process_words(pl, joined) if pl and joined else None
    miss_b, dup_b = 0, 0
    if o:
        for al in o.alignments[0]:
            near = [bi for bi, b in enumerate(bounds) if abs(al.hyp_start_idx - b) <= 2]
            if not near:
                continue
            if al.type == "delete":
                miss_b += al.ref_end_idx - al.ref_start_idx
                for bi in near:
                    child_flags[ks[bi + 1]["seg_id"]].append("BOUNDARY_MISSING_WORD")
            if al.type == "insert":
                ins = joined.split()[al.hyp_start_idx:al.hyp_end_idx]
                around = joined.split()[max(0, al.hyp_start_idx - 3):al.hyp_start_idx] + joined.split()[al.hyp_end_idx:al.hyp_end_idx + 3]
                if any(w in around for w in ins):
                    dup_b += len(ins)
                    for bi in near:
                        child_flags[ks[bi + 1]["seg_id"]].append("BOUNDARY_DUPLICATE_WORD")
    cp, cj = critical(parent), critical(" ".join(k["prisma_text"] for k in ks))
    dchg = sorted(set(cp["digits"]) ^ set(cj["digits"]))
    nchg = len(cp["negations"]) - len(cj["negations"])
    if (dchg or nchg) and o:
        neg_lat = {to_latin(w) for w in NEG}
        starts = [0] + bounds
        hw, rw = joined.split(), pl.split()
        for al in o.alignments[0]:
            if al.type == "equal":
                continue
            seg_words = rw[al.ref_start_idx:al.ref_end_idx] + hw[al.hyp_start_idx:al.hyp_end_idx]
            if any(w in neg_lat for w in seg_words) or any(any(ch.isdigit() for ch in w) for w in seg_words):
                pi = max(i for i, st in enumerate(starts) if st <= al.hyp_start_idx)
                child_flags[ks[min(pi, len(ks) - 1)]["seg_id"]].append("PARENT_CRITICAL_TOKEN_CHANGE")
    wer = o.wer if o else None
    rep_out.append({"parent": pid, "pieces": len(ks), "parent_words": len(pl.split()), "word_diff_rate_latin": round(wer, 3) if wer is not None else None,
                    "missing_words_at_cuts": miss_b, "duplicated_words_at_cuts": dup_b, "digit_changes": dchg, "negation_count_change": nchg})
    tot["parents"] += 1
    tot["words"] += len(pl.split())
    tot["missing"] += miss_b
    tot["dup"] += dup_b
    tot["digit_parents"] += bool(dchg)
    tot["neg_parents"] += bool(nchg)
    tot["cuts"] += len(bounds)
print(f"parents {tot['parents']}, cuts {tot['cuts']}, parent words {tot['words']}")
print(f"words lost right at a cut (+-2 words): {tot['missing']} | words duplicated at a cut: {tot['dup']}")
print(f"parents whose digits changed: {tot['digit_parents']} | whose negation count changed: {tot['neg_parents']}")
med = sorted(x["word_diff_rate_latin"] for x in rep_out if x["word_diff_rate_latin"] is not None)
print(f"word-level difference parent vs joined pieces (stability, not accuracy): median {med[len(med) // 2]:.3f}, max {med[-1]:.3f}")
for x in sorted(rep_out, key=lambda x: -(x["missing_words_at_cuts"] + x["duplicated_words_at_cuts"]))[:3]:
    print("  ", x)
for x in [x for x in rep_out if x["digit_changes"] or x["negation_count_change"]][:6]:
    print("   critical:", x["parent"], "digits", x["digit_changes"], "neg change", x["negation_count_change"])
Path("outputs/pipeline/repair_verification.json").write_text(json.dumps(rep_out, indent=1, ensure_ascii=False))

print("\n== 2. WHISPER vs INDICCONFORMER: who catches what ==")
vocab = Vocab()


def detectors(r, text, w, ic):
    x = dict(r, final_text=text, flags=list(r["flags"]))
    x["flags"] = text_flags(x)
    featurize(x, w, ic)
    c = cal[f"{x['rec_lang']}_{x['kind']}"]
    W = bool(x["whisper_usable"] and x["skel_cer_vs_whisper"] > max(c["skel_p95"], 0.6))
    I = bool((x["ic_usable"] and x["ic_skel"] > max(c.get("ic_skel_p95", 0.5), 0.5)) or
             (x["min_word_fit"] is not None and x["min_word_fit"] < c["word_fit_thr"]) or x["missing_words"])
    return W, I


inj = list(csv.DictReader(open("outputs/final/injection_results.csv", encoding="utf-8")))
MODEL_KINDS = ("DROP_ONE_WORD", "SUBSTITUTE_WORD", "DROP_NEGATION", "TRUNCATE_END_40PCT", "SWAP_TRANSCRIPT")
res = defaultdict(Counter)
for v in inj:
    if v["kind"] not in MODEL_KINDS and not v["kind"].startswith("CONTROL"):
        continue
    sid = v["seg_id"]
    lp = load_lp(sid)
    ic = analyze(lp, R[sid]["rec_lang"], v["text"], vocab) if lp is not None else None
    W, I = detectors(R[sid], v["text"], wmap.get(sid), ic)
    key = "controls (false alarms)" if v["kind"].startswith("CONTROL") else v["kind"]
    res[key]["W only" if W and not I else "IC only" if I and not W else "both" if W and I else "neither"] += 1
for k in list(MODEL_KINDS) + ["controls (false alarms)"]:
    c = res[k]
    n = sum(c.values())
    print(f"  {k:24s} n={n:3d} | Whisper only {c['W only']:3d} | IC only {c['IC only']:3d} | both {c['both']:3d} | neither {c['neither']:3d}")
allerr = sum((res[k] for k in MODEL_KINDS), Counter())
print(f"  ALL model-dependent errors: n={sum(allerr.values())} | Whisper adds {allerr['W only']} catches IC misses ({allerr['W only'] / max(1, sum(allerr.values())):.1%})")
hk = Path("outputs/refs/listening_hi_results.json")
if hk.exists():
    hc = Counter()
    for h in json.loads(hk.read_text()):
        if h["real_error"] is None:
            continue
        sid = h["seg_id"]
        W, I = detectors(R[sid], final[sid]["text"], wmap.get(sid), (icmap.get(sid) or {}).get("final"))
        tag = "real error" if h["real_error"] else "correct"
        hc[(tag, "W only" if W and not I else "IC only" if I and not W else "both" if W and I else "neither")] += 1
    print("  human-verified Hindi clips (whole-clip detectors):", dict(hc))
wsec = 76 * 60
print(f"  compute: Whisper took about {wsec / 60:.0f} min wall time for 318 min of audio on this Mac (IndicConformer: about 2 min of model time + cached scoring)")

print("\n== 3. PROVENANCE + NORMALIZATION ==")
prov = []
chg = Counter()
for r in rows:
    s = r["seg_id"]
    f = final[s]
    rp = r["repairs"]
    fl = next((x for x in rp if x.get("type") == "forced_language"), None)
    rc = next((x for x in rp if x.get("type") == "recut"), None)
    unit = f"{Path(r['source_file']).stem}_ch{r['channel']}"
    if r["source_kind"] == "short_rest":
        params = {"endpoint": "REST", "language_code": "indic-auto", "format": "codemix"}
        cache = f"outputs/checks/prisma_lid/{unit}_0.json"
    elif rc:
        params = {"endpoint": "REST", "language_code": rc["language_code"], "format": "codemix", "previous_text": not s.endswith("_p00")}
        cache = f"prisma_request_id:{rc.get('request_id')}"
    else:
        params = {"endpoint": "batch", "language_code": "indic-auto", "mode": "transcribe", "format": "codemix", "with_diarization": True, "num_speakers": 4}
        cache = f"prisma_batch_job:{JOBS.get(unit, JOB_DEFAULT)}"
    repair = "recut" if rc else ("forced_language:" + fl["outcome"]) if fl else "none"
    if "kept_after_tiebreak" in (f.get("text_source") or ""):
        repair += "+tiebreak_kept_original"
    primary = r["prisma_text"]
    sel = f["text"]
    cp, cs = critical(primary), critical(sel)
    ch = {k: {"primary": cp[k], "selected": cs[k]} for k in cp if cp[k] != cs[k]}
    for k in ch:
        chg[k] += 1
    alt = {}
    if fl and fl.get("new_text") is not None:
        alt["prisma_forced_language"] = fl["new_text"]
    if s in wmap:
        alt["whisper_large_v3_turbo"] = wmap[s]["whisper_text"]
    if s in icmap:
        alt["indicconformer_600m_ctc_greedy"] = icmap[s]["final"]["ic_text"]
    prov.append({"seg_id": s, "raw_transcript": primary, "primary_transcript": primary, "alternative_transcripts": alt,
                 "selected_transcript": sel, "normalized_transcript": normalized(sel), "romanized_transcript": to_latin(sel),
                 "critical_tokens": cs, "critical_token_changes": ch, "transcript_source": f.get("text_source"),
                 "context_used": bool(rc) and not s.endswith("_p00"), "repair_type": repair,
                 "repair_checks": sorted(set(child_flags.get(s, []))),
                 "model_version": {"primary": "gnani prisma-v3.0", "whisper": "mlx-community/whisper-large-v3-turbo", "indicconformer": "ai4bharat/indic-conformer-600m-multilingual (CTC)"},
                 "transcription_parameters": params, "cache_identity": cache})
Path("outputs/pipeline/transcript_provenance.jsonl").write_text("\n".join(json.dumps(p, ensure_ascii=False) for p in prov) + "\n")
print(f"provenance rows {len(prov)} | context_used {sum(p['context_used'] for p in prov)} | repair types {dict(Counter(p['repair_type'].split(':')[0] for p in prov))}")
print(f"segments where selected text changed a critical token vs Prisma's first output: {dict(chg)}")
print(f"repair-check flags on pieces: {dict(Counter(x for v in child_flags.values() for x in set(v)))}")
