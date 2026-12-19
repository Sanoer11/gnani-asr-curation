import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "core"))
import json, random, re, sys
from collections import defaultdict
from pathlib import Path
from common import cer, load16, prisma_rest, to_latin
from ic_core import Vocab, analyze, load_lp

SEED = 3
AUDIO = Path("data/combined_audio")
OUT = Path("outputs/pipeline/context_test.jsonl")
NEG = {"नहीं", "ना", "मत", "না", "নাই", "নেই", "નહીં", "નથી", "ના", "இல்லை", "இல்ல", "ಇಲ್ಲ", "ಬೇಡ"}
rng = random.Random(SEED)
rows = [json.loads(l) for l in open("outputs/pipeline/segments_stage2.jsonl")]
kids = [r for r in rows if r.get("parent_seg_id") and not r["seg_id"].endswith("_p00") and r["dur_s"] >= 2.0]
by_parent = defaultdict(list)
for r in kids:
    by_parent[r["parent_seg_id"]].append(r)
toks = lambda t: {re.sub(r"[^\w\u0900-\u0DFF]", "", w) for w in (t or "").split()}
crit = lambda t: bool(re.search(r"\d", t or "")) or bool(toks(t) & NEG)
picked, used_parents = [], set()
for p in sorted(by_parent, key=lambda p: -by_parent[p][0].get("recut_parent_cer_latin", 0)):
    if len([x for x in picked if x[1] == "high_disagreement"]) == 10:
        break
    r = rng.choice(by_parent[p])
    picked.append((r, "high_disagreement"))
    used_parents.add(p)
pool = [r for r in kids if crit(r["final_text"]) and r["parent_seg_id"] not in used_parents]
for r in rng.sample(pool, min(5, len(pool))):
    picked.append((r, "number_or_negation"))
    used_parents.add(r["parent_seg_id"])
stable = [r for r in kids if r.get("recut_parent_cer_latin", 1) <= 0.03 and r["parent_seg_id"] not in used_parents]
for r in rng.sample(stable, min(5, len(stable))):
    picked.append((r, "stable_random"))
mins = sum(r["dur_s"] for r, _ in picked) / 60
print(f"{len(picked)} pieces, {mins:.1f} min of audio -> {len(picked)} new Prisma REST calls without previous_text")
print(f"cost estimate: about Rs {mins * 0.33:.1f} at the observed batch rate (REST rate not published; likely similar order)")
if "--yes" not in sys.argv and input("proceed? [y/N] ").strip().lower() != "y":
    sys.exit("stopped before any API call")
vocab = Vocab()
units = {}
out = []
for r, why in picked:
    k = (r["source_file"], r["channel"])
    if k not in units:
        units.clear()
        units[k] = load16(AUDIO / r["source_file"], r["channel"])
    x = units[k][int(r["start_s"] * 16000):int(r["end_s"] * 16000)]
    lc = r["repairs"][0]["language_code"]
    body, cached = prisma_rest(x, lc)
    no_ctx = (body.get("transcript") or "").strip()
    with_ctx = r["prisma_text"]
    lp = load_lp(r["seg_id"])
    a_w = analyze(lp, r["rec_lang"], with_ctx, vocab) if lp is not None else {}
    a_n = analyze(lp, r["rec_lang"], no_ctx, vocab) if lp is not None else {}
    sib = sorted(by_parent.get(r["parent_seg_id"], []) + [x2 for x2 in rows if x2["seg_id"] == r["parent_seg_id"] + "_p00"], key=lambda q: q["start_s"])
    prev = next((q for q in reversed(sib) if q["start_s"] < r["start_s"]), None)
    prev_tail = to_latin(prev["prisma_text"]).split()[-4:] if prev else []
    head = lambda t: to_latin(t).split()[:4]
    dup = lambda t: sum(1 for w in head(t) if w in prev_tail)
    rec = {"seg_id": r["seg_id"], "why": why, "dur_s": r["dur_s"], "http": body.get("_http"), "cached": cached,
           "with_context": with_ctx, "without_context": no_ctx,
           "cer_latin_between": round(cer(to_latin(with_ctx), to_latin(no_ctx)), 3),
           "digits_with": re.findall(r"\d+", with_ctx), "digits_without": re.findall(r"\d+", no_ctx),
           "neg_with": sorted(toks(with_ctx) & NEG), "neg_without": sorted(toks(no_ctx) & NEG),
           "ctc_gap_with": a_w.get("gap"), "ctc_gap_without": a_n.get("gap"),
           "head_words_repeating_prev_tail_with": dup(with_ctx), "head_words_repeating_prev_tail_without": dup(no_ctx)}
    out.append(rec)
    print(f"{r['seg_id']:32s} {why:18s} CER {rec['cer_latin_between']:.2f} | gap with {rec['ctc_gap_with']} vs without {rec['ctc_gap_without']} | repeat-from-prev {rec['head_words_repeating_prev_tail_with']}/{rec['head_words_repeating_prev_tail_without']}")
OUT.write_text("\n".join(json.dumps(o, ensure_ascii=False) for o in out) + "\n")
ok = [o for o in out if o["ctc_gap_with"] is not None and o["ctc_gap_without"] is not None and o["http"] == 200]
same = sum(o["cer_latin_between"] == 0 for o in ok)
better_w = sum(o["ctc_gap_with"] < o["ctc_gap_without"] - 0.02 for o in ok)
better_n = sum(o["ctc_gap_without"] < o["ctc_gap_with"] - 0.02 for o in ok)
print(f"\nidentical text: {same}/{len(ok)} | audio fits WITH context better: {better_w} | WITHOUT better: {better_n} | about equal: {len(ok) - better_w - better_n}")
print(f"critical-token changes: digits {sum(o['digits_with'] != o['digits_without'] for o in ok)}, negations {sum(o['neg_with'] != o['neg_without'] for o in ok)}")
print(f"words copied from the previous piece's tail: with context {sum(o['head_words_repeating_prev_tail_with'] for o in ok)}, without {sum(o['head_words_repeating_prev_tail_without'] for o in ok)}")
print(f"-> {OUT}")
