import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "core"))
import csv, json, random, re
from collections import Counter, defaultdict
from pathlib import Path
from indic_transliteration import sanscript
from common import LANG_SCRIPT, SCHEME, script_counts, to_latin
from rules import decide, featurize, grade, text_flags
from ic_core import Vocab, analyze, load_lp

vocab = Vocab()

SEED = 7
PER_LANG = 8
NEG = {"hi": ["नहीं", "ना"], "bn": ["না", "নাই", "নেই"], "gu": ["નહીં", "ના"], "ta": ["இல்லை", "இல்ல"], "kn": ["ಇಲ್ಲ", "ಬೇಡ"]}
CONTROLS = {"CONTROL_SAME", "CONTROL_PUNCT", "CONTROL_CODEMIX"}

rows = {r["seg_id"]: r for r in map(json.loads, open("outputs/pipeline/segments_stage2.jsonl"))}
wmap = {j["seg_id"]: j for j in map(json.loads, open("outputs/pipeline/whisper_stage3.jsonl"))}
cal = json.load(open("outputs/final/calibration.json"))
acc = [json.loads(l) for l in open("outputs/final/manifest_accepted.jsonl")]
rng = random.Random(SEED)


def pick(tier):
    out = []
    for lang in ("hi", "bn", "gu", "ta", "kn"):
        pool = [a for a in acc if a["tier"] == tier and a["language"] == lang and len(a["text"].split()) >= 6]
        out += rng.sample(pool, min(PER_LANG, len(pool)))
    return out


def words(t):
    return t.split()


def mutate(kind, text, lang, other):
    w = words(text)
    if kind == "CONTROL_SAME":
        return text
    if kind == "CONTROL_PUNCT":
        return re.sub(r"\s+", " ", re.sub(r"[.,?!।;:\"']", " ", text)).strip()
    if kind == "CONTROL_CODEMIX":
        idx = [i for i, x in enumerate(w) if len(to_latin(x)) >= 4]
        if not idx:
            return None
        i = rng.choice(idx)
        return " ".join(w[:i] + [to_latin(w[i])] + w[i + 1:])
    if kind == "DROP_NEGATION":
        idx = [i for i, x in enumerate(w) if re.sub(r"[.,?!।]", "", x) in NEG[lang]]
        if not idx:
            return None
        i = idx[0]
        return " ".join(w[:i] + w[i + 1:])
    if kind == "DROP_ONE_WORD":
        idx = [i for i, x in enumerate(w) if len(to_latin(x)) >= 4]
        i = rng.choice(idx) if idx else rng.randrange(len(w))
        return " ".join(w[:i] + w[i + 1:])
    if kind == "SUBSTITUTE_WORD":
        ow = [x for x in words(other) if len(to_latin(x)) >= 4]
        idx = [i for i, x in enumerate(w) if len(to_latin(x)) >= 4]
        if not ow or not idx:
            return None
        i = rng.choice(idx)
        return " ".join(w[:i] + [rng.choice(ow)] + w[i + 1:])
    if kind == "TRUNCATE_END_40PCT":
        return " ".join(w[:max(1, int(len(w) * 0.6))])
    if kind == "REPEAT_LOOP":
        i = rng.randrange(max(1, len(w) - 3))
        return " ".join(w + w[i:i + 3] * 4)
    if kind == "SWAP_TRANSCRIPT":
        return other
    if kind == "WRONG_SCRIPT":
        src = LANG_SCRIPT[lang]
        dst = "beng" if src == "deva" else "deva"
        return sanscript.transliterate(text, SCHEME[src], SCHEME[dst])
    if kind == "TEXT_OVER_SILENCE":
        return text
    raise ValueError(kind)


KINDS = ["CONTROL_SAME", "CONTROL_PUNCT", "CONTROL_CODEMIX", "DROP_NEGATION", "DROP_ONE_WORD", "SUBSTITUTE_WORD",
         "TRUNCATE_END_40PCT", "REPEAT_LOOP", "SWAP_TRANSCRIPT", "WRONG_SCRIPT", "TEXT_OVER_SILENCE"]
results = []
for tier in ("A", "B"):
    clips = pick(tier)
    by_lang = defaultdict(list)
    for a in clips:
        by_lang[a["language"]].append(a)
    for a in clips:
        others = [o for o in acc if o["language"] == a["language"] and o["seg_id"] != a["seg_id"] and len(o["text"].split()) >= 6]
        other = rng.choice(others)["text"]
        for kind in KINDS:
            base = dict(rows[a["seg_id"]])
            base["flags"] = list(base["flags"])
            base["final_text"] = a["text"]
            base["tiebreak"] = None
            new = mutate(kind, a["text"], a["language"], other)
            if new is None:
                continue
            r = dict(base, final_text=new)
            w = wmap.get(a["seg_id"])
            lp = load_lp(a["seg_id"])
            ic = analyze(lp, r["rec_lang"], new, vocab) if lp is not None else None
            if kind == "TEXT_OVER_SILENCE":
                r["speech_cov"] = 0.05
                w, ic = None, None
            r["flags"] = text_flags(r)
            featurize(r, w, ic)
            c = cal[f"{r['rec_lang']}_{r['kind']}"]
            r["decision"], r["reasons"] = decide(r, c)
            grade(r)
            results.append({"tier_of_clip": tier, "seg_id": a["seg_id"], "language": a["language"], "kind": kind,
                            "control": kind in CONTROLS, "decision": r["decision"], "reasons": "|".join(r["reasons"]),
                            "caught": r["decision"] != "ACCEPT", "new_tier": r["tier"],
                            "skel_cer_vs_whisper": r["skel_cer_vs_whisper"], "chars_per_sec": r["chars_per_sec"],
                            "ic_gap": r["ic_gap"], "min_word_fit": r["min_word_fit"], "worst_word": r["worst_word"],
                            "missing": "|".join(r["missing_words"]),
                            "text": new})

out = Path("outputs/final/injection_results.csv")
with out.open("w", newline="") as f:
    wr = csv.DictWriter(f, fieldnames=list(results[0].keys()))
    wr.writeheader()
    wr.writerows(results)

print(f"clips: tier A {len({r['seg_id'] for r in results if r['tier_of_clip'] == 'A'})}, tier B {len({r['seg_id'] for r in results if r['tier_of_clip'] == 'B'})} | variants {len(results)}")
print(f"{'kind':22s} {'tierA caught':>13s} {'tierB caught':>13s}   top reasons")
for kind in KINDS:
    line = f"{kind:22s}"
    for tier in ("A", "B"):
        x = [r for r in results if r["kind"] == kind and r["tier_of_clip"] == tier]
        n = sum(r["caught"] for r in x)
        line += f" {n:>5d}/{len(x):<3d}{(100 * n / len(x) if x else 0):4.0f}%"
    rs = Counter(z for r in results if r["kind"] == kind for z in r["reasons"].split("|") if z)
    print(line, "  ", dict(rs.most_common(3)))
print("\nby language (errors only, both tiers):")
for lang in ("hi", "bn", "gu", "ta", "kn"):
    x = [r for r in results if r["language"] == lang and not r["control"]]
    print(f"  {lang}: {sum(r['caught'] for r in x)}/{len(x)}")
print(f"\nfalse alarms on controls: {sum(r['caught'] for r in results if r['control'])}/{sum(r['control'] for r in results)}")
print("tier A -> B demotions among errors:", sum(1 for r in results if not r["control"] and not r["caught"] and r["tier_of_clip"] == "A" and r["new_tier"] == "B"))
print(f"-> {out}")
