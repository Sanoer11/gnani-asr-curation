import json, re
from pathlib import Path
import numpy as np
from common import is_filler, skeleton_cer, to_latin

BLANK = 256
PUNCT = re.compile(r"[.,?!।॥;:\"'()\[\]\-–—…]")
NEG_LAT = {"na", "naa", "nahi", "nahim", "nei", "nai", "illa", "illai", "beda", "nathi", "nahin"}
NEG_INF = -1e30
FRAME_S = 0.08
LP_DIR = Path("outputs/ic_lp")


def skel(t):
    t = re.sub(r"[aeiou]", "", t)
    return re.sub(r"(.)\1+", r"\1", t).replace(" ", "")


class Vocab:
    def __init__(self, path=LP_DIR / "vocab.json"):
        self.v = json.loads(Path(path).read_text())
        self.tables = {}

    def table(self, lang):
        if lang not in self.tables:
            v = self.v[lang]
            t = {p: i for i, p in enumerate(v) if i != BLANK and p}
            self.tables[lang] = (t, max(len(p) for p in t))
        return self.tables[lang]

    def tokenize(self, words, lang):
        t, mx = self.table(lang)
        ids, owner, unk = [], [], 0
        for wi, w in enumerate(words):
            s, i = "▁" + w, 0
            while i < len(s):
                for L in range(min(mx, len(s) - i), 0, -1):
                    if s[i:i + L] in t:
                        ids.append(t[s[i:i + L]])
                        owner.append(wi)
                        i += L
                        break
                else:
                    unk += 1
                    i += 1
        return ids, owner, unk


def _ext(ids):
    S = 2 * len(ids) + 1
    ext = np.full(S, BLANK)
    ext[1::2] = ids
    skip = np.zeros(S, dtype=bool)
    skip[2:] = (ext[2:] != BLANK) & (ext[2:] != ext[:-2])
    return ext, skip


def ctc_nll(lp, ids):
    T = lp.shape[0]
    ext, skip = _ext(ids)
    S = len(ext)
    a = np.full(S, NEG_INF)
    a[0] = lp[0, ext[0]]
    if S > 1:
        a[1] = lp[0, ext[1]]
    for t in range(1, T):
        a2 = np.concatenate(([NEG_INF], a[:-1]))
        a3 = np.concatenate(([NEG_INF, NEG_INF], a[:-2]))
        a3[~skip] = NEG_INF
        a = np.logaddexp(np.logaddexp(a, a2), a3) + lp[t, ext]
    return -float(np.logaddexp(a[-1], a[-2]) if S > 1 else a[-1])


def viterbi_token_scores(lp, ids):
    T = lp.shape[0]
    ext, skip = _ext(ids)
    S = len(ext)
    d = np.full(S, NEG_INF)
    d[0] = lp[0, ext[0]]
    if S > 1:
        d[1] = lp[0, ext[1]]
    bp = np.zeros((T, S), dtype=np.int8)
    for t in range(1, T):
        c = np.stack([d, np.concatenate(([NEG_INF], d[:-1])), np.concatenate(([NEG_INF, NEG_INF], d[:-2]))])
        c[2, ~skip] = NEG_INF
        k = c.argmax(0)
        bp[t] = k
        d = c[k, np.arange(S)] + lp[t, ext]
    s = S - 1 if S == 1 or d[-1] >= d[-2] else S - 2
    total = float(d[s])
    tok = [[] for _ in ids]
    first = [None] * len(ids)
    last = [None] * len(ids)
    for t in range(T - 1, -1, -1):
        if ext[s] != BLANK:
            tok[s // 2].append(lp[t, ext[s]])
            first[s // 2] = t
            if last[s // 2] is None:
                last[s // 2] = t
        s -= int(bp[t, s])
    viterbi_token_scores.last = last
    return [float(np.mean(v)) if v else -30.0 for v in tok], first, total


def greedy_words(lp, pieces):
    path = lp.argmax(1)
    mx = lp.max(1)
    words, cur, confs, ids, t0 = [], "", [], [], 0
    t = 0
    T = len(path)
    while t < T:
        k = path[t]
        t2 = t
        while t2 < T and path[t2] == k:
            t2 += 1
        if k != BLANK:
            p = pieces[k]
            if p.startswith("▁") and cur:
                words.append((cur, float(np.mean(confs)), ids, t0))
                cur, confs, ids = "", [], []
            if not cur:
                t0 = t
            cur += p.replace("▁", "")
            confs.append(float(mx[t:t2].mean()))
            ids.append(int(k))
        t = t2
    if cur:
        words.append((cur, float(np.mean(confs)), ids, t0))
    return words


def align_words(a, b):
    n, m = len(a), len(b)
    D = np.zeros((n + 1, m + 1))
    D[:, 0] = np.arange(n + 1)
    D[0, :] = np.arange(m + 1)
    sub = np.ones((n, m))
    for i in range(n):
        for j in range(m):
            sub[i, j] = min(1.0, skeleton_cer(a[i], b[j])) if a[i] and b[j] else 1.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i, j] = min(D[i - 1, j] + 1, D[i, j - 1] + 1, D[i - 1, j - 1] + sub[i - 1, j - 1])
    pairs, i, j = [], n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and abs(D[i, j] - (D[i - 1, j - 1] + sub[i - 1, j - 1])) < 1e-9:
            pairs.append((i - 1, j - 1))
            i, j = i - 1, j - 1
        elif i > 0 and abs(D[i, j] - (D[i - 1, j] + 1)) < 1e-9:
            pairs.append((i - 1, None))
            i -= 1
        else:
            pairs.append((None, j - 1))
            j -= 1
    return pairs[::-1], sub


def analyze(lp, lang, text, vocab):
    lp = lp.astype(np.float64)
    pieces = vocab.v[lang]
    words = PUNCT.sub(" ", text or "").split()
    icw = greedy_words(lp, pieces)
    pl = [to_latin(w) for w in words]
    il = [to_latin(w[0]) for w in icw]
    pairs, sub = align_words(pl, il)
    ids, owner, tmap, unscored, unk = [], [], [], 0, 0
    for i, j in pairs:
        if i is None:
            continue
        if re.search(r"[A-Za-z]", words[i]):
            if j is not None and sub[i, j] <= 0.5:
                piece_ids = icw[j][2]
            else:
                unscored += 1
                continue
        elif j is not None and words[i] == icw[j][0]:
            piece_ids = icw[j][2]
        else:
            piece_ids, _, u = vocab.tokenize([words[i]], lang)
            unk += u
        if not piece_ids:
            continue
        ids += piece_ids
        owner += [len(tmap)] * len(piece_ids)
        tmap.append(i)
    T = lp.shape[0]
    best = -float(lp.max(1).sum())
    out = {"ic_text": " ".join(w[0] for w in icw), "n_frames": T, "unscored_latin": unscored, "unk_chars": unk,
           "gap": None, "gap_ctc_marginal": None, "word_fit": [], "min_word_fit": None, "worst_word": None, "missing": []}
    need = len(ids) + sum(1 for a, b in zip(ids, ids[1:]) if a == b)
    out["alignment_feasible"] = bool(ids) and T >= need
    if out["alignment_feasible"]:
        ts, firsts, vit_total = viterbi_token_scores(lp, ids)
        out["gap"] = round((-vit_total - best) / T, 4)
        out["gap_ctc_marginal"] = round((ctc_nll(lp, ids) - best) / T, 4)
        wf, wt = {}, {}
        for sc, o, fr in zip(ts, owner, firsts):
            wf.setdefault(o, []).append(sc)
            if fr is not None and o not in wt:
                wt[o] = fr
        out["word_times"] = [round(wt.get(o, 0) * FRAME_S, 2) for o in sorted(wf)]
        lasts = viterbi_token_scores.last
        we = {}
        for o, la in zip(owner, lasts):
            if la is not None:
                we[o] = max(we.get(o, 0), la)
        out["word_spans"] = [(round(wt.get(o, 0) * FRAME_S, 2), round((we.get(o, wt.get(o, 0)) + 1) * FRAME_S, 2)) for o in sorted(wf)]
        fits = [(words[tmap[o]], round(float(np.mean(v)), 3)) for o, v in sorted(wf.items())]
        out["word_fit"] = fits
        if fits:
            ww = min(fits, key=lambda x: x[1])
            out["min_word_fit"], out["worst_word"] = ww[1], ww[0]
    aligned_i = [i for i, _ in pairs]
    for k, (i, j) in enumerate(pairs):
        if i is not None or j is None:
            continue
        w, conf, t_word = icw[j][0], icw[j][1], icw[j][3]
        lat = il[j]
        if conf < -0.2 or is_filler(w):
            continue
        if len(lat.replace(" ", "")) <= 2 and lat not in NEG_LAT:
            continue
        if (j > 0 and il[j - 1] == lat) or (j + 1 < len(il) and il[j + 1] == lat):
            continue
        prev_i = next((aligned_i[q] for q in range(k - 1, -1, -1) if aligned_i[q] is not None), None)
        next_i = next((aligned_i[q] for q in range(k + 1, len(pairs)) if aligned_i[q] is not None), None)
        neigh = "".join(skel(pl[q]) for q in (prev_i, next_i) if q is not None)
        if skel(lat) and skel(lat) in neigh:
            continue
        out["missing"].append((w, round(conf, 3), round(t_word * FRAME_S, 2)))
    return out


def load_lp(seg_id):
    f = LP_DIR / f"{seg_id}.npz"
    return np.load(f)["lp"] if f.exists() else None
