import re, unicodedata
import numpy as np
from common import to_latin

NEG_WORDS = {
    "hi": {"नहीं", "नही", "नहि", "मत"},
    "bn": {"না", "নাই", "নেই", "নয়", "নয়", "নি"},
    "gu": {"નહીં", "નહિ", "નથી", "નહોતું", "નહોતો", "નહોતી", "નહોતા"},
    "ta": {"இல்லை", "இல்ல", "இல்லே", "வேண்டாம்", "வேணாம்", "முடியாது", "கூடாது", "தெரியாது"},
    "kn": {"ಇಲ್ಲ", "ಇಲ್ಲಾ", "ಬೇಡ", "ಬೇಡಾ", "ಅಲ್ಲ", "ಬಾರದು", "ಕೂಡದು"},
}
NEG_SUFFIX = {
    "ta": ("இல்லை", "இல்ல", "மாட்டேன்", "மாட்டான்", "மாட்டாள்", "மாட்டாங்க", "மாட்டோம்", "மாட்டே", "முடியாது", "கூடாது", "தெரியாது"),
    "kn": ("ಇಲ್ಲ", "ಿಲ್ಲ", "ಿಲ್ಲಾ", "ಲಿಲ್ಲ", "ಡಲ್ಲ", "ರಲ್ಲ", "ಗಲ್ಲ", "ಕಲ್ಲ", "ಯಲ್ಲ", "ಬಾರದು", "ಕೂಡದು", "ಲಾರೆ", "ಲಾರದು"),
    "bn": ("নি", "নেই"),
    "gu": ("નથી", "નહોતું", "નહોતો", "નહોતી"),
}
NEG_EXCLUDE = {"kn": {"ಎಲ್ಲ", "ಎಲ್ಲಾ", "ಎಲ್ಲರೂ", "ಎಲ್ಲಾ", "ಎಲ್ಲಿ", "ಮೆಲ್ಲ", "ಒಳ್ಳ", "ಬಲ್ಲ"}, "bn": {"আমি", "তুমি", "কি", "নিজে", "নিয়ে", "নিয়ে", "দিনি"}}


def word_list(t):
    return ["".join(ch for ch in w if unicodedata.category(ch)[0] in "LM") for w in unicodedata.normalize("NFC", t or "").split()]


KN_ALL = ("ೆಲ್ಲ", "ೆಲ್ಲಾ", "ಎಲ್ಲ", "ಗಳಲ್ಲ", "ಳಲ್ಲ")


def neg_key(w):
    t = vowel_norm(to_latin(w))
    return re.sub(r"[^a-z]", "", t)


def negations(text, lang):
    ws = word_list(text)
    out = []
    for i, w in enumerate(ws):
        if not w:
            continue
        if lang == "kn" and w.startswith(("ಇಲ್ಲ", "ಬೇಡ")):
            out.append(w)
            continue
        if lang == "kn" and w.endswith(KN_ALL):
            continue
        if w in NEG_WORDS.get(lang, ()) or neg_key(w) in NEG_KEYS.get(lang, ()):
            if lang in ("bn", "hi", "gu") and neg_key(w) in ("na",) and i == len(ws) - 1 and i > 0:
                continue
            out.append(w)
        elif any(w.endswith(sfx) for sfx in NEG_SUFFIX.get(lang, ())) and len(w) > 2 and w not in NEG_EXCLUDE.get(lang, set()):
            if lang == "bn" and w.endswith("নি") and len(w) < 4:
                continue
            out.append(w)
    return out


def vowel_norm(lat):
    t = lat.replace("~", "").replace(".n", "")
    t = re.sub(r"aa", "a", t)
    t = re.sub(r"ii", "i", t)
    t = re.sub(r"uu", "u", t)
    t = re.sub(r"[mn](?=\s|$)", "", t)
    return t


def skel(w):
    return re.sub(r"(.)\1+", r"\1", re.sub(r"[aeiou]", "", w))


def masked_word_pairs(prisma, ic):
    pa = [vowel_norm(w) for w in to_latin(prisma).split()]
    ia = [vowel_norm(w) for w in to_latin(ic).split()]
    iset = {}
    for w in ia:
        iset.setdefault(skel(w), set()).add(w)
    out = []
    for w in pa:
        s = skel(w)
        if len(s) >= 2 and s in iset and w not in iset[s]:
            if all(_vowel_quality_differs(w, v) for v in iset[s]):
                out.append((w, sorted(iset[s])[0]))
    return out


def _vowel_quality_differs(a, b):
    va = re.findall(r"[aeiou]+", a)
    vb = re.findall(r"[aeiou]+", b)
    return len(va) == len(vb) and va != vb


def speech_coverage(word_spans, vad_probs, frame_s, seg_start, seg_dur):
    if not word_spans:
        return None
    a0 = int(seg_start / frame_s)
    p = vad_probs[a0:a0 + int(np.ceil(seg_dur / frame_s))] > 0.5
    t = np.arange(len(p)) * frame_s
    starts = [s for s, _ in word_spans]
    head = float(p[t < max(0.0, starts[0] - 0.3)].sum() * frame_s)
    tail_from = word_spans[-1][1] + 0.4
    tail = float(p[t > tail_from].sum() * frame_s)
    internal = 0.0
    for (s0, _), (s1, _) in zip(word_spans, word_spans[1:]):
        internal = max(internal, float(p[(t >= s0) & (t < s1)].sum() * frame_s))
    silent_words = 0
    for s0, e0 in word_spans:
        m = (t >= s0 - 0.08) & (t <= e0 + 0.08)
        if m.sum() >= 3 and p[m].mean() < 0.1:
            silent_words += 1
    return {"speech_before_first_word_s": round(head, 2), "speech_after_last_word_s": round(tail, 2),
            "max_speech_between_two_words_s": round(internal, 2), "words_on_silence": silent_words}


NEG_KEYS = {l: {neg_key(w) for w in ws} for l, ws in NEG_WORDS.items()}


def has_neg(text, lang):
    return len(negations(text, lang)) > 0
