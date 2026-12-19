import re, unicodedata

BLOCKS = [(0x0900, 0x097F, "deva"), (0x0980, 0x09FF, "beng"), (0x0A00, 0x0A7F, "guru"), (0x0A80, 0x0AFF, "gujr"),
          (0x0B00, 0x0B7F, "orya"), (0x0B80, 0x0BFF, "taml"), (0x0C00, 0x0C7F, "telu"), (0x0C80, 0x0CFF, "knda"),
          (0x0D00, 0x0D7F, "mlym"), (0x0600, 0x06FF, "arab")]
SCRIPT_LANG = {"deva": "hi", "beng": "bn", "gujr": "gu", "taml": "ta", "knda": "kn", "guru": "pa", "telu": "te",
               "mlym": "ml", "orya": "or", "arab": "ur", "latn": "en"}
LANG_SCRIPT = {"hi": "deva", "bn": "beng", "gu": "gujr", "ta": "taml", "kn": "knda", "en": "latn"}
STRONG_LETTERS = 6


def char_script(ch):
    o = ord(ch)
    if o in (0x0964, 0x0965):
        return None
    cat = unicodedata.category(ch)
    if cat[0] not in "LM":
        return None
    if ch.isascii():
        return "latn"
    for lo, hi, s in BLOCKS:
        if lo <= o <= hi:
            return s
    return "other"


def script_distribution(text):
    c = {}
    for ch in unicodedata.normalize("NFC", text or ""):
        s = char_script(ch)
        if s:
            c[s] = c.get(s, 0) + 1
    return c


def words_by_script(text):
    out = []
    for w in re.split(r"\s+", re.sub(r"[^\w\s]", " ", unicodedata.normalize("NFC", text or ""))):
        d = script_distribution(w)
        if d:
            out.append((w, max(d, key=d.get)))
    return out


def text_language(text):
    dist = script_distribution(text)
    words = words_by_script(text)
    indic = {s: n for s, n in dist.items() if s not in ("latn", "other")}
    n_ind = sum(indic.values())
    latin_words = [w for w, s in words if s == "latn"]
    acronyms = [w for w in latin_words if w.isupper() and len(w) <= 5]
    real_latin = [w for w in latin_words if w not in acronyms]
    res = {"script_distribution": dist, "text_lang": None, "letters_main": 0, "code_mixed": "none", "secondary": []}
    if indic:
        main = max(indic, key=indic.get)
        res["text_lang"] = SCRIPT_LANG.get(main)
        res["letters_main"] = indic[main]
        others = [s for s, n in indic.items() if s != main and n >= 4 and n / n_ind >= 0.2]
        if others:
            res["code_mixed"] = "indic_indic"
            res["secondary"] = [SCRIPT_LANG.get(s) for s in others]
        if len(real_latin) >= 2:
            res["code_mixed"] = "indic_english" if res["code_mixed"] == "none" else res["code_mixed"] + "+english"
            res["secondary"].append("en")
        elif len(real_latin) == 1 or acronyms:
            if res["code_mixed"] == "none":
                res["code_mixed"] = "isolated_english_token"
    elif latin_words:
        res["text_lang"] = "en"
        res["letters_main"] = dist.get("latn", 0)
        res["code_mixed"] = "english_only"
    return res
