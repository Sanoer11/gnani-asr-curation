import hashlib, io, json, os, re, subprocess, time, unicodedata
from pathlib import Path
import numpy as np
import requests
import soundfile as sf
import jiwer
from dotenv import load_dotenv
from indic_transliteration import sanscript

load_dotenv()
RANGES = [(0x0900, 0x097F, "deva"), (0x0980, 0x09FF, "beng"), (0x0A00, 0x0A7F, "guru"),
          (0x0A80, 0x0AFF, "gujr"), (0x0B80, 0x0BFF, "taml"), (0x0C00, 0x0C7F, "telu"),
          (0x0C80, 0x0CFF, "knda"), (0x0D00, 0x0D7F, "mlym"), (0x0600, 0x06FF, "arab")]
LANG_SCRIPT = {"hi": "deva", "mr": "deva", "bn": "beng", "gu": "gujr", "ta": "taml",
               "kn": "knda", "pa": "guru", "te": "telu", "ml": "mlym"}
SCHEME = {"deva": sanscript.DEVANAGARI, "beng": sanscript.BENGALI, "guru": sanscript.GURMUKHI,
          "gujr": sanscript.GUJARATI, "taml": sanscript.TAMIL, "telu": sanscript.TELUGU,
          "knda": sanscript.KANNADA, "mlym": sanscript.MALAYALAM}
REST_URL = "https://api.vachana.ai/stt/v3"
FILLER = re.compile(r"^(m+|hm+|h[aeu]?mm+a?|hum+a?|u?mm+a?|u+m+|a+h+a?|u+h+a?|o+h+o?)$")


def script_of(ch):
    o = ord(ch)
    if o in (0x0964, 0x0965):
        return None
    for lo, hi, s in RANGES:
        if lo <= o <= hi:
            return s
    return None


def script_counts(text):
    c = {}
    for ch in text:
        s = script_of(ch)
        if s:
            c[s] = c.get(s, 0) + 1
        elif ch.isascii() and ch.isalpha():
            c["latn"] = c.get("latn", 0) + 1
    return c


def off_script(text, lang):
    exp = LANG_SCRIPT.get(lang)
    return {k: v for k, v in script_counts(text).items() if k not in ("latn", exp) and v >= 2}


def to_latin(text):
    text = unicodedata.normalize("NFC", text.replace("[filler]", " ")).replace("\u0ba9", "\u0ba8").replace("\u09f1", "\u09b0")
    out, run, cur = [], "", None
    for ch in text + " ":
        s = script_of(ch)
        if s is None and ch.isspace() and cur:
            s = cur
        if s != cur and run:
            out.append(sanscript.transliterate(run, SCHEME[cur], sanscript.ITRANS) if cur in SCHEME else run)
            run = ""
        cur = s
        run += ch
    if run:
        out.append(sanscript.transliterate(run, SCHEME[cur], sanscript.ITRANS) if cur in SCHEME else run)
    t = "".join(out).lower().replace("\u00e8", "e").replace("\u00f2", "o")
    t = re.sub(r"[^\w\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def cer(a, b):
    if not a and not b:
        return 0.0
    if not a or not b:
        return 1.0
    return float(jiwer.cer(a, b))


def is_filler(text):
    toks = to_latin(text).split()
    return 0 < len(toks) <= 2 and all(FILLER.match(t) for t in toks)


def load16(path, ch):
    cmd = ["ffmpeg", "-v", "error", "-i", str(path), "-af", f"pan=mono|c0=c{ch}",
           "-ar", "16000", "-f", "f32le", "-"]
    return np.frombuffer(subprocess.run(cmd, capture_output=True, check=True).stdout, np.float32)


def prisma_rest(x, language_code, fmt="codemix", previous_text=None, cache=Path("outputs/prisma_rest_cache")):
    cache.mkdir(parents=True, exist_ok=True)
    ah = hashlib.sha1(np.ascontiguousarray(x).tobytes()).hexdigest()[:16]
    ch = hashlib.sha1(f"{language_code}|{fmt}|{previous_text or ''}".encode()).hexdigest()[:8]
    cf = cache / f"{ah}_{ch}.json"
    if cf.exists():
        return json.loads(cf.read_text()), True
    buf = io.BytesIO()
    sf.write(buf, x, 16000, format="WAV", subtype="PCM_16")
    data = {"model": "prisma-v3.0", "language_code": language_code, "format": fmt}
    if previous_text:
        data["previous_text"] = previous_text[-300:]
    body = {"error": "no attempt"}
    for attempt in range(6):
        buf.seek(0)
        try:
            r = requests.post(REST_URL, headers={"X-API-Key-ID": os.environ["GNANI_API_KEY"]},
                              files={"audio_file": ("seg.wav", buf, "audio/wav")}, data=data, timeout=90)
        except requests.RequestException as e:
            body = {"error": str(e)}
            time.sleep(2 * (attempt + 1))
            continue
        if r.status_code == 429 or r.status_code >= 500:
            body = {"error": f"http {r.status_code}"}
            time.sleep(1.5 * (attempt + 1))
            continue
        try:
            body = r.json()
        except ValueError:
            body = {"error": r.text[:300]}
        body["_http"] = r.status_code
        break
    body["_request"] = {"language_code": language_code, "format": fmt, "previous_text": bool(previous_text)}
    if body.get("_http") == 200:
        cf.write_text(json.dumps(body, ensure_ascii=False))
    return body, False


def skeleton_cer(a, b):
    def sk(t):
        t = re.sub(r"[aeiou]", "", t)
        t = re.sub(r"(.)\1+", r"\1", t)
        return re.sub(r"\s+", " ", t).strip()
    return cer(sk(a), sk(b))


CHAR_LOOP = re.compile(r"(.{2,8}?)\1{3,}")
