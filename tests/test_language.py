import sys, pathlib; _root = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(_root / "core"), str(_root / "stage5_error_detection")]
from langid import text_language

cases = [
    ("punctuation only", "।।, ... ?!", dict(text_lang=None, letters_main=0)),
    ("digits only", "123 456", dict(text_lang=None)),
    ("danda ignored", "ભરૂચ શહેરમાં વહેલી સવારથી।", dict(text_lang="gu", code_mixed="none")),
    ("short Hindi", "हाँ", dict(text_lang="hi", letters_main=3)),
    ("English only", "Hello", dict(text_lang="en", code_mixed="english_only")),
    ("single English word = isolated token", "उसका color नहीं आ पाता", dict(text_lang="hi", code_mixed="isolated_english_token")),
    ("acronym not code-mixing", "IPL ચાલુ કરી", dict(text_lang="gu", code_mixed="isolated_english_token")),
    ("real Hindi-English mixing", "depend करता है कि situation को analysis करने का", dict(text_lang="hi", code_mixed="indic_english")),
    ("Indic-Indic mixing", "ਪਰ ਲਾਲ color ਤੋਂ ਕਾਫੀ पर लाल रंग से काफी", dict(code_mixed="indic_indic")),
    ("wrong script detected as its script", "ਪਰ ਲਾਲ ਤੋਂ ਕਾਫੀ", dict(text_lang="pa")),
    ("one stray letter is not mixing", "ಇದು ನಮ್ಮ ಜೀವನಕ್ಕೆ ह", dict(text_lang="kn", code_mixed="none")),
]
fails = 0
for name, text, exp in cases:
    got = text_language(text)
    bad = {k: (v, got[k]) for k, v in exp.items() if got[k] != v}
    print(("PASS " if not bad else "FAIL ") + name + ("" if not bad else f"  expected/got {bad}"))
    fails += bool(bad)
print("ALL PASS" if not fails else f"{fails} FAILED")
