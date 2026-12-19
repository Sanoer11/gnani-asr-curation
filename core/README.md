# Core library

Shared helpers imported by every stage. Nothing here runs on its own.

| Node | What it does | Reads | Writes |
|---|---|---|---|
| `common.py` | Audio loading, script detection, transliteration (ITRANS), CER and consonant-skeleton CER, cached Prisma REST client | - | - |
| `ic_core.py` | IndicConformer CTC utilities: tokenizer, Viterbi forced alignment, word-fit scores, greedy decoding, missing-word detection | cached CTC log-probs | - |
| `ctc_score.py` | Loads AI4Bharat IndicConformer-600M and produces per-language CTC log-probabilities | audio | - |
| `rules.py` | All decision rules: flags, tiers, judge with per-language cutoffs, review priority, checker status | judge_cutoffs.json | - |
| `langid.py` | Script-based language identification and code-mix typing | - | - |
| `detect5.py` | Per-language negation and number detection (verb suffixes, question tags, exclusions) | - | - |

Run from the repository root, for example `python stage4_accuracy/stage4_decide.py --sr16`.
