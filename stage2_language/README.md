# Stage 2: Language identification

Labels every clip's language from script plus two acoustic models, trusting each model only as far as it proved reliable per language.

| Node | What it does | Reads | Writes |
|---|---|---|---|
| `acoustic_lid.py` | IndicConformer language head: which language's vocabulary fits the audio best | segments_stage2 | acoustic_lid.jsonl |
| `voxlingua_lid.py` | VoxLingua107 ECAPA language ID for clips of 3 s or more | segments_stage2 | voxlingua_lid.jsonl |
| `stage2b_language.py` | Combines script, audio and conversation context into language, confidence, code-mix type and flags | the two above | language_annotations.jsonl |

Run from the repository root, for example `python stage2_language/acoustic_lid.py`.
