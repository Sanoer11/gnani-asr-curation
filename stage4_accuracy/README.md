# Stage 4: Accuracy for training

Scores every transcript against the audio, applies the rules, assigns tiers and exports the audio.

| Node | What it does | Reads | Writes |
|---|---|---|---|
| `stage4_decide.py` | Word-level CTC fit, model agreement, judge, tiers, decision trace; writes manifests and 16 kHz clips (`--sr16`) | every annotation file | outputs/final |

Run from the repository root, for example `python stage4_accuracy/stage4_decide.py`.
