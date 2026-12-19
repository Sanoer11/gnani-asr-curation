# Stage 5: Incorrect and hallucinated transcripts

Flags meaning-critical errors and measures every check by injecting errors on purpose.

| Node | What it does | Reads | Writes |
|---|---|---|---|
| `stage5c_detect.py` | Negation, number and coverage checks per language (`annotate`); injection evaluation (`--inject`) | stage 3 outputs, vad | stage5_annotations.jsonl, injection_results_stage5.csv |
| `stage5_inject.py` | Injection test: drops, swaps, truncations, swapped transcripts, untouched controls | final manifests | injection_results.csv |

Run from the repository root, for example `python stage5_error_detection/stage5c_detect.py`.
