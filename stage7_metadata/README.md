# Stage 7: Metadata

Documents every field and makes the dataset ready to train on.

| Node | What it does | Reads | Writes |
|---|---|---|---|
| `stage7_metadata.py` | Clip SHA-1, SNR, split by recording, schema + FIELDS.md, CSV tables, NeMo and Kaldi exports | manifests, audio | outputs/final, outputs/final/exports |

Run from the repository root, for example `python stage7_metadata/stage7_metadata.py`.
