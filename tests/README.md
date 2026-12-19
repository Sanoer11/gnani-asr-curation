# Tests and freezing

The 50-check suite that runs on every build, and the SHA-1 freeze of rules and outputs.

| Node | What it does | Reads | Writes |
|---|---|---|---|
| `test_stage1.py` | End-to-end checks: timestamps, speakers, known cases, language, provenance, critical errors, conflicts, reliability, metadata, exports | outputs/final | - |
| `test_language.py` | Unit tests for script-based language ID | - | - |
| `test_stage6_scenarios.py` | 14 conflict scenarios with fixed expected decisions | - | - |
| `freeze_rules.py` | SHA-1 fingerprints of the rule code, calibration and final manifests | - | frozen_rules.json |

Run from the repository root, for example `python tests/test_stage1.py`.
