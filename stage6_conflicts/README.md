# Stage 6: Conflicting validation signals

Measures how much each flag can be trusted and ranks the review queue by expected error.

| Node | What it does | Reads | Writes |
|---|---|---|---|
| `stage6b_reliability.py` | Flag strength (likelihood ratios), signal overlap, ranked review queue | manifests, injection results, human audits | flag_reliability.json, review_queue_ranked.csv |
| `stage6c_flag_proxy.py` | Matched-speaker validation for flags without an injection test | manifests | flag_proxy_strength.json |

Run from the repository root, for example `python stage6_conflicts/stage6b_reliability.py`.
