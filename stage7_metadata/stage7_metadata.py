"""Stage 7: metadata. Adds audio fingerprints and a leak-free split, documents every field, writes readable tables.
Runs after stage4_decide / stage6b and before test_stage1 / freeze_rules. Never changes decisions or text.
Outputs (outputs/final): manifests updated in place with audio_sha1 + split; manifest_accepted.csv; speakers.csv;
recordings.csv; dataset_summary.json; metadata_schema.json; FIELDS.md."""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "core"))
import csv, hashlib, json, re, unicodedata
from collections import Counter, defaultdict
from pathlib import Path

OUT = Path("outputs/final")
NAMES = ("manifest_accepted", "review_queue", "rejected")
G = "identity", "audio", "speaker", "language", "transcript", "quality", "decision"
S = {
 "seg_id": (0, "id", "stage1", "Unique clip id: <recording>_ch<channel>_<start in ms x100>[_pNN for re-cut pieces]"),
 "parent_seg_id": (0, "id", "stage2", "Id of the longer segment this piece was re-cut from (null if not re-cut)"),
 "audio_path": (0, "path", "stage4", "Clip file, relative to the dataset root (null for rejected clips: no audio exported)"),
 "audio_sha1": (0, "hex", "stage7", "SHA-1 of the exported 16 kHz WAV, to verify the file is unchanged"),
 "source_file": (0, "file", "input", "Original recording the clip comes from"),
 "source_sha1": (0, "hex", "stage1", "SHA-1 (first 12 hex) of the original recording"),
 "channel": (0, "int", "stage1", "Channel of the original recording (stereo: 0/1 = one person each)"),
 "start_s": (0, "s", "stage1", "Start time in the original recording"),
 "end_s": (0, "s", "stage1", "End time in the original recording"),
 "duration_s": (0, "s", "stage1", "end_s - start_s"),
 "orig_sample_rate": (1, "Hz", "stage1", "Sample rate of the original recording"),
 "orig_subtype": (1, "str", "stage1", "Original sample format, e.g. PCM_16, PCM_24"),
 "orig_channels": (1, "int", "stage1", "Channels in the original recording (1 mono, 2 stereo)"),
 "out_sample_rate": (1, "Hz", "stage4", "Sample rate of the exported clip (always 16000, mono)"),
 "rms_dbfs": (1, "dBFS", "stage1", "Loudness of the clip (0 = maximum)"),
 "clip_frac": (1, "0-1", "stage1", "Share of samples at full scale (distortion)"),
 "zero_frac": (1, "0-1", "stage1", "Share of exactly-zero samples (digital silence / dropouts)"),
 "speech_coverage": (1, "0-1", "stage1", "Share of the clip Silero VAD marks as speech"),
 "snr_db": (1, "dB", "stage7", "Estimated signal-to-noise ratio: speech-frame power vs pause-frame power (Silero VAD), from the exported clip"),
 "snr_method": (1, "enum", "stage7", "pauses = measured from pause frames; gated = pauses are below -70 dBFS (the phone noise gate muted them), so SNR cannot be measured and snr_db is null; floor = no pauses, quietest 10% of frames used (less reliable); null = no audio"),
 "speech_kind": (1, "conv|read", "stage1", "Conversation or read speech (from recording layout)"),
 "speaker_id": (2, "id", "stage1", "<recording>_ch<channel>_spk<n>. Unique within a recording only: the same person in two recordings gets two ids"),
 "speaker_source": (2, "enum", "stage1b", "How the speaker label was decided: CHANNEL (stereo), DIARIZATION (Prisma), CHANNEL_INFERRED/NEIGHBOR_INFERRED, UNRESOLVED"),
 "speaker_verification_status": (2, "enum", "stage1b", "HUMAN_VERIFIED only for clips a person listened to; else UNVERIFIED"),
 "original_speaker_id": (2, "id", "stage1b", "Speaker label before stage 1b corrections"),
 "speaker_inferred": (2, "bool", "stage1b", "True if the label was inferred, not observed (never tier A)"),
 "speaker_evidence": (2, "list", "stage1b", "Evidence used for the speaker label"),
 "same_channel_overlap_s": (2, "s", "stage1b", "Overlap with another speaker's segment on the same channel"),
 "other_channel_overlap_s": (2, "s", "stage1b", "Overlap with speech on the other channel (stereo only)"),
 "boundary_info_flags": (2, "list", "stage1b", "Information-only boundary notes (not used for decisions)"),
 "proposed_revised_bounds": (2, "obj", "stage1b", "Suggested new start/end if a boundary repair is queued (not applied)"),
 "language": (3, "ISO 639-1", "stage1", "Recording-level language (kept for compatibility)"),
 "primary_language": (3, "ISO 639-1", "stage2b", "Segment language decided by script + audio evidence"),
 "secondary_languages": (3, "list", "stage2b", "Other languages present (e.g. 'en' for code-mixed English)"),
 "language_source": (3, "enum", "stage2b", "FORCED_SCRIPT, SCRIPT_OBSERVED, CONTEXT_INFERRED (short turns), WEAK, UNDETERMINED, HUMAN_VERIFIED"),
 "language_confidence_level": (3, "HIGH|MEDIUM|LOW", "stage2b", "HIGH requires audio or human evidence"),
 "script_distribution": (3, "obj", "stage2b", "Letter counts per script in the text"),
 "code_mixed": (3, "enum", "stage2b", "none / indic_english / indic_indic"),
 "language_review_required": (3, "bool", "stage2b", "Language evidence conflicts or is too weak"),
 "language_reason": (3, "text", "stage2b", "Plain-language explanation of the language decision"),
 "language_flags": (3, "list", "stage2b", "LANGUAGE_CONFLICT, UNCONFIRMED_SWITCH, ..."),
 "audio_evidence": (3, "list", "stage2b", "Audio models that confirmed the language (AUDIO_VOXLINGUA, AUDIO_INDICCONFORMER)"),
 "voxlingua_language": (3, "ISO 639-1", "stage2b", "VoxLingua107 top language (clips >= 3 s)"),
 "acoustic_language": (3, "ISO 639-1", "stage2b", "IndicConformer best-fitting language (off for Gujarati: 26% accurate)"),
 "transcript_script_language": (3, "ISO 639-1", "stage2b", "Language implied by the text's script"),
 "text": (4, "text", "stage4", "THE TRAINING TRANSCRIPT (original punctuation and casing)"),
 "text_source": (4, "enum", "stage4", "Which request produced the text (prisma_batch, prisma_rest_recut, _forced, _kept_after_tiebreak)"),
 "primary_transcript": (4, "text", "stage3c", "First Prisma transcript, kept unchanged"),
 "alternative_transcripts": (4, "obj", "stage3c", "Other candidate texts: forced-language Prisma, Whisper, IndicConformer"),
 "selected_transcript": (4, "text", "stage4", "Same as text (checked by test)"),
 "selected_at_stage3": (4, "text", "stage3c", "Text chosen before the stage-6 tiebreak"),
 "selection_changed_by_tiebreak": (4, "bool", "stage4", "True if the stage-6 judge changed the text"),
 "normalized_transcript": (4, "text", "stage4", "NFC, punctuation removed, lower-cased (for scoring, not training)"),
 "romanized_transcript": (4, "text", "stage4", "ITRANS-style Latin transliteration (for cross-model comparison)"),
 "critical_tokens": (4, "obj", "stage3c", "Digits, negations, repetitions extracted BEFORE normalization"),
 "critical_token_changes": (4, "obj", "stage3c", "Critical tokens that changed during repair"),
 "context_used": (4, "bool", "stage3c", "Previous text passed to Prisma as a hint (only re-cut pieces after the first)"),
 "repair_type": (4, "enum", "stage3c", "none / recut / forced_language"),
 "repair_checks": (4, "list", "stage3c", "Checks run on the repair"),
 "repairs": (4, "list", "stage2", "Every repair request with id, language code and outcome"),
 "whisper_text": (4, "text", "stage3", "Whisper large-v3-turbo transcript"),
 "ic_text": (4, "text", "stage3b", "IndicConformer-600M greedy CTC transcript"),
 "model_version": (4, "obj", "stage3c", "Exact model ids used"),
 "transcription_parameters": (4, "obj", "stage3c", "Endpoint, language code, format, hint used"),
 "cache_identity": (4, "id", "stage3c", "Prisma request id (lets the exact API answer be traced)"),
 "confidence": (5, "0-1", "stage4", "= heuristic_quality_score; for sorting only"),
 "heuristic_quality_score": (5, "0-1", "stage4", "Rule-based score from model agreement. NOT a probability of correctness"),
 "heuristic_quality_score_note": (5, "text", "stage4", "Reminder of the above"),
 "evidence": (5, "enum", "stage4", "both_confirm / ic_confirms / whisper_confirms / prisma_only"),
 "acoustic_fit_viterbi_gap_per_frame": (5, ">=0", "stage4", "CTC cost of the text vs the model's best path, per frame (0 = perfect fit)"),
 "ic_gap_per_frame": (5, ">=0", "stage4", "Same as above (legacy name)"),
 "cer_vs_whisper": (5, "0-1", "stage4", "Character error rate vs Whisper"),
 "skel_cer_vs_ic": (5, "0-1", "stage4", "Consonant-skeleton CER vs IndicConformer (vowels removed, spelling-tolerant)"),
 "skel_cer_vs_whisper": (5, "0-1", "stage4", "Consonant-skeleton CER vs Whisper"),
 "min_word_fit": (5, "log-prob", "stage4", "Worst word's mean token log-probability on the forced alignment; < -8 => LOW_FIT_WORD"),
 "worst_fit_word": (5, "text", "stage4", "The word with min_word_fit"),
 "possible_missing_words": (5, "list", "stage4", "Words IndicConformer heard confidently that the text lacks"),
 "whisper_usable": (5, "bool", "stage3", "Whisper output usable as a judge"),
 "whisper_loop": (5, "bool", "stage3", "Whisper produced a repetition loop"),
 "chars_per_sec": (5, "chars/s", "stage4", "Text speed; outliers => TOO_MUCH / TOO_LITTLE_TEXT_FOR_AUDIO"),
 "critical_error_flags": (5, "list", "stage5c", "NEGATION_MISSING, NUMBER_CONFLICT, REPAIR_NEGATION_CHANGE"),
 "critical_error_info": (5, "obj", "stage5c", "Negations/numbers found in text vs IndicConformer"),
 "tiebreak": (5, "enum", "stage4", "Judge verdict between two texts: NEW_WINS, OLD_WINS, BOTH_POOR, UNRESOLVED, UNRESOLVED_NO_JUDGE"),
 "tiebreak_judge": (5, "enum", "stage4", "Model used as the judge"),
 "decision": (6, "ACCEPT|REVIEW|REJECT", "stage4", "Final decision"),
 "tier": (6, "A|B|null", "stage4", "A = an independent model confirms the text; B = accepted with less proof"),
 "reasons": (6, "list", "stage4", "Why the clip is in review / rejected"),
 "flags": (6, "list", "stage4", "All flags raised (some information-only)"),
 "stage1_flags": (6, "list", "stage1", "Flags from segmentation"),
 "decision_trace": (6, "obj", "stage6", "First/previous/final decision, primary reason, priority, checker status, rule version"),
 "pipeline_version": (6, "str", "stage4", "Rule version that produced this row"),
 "split": (6, "train|dev|test", "stage7", "Recommended split, BY RECORDING so no voice or conversation appears in two splits"),
}
DOC_EXTRA = {"heuristic_quality_score_note"}


def sha1(p):
    h = hashlib.sha1()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def norm(t):
    t = unicodedata.normalize("NFC", t or "")
    return re.sub(r"\s+", " ", "".join(c if unicodedata.category(c)[0] in "LMN" else " " for c in t)).strip().lower()


rows = {n: [json.loads(l) for l in open(OUT / f"{n}.jsonl", encoding="utf-8")] for n in NAMES}
allr = [r for n in NAMES for r in rows[n]]

for r in allr:
    p = OUT / r["audio_path"] if r.get("audio_path") else None
    r["audio_sha1"] = sha1(p) if p and p.exists() else None

import numpy as np
import soundfile as sf
_vad = {}


def snr(r):
    p = OUT / r["audio_path"] if r.get("audio_path") else None
    if not p or not p.exists():
        return None, None
    x, sr = sf.read(str(p))
    hop = int(0.032 * sr)
    n = len(x) // hop
    if n < 4:
        return None, None
    pw = (x[:n * hop].reshape(n, hop) ** 2).mean(axis=1) + 1e-12
    unit = f"{Path(r['source_file']).stem}_ch{r['channel']}"
    if unit not in _vad:
        _vad[unit] = np.load(f"outputs/pipeline/vad/{unit}.npz")["probs"].astype(float)
    v = _vad[unit]
    i0 = int(round(r["start_s"] / 0.032))
    pr = v[i0:i0 + n]
    if len(pr) < n:
        pr = np.pad(pr, (0, n - len(pr)))
    sp, ns = pw[pr > 0.5], pw[pr < 0.2]
    if len(sp) < 3:
        return None, None
    if len(ns) >= 3 and float(np.median(ns)) < 1e-7:
        return None, "gated"
    if len(ns) >= 3:
        noise, how = float(np.median(ns)), "pauses"
    else:
        noise, how = float(np.percentile(pw, 10)), "floor"
    sig = max(float(np.mean(sp)) - noise, 1e-12)
    return round(float(10 * np.log10(sig / noise)), 1), how


for r in allr:
    r["snr_db"], r["snr_method"] = snr(r)

acc = rows["manifest_accepted"]
rec_min = defaultdict(float)
rec_lang = {}
for r in acc:
    rec_min[r["source_file"]] += r["duration_s"] / 60
    rec_lang[r["source_file"]] = r["language"]
split_of = {}
TARGET = {"test": 0.12, "dev": 0.10}
for lang in sorted(set(rec_lang.values())):
    recs = sorted((f for f in rec_min if rec_lang[f] == lang), key=lambda f: hashlib.sha1(f.encode()).hexdigest())
    total = sum(rec_min[f] for f in recs)
    free = list(recs)
    for sp in ("test", "dev"):
        big = [f for f in free if rec_min[f] >= 1.0]
        tiny = [f for f in free if rec_min[f] < 1.0]
        best = None
        import itertools as _it
        for k in (0, 1, 2):
            for combo in _it.combinations(big, k):
                chosen, m = list(combo), sum(rec_min[f] for f in combo)
                for f in tiny:
                    if m + rec_min[f] <= TARGET[sp] * total:
                        chosen.append(f); m += rec_min[f]
                left = total - m - sum(rec_min[f] for f in recs if split_of.get(f))
                if left < 0.5 * total or m < 0.05 * total:
                    continue
                cost = abs(m - TARGET[sp] * total)
                if best is None or cost < best[0]:
                    best = (cost, chosen)
        if best is None:
            chosen = [f for f in tiny]
            best = (0, chosen)
        for f in best[1]:
            split_of[f] = sp
            free.remove(f)
    for f in free:
        split_of[f] = "train"
for r in allr:
    r["split"] = split_of.get(r["source_file"], "train")

txt_recs = defaultdict(set)
for r in acc:
    k = norm(r["text"])
    if len(k) >= 20:
        txt_recs[k].add(r["source_file"])
dups = {k: v for k, v in txt_recs.items() if len(v) > 1}
cross_split = {k: v for k, v in dups.items() if len({split_of[f] for f in v}) > 1}

for n in NAMES:
    with open(OUT / f"{n}.jsonl", "w", encoding="utf-8") as fh:
        for r in rows[n]:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

CSV_COLS = ["seg_id", "audio_path", "audio_sha1", "split", "tier", "language", "secondary_languages", "code_mixed", "text",
            "duration_s", "start_s", "end_s", "source_file", "channel", "speaker_id", "speaker_source", "orig_sample_rate",
            "out_sample_rate", "speech_kind", "language_confidence_level", "evidence", "heuristic_quality_score",
            "skel_cer_vs_ic", "min_word_fit", "rms_dbfs", "snr_db", "snr_method", "speech_coverage", "text_source", "pipeline_version"]
with open(OUT / "manifest_accepted.csv", "w", newline="", encoding="utf-8-sig") as fh:
    w = csv.writer(fh)
    w.writerow(CSV_COLS)
    for r in acc:
        w.writerow([json.dumps(r.get(c), ensure_ascii=False) if isinstance(r.get(c), (list, dict)) else r.get(c) for c in CSV_COLS])

spk = defaultdict(lambda: Counter())
spk_info = {}
for r in allr:
    s = spk[r["speaker_id"]]
    s[r["decision"]] += r["duration_s"] / 60
    s["clips_" + r["decision"]] += 1
    spk_info[r["speaker_id"]] = (r["source_file"], r["channel"], r["language"], r.get("speaker_source"), r["split"])
with open(OUT / "speakers.csv", "w", newline="", encoding="utf-8-sig") as fh:
    w = csv.writer(fh)
    w.writerow(["speaker_id", "source_file", "channel", "language", "speaker_source", "split", "accepted_min", "review_min",
                "rejected_min", "accepted_clips", "review_clips", "rejected_clips"])
    for k in sorted(spk, key=str):
        s = spk[k]
        w.writerow([k, *spk_info[k], round(s["ACCEPT"], 2), round(s["REVIEW"], 2), round(s["REJECT"], 2),
                    s["clips_ACCEPT"], s["clips_REVIEW"], s["clips_REJECT"]])

recs = defaultdict(Counter)
for r in allr:
    recs[r["source_file"]][r["decision"]] += r["duration_s"] / 60
src = {r["source_file"]: r for r in allr}
with open(OUT / "recordings.csv", "w", newline="", encoding="utf-8-sig") as fh:
    w = csv.writer(fh)
    w.writerow(["source_file", "source_sha1", "language", "orig_channels", "orig_sample_rate", "orig_subtype", "split",
                "accepted_min", "review_min", "rejected_min", "speakers"])
    for f in sorted(recs):
        r = src[f]
        w.writerow([f, r["source_sha1"], r["language"], r["orig_channels"], r["orig_sample_rate"], r["orig_subtype"],
                    split_of.get(f, "train"), round(recs[f]["ACCEPT"], 2), round(recs[f]["REVIEW"], 2), round(recs[f]["REJECT"], 2),
                    len({x["speaker_id"] for x in allr if x["source_file"] == f})])

summ = {"clips": {n: len(rows[n]) for n in NAMES},
        "minutes": {d: round(sum(r["duration_s"] for r in allr if r["decision"] == d) / 60, 1) for d in ("ACCEPT", "REVIEW", "REJECT")},
        "accepted_minutes_by_language_and_tier": {}, "split_minutes_by_language": {}, "recordings_by_split": Counter(split_of.values()),
        "speakers": len(spk), "recordings": len(recs),
        "duplicate_sentences_across_recordings": len(dups), "duplicates_crossing_splits": len(cross_split),
        "duplicate_examples": [sorted(v) for v in list(dups.values())[:5]],
        "speaker_id_scope": "per recording: the same person in two recordings gets two ids (no cross-recording speaker matching done)"}
for r in acc:
    d = summ["accepted_minutes_by_language_and_tier"].setdefault(r["language"], {"A": 0.0, "B": 0.0})
    d[r["tier"]] += r["duration_s"] / 60
    e = summ["split_minutes_by_language"].setdefault(r["language"], {"train": 0.0, "dev": 0.0, "test": 0.0})
    e[r["split"]] += r["duration_s"] / 60
for blk in ("accepted_minutes_by_language_and_tier", "split_minutes_by_language"):
    summ[blk] = {l: {k: round(v, 1) for k, v in d.items()} for l, d in summ[blk].items()}

present = Counter(k for r in allr for k in r)
fill = {k: round(sum(r.get(k) not in (None, "", [], {}) for r in allr) / len(allr), 3) for k in present}
schema = {k: {"group": G[g], "type_or_unit": t, "produced_by": st, "meaning": m, "fill_rate_all_rows": fill.get(k)}
          for k, (g, t, st, m) in S.items()}
summ["undocumented_fields"] = sorted(set(present) - set(S))
summ["documented_but_missing_fields"] = sorted(set(S) - set(present))
json.dump(summ, open(OUT / "dataset_summary.json", "w"), indent=1, ensure_ascii=False)
json.dump(schema, open(OUT / "metadata_schema.json", "w"), indent=1, ensure_ascii=False)

old = (OUT / "FIELDS.md").read_text(encoding="utf-8")
score_part = old.split("\n## Every field")[0].rstrip()
lines = [score_part, "", "## Every field (generated by scripts/stage7_metadata.py; fill rate = share of all 2,635 rows with a value)", ""]
for gi, gname in enumerate(G):
    lines += [f"### {gname}", "", "| Field | Type / unit | Made by | Fill | Meaning |", "|---|---|---|---|---|"]
    for k, (g, t, st, m) in S.items():
        if g == gi:
            lines.append(f"| `{k}` | {t} | {st} | {fill.get(k, 0)*100:.0f}% | {m} |")
    lines.append("")
lines += ["## How to use", "", "- Training set: `decision == ACCEPT`; strictest: `tier == A`.",
          "- Use `split` for train/dev/test: it is by recording, so no voice or conversation is in two splits.",
          "- Verify files: `sha1(audio_path) == audio_sha1`.",
          "- `speaker_id` is unique within a recording only.", ""]
(OUT / "FIELDS.md").write_text("\n".join(lines), encoding="utf-8")

print(f"clips {summ['clips']} | minutes {summ['minutes']} | speakers {summ['speakers']} | recordings {summ['recordings']}")
print("audio fingerprints:", sum(1 for r in allr if r["audio_sha1"]), "clips hashed;", sum(1 for r in allr if r.get("audio_path") and not r["audio_sha1"]), "missing files")
print("split by recording -> recordings", dict(summ["recordings_by_split"]))
for l, d in summ["split_minutes_by_language"].items():
    t = sum(d.values())
    print(f"  {l}: train {d['train']} / dev {d['dev']} / test {d['test']} min  ({d['dev']/t*100:.0f}% dev, {d['test']/t*100:.0f}% test)")
print(f"duplicate sentences across recordings: {len(dups)}; crossing splits: {len(cross_split)}")
print("undocumented fields:", summ["undocumented_fields"], "| documented but absent:", summ["documented_but_missing_fields"])
print("lowest fill rates:", sorted(((v, k) for k, v in fill.items()))[:8])


EXP = OUT / "exports"
for sub in ("nemo", "kaldi"):
    (EXP / sub).mkdir(parents=True, exist_ok=True)
for sp in ("train", "dev", "test"):
    sel = [r for r in acc if r["split"] == sp]
    for name, subset in (("all", sel), ("tierA", [r for r in sel if r["tier"] == "A"])):
        with open(EXP / "nemo" / f"{sp}_{name}_manifest.json", "w", encoding="utf-8") as fh:
            for r in subset:
                fh.write(json.dumps({"audio_filepath": r["audio_path"], "duration": r["duration_s"], "text": r["text"],
                                     "lang": r["primary_language"] or r["language"], "speaker": r["speaker_id"],
                                     "tier": r["tier"], "seg_id": r["seg_id"]}, ensure_ascii=False) + "\n")
    kd = EXP / "kaldi" / sp
    kd.mkdir(exist_ok=True)
    utt = sorted(((f"{r['speaker_id']}-{r['seg_id']}", r) for r in sel), key=lambda t: t[0])
    s2u = defaultdict(list)
    with open(kd / "wav.scp", "w") as a, open(kd / "text", "w", encoding="utf-8") as b, open(kd / "utt2spk", "w") as c, \
            open(kd / "utt2lang", "w") as d, open(kd / "utt2dur", "w") as e:
        for u, r in utt:
            a.write(f"{u} {r['audio_path']}\n")
            b.write(f"{u} {' '.join(r['text'].split())}\n")
            c.write(f"{u} {r['speaker_id']}\n")
            d.write(f"{u} {r['primary_language'] or r['language']}\n")
            e.write(f"{u} {r['duration_s']}\n")
            s2u[r["speaker_id"]].append(u)
    with open(kd / "spk2utt", "w") as f:
        for k in sorted(s2u):
            f.write(f"{k} {' '.join(s2u[k])}\n")
(EXP / "README.txt").write_text(
    "Training-ready exports of the ACCEPTED clips (paths are relative to the dataset root).\n"
    "nemo/<split>_all_manifest.json   NVIDIA NeMo manifest (JSON lines: audio_filepath, duration, text, lang, speaker)\n"
    "nemo/<split>_tierA_manifest.json same, only tier A (an independent model confirmed the text)\n"
    "kaldi/<split>/                   wav.scp, text, utt2spk, spk2utt, utt2lang, utt2dur (utterance ids = <speaker>-<seg_id>, sorted)\n"
    "Splits are by recording: no voice or conversation appears in two splits.\n")


def _fail(r):
    a = r.get("skel_cer_vs_ic")
    c = r.get("_calp")
    out = []
    if a is not None and c:
        out.append(a > c or bool(r.get("possible_missing_words")) or (r.get("min_word_fit") is not None and r["min_word_fit"] < -8))
    return out[0] if out else None


cal = json.load(open(OUT / "calibration.json"))
for r in allr:
    r["_calp"] = cal.get(f"{r['language']}_{r.get('speech_kind')}", {}).get("ic_skel_p95")
bys = defaultdict(list)
for r in allr:
    if r.get("snr_db") is not None and _fail(r) is not None and r["snr_method"] == "pauses":
        bys[r["speaker_id"]].append(r)
strata = []
for k, rs in bys.items():
    if len(rs) < 6:
        continue
    med = float(np.median([x["snr_db"] for x in rs]))
    lo = [_fail(x) for x in rs if x["snr_db"] < med - 3]
    hi = [_fail(x) for x in rs if x["snr_db"] >= med]
    if lo and hi:
        strata.append((sum(lo), len(lo), sum(hi), len(hi)))
num = sum(a * n0 / (n1 + n0) for a, n1, c, n0 in strata)
den = sum(c * n1 / (n1 + n0) for a, n1, c, n0 in strata)
snrs = [r["snr_db"] for r in allr if r.get("snr_db") is not None]
summ_snr = {"clips_with_snr": len(snrs), "method_counts": dict(Counter(r["snr_method"] for r in allr)),
            "median_db": round(float(np.median(snrs)), 1), "p10_db": round(float(np.percentile(snrs, 10)), 1),
            "share_below_10db": round(float(np.mean(np.array(snrs) < 10)), 3),
            "noisy_vs_same_speaker_test": {"speakers": len(strata), "noisy_clips": sum(t[1] for t in strata),
                                           "fail_rate_noisy": round(sum(t[0] for t in strata) / max(sum(t[1] for t in strata), 1), 3),
                                           "fail_rate_quieter_half": round(sum(t[2] for t in strata) / max(sum(t[3] for t in strata), 1), 3),
                                           "risk_ratio_mh": round(num / den, 2) if den else None,
                                           "definition": "within each speaker: clips >= 3 dB below the speaker's median SNR vs clips at/above median; failure = IndicConformer disagreement / missing word / low-fit word"}}
d = json.load(open(OUT / "dataset_summary.json"))
d["snr"] = summ_snr
json.dump(d, open(OUT / "dataset_summary.json", "w"), indent=1, ensure_ascii=False)
for r in allr:
    r.pop("_calp", None)
print("SNR:", {k: v for k, v in summ_snr.items() if k != "noisy_vs_same_speaker_test"})
print("noisier clips vs same speaker:", summ_snr["noisy_vs_same_speaker_test"])
for sp in ("train", "dev", "test"):
    print(f"export {sp}: nemo all {sum(1 for _ in open(EXP / 'nemo' / f'{sp}_all_manifest.json'))} | tierA {sum(1 for _ in open(EXP / 'nemo' / f'{sp}_tierA_manifest.json'))} | kaldi utts {sum(1 for _ in open(EXP / 'kaldi' / sp / 'text'))}")
