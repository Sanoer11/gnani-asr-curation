"""Measure Prisma's speaker-diarization error on MONO audio using the stereo files as free ground truth.
Each stereo channel holds one person, so mixing the two channels to mono and diarizing it can be scored
against who actually spoke on which channel.
  python stage1_segmentation/der_stereo.py submit   (paid, about 67 min of audio)
  python stage1_segmentation/der_stereo.py fetch
  python stage1_segmentation/der_stereo.py score    (free)
Reference per 10 ms frame: channel c is speaking if Silero says speech on c AND c is within 10 dB of the loudest
channel (removes crosstalk/bleed). Standard DER = (missed + false alarm + speaker confusion) / reference speech,
best one-to-one speaker mapping, reported with no collar and with the common 0.25 s collar."""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "core"))
import itertools, json, os, subprocess, sys, time
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
import soundfile as sf

FILES = ["audio_024", "audio_034", "audio_038", "audio_042", "audio_043"]
AUDIO = Path("data/combined_audio")
OUT = Path("outputs/der_stereo")
ENC = OUT / "encoded"
BASE = "https://api.vachana.ai/stt/v3/batch/jobs"
CFG = {"model": "prisma-v3.0", "language_code": "indic-auto", "mode": "transcribe",
       "format": "codemix", "with_diarization": True, "num_speakers": 4}
STEP = 0.01


def api():
    import requests
    from dotenv import load_dotenv
    load_dotenv()
    return requests, {"X-API-Key-ID": os.environ["GNANI_API_KEY"]}


def submit():
    requests, H = api()
    ENC.mkdir(parents=True, exist_ok=True)
    encs, total = [], 0.0
    for f in FILES:
        enc = ENC / f"{f}_mono_mix.ogg"
        if not enc.exists():
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(AUDIO / f"{f}.wav"), "-ac", "1", "-ar", "16000",
                            "-c:a", "libopus", "-b:a", "24k", str(enc)], check=True)
        total += sf.info(str(AUDIO / f"{f}.wav")).duration
        encs.append(enc)
    print(f"{len(encs)} files, {total / 60:.1f} min of audio, about Rs {total / 60 * 0.33:.0f}")
    handles = [("files", (e.name, e.open("rb"), "audio/ogg")) for e in encs]
    r = requests.post(BASE, headers=H, timeout=900, files=[("config", (None, json.dumps(CFG), "application/json"))] + handles)
    for _, (_, fh, _) in handles:
        fh.close()
    print("create:", r.status_code, r.text[:300])
    r.raise_for_status()
    job = r.json()["job_id"]
    (OUT / "job_id.txt").write_text(job)
    print("start:", requests.post(f"{BASE}/{job}/start", headers=H, timeout=60).status_code)
    t0 = time.time()
    while True:
        st = requests.get(f"{BASE}/{job}", headers=H, timeout=60).json().get("status")
        print(f"{time.time() - t0:5.0f}s status={st}")
        if st in ("COMPLETED", "PARTIAL_FAILURE", "FAILED", "START_FAILED", "CANCELLED"):
            break
        time.sleep(20)
    fetch()


def fetch():
    requests, H = api()
    job = (OUT / "job_id.txt").read_text().strip()
    resp = requests.get(f"{BASE}/{job}/files", headers=H, timeout=60)
    body = resp.json()
    items = body.get("data", []) if isinstance(body, dict) else body
    print(f"job {job}: files listing HTTP {resp.status_code}, {len(items)} items")
    if not items:
        print(json.dumps(body, ensure_ascii=False)[:1500])
    for it in items:
        if not it.get("transcript_url"):
            print("no url:", it.get("file_name"), it.get("status"), it.get("error"))
            continue
        doc = requests.get(it["transcript_url"], timeout=120).json()
        name = Path(doc.get("original_path", it.get("file_name"))).stem.replace("_mono_mix", "")
        (OUT / f"{name}_mono_mix_transcript.json").write_text(json.dumps(doc, ensure_ascii=False, indent=1))
        print(f"saved {name}: {len(doc.get('segments', []))} segments, speakers {dict(Counter(s.get('speaker_id') for s in doc.get('segments', [])))}")


def reference(f):
    x, sr = sf.read(str(AUDIO / f"{f}.wav"), always_2d=True)
    n = int(len(x) / sr / STEP)
    hop = int(sr * STEP)
    db = np.stack([10 * np.log10(np.mean(x[:n * hop, c].reshape(n, hop) ** 2, axis=1) + 1e-12) for c in range(2)])
    act = []
    for c in range(2):
        p = np.load(f"outputs/pipeline/vad/{f}_ch{c}.npz")["probs"].astype(float)
        idx = np.minimum((np.arange(n) * STEP / 0.032).astype(int), len(p) - 1)
        act.append(p[idx] > 0.5)
    act = np.stack(act)
    loud = db >= db.max(axis=0, keepdims=True) - 10
    return act & loud, n


def hyp_frames(segs, n, key):
    spk = sorted({s[key] for s in segs})
    h = np.zeros((len(spk), n), bool)
    for s in segs:
        a, b = int(float(s["start_time"]) / STEP), int(float(s["end_time"]) / STEP)
        h[spk.index(s[key]), max(a, 0):min(b, n)] = True
    return h, spk


def der(ref, hyp, collar=0.0):
    n = ref.shape[1]
    mask = np.ones(n, bool)
    if collar:
        c = int(collar / STEP)
        r_any = ref.any(axis=0)
        for i in range(ref.shape[0]):
            d = np.flatnonzero(np.diff(ref[i].astype(int)))
            for e in d:
                mask[max(0, e - c):e + c + 1] = False
    best = None
    k = hyp.shape[0]
    for perm in itertools.permutations(range(max(k, 2)), 2):
        m = {perm[0]: 0, perm[1]: 1}
        hits = sum((hyp[h] & ref[r] & mask).sum() for h, r in m.items() if h < k)
        if best is None or hits > best[0]:
            best = (hits, m)
    rn, hn = ref[:, mask].sum(axis=0), hyp[:, mask].sum(axis=0)
    total = rn.sum()
    miss = np.maximum(rn - hn, 0).sum()
    fa = np.maximum(hn - rn, 0).sum()
    conf = np.minimum(rn, hn).sum() - best[0]
    return {"ref_speech_min": round(total * STEP / 60, 2), "missed": miss / total, "false_alarm": fa / total,
            "confusion": conf / total, "DER": (miss + fa + conf) / total, "mapping": {int(a): b for a, b in best[1].items()}}


def purity(segs, ref):
    pure = mixed = 0
    mixed_s = 0.0
    for s in segs:
        a, b = int(float(s["start_time"]) / STEP), int(float(s["end_time"]) / STEP)
        r = ref[:, a:b]
        tot = r.any(axis=0).sum()
        if tot == 0:
            continue
        dom = r.sum(axis=1).max() / max(r.sum(), 1)
        other = r.sum(axis=1).min()
        if other * STEP >= 0.5 and dom < 0.9:
            mixed += 1
            mixed_s += (b - a) * STEP
        else:
            pure += 1
    return pure, mixed, mixed_s


def score():
    res, agg = {}, defaultdict(float)
    print(f"{'file':10s} {'speech':>7s} {'DER':>6s} {'miss':>6s} {'FA':>6s} {'conf':>6s} | {'DER@0.25':>8s} {'conf@0.25':>9s} | segs  2-person segs  overlap%")
    for f in FILES:
        p = OUT / f"{f}_mono_mix_transcript.json"
        if not p.exists():
            print(f"{f}: no result yet")
            continue
        segs = json.load(open(p))["segments"]
        ref, n = reference(f)
        hyp, spk = hyp_frames(segs, n, "speaker_id")
        d0, d25 = der(ref, hyp), der(ref, hyp, 0.25)
        pure, mixed, mixed_s = purity(segs, ref)
        ov = (ref.sum(axis=0) == 2).sum() / max(ref.any(axis=0).sum(), 1)
        res[f] = {"no_collar": d0, "collar_0.25s": d25, "prisma_speakers": len(spk), "segments": len(segs),
                  "segments_with_two_people": mixed, "two_people_seconds": round(mixed_s, 1), "reference_overlap_frac": round(float(ov), 3)}
        for k in ("missed", "false_alarm", "confusion", "DER"):
            agg[k + "0"] += d0[k] * d0["ref_speech_min"]
            agg[k + "25"] += d25[k] * d25["ref_speech_min"]
        agg["m0"] += d0["ref_speech_min"]; agg["m25"] += d25["ref_speech_min"]
        agg["segs"] += len(segs); agg["mixed"] += mixed
        print(f"{f:10s} {d0['ref_speech_min']:6.1f}m {d0['DER']*100:5.1f}% {d0['missed']*100:5.1f}% {d0['false_alarm']*100:5.1f}% {d0['confusion']*100:5.1f}% | "
              f"{d25['DER']*100:7.1f}% {d25['confusion']*100:8.1f}% | {len(segs):4d}  {mixed:4d}           {ov*100:4.1f}  (Prisma found {len(spk)} speakers)")
    if agg["m0"]:
        tot = {k: round(agg[k + "0"] / agg["m0"], 4) for k in ("missed", "false_alarm", "confusion", "DER")}
        tot25 = {k: round(agg[k + "25"] / agg["m25"], 4) for k in ("missed", "false_alarm", "confusion", "DER")}
        print(f"\nALL (time-weighted): DER {tot['DER']*100:.1f}% (miss {tot['missed']*100:.1f}, FA {tot['false_alarm']*100:.1f}, confusion {tot['confusion']*100:.1f}) | "
              f"collar 0.25 s: DER {tot25['DER']*100:.1f}%, confusion {tot25['confusion']*100:.1f}% | segments with two people: {int(agg['mixed'])}/{int(agg['segs'])}")
        json.dump({"method": __doc__, "per_file": res, "all_no_collar": tot, "all_collar_0.25s": tot25,
                   "segments_with_two_people": [int(agg["mixed"]), int(agg["segs"])]},
                  open("outputs/final/diarization_der.json", "w"), indent=1)


if __name__ == "__main__":
    {"submit": submit, "fetch": fetch, "score": score}[sys.argv[1]]()
