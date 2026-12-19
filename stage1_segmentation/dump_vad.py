import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "core"))
import json
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
from silero_vad import load_silero_vad, get_speech_timestamps
from common import load16

AUDIO = Path("data/combined_audio")
OUT = Path("outputs/pipeline/vad")
OUT.mkdir(parents=True, exist_ok=True)
vad = load_silero_vad(onnx=True)
index = {}
for p in sorted(AUDIO.glob("*.wav")):
    info = sf.info(str(p))
    for ch in range(info.channels):
        key = f"{p.stem}_ch{ch}"
        x = load16(p, ch)
        t = torch.from_numpy(x.copy())
        r300 = [(round(s["start"], 3), round(s["end"], 3)) for s in get_speech_timestamps(t, vad, sampling_rate=16000, return_seconds=True, min_silence_duration_ms=300)]
        r100 = [(round(s["start"], 3), round(s["end"], 3)) for s in get_speech_timestamps(t, vad, sampling_rate=16000, return_seconds=True, min_silence_duration_ms=100)]
        if hasattr(vad, "audio_forward"):
            probs = vad.audio_forward(t, sr=16000).squeeze(0).numpy().astype(np.float16)
        else:
            vad.reset_states()
            pad = torch.nn.functional.pad(t, (0, (-len(t)) % 512))
            probs = np.array([float(vad(pad[i:i + 512], 16000)) for i in range(0, len(pad), 512)], dtype=np.float16)
        vad.reset_states()
        np.savez_compressed(OUT / f"{key}.npz", probs=probs)
        index[key] = {"dur_s": round(len(x) / 16000, 3), "frame_s": 512 / 16000, "regions_300ms": r300, "regions_100ms": r100}
        print(f"{key}: {len(r300)} regions, {sum(e - s for s, e in r300) / 60:.1f} min speech, {len(probs)} prob frames")
(OUT / "index.json").write_text(json.dumps(index))
print("done ->", OUT)
