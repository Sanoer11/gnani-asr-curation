import os, re
import numpy as np
import torch
import torch.jit._serialization as _jit_ser
import torch.nn.functional as F
from dotenv import load_dotenv
from transformers import AutoModel

torch.jit.load = _jit_ser.load
load_dotenv()
REPO = "ai4bharat/indic-conformer-600m-multilingual"
PUNCT = re.compile(r"[.,?!।॥;:\"'()\[\]\-–—…]")


class Scorer:
    def __init__(self):
        self.m = AutoModel.from_pretrained(REPO, trust_remote_code=True, token=os.environ.get("HF_TOKEN"))
        self.blank = self.m.config.BLANK_ID
        self.pieces = {}

    def logprobs(self, x):
        wav = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).unsqueeze(0)
        enc, lens = self.m.encode(wav)
        return enc, lens

    def lang_lp(self, enc, lens, lang):
        lp = self.m.models["ctc_decoder"].run(["logprobs"], {"encoder_output": enc})[0]
        lp = torch.from_numpy(lp[:, :, self.m.language_masks[lang]]).log_softmax(dim=-1)[0]
        return lp[: int(lens[0])]

    def greedy(self, lp, lang):
        idx = torch.unique_consecutive(lp.argmax(-1))
        return "".join(self.m.vocab[lang][i] for i in idx.tolist() if i != self.blank).replace("▁", " ").strip()

    def tokenize(self, text, lang):
        if lang not in self.pieces:
            v = self.m.vocab[lang]
            self.pieces[lang] = ({p: i for i, p in enumerate(v) if i != self.blank and p}, max(len(p) for p in v if p))
        table, mx = self.pieces[lang]
        words = [w for w in PUNCT.sub(" ", text).split()]
        native = [w for w in words if not re.search(r"[A-Za-z]", w)]
        latin = len(words) - len(native)
        s = "▁" + "▁".join(native)
        ids, spans, i, unk = [], [], 0, 0
        word_id = -1
        while i < len(s):
            if s[i] == "▁":
                word_id += 1
            for L in range(min(mx, len(s) - i), 0, -1):
                if s[i:i + L] in table:
                    ids.append(table[s[i:i + L]])
                    spans.append(word_id)
                    i += L
                    break
            else:
                unk += 1
                i += 1
        return ids, spans, native, latin, unk

    def score(self, lp, ids):
        T = lp.shape[0]
        if not ids or T < len(ids):
            return None
        tgt = torch.tensor([ids])
        nll = F.ctc_loss(lp.unsqueeze(1), tgt, torch.tensor([T]), torch.tensor([len(ids)]), blank=self.blank,
                         reduction="sum", zero_infinity=True).item()
        best = -lp.max(-1).values.sum().item()
        return (nll - best) / T

    def align(self, lp, ids):
        lpn = lp.numpy()
        T, S = lpn.shape[0], 2 * len(ids) + 1
        ext = [self.blank if k % 2 == 0 else ids[k // 2] for k in range(S)]
        NEG = -1e9
        dp = np.full((T, S), NEG)
        bp = np.zeros((T, S), dtype=np.int8)
        dp[0, 0] = lpn[0, ext[0]]
        if S > 1:
            dp[0, 1] = lpn[0, ext[1]]
        for t in range(1, T):
            for s in range(S):
                c = [dp[t - 1, s], dp[t - 1, s - 1] if s >= 1 else NEG,
                     dp[t - 1, s - 2] if s >= 2 and ext[s] != self.blank and ext[s] != ext[s - 2] else NEG]
                k = int(np.argmax(c))
                dp[t, s] = c[k] + lpn[t, ext[s]]
                bp[t, s] = k
        s = S - 1 if S == 1 or dp[T - 1, S - 1] >= dp[T - 1, S - 2] else S - 2
        tok_lp = [[] for _ in ids]
        for t in range(T - 1, -1, -1):
            if ext[s] != self.blank:
                tok_lp[s // 2].append(lpn[t, ext[s]])
            s -= int(bp[t, s])
        return [float(np.mean(v)) if v else -30.0 for v in tok_lp]
