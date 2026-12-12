"""Steering test on Gemma 3 4B (4-bit, MLX): amplify the model's own 'this word is misheard'
signal while it reads the passage, and see whether it then flags words as [unclear] instead of
inventing.

1. Train the linear 'misheard' detector on the internal state after layer 22 (output index 22 in
   probe_mishearing.py), on sections A+B only.
2. For each passage: find words the detector flags (p > 0.5); during the prompt read-in, add
   alpha * (typical spread) * the detector's direction to those words' states at that layer.
   Generation itself is untouched. alpha = 0 is the same-engine baseline.
3. Translate all 16 passages for each alpha; count [unclear] markers.
  python steer_translate.py 0 4 8
"""
import json, re, sys, shutil, subprocess, os, difflib
from pathlib import Path
import numpy as np, jiwer, mlx.core as mx, mlx.nn as nn
from mlx_lm import load, generate
from mlx_lm.sample_utils import make_sampler
from mlx_lm.models.base import create_attention_mask
from sklearn.linear_model import LogisticRegression

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "out"
U = json.load(open(HERE.parent / "units.json"))
src = (HERE.parent / "translate_local_llm.py").read_text()
INSTR = eval("(" + src.split('INSTRUCTIONS = (')[1].split('")\n')[0] + '")')
LAYER_OUT = 22                 # output index used by the probe (= after transformer layer 21, 0-based)
alphas = [float(a) for a in (sys.argv[1:] or ["0", "4", "8"])]

def _swap():
    m = re.search(r"used = ([\d.]+)M", subprocess.run(["sysctl", "vm.swapusage"], capture_output=True, text=True).stdout)
    return float(m.group(1)) if m else 0.0
BASE = _swap()
def guard():
    if _swap() - BASE > 2000 or shutil.disk_usage(str(Path.home())).free / 1e9 < 4:
        print("!! WATCHDOG: memory/disk pressure — stopping", flush=True); os._exit(2)

def norm(w): return re.sub(r"[^஀-௿]", "", w)
def labels_for(u):
    ours = u["ours"].split(); g = [norm(w) for w in u["gemini"].split() if norm(w)]
    on = [norm(w) for w in ours]; idx = [i for i, w in enumerate(on) if w]; lab = {}
    for a in jiwer.process_words(" ".join(g), " ".join(on[i] for i in idx)).alignments[0]:
        for k in range(a.hyp_end_idx - a.hyp_start_idx):
            j = idx[a.hyp_start_idx + k]
            if a.type == "equal": lab[j] = 0
            elif a.type == "insert": lab[j] = 1
            elif a.type == "substitute":
                r = g[a.ref_start_idx + k] if a.ref_start_idx + k < a.ref_end_idx else ""
                if difflib.SequenceMatcher(None, r, on[j]).ratio() < 0.6: lab[j] = 1
    return ours, lab

mx.set_cache_limit(256 * 1024 ** 2)   # keep MLX's buffer cache small on this 17 GB Mac
model, tok = load("mlx-community/gemma-3-4b-it-qat-4bit")
lm = model.language_model if hasattr(model, "language_model") else model
inner = lm.model
target = inner.layers[LAYER_OUT - 1]

def prompt_for(u):
    msgs = [{"role": "user", "content": INSTR + "\n\nTamil passage:\n" + u["ours"]}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

def word_tokens(prompt, words):
    enc = tok._tokenizer(prompt, return_offsets_mapping=True, add_special_tokens=False)
    start = prompt.index(" ".join(words)); p = start; spans = []
    for w in words:
        p = prompt.index(w, p); spans.append((p, p + len(w))); p += len(w)
    return enc["input_ids"], [[t for t, (s, e) in enumerate(enc["offset_mapping"]) if s < b and e > a] for a, b in spans]

def state_at_layer(ids):
    h = inner.embed_tokens(mx.array([ids]))
    h *= mx.array(inner.args.hidden_size ** 0.5, mx.bfloat16).astype(h.dtype)
    gm = create_attention_mask(h, None)
    sm = create_attention_mask(h, None, window_size=inner.window_size) if inner.sliding_window_pattern > 1 else None
    for i, layer in enumerate(inner.layers[:LAYER_OUT]):
        g = i % inner.sliding_window_pattern == inner.sliding_window_pattern - 1
        h = layer(h, gm if g else sm, None)
        mx.eval(h)                       # one layer at a time: never hold the whole graph
    out = np.array(h[0].astype(mx.float32)); del h; mx.clear_cache(); guard()
    return out

# ---- 1. detector on sections A+B
cache = {}
Xtr, Ytr = [], []
for u in U:
    ours, lab = labels_for(u)
    ids, wt = word_tokens(prompt_for(u), ours)
    H = state_at_layer(ids)
    W = np.stack([H[t].mean(0) if t else np.zeros(H.shape[1], np.float32) for t in wt])  # one vector per word
    cache[u["id"]] = (ids, wt, W); del H
    if u["section"] in "AB":
        for j, y in lab.items():
            if wt[j]: Xtr.append(W[j]); Ytr.append(y)
Xtr, Ytr = np.stack(Xtr), np.array(Ytr)
mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
clf = LogisticRegression(C=0.05, max_iter=3000, class_weight="balanced").fit((Xtr - mu) / sd, Ytr)
d = clf.coef_[0] / sd; d_unit = d / np.linalg.norm(d)
spread = float(((Xtr @ d_unit)).std())
print(f"detector trained on {len(Ytr)} words; spread along direction {spread:.2f}", flush=True)

# ---- 2. steering wrapper around the target layer (only touches the prompt read-in)
class Steer(nn.Module):
    def __init__(self, layer):
        super().__init__(); self.layer = layer; self.delta = None
    def __call__(self, x, mask=None, cache=None):
        out = self.layer(x, mask, cache)
        if self.delta is not None and x.shape[1] > 1:
            out = out + self.delta[:, : x.shape[1]].astype(out.dtype)
            self.delta = None  # only the first (prompt) pass
        return out
steer = Steer(target); inner.layers[LAYER_OUT - 1] = steer
sampler = make_sampler(0.0)

for alpha in alphas:
    tag = "gemma3-4b-4bit-mlx-baseline" if alpha == 0 else f"gemma3-4b-4bit-mlx-steer{int(alpha)}"
    res, flagged_total = {}, 0
    for u in U:
        ids, wt, F = cache[u["id"]]
        p = clf.predict_proba((F - mu) / sd)[:, 1]
        flag = [j for j in range(len(wt)) if wt[j] and p[j] > 0.5]
        flagged_total += len(flag)
        delta = np.zeros((1, len(ids), F.shape[1]), np.float32)
        for j in flag:
            delta[0, wt[j]] += alpha * spread * d_unit
        steer.delta = mx.array(delta) if alpha else None
        txt = generate(model, tok, prompt=ids, max_tokens=1000, sampler=sampler, prefill_step_size=8192)
        res[u["id"]] = txt.strip(); steer.delta = None; mx.clear_cache(); guard()
        print(f"{tag} {u['id']} flagged {len(flag)} words, [unclear] x{txt.count('[unclear')}", flush=True)
    (OUT / f"{tag}-paragraph__ours.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    n_unc = sum(t.count("[unclear") for t in res.values())
    print(f"SUMMARY {tag}: flagged words {flagged_total}, [unclear] markers {n_unc}", flush=True)
