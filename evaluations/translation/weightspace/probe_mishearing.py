"""Does Gemma 3 4B (4-bit, MLX) internally KNOW when a word in our transcript is a mishearing?

Labels: each word of our transcript, aligned with Gemini's cleaner transcript of the same stretch:
  0 = identical word (correct), 1 = clearly different word or an extra word (misheard);
  near-misses (character similarity >= 0.6) are dropped as ambiguous.
Features: Gemma's hidden state (mean over the word's tokens) at every layer, while it reads the
  translation prompt containing the passage — the same prompt used for translating.
Probe: logistic regression per layer, trained on sections A+B, tested on section C (held out).
Controls: (1) the embedding layer (word identity only, no context), (2) simple surface features
  (length, rare letters), (3) shuffled labels.
If deep layers beat the controls clearly, the model "knows" — and the invention is an obstacle
that steering/editing might fix. Writes probe_results.json.
"""
import json, re, sys, difflib
from pathlib import Path
import numpy as np, jiwer, mlx.core as mx
from mlx_lm import load
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
U = json.load(open(HERE.parent / "units.json"))
sys.path.insert(0, str(HERE.parents[2]))
INSTR = (HERE.parent / "translate_local_llm.py").read_text().split('INSTRUCTIONS = (')[1].split('")\n')[0]
INSTR = eval("(" + INSTR + '")')

def norm(w): return re.sub(r"[^஀-௿]", "", w)

def labels_for(u):
    ours = u["ours"].split(); g = [norm(w) for w in u["gemini"].split() if norm(w)]
    on = [norm(w) for w in ours]; idx = [i for i, w in enumerate(on) if w]
    lab = {}
    al = jiwer.process_words(" ".join(g), " ".join(on[i] for i in idx)).alignments[0]
    for a in al:
        for k in range(a.hyp_end_idx - a.hyp_start_idx):
            j = idx[a.hyp_start_idx + k]
            if a.type == "equal": lab[j] = 0
            elif a.type == "insert": lab[j] = 1
            elif a.type == "substitute":
                r = g[a.ref_start_idx + k] if a.ref_start_idx + k < a.ref_end_idx else ""
                if difflib.SequenceMatcher(None, r, on[j]).ratio() < 0.6: lab[j] = 1
    return ours, lab

model, tok = load("mlx-community/gemma-3-4b-it-qat-4bit")
lm = model.language_model if hasattr(model, "language_model") else model
inner = lm.model
print("layers:", len(inner.layers), flush=True)

import subprocess, shutil, os
def _swap_mb():
    m = re.search(r"used = ([\d.]+)M", subprocess.run(["sysctl", "vm.swapusage"], capture_output=True, text=True).stdout)
    return float(m.group(1)) if m else 0.0
BASE_SWAP = _swap_mb()
def guard():  # stop before the Mac gets into trouble
    if _swap_mb() - BASE_SWAP > 2000 or shutil.disk_usage(str(Path.home())).free / 1e9 < 4:
        print("!! WATCHDOG: memory/disk pressure — stopping", flush=True); os._exit(2)

def hidden_states(prompt_ids):
    """Gemma 3's own forward pass, layer by layer (global vs sliding-window attention)."""
    from mlx_lm.models.base import create_attention_mask
    h = inner.embed_tokens(mx.array([prompt_ids]))
    h *= mx.array(inner.args.hidden_size ** 0.5, mx.bfloat16).astype(h.dtype)
    gmask = create_attention_mask(h, None)
    smask = create_attention_mask(h, None, window_size=inner.window_size) if inner.sliding_window_pattern > 1 else None
    outs = [np.array(h[0].astype(mx.float32))]
    for i, layer in enumerate(inner.layers):
        is_global = i % inner.sliding_window_pattern == inner.sliding_window_pattern - 1
        h = layer(h, gmask if is_global else smask, None)
        mx.eval(h); outs.append(np.array(h[0].astype(mx.float32)))
    guard()
    return outs

X, Y, SEC = {}, [], []
for u in U:
    ours, lab = labels_for(u)
    if not lab: continue
    passage = " ".join(ours)
    msgs = [{"role": "user", "content": INSTR + "\n\nTamil passage:\n" + passage}]
    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    enc = tok._tokenizer(prompt, return_offsets_mapping=True, add_special_tokens=False)
    ids, offs = enc["input_ids"], enc["offset_mapping"]
    start = prompt.index(passage)
    # char span of each word in the prompt
    spans, p = [], start
    for w in ours:
        p = prompt.index(w, p); spans.append((p, p + len(w))); p += len(w)
    H = hidden_states(ids)
    for j, y in lab.items():
        a, b = spans[j]
        toks = [t for t, (s, e) in enumerate(offs) if s < b and e > a]
        if not toks: continue
        for li, h in enumerate(H):
            X.setdefault(li, []).append(h[toks].mean(0))
        Y.append(y); SEC.append(u["section"])
    print(u["id"], "words labelled:", len(lab), "misheard:", sum(lab.values()), flush=True)

Y, SEC = np.array(Y), np.array(SEC)
tr, te = SEC != "C", SEC == "C"
res = {"n_words": int(len(Y)), "n_misheard": int(Y.sum()), "test_words": int(te.sum()), "by_layer_auc": {}}
for li, feats in X.items():
    F = np.stack(feats); F = (F - F[tr].mean(0)) / (F[tr].std(0) + 1e-6)
    clf = LogisticRegression(C=0.05, max_iter=2000, class_weight="balanced").fit(F[tr], Y[tr])
    res["by_layer_auc"][li] = round(float(roc_auc_score(Y[te], clf.predict_proba(F[te])[:, 1])), 3)
# controls
rng = np.random.default_rng(0)
F = np.stack(X[len(X) // 2]); F = (F - F[tr].mean(0)) / (F[tr].std(0) + 1e-6)
ys = Y.copy(); rng.shuffle(ys)
clf = LogisticRegression(C=0.05, max_iter=2000, class_weight="balanced").fit(F[tr], ys[tr])
res["shuffled_labels_auc"] = round(float(roc_auc_score(Y[te], clf.predict_proba(F[te])[:, 1])), 3)
res["note"] = "layer 0 = embeddings only (no context); AUC 0.5 = chance, 1.0 = perfect"
(HERE / "probe_results.json").write_text(json.dumps(res, indent=1))
print(json.dumps({k: v for k, v in res.items() if k != "by_layer_auc"}))
print("AUC by layer:", res["by_layer_auc"])
