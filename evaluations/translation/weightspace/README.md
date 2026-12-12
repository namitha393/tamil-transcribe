# Can weight-space methods fix the small offline translators? — diagnosis

**Question.** Gemma 3 4B (4-bit) invents content in 9 of 16 paragraphs when translating our
noisy transcript. Following *Sparks of Weight-Space Programming* (edits remove obstacles but don't
add missing abilities), we first test: **does the model internally know a word is misheard and
invent anyway (an obstacle → editable), or does it not know (missing ability → needs training)?**

**Method** — `probe_mishearing.py`
- Labels: each word of our transcript aligned with Gemini's transcript of the same stretch:
  correct (identical) vs misheard (clearly different / extra word); near-misses dropped.
  1,015 words, 248 misheard.
- Gemma 3 4B (4-bit, MLX) reads the exact translation prompt; we take its internal state for each
  word at every layer (34 layers) and train a simple linear detector on sections A+B, testing on
  section C (330 held-out words).

**Result** (`probe_results.json`; AUC: 0.5 = chance, 1.0 = perfect)

| Signal used | AUC |
|---|--:|
| shuffled labels (sanity check) | 0.49 |
| layer 0 — the words alone, no context | 0.57 |
| **middle–late layers (best: layer 22)** | **0.72** |
| final layers | 0.66 |

**Reading:** the model's middle layers carry a **real but weak** sense that a word doesn't fit
(0.72 vs 0.57 without context) — partial knowledge. It fades in the last layers, which fits the
behaviour: the signal is there but doesn't reach the output, so the model writes a fluent guess.
Caveat: labels are noisy (Gemini isn't perfect; some differences are subtle), which caps the AUC.

**Implication:** a steering/editing experiment could plausibly make the model flag *some* garbled
words as `[unclear]` instead of inventing — but the detection is too weak to make it reliable or to
lift meaning from ~2.3 to the cloud LLM's ~4. Teaching it the domain (fine-tuning) remains the
real fix. Next experiment if pursued: amplify the layer-22 "misheard" direction on flagged words
during translation, re-score blind (invention rate, meaning).

## Steering test — `steer_translate.py` (round 4, blind)

The detector's direction (trained on sections A+B) was amplified on the words it flagged
(311 words) while Gemma read each passage; generation untouched. Same engine (MLX), same prompt.

| System | Meaning | Fluency | Invented | [unclear] markers | Meaning, held-out section C |
|---|--:|--:|--:|--:|--:|
| Cloud LLM (anchor) | **4.25** | 4.00 | 0/16 | 31 | 4.00 |
| Gemma 3 4B, no steering | 2.25 | 2.94 | 11/16 | 13 | 2.40 |
| Gemma 3 4B, steering ×4 | 2.25 | 3.00 | 11/16 | 13 | 2.40 |
| Gemma 3 4B, steering ×8 | 2.19 | 3.00 | 10/16 | 10 | 2.40 |

**Result: no effect.** Steering changed the wording (11 of 16 translations differ) but not the
quality: meaning, invention and `[unclear]` use are unchanged within noise. The weak "misheard"
signal can be pushed, but the model has no reliable way to act on it — consistent with the Sparks
finding that edits remove obstacles but cannot add missing ability. The gap to the cloud LLM
(understanding spoken Tamil + astrology) needs **training** (e.g. distillation fine-tuning), not
editing. Memory note: the first attempt tripped the watchdog; the final run processes one layer
at a time with a capped MLX cache.
