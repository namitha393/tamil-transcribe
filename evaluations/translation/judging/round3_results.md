# Round 3 — small local LLMs (4-bit, offline) vs anchors; blind; 16 units, all from OUR transcript

| System | Runs | Meaning | Fluency | Terms | Invented | Secs/paragraph | Peak memory |
|---|---|--:|--:|--:|--:|--:|--:|
| Cloud LLM, whole paragraph (anchor) | cloud | **4.38** | 3.94 | 4.60 | 0/16 | — | — |
| Sarvam-Translate 4B, 4-bit | offline | **2.62** | 2.19 | 2.13 | 0/16 | 4.0 | 3.49 GB |
| Sarvam-Translate cloud API (anchor) | cloud | **2.62** | 2.19 | 2.13 | 0/16 | — | — |
| Qwen3.5 4B, 4-bit | offline | **2.31** | 2.75 | 2.27 | 7/16 | 4.7 | 4.14 GB |
| Gemma 3 4B, 4-bit | offline | **2.31** | 3.38 | 2.00 | 9/16 | 5.0 | 4.03 GB |

Judges' notes, lowest-meaning paragraphs per local model:
- **Gemma 3 4B, 4-bit**: B2: Postcode point lost; invents 'don't go to city'; B6: Fabricated seventh-house content; preamble; A2: Preamble; 'karpam imagination', thoughts erased; mostly wrong
- **Qwen3.5 4B, 4-bit**: A2: Mother right; navel cord, father errors; mute garbled; A3: 'Sireethan's mother's place' for prison; sun dasa garbled; A5: Partial refund, wrong numbers (16/17); womb deduction partially
- **Sarvam-Translate 4B, 4-bit**: A2: Thailand, horoscope removed; core womb-Moon logic garbled; A5: Pension, ten-year pension; garbled throughout; B2: Kilpauk as 'looking down', 'muscle'; wordplay lost
