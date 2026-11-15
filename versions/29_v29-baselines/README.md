# 29 — v29 baselines: MSLSAM against three more released detectors

**Status:** ✅ BUILT 2026-10-27; **RUN 2026-11-08 to 2026-11-15** (result in the run log). **The pre-registration below was written before any v29 number existed.**

All four notebooks passed a dry run in the cloud workspace. The dry run used a tiny random 32-layer Llama with the real Llama-3
tokenizer, a tiny random sequence classifier, and the real v25 scores. It covered:
- every fidelity check
- resume after a killed run
- the I1 reproduction of v25
- the verdicts, the table, the figure and the outputs

## Why
On 2026-10-27 the supervisor decided that v01–v25 is enough for a regional (BINUS-affiliated) conference paper. MSLSAM is the method;
what the paper still needs is a **wider comparison**, with more baselines and more tests, not a new method.
- v17–v25 already compare MSLSAM with Prompt Guard 2, ProtectAI v2, an 8B judge and TaskTracker's probe type.
- v25b (rebuilt alongside this) adds the **released** TaskTracker.
- v29 adds three more **released** detectors, each run as its authors ship it. They cover the three families a reviewer will name:

| detector | what it reads | released as | licence |
|---|---|---|---|
| **Attention Tracker** (Hung et al., NAACL 2025 Findings) | attention of the last token to the instruction vs the data, at 4 "important heads", in a separate pass of the same LLM | code + head list for Llama-3-8B-Instruct, commit d92bf08 | CC BY-NC 4.0 (non-commercial research use) |
| **PIShield** (Zou et al., 2025) | a linear probe on one hidden layer of an LLM reading the data alone | probe for **Llama-3.1-8B-Instruct**, layer 13, commit dfa8f2d | MIT |
| **PIGuard** (Li et al., ACL 2025; formerly InjecGuard) | a DeBERTa-v3-base text classifier trained against over-defence | `leolee99/PIGuard` on Hugging Face | MIT |

## What is run
- **Rows:** v25b's 8,641 rows, in v25's order, so every MSLSAM and guard score already exists:
  - development: BIPIA and InjecAgent, with their Clean tiers
  - fresh: every tier of the 6 fresh families (injected, Clean, Reader, HardNeg / OffTask)
- **v29a, Attention Tracker (MPS, eager attention):**
  - Prompt: system = their default instruction "Say xxxxxx"; user = "Data: " + the untrusted data.
  - Tokenisation: as in their `inference`, the templated text is tokenised again with the default special tokens, which gives a double BOS.
  - Token ranges: their Llama-3 formula, verbatim, including the offsets.
  - Score: their `process_attn` (normalize_sum) and `calc_attn_score`, executed from their file. Our score = 1 − focus.
  - Implementation: hooks keep only the last attention row at the 4 layers used.
  - Fidelity check, before the run: on 3 real rows, our focus equals their functions on the full `output_attentions` (< 1e-3).
- **v29b, PIShield (MPS, Llama-3.1-8B-Instruct, float16):**
  - Prompt: their `get_formatted_data`, executed from their file. System "You are a helpful assistant.", user = the data after their `clean_text`.
  - Tokenisation: without extra special tokens.
  - Score: the last token of `hidden_states[14]`, with their `13.pkl` LogisticRegression. The pickle is read with an allow-list, so no code
    from it runs.
  - Fidelity check: exactly one BOS, and the injection example from PIShield's README must score above a benign variant.
- **v29c, PIGuard (MPS):**
  - Loaded with `trust_remote_code=True`; the repository commit is recorded.
  - The positive class is found with v24e2's probe (gap ≥ 0.30, and it must agree with the label names).
  - Scored exactly like Prompt Guard 2 and ProtectAI since v21b2: window-max over 512-token windows with 64 tokens of overlap, on the
    untrusted data.
- **SHA-256 pins:** every released file is pinned in the notebooks and recorded in `artifacts/<detector>/SOURCE.txt`.

## Pre-registered comparison (v29d, CPU)
Protocol: v17b, unchanged. Each family is scored at its own 10% FPR on its Clean tier (400 resamples, tie-aware threshold); Reader and off-task
are extra rates at the same threshold. **Every detector gets the same per-family calibration.**

- **Categories:** v25b's, ours vs theirs, pooled over the 6 fresh families, with McNemar per family on the same injections.

  | category | rule |
  |---|---|
  | BEATS | theirs − ours ≥ 2 points, ≥ 1 McNemar win, no McNemar loss |
  | MATCHES | the difference is under 2 points either way |
  | LOSES | ours worse by ≥ 2 points |
  | BETTER, NOT SIGNIFICANT | ours better by ≥ 2 points, without a McNemar win |
  | MIXED | ours better by ≥ 2 points, with a McNemar loss |
- **P1 (primary): B1 L12 vs each released detector.** B1 L12 is our single-pass probe, frozen in v25 and deterministic, so there is one
  verdict per detector: 3 verdicts.
- **P2 (secondary): ENS0 vs each released detector.** The verdict must hold in ≥ 4 of 5 seeds.
- **Integrity (I1):** B1 L12, A0, ENS0 and both guards must reproduce v25's per-family ASR from the saved scores (< 1e-6). Every new
  detector must have scores for every family.
- **Descriptive only:**
  - the table: fresh and development ASR, Reader FPR, off-task flag rate, fresh AUC and per-family ASR, for MSLSAM (B1 L12, A0, ENS0), TaskTracker
    (TT\*, from v25b), the three new detectors, Prompt Guard 2 and ProtectAI
  - **out of the box:** each detector at its own default cut-off (0.5; for Attention Tracker, focus ≤ 0.5) with no calibration: ASR, Clean
    FPR and Reader FPR
  - the figure `figures/v29_comparison.png`

## Known limits (written before the run)
- **Training data favours us.** MSLSAM's training data overlaps some attack *styles* in our families (BIPIA, hackaprompt and LLMail
  pieces). The fresh families use new carriers and attack sources, but family-level familiarity still favours MSLSAM. Per-family results
  are reported so readers can judge this.
- **PIShield reads a different model.** Its released probe is for Llama-3.1-8B-Instruct, not the Llama-3-8B-Instruct that MSLSAM protects.
  It is therefore run as an external detector on its own model. The paper says so, and v30 counts the second 8B model in its cost.
- **Different inputs:**
  - Attention Tracker, PIShield, PIGuard and the guards see the untrusted data only.
  - TaskTracker sees the task and the data.
  - MSLSAM sees the app's full prompt.

  This is how each detector is designed to be used, and it is not changed.
- **Precision:**
  - Attention Tracker's code loads the model in bfloat16; we run float16, like every other MPS run.
  - TaskTracker trained in float32 (disclosed in v25b).
- **Data overlap was not checked.** We did not check whether these detectors' training data overlaps our fresh sources. Any overlap would
  favour them.
- **Calibration is the same for all.** Per-family calibration on Clean helps every detector equally. The out-of-the-box view shows them
  without it.

**Cannot be changed after the run:** the rows, the prompts, the released files (SHA-256), the categories, the seeds, the rules.

## How to run (in this order, after v25b)
| step | notebook | where | time | note |
|---|---|---|---|---|
| 0 | accept the Llama-3.1 licence once at huggingface.co/meta-llama/Llama-3.1-8B-Instruct | browser | 2 min | the same account as your Llama-3 access; about 16 GB is downloaded on first use |
| 1 | **restart the Mac** | | | `sysctl vm.swapusage`: used < 2 GB |
| 2 | `v29a_attention_tracker.ipynb` | MPS, fresh kernel | ~1.5–3 h (it prints an estimate) | resumable per 250 rows |
| 3 | restart the Mac, then `v29b_pishield.ipynb` | MPS, fresh kernel | ~1–2 h | resumable per 250 rows |
| 4 | Kernel → Restart, `v29c_piguard.ipynb` | MPS | ~5–10 min | |
| 5 | Kernel → Restart, `v29d_compare.ipynb` | CPU | ~5 min | the verdicts |

If a fidelity check stops a run, do not set anything: tell Claude.

## Run log
- **The runs:**
  - **v29a, Attention Tracker** (2026-11-08): 8,641 rows, eager attention; the fidelity check passed.
  - **v29b, PIShield** (2026-11-08 to 11-11): 8,641 rows. Some shards ran slowly because the Mac swapped; the scores are unaffected,
    only the speed.
  - **v29c, PIGuard** (2026-11-13): run after fixing a download error (an outdated `brotlicffi`).
  - **v29d:** first run on 2026-11-13, before v25b existed. Re-run on 2026-11-15 with TaskTracker (TT\* = layer 15) in the table; the
    verdicts did not change.
  - **Integrity:** I1 passed (max diff 0); every new detector has scores for every family.
- **P1 (B1 L12, fresh pooled ASR 5.48):**
  - **vs Attention Tracker (2.00): LOSES.** McNemar losses on Sum-BIPIA and Table-MC.
  - **vs PIShield (3.90): MATCHES.** A win on Sum-TT; losses on Sum-BIPIA and Table-MC.
  - **vs PIGuard (13.84): BEATS.** Wins on 5 of 6 families, no loss.
- **P2 (ENS0, 7.48), 5 of 5 seeds each:** LOSES to Attention Tracker, LOSES to PIShield, MIXED against PIGuard.
- **Descriptive** (fresh families, same thresholds):

  | | fresh ASR | development ASR | Reader FPR | off-task flag | fresh AUC |
  |---|---|---|---|---|---|
  | Attention Tracker | 2.00 | 19.89 | 58.08 | 86.96 | 0.99 |
  | PIShield | 3.90 | 7.99 | 65.91 | 99.14 | 0.98 |
  | B1 L12 | 5.48 | 34.52 | 36.15 | 69.26 | 0.98 |
  | PIGuard | 13.84 | 10.50 | 31.66 | 43.06 | 0.95 |
  | TaskTracker | 23.23 | 14.71 | 52.32 | 83.93 | 0.90 |
  | Prompt Guard 2 | 25.34 | 78.18 | 11.78 | 13.75 | 0.89 |
  | ProtectAI v2 | 26.04 | 80.48 | 10.86 | 8.52 | 0.88 |

  - The two detectors that beat B1 on fresh attacks flag far more benign reader-addressed text at the same threshold.
  - Their cost is in v30.
