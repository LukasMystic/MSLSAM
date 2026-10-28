# 30 — v30 cost: what each detector adds to the protected app

**Status:** ⏸ BUILT 2026-10-27, NOT RUN. **The pre-registration below was written before any v30 number existed.**

All four notebooks passed a dry run in the cloud workspace, on a tiny random 32-layer Llama and tiny random classifiers, on the CPU. The
dry run covered:
- every check
- the skip rule for memory
- the synthetic power log (split over two files)
- the table, both figures and the outputs

The dry-run numbers mean nothing.

## Why
A detector that catches more attacks is only useful if a deployer can afford it. v21–v25 measured parts of MSLSAM's cost:
- v21: latency
- v23d: GFLOPs
- v25 E: TaskTracker's two extra prefills

Each was measured on different prompts and settings. For the regional paper, every detector in the v29 table gets **one cost table, on one
machine, under one set of rules**:
- arithmetic (GFLOPs)
- time (latency, throughput)
- memory
- extra passes and tokens
- energy (optional)

Measuring more than latency was Stanley's own addition (2026-10-27).

## Two forms of every LLM-based baseline
- **R, as released:** the compute of the released code path.
  - **TaskTracker:** 2 causal-LM passes with `output_hidden_states` and every logit.
  - **Attention Tracker:** a causal-LM pass with eager attention, `output_attentions`, and every map copied to the CPU.
  - **PIShield:** a causal-LM pass of Llama-3.1-8B with `output_hidden_states` and every logit.
- **E, efficient:** the same number with the least work. Only the decoder layers up to the deepest one read run, there are no logits, and
  hooks replace the `output_*` flags. That means TT\* + 1 layers for TaskTracker, 18 for Attention Tracker and 14 for PIShield.
  - Before timing, a check confirms that **E gives R's number** (TaskTracker and PIShield: the same hidden state, < 1e-2 relative;
    Attention Tracker: the same focus, < 1e-3).
  - **E is the main comparison**, because it is the most favourable form for each baseline.
- **MSLSAM has one form.** It reads the app's own pass (hooks at 1 or 8 layers; 2 positions each copied to the CPU) and runs a numpy head.
  Its extra cost is measured as a **paired** difference: the same pass with and without the hooks, in the same round.
- **Text guards** (Prompt Guard 2, ProtectAI v2, PIGuard) run as v21b2 runs them: window-max over the data, batches of 16 windows.
- **ENS0** = A0's extra cost + Prompt Guard 2's.

## What is measured
- **v30a (CPU):**
  - **GFLOPs** with PyTorch's FLOP counter, using v23d's method on 1- and 2-layer copies of the real configs: exact a·n + b·n² polynomials,
    checked. Counted on the real v25b rows, with each detector's own prompt format and tokenizer.
  - **Parameters**, the **extra weights** each detector keeps resident (PIShield: a second 8B model), and the detectors' own file sizes.
  - **Extra passes and tokens.**
  - **Analytic memory** of the R forms' big buffers.
- **v30b1 (MPS, Llama-3-8B):**
  - **Latency against length** at batch 1, for 32 … 4,096 data tokens, each detector's prompt = its median overhead + n. In each repetition
    the methods run round-robin; there are 10–30 repetitions per length (as many as fit in about 60 s).
  - **Throughput** at batch 1, 4 and 8 (512 data tokens).
  - **Memory high-water** at 512 and 2,048 data tokens. The proxy is MPS driver memory after the pass, cache not emptied.
  - **Energy windows**: 15 s idle, then 12 s of each method.
  - The **eager / fused-attention ratio** of the app's own pass.
- **v30b2 (MPS):** the same measurements for PIShield (Llama-3.1-8B) and the three guards.
- **Inputs:** random token ids of the right lengths, because the cost of a dense model does not depend on which tokens it reads.
- **Memory skip rule:** an R form whose predicted buffers exceed 3 GB is not run, because it would push a 24 GB Mac into swap. Its memory
  is then reported analytically. For example, Attention Tracker's released path holds every attention map: about 4.4 GB at 1,024 data
  tokens and 66 GB at 4,096.

## Pre-registered check (v30c)
**C1:** at the median v25b row, MSLSAM's extra latency (B1 L12 and A0, the paired difference: hooks + head) is **below 2%** of the app's own
prefill.
- If C1 holds, the paper may describe MSLSAM as "single pass, about zero extra cost", with the measured numbers.
- If it does not hold, the paper reports the measured overhead and drops that phrase.

Everything else is descriptive:
- **the cost table:**
  - fresh ASR from v29, runs on, extra passes, fused attention yes / no, extra tokens
  - GFLOPs E and R (and % of the app's prefill)
  - latency E and R at the median row (and %)
  - **Mac-hours per 1M prompts**, at batch 1 over the real row lengths
  - ms per prompt at batch 1 / 4 / 8
  - extra weights, file size, memory high-water
  - energy if logged
- TaskTracker's two lighter variants, in GFLOPs: the primary pass cached per task; and the app adopting TaskTracker's prompt, so the full
  pass is the app's own.
- **cross-check:** the grid against the timings measured on the real rows in v25b1, v29a and v29b. A ratio outside 0.67–1.5 is flagged.
- **figures:** cost against data length, and detection (v29) against cost.
- **No cloud-dollar estimate.** Every timing is one 24 GB Apple-silicon MacBook (MPS, float16, batch ≤ 8). A server's cost depends on
  the accelerator, batching, fused kernels, utilisation and the price contract, none of which is measured here. Converting would invent
  precision. GFLOPs is the hardware-independent column.

## Known limits (written before the run)
- **One machine.** It is one Mac, with float16, MPS and the installed torch (recorded in the results). The ratios between detectors are expected to transfer; the absolute
  milliseconds are not.
- **The grid is interpolated.** The cost at each real row is interpolated from the grid; the cross-check tests this against v25b1, v29a
  and v29b.
- **The real rows are short.** Their data is ≤ about 1,000 tokens, so the grid above that is extrapolation for the curves only, and no
  table number uses it.
- **MSLSAM's overhead includes 2 or 16 device-to-CPU copies.** It is close to the timing noise. The bootstrap CI of the paired median is
  reported, and a negative median counts as 0 in Mac-hours.
- **Energy is optional and approximate.** It is powermetrics' package-level estimate, minus idle, at 512 data tokens only.
- **Throughput** is measured at 512 data tokens only.
- **Resume** (v30b1 / v30b2 continue from the last finished length) is simple but was not exercised in the dry run, which always starts fresh.

**Cannot be changed after the run:** the forms, the grid, the repetition rule, the skip rule, C1 and its 2% threshold.

## How to run (after v29)
| step | notebook / action | where | time | note |
|---|---|---|---|---|
| 1 | `v30a_flops.ipynb` | CPU, any kernel | ~15–25 min | needs v25b2 done (TT\*) and the Llama-3.1 licence (v29b) |
| 2 | **restart the Mac**; close everything else; keep it on power | | | swap used < 2 GB |
| 3 | *optional energy:* in Terminal, from the Experiments folder: `sudo powermetrics --samplers cpu_power,gpu_power -i 500 -o results/v30/powermetrics.txt` | Terminal | | asks for your Mac password; leave it running |
| 4 | `v30b1_latency_llama3.ipynb` | MPS, fresh kernel | ~20–40 min | leave the Mac alone while it runs; re-run to resume |
| 5 | Kernel → Restart, `v30b2_latency_others.ipynb`. If it stops on swap, restart the Mac and, if you log energy, start powermetrics again with `-o results/v30/powermetrics_2.txt` | MPS, fresh kernel | ~15–25 min | v30c reads every `powermetrics*.txt` |
| 6 | stop powermetrics (Ctrl-C), then `v30c_report.ipynb` | CPU | ~1 min | the table, C1, figures |

If a check stops a run, or the cross-check flags a ratio, do not set anything: tell Claude.

## Run log
_(empty — filled in after the owner's runs)_
