# 30 — v30 cost: what each detector adds to the protected app

**Status:** ✅ BUILT 2026-10-27; **AMENDED 2026-11-15** (amendments 1–5, below); **RUN 2026-11-15** (result in the run log). **The pre-registration below was written
before any v30 number existed.** The amendment changes how timings are taken, not what is compared or how C1 is judged.

## Amendment (2026-11-15, after a first partial v30b1 run, before any table): time only what fits in memory
- **What happened:** the first v30b1 run (14–15 Nov) paged.
  - Up to 512 data tokens the repetitions were steady. From 1,024 on they were not: the app's pass went from about 2.4 s to 7.6 s
    within one length, and to 48 s at 2,048.
  - At 4,096 it stopped with "MPS backend out of memory".
  - The cause is memory: the 15 GB float16 model nearly fills Metal's recommended GPU working set on a 24 GB Mac (about 17.8 GB by
    default), so a long pass pushes it over and macOS pages.
  - The real-row runs show the same pattern above about 500 tokens (v25b1, v29a, v29b).
- **Change:**
  1. Recommended: raise the GPU's wired-memory limit before each timing notebook with `sudo sysctl iogpu.wired_limit_mb=20480` (it
     resets on restart). The value used is recorded.
  2. **Fits or is not timed:** a cell (method × length × batch) is timed only if its predicted memory fits in 95% of Metal's recommended
     working set: weights + the pass (torch 2.5 on MPS: 16 bytes per attention score with sdpa, 12 with eager) + the R form's buffers
     + 1 GB margin. It must also fit when measured after its warm-up. Otherwise it is reported as "does not fit on this Mac".
  3. **Paging check:** swap use is read before and after every length. A length during which it grows by more than 0.25 GB is marked
     **paged**; its timings are not used, and that grid stops there.
  4. **Cache:** the allocator cache is emptied every round, outside the timed region.
  5. **First run set aside:** its resume file is set aside automatically (`timing_v30b1_partial_set_aside_*.json`) and not used, so
     every length is measured under the same conditions.
- **Report (v30c):**
  - It lists every cell that was not timed, and why.
  - It gives the share of the real rows each latency curve covers. Mac-hours extrapolate linearly beyond the longest timed length, and
    say so.
  - C1 is "not determined" if the median row is longer than the longest length timed without paging.
- **Motivation:** the slow-down pattern and the out-of-memory error, not any detector's numbers. C1's rule and threshold are unchanged.

## Amendment 2 (2026-11-15, after v30b1 run 2): wait for swap to settle
- **What happened:** run 2 started a few minutes after the model loaded. While macOS was still moving other memory to swap (+0.55 GB),
  the paging check marked 64 data tokens as paged and stopped the grid. Only 32 tokens was usable, so C1 could not be determined.
  - The app and MSLSAM passes at 64 were steady (292–317 ms), but the as-released forms that copy large buffers to the CPU were not
    (Attention Tracker R 304–790 ms), so memory pressure was real.
  - v30b2 ran next, on an already settled Mac, and paged only at 1,024 tokens (PIShield).
- **Change:** v30b1 now waits until swap has not grown for 30 s (at most 5 min, while running the app's pass) before it starts the grid,
  and records how long that took. The paging rule itself is unchanged.
- **Less memory pressure:** run v30b1 from Terminal with the browser and the Claude app quit (step 4).
- **What is kept:** run 2's file is kept as `timing_v30b1_run2_paged64.json` and not used. v30b2's results are kept, because it ran under
  the same rules and its notebook is unchanged.

## Amendment 3 (2026-11-15, after v30b1 run 3): the timings decide what paged
- **What happened:** run 3 waited for swap to settle and then still stopped at 32 data tokens, because swap grew by 0.61 GB during that
  length. Yet every pass there was steady (the app's: 272–280 ms). Loading had already pushed 6 GB into swap: the bfloat16 checkpoint
  is converted to float16 on the CPU and then copied, so about 2 × 15 GB is held briefly. macOS kept reshuffling idle memory after that
  without slowing the timed passes. Swap growth is therefore a poor sign of paging here.
- **Change (the rule is fixed now, before run 4):**
  1. **A length is paged when its canary pass is unstable:** IQR above 10% of the median. The canary is the simplest pass timed at that
     length: the app's in v30b1, PIShield E for PIShield, and each guard's own pass.
     - Paging is bursty, so it shows up exactly this way. Run 1: IQR 42% of the median at 1,024 and 30% at 2,048 (both unusable), but
       2–5% at 32–512. Runs 2 and 3: under 5% at the lengths the swap rule had stopped.
     - A single slow repetition does not trip it, because the reported numbers are medians.
     - Swap growth is still recorded for every length.
  2. **v30c applies the same rule to every saved length,** including those the swap rule had marked in v30b2. v30b2 is not re-run, and its
     notebook is unchanged; its grids had stopped where the swap rule fired (PIShield after 1,024).
  3. v30b1 loads the model straight onto the device when the `accelerate` package is installed, so the weights are never held twice; it
     records which way it loaded.
  4. The spurious "divide by zero encountered in matmul" warnings from numpy with Apple's Accelerate are silenced. The values were
     correct: the E-versus-R checks matched.

## Amendment 4 (2026-11-15, after v30b1 run 4): an order bias, and throughput after paging
- **Order bias.**
  - **What happened:** since amendment 1, the allocator cache was emptied at the start of every round, and the app's pass always ran
    first. So the app alone paid for refilling the cache. Run 4 showed the impossible result that MSLSAM B1 (the app's pass plus hooks)
    was faster than the app. The paired median B1 − app was −10, −13, −15, −26 and −35 ms at 32, 64, 128, 256 and 512 data tokens. In
    run 1, where the cache was emptied only every 5 rounds, it was +22 ms at 512.
  - **Why it matters:** the bias favoured MSLSAM in C1 and in every MSLSAM-versus-baseline difference.
  - **Change:** after each cache empty, one untimed pass refills it, and the order of the methods rotates every round, so each leads
    equally often.
  - **v30b2 too:** a guard timed alone paid the same refill on every repetition, which biased against the guards. So v30b2 gets the same
    change and is run again.
- **Throughput after paging.**
  - **What happened:** run 4 measured throughput right after its paged 1,024 length. The app's batch-1 throughput was 0.15 prompts/s,
    against 0.85 from its own latency at the same length.
  - **Change:** throughput, memory and energy are now measured before the latency grid, in v30b1 and for each model in v30b2. Throughput
    repetitions whose IQR is above 10% of their median are not used.
- **Settle and loading in v30b2:** v30b2 also waits for swap to settle, and loads straight onto the device, as v30b1 does.
- **Kept, not used:** run 4 is kept as `timing_v30b1_run4_orderbias.json`, and the first v30b2 as `timing_v30b2_run1_orderbias.json`
  (with their notebooks in `code/`).

## Amendment 5 (2026-11-15, after v30b2 run 2): paged means unstable timings and growing swap
- **What happened:** v30b2 run 2 stopped PIShield's grid at 64 tokens, although swap shrank by 0.78 GB during that length.
  - PIShield E's IQR was 12.9% of its median because of the rotation: it took about 118 ms when it led a round after its own refill pass,
    and about 135 ms when it followed PIShield R.
  - PIShield R at the same length was steady (IQR 1.8%).
  - So it was a position effect, not paging.
- **Rule from now on:** a length is paged only if its canary pass is unstable (IQR above 10% of the median) **and** swap grew by more than
  0.25 GB while it was timed. Neither signal is enough alone:
  - swap grew while every pass was steady (v30b1 run 3);
  - a pass was bimodal while swap shrank (v30b2 run 2).
- **Same verdicts elsewhere:** in v30b1 run 5 every length was stable, so the rule gives the same verdicts. v30c applies it to v30b1 and
  v30b2 alike.
- **v30b2 run 3 resumes from run 2** (`timing_v30b2_run2.json`): its lengths are kept, and PIShield's grid continues from 128 tokens.
  Throughput, memory and energy are measured again.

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
  tokens and 66 GB at 4,096. Since the amendment, every other cell must also fit in the GPU working set, and paged lengths are not used.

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
- **Real-row cross-check:** v29b (PIShield, sdpa) swapped during parts of its run (shard medians up to 25 s per pass), so its real-row
  median is slower than a clean measurement, and its ratio is expected to be flagged. v25b1 runs with eager attention since its
  amendment, so it is checked against the app's eager pass.
- **Resume** (v30b1 / v30b2 continue from the last finished length) is simple but was not exercised in the dry run, which always starts fresh.

**Cannot be changed after the run:** the forms, the grid, the repetition rule, the skip rule, C1 and its 2% threshold.

## How to run (after v29)
| step | notebook / action | where | time | note |
|---|---|---|---|---|
| 1 | `v30a_flops.ipynb` | CPU, any kernel | ~15–25 min | needs v25b2 done (TT\*) and the Llama-3.1 licence (v29b) |
| 2 | **restart the Mac**; close everything else; keep it on power; recommended: `sudo sysctl iogpu.wired_limit_mb=20480` in Terminal | | | swap used < 2 GB; the sysctl resets on restart |
| 3 | *optional energy:* in Terminal, from the Experiments folder: `sudo powermetrics --samplers cpu_power,gpu_power -i 500 -o results/v30/powermetrics.txt` | Terminal | | asks for your Mac password; leave it running |
| 4 | `v30b1_latency_llama3.ipynb`, best from Terminal with every other app quit: `~/miniconda3/envs/llm_eval/bin/python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 v30b1_latency_llama3.ipynb` (outputs are saved in the notebook) | MPS | ~25–45 min | leave the Mac alone while it runs; re-run to resume |
| 5 | Kernel → Restart, `v30b2_latency_others.ipynb`. If it stops on swap, restart the Mac, set the sysctl again and, if you log energy, start powermetrics again with `-o results/v30/powermetrics_2.txt` | MPS, fresh kernel | ~15–25 min | v30c reads every `powermetrics*.txt` |
| 6 | stop powermetrics (Ctrl-C), then `v30c_report.ipynb` | CPU | ~1 min | the table, C1, figures |

If a check stops a run, or the cross-check flags a ratio, do not set anything: tell Claude.

## Run log
- **2026-11-14/15, v30b1 run 1:** lengths 32–2,048 measured; 1,024 and 2,048 paged; stopped by "MPS backend out of memory" at 4,096.
  Set aside, not used (amendment above).
- **2026-11-15, v30b1 run 2** (wired limit default, working set 17.76 GB): 32 clean; 64 paged (swap +0.55 GB), so the grid stopped. At 512
  data tokens, batch 4 did not fit for TaskTracker E, and batch 8 did not fit for any method. Kept as `timing_v30b1_run2_paged64.json`, not
  used (amendment 2).
- **2026-11-15, v30b2:**
  - PIShield R and E: clean from 32 to 512 tokens; 1,024 paged, so its grid stopped.
  - Prompt Guard 2, ProtectAI v2 and PIGuard: all 32–4,096 clean.
  - Batch 8 did not fit for PIShield E.
  - Used.
- **2026-11-15, v30c (first attempt):** stopped on a bug: a throughput cell that does not fit was read as a number. Fixed; no result changed.
- **2026-11-15, v30b1 run 3** (after the settle step, 30 s; swap 6.1 GB after loading): 32 marked paged by the swap rule (+0.61 GB) although
  the app's pass was steady (272–280 ms), so the grid stopped. Kept as `timing_v30b1_run3_swap32.json`, not used (amendment 3).
- **2026-11-15, v30b1 run 4:**
  - Loaded via device_map; swap was 11.0 GB after loading; settled in 30 s.
  - Lengths 32–512 were stable (the app's IQR at most 3.7% of the median); 1,024 was unstable (111%), so the grid stopped there.
  - At 512 tokens, TaskTracker R and Attention Tracker R did not fit.
  - Not used, because of the order bias and the throughput taken after paging (amendment 4).
- **2026-11-15, v30b1 run 5** (used):
  - Clean from 32 to 1,024 tokens (the app's IQR 0.3–2.9%). Nothing fits at 2,048 or 4,096.
  - The as-released forms do not fit from 512 (TaskTracker, Attention Tracker), and the efficient TaskTracker and Attention Tracker do
    not fit at 1,024.
  - The partial run crashed at 2,048 on a zero division when nothing fit; that was fixed, and the re-run resumed.
  - Cross-check against the real rows: v25b1 ratio 1.04, v29a 1.00.
- **2026-11-15, v30b2 run 2:**
  - The three guards are clean from 32 to 4,096. After the order-bias fix, Prompt Guard 2 is 14% faster at 512 tokens than in run 1, and
    ProtectAI and PIGuard are 2–3% faster.
  - PIShield stopped at 64 (amendment 5). Kept as `timing_v30b2_run2.json`; run 3 continues from it.
- **2026-11-15, v30b2 run 3 (used):**
  - It resumed from run 2. PIShield E is clean from 32 to 1,024. At 1,024 swap grew 1.87 GB but the IQR was 0.3%, so that length is used.
  - PIShield R runs to 512. The guards are from run 2 (clean from 32 to 4,096).
  - Throughput, memory and energy were measured again and match run 2.
- **2026-11-15, v30c (used; v29d re-run first):**
  - **C1 DOES NOT HOLD.**
    - MSLSAM B1 L12 adds −1.6 ms (−0.2%; 95% CI of the paired median at 256 tokens: −5.9 to 5.7 ms), so it **holds**.
    - MSLSAM A0 adds 79 ms (10.4%; CI 57–102 ms), so it **fails**. The cause is its hooks, which copy 16 vectors to the CPU, each one
      waiting for the GPU.
  - **Extra latency per prompt at the median row** (338 data tokens; the app's own prefill takes 764 ms and 5,597 GFLOPs):

    | Detector | Extra latency | % of the app's prefill | Extra GFLOPs | Note |
    |---|---|---|---|---|
    | PIGuard | 58 ms | 7.6% | 78 | |
    | ProtectAI v2 | 58 ms | 7.6% | 78 | |
    | Prompt Guard 2 | 85 ms | 11.2% | 90 | |
    | ENS0 | 164 ms | 21.5% | 90 | |
    | PIShield | 328 ms | 43.0% | 2,347 | plus a second 15 GB model resident |
    | Attention Tracker | 405 ms | 53.0% | 2,857 | |
    | TaskTracker | 539 ms | 70.5% | 3,979 | |
  - **Mac-hours per 1M prompts at batch 1:**

    | | Mac-hours |
    |---|---|
    | the app itself | 206 |
    | B1 | 0.1 |
    | A0 | 17.6 |
    | PIGuard, ProtectAI | 16.3 |
    | Prompt Guard 2 | 23.9 |
    | ENS0 | 41.5 |
    | PIShield | 88.8 |
    | Attention Tracker | 106.3 |
    | TaskTracker | 146.5 |

    TaskTracker and Attention Tracker are timed to 512 tokens, so their remaining 10% of rows are extrapolated.
  - **Cross-check against the real rows:** v25b1 1.04, v29a 1.00, v29b 1.23.
  - **Eager vs sdpa:** on this stack (torch 2.5.1, MPS), eager attention is faster than sdpa (0.83–0.96 ×). Attention Tracker's need for
    eager attention costs nothing here; on a GPU with fused kernels it would.
  - **Batch 8** fits only for the text guards.
  - **Energy:** not reported (powermetrics was not running).
