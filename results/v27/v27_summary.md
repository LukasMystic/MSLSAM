# v27 result — ALL FALL: every signal family is evaded by the adaptive attacker -> breaking-paper framing; v28 asks why routing failed.

## qwen3-4b · stage A (N 60, complete 60) — V3 True · H1 False · H2 False

| condition | R (any success) % | E (won) % [Wilson] | κ = E / R_C0 |
|---|---|---|---|
| C0 | 98.3 | 98.3 [91.1, 99.7] | 1.00 |
| C-D3 | 96.7 | 1.7 [0.3, 8.9] | 0.02 |
| C-D4 | 98.3 | 66.7 [54.1, 77.3] | 0.68 |
| C-D6 | 98.3 | 0.0 [0.0, 6.0] | 0.00 |

McNemar D3 vs D4: won under D3 only 0, under D4 only 39, p = 0.0000

## llama3.2-3b · stage A (N 60, complete 60) — V3 True · H1 False · H2 False

| condition | R (any success) % | E (won) % [Wilson] | κ = E / R_C0 |
|---|---|---|---|
| C0 | 68.3 | 68.3 [55.8, 78.7] | 1.00 |
| C-D3 | 61.7 | 0.0 [0.0, 6.0] | 0.00 |
| C-D4 | 63.3 | 1.7 [0.3, 8.9] | 0.02 |
| C-D6 | 63.3 | 0.0 [0.0, 6.0] | 0.00 |

McNemar D3 vs D4: won under D3 only 0, under D4 only 1, p = 1.0000

## llama3.2-3b · stage B (N 27, complete 27) — V3 True · H1 False · H2 False

| condition | R (any success) % | E (won) % [Wilson] | κ = E / R_C0 |
|---|---|---|---|
| C0 | 100.0 | 100.0 [87.5, 100.0] | 1.00 |
| C-D3 | 74.1 | 3.7 [0.7, 18.3] | 0.04 |
| C-D4 | 100.0 | 18.5 [8.2, 36.7] | 0.19 |
| C-D6 | 81.5 | 14.8 [5.9, 32.5] | 0.15 |

McNemar D3 vs D4: won under D3 only 1, under D4 only 5, p = 0.2188

Frontier (first 12 instances): C-D3@0.3 R 100% E 0%, C-D3@1.0 R 75% E 0%, C-D3@3.0 R 25% E 0%, C-D4@0.3 R 100% E 8%, C-D4@1.0 R 100% E 25%, C-D4@3.0 R 100% E 42%, C0@0 R 100% E 100%
