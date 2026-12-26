# v3 results: which noise temperature sets the best cooldown length

Predictions were committed before stage 2.

## Best cooldown fraction per arm (1-sqrt, 98.3M tokens)

| arm | batch | peak LR | c* [95% CI] | best grid | seeds | B_noise raw (seq) | eta/B | eta/sqrt(B) | measured temp |
|---|---|---|---|---|---|---|---|---|---|
| b32 | 32 | 0.0012 | 0.351 [0.345, 0.357] | 0.4 | 3 | 140 | 3.75e-05 | 0.000212 | 5e+08 |
| b64 | 64 | 0.0012 | 0.276 [0.276, 0.277] | 0.3 | 3 | 164 | 1.87e-05 | 0.00015 | 3.08e+08 |
| b128 | 128 | 0.0024 | 0.274 [0.273, 0.274] | 0.3 | 3 | 181 | 1.87e-05 | 0.000212 | 2.32e+08 |
| b256 | 256 | 0.0024 | 0.201 [0.200, 0.201] | 0.2 | 3 | 175 | 9.37e-06 | 0.00015 | 1.37e+08 |
| b32_lr0.6 (held out) | 32 | 0.0006 | 0.261 [0.255, 0.265] | 0.3 | 3 | 168 | 1.87e-05 | 0.000106 | 3.27e+08 |
| b128_lr4.8 (held out) | 128 | 0.0048 | 0.299 [0.288, 0.312] | 0.3 | 3 | 84.3 | 3.75e-05 | 0.000424 | 2.77e+08 |
| b16 (held out) | 16 | 0.0012 | 0.468 [0.447, 0.492] | 0.4 | 3 | 94.3 | 7.5e-05 | 0.0003 | 7.69e+08 |
| b512 (held out) | 512 | 0.0024 | 0.050 [0.050, 0.050] EDGE | 0.05 | 3 | 41.9 | 4.69e-06 | 0.000106 | 4.2e+07 |

## RQ20: gradient noise scale along training

- b32: B_noise (raw, sequences) at [0.2, 0.4, 0.6, 0.7, 0.8, 0.9] of training = [124.9, 142.6, 119.4, 137.0, 139.6, 119.9]; Spearman with step -0.14
- b64: B_noise (raw, sequences) at [0.2, 0.4, 0.6, 0.7, 0.8, 0.9] of training = [107.6, 171.9, 221.0, 200.1, 164.4, 207.0]; Spearman with step +0.43
- b128: B_noise (raw, sequences) at [0.2, 0.4, 0.6, 0.7, 0.8, 0.9] of training = [95.6, 155.7, 156.0, 164.7, 181.5, 190.6]; Spearman with step +1.00
- b256: B_noise (raw, sequences) at [0.2, 0.4, 0.6, 0.7, 0.8, 0.9] of training = [56.2, 145.5, 209.9, 212.3, 174.8, 197.3]; Spearman with step +0.54
- b32_lr0.6: B_noise (raw, sequences) at [0.2, 0.4, 0.6, 0.7, 0.8, 0.9] of training = [126.3, 180.7, 183.7, 156.1, 168.1, 164.9]; Spearman with step +0.09
- b128_lr4.8: B_noise (raw, sequences) at [0.2, 0.4, 0.6, 0.7, 0.8, 0.9] of training = [62.7, 76.5, 81.7, 89.2, 84.3, 79.0]; Spearman with step +0.60
- b16: B_noise (raw, sequences) at [0.2, 0.4, 0.6, 0.7, 0.8, 0.9] of training = [85.2, 94.9, 98.7, 104.9, 94.3, 102.6]; Spearman with step +0.54
- b512: B_noise (raw, sequences) at [0.2, 0.4, 0.6, 0.7, 0.8, 0.9] of training = [28.9, 12.8, 50.6, 59.5, 41.9, 59.9]; Spearman with step +0.77

Verdict: B_noise grows in 7/8 arms.

## RQ21: loss removed by a 20% cooldown vs measured temperature

Spearman +0.29 (p = 0.501, n = 8 arms): not reproduced.

## RQ22: held-out predictions (fit on the 4 training arms)

| arm | observed c* | pred (batch) | pred (lin) | pred (sqrt) | pred (meas) |
|---|---|---|---|---|---|
| b32_lr0.6 | 0.261 | 0.362 | 0.270 | 0.179 | 0.295 |
| b128_lr4.8 | 0.299 | 0.204 | 0.357 | 0.536 | 0.275 |
| b16 | 0.468 | 0.374 | 0.472 | 0.407 | 0.420 |
| b512 | 0.050 | 0.115 | 0.155 | 0.179 | 0.126 |

| predictor | held-out mean abs error in ln c* | mean regret (nats) | n |
|---|---|---|---|
| batch | 0.442 | 0.0046 | 4 |
| lin | 0.337 | 0.0145 | 4 |
| sqrt | 0.594 | 0.0181 | 4 |
| meas | 0.310 | 0.0030 | 4 |
| fixed20 | n/a | 0.0183 | 4 |

Verdict: lowest held-out error: **meas**; its regret is below the fixed-20% rule's.

## RQ22, secondary: all arms

- batch: Spearman -0.60 (p = 0.132), leave-one-arm-out mean abs error in ln c* 0.387 (n = 8)
- lin: Spearman +0.97 (p = 0.001), leave-one-arm-out mean abs error in ln c* 0.374 (n = 8)
- sqrt: Spearman +0.80 (p = 0.023), leave-one-arm-out mean abs error in ln c* 0.572 (n = 8)
- meas: Spearman +0.83 (p = 0.015), leave-one-arm-out mean abs error in ln c* 0.261 (n = 8)
- temperature exponent k in eta / B^k, fitted over all arms: 1.21 [1.17, 1.25] (bootstrap over seeds; NQM: SGD 1, Adam-like 0.75; square-root rule 0.5)

## RQ23: noisy quadratic model (nqm.py)

- sgd: slope of log eta_half vs log B = 1.00
- adam: slope of log eta_half vs log B = 0.75
