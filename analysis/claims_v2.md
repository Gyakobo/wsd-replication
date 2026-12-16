# Claims report, v2 extension

Paired by seed, final validation loss (nats), mean [95% CI]; margin ±0.02.

## RQ9. Does the optimal peak LR fall as training gets longer?

| schedule | 3k | 6k | 12k | 24k | verdict |
|---|---|---|---|---|---|
| cosine | 0.0024 | 0.0024 | 0.0024 | 0.0012 | reproduced |
| wsd | 0.0012 | 0.0012 | 0.0012 | 0.0012 | inconclusive (same grid point) |

Best WSD LR / best cosine LR per horizon: 3k 0.50, 6k 0.50, 12k 0.50, 24k 1.00

## RQ10. WSD (20% linear) vs cosine, each at its own best LR for that horizon (seeds 0–1)

| length | best WSD − best cosine | both seeds same sign |
|---|---|---|
| 3000 | -0.0188 (seeds: -0.0203, -0.0173) | yes |
| 6000 | -0.0181 (seeds: -0.0201, -0.0162) | yes |
| 12000 | -0.0138 (seeds: -0.0144, -0.0133) | yes |
| 24000 | -0.0086 (seeds: -0.0084, -0.0088) | yes |

## RQ12. WSD vs decay-to-zero baselines (each at its 12k-tuned LR; seeds 0–4)

LRs: cosine→0 0.0024, linear→0 0.0024, WSD 0.0012 (v1), cosine→10% 0.0024 (v1).

| length | WSD sqrt 20% − cosine→0 | WSD sqrt 20% − linear→0 | WSD linear 20% − linear→0 | linear→0 − cosine→0 |
|---|---|---|---|---|
| 3000 | -0.0282 [-0.0327, -0.0237] (n=5) better | -0.0097 [-0.0148, -0.0046] (n=5) equivalent | -0.0085 [-0.0134, -0.0036] (n=5) equivalent | -0.0185 [-0.0197, -0.0172] (n=5) equivalent |
| 6000 | -0.0199 [-0.0232, -0.0165] (n=5) better | -0.0070 [-0.0106, -0.0035] (n=5) equivalent | -0.0042 [-0.0077, -0.0008] (n=5) equivalent | -0.0128 [-0.0145, -0.0111] (n=5) equivalent |
| 12000 | -0.0070 [-0.0089, -0.0051] (n=5) equivalent | +0.0001 [-0.0015, +0.0017] (n=5) equivalent | +0.0044 [+0.0029, +0.0060] (n=5) equivalent | -0.0071 [-0.0076, -0.0066] (n=5) equivalent |
| 24000 | +0.0074 [+0.0051, +0.0097] (n=5) equivalent | +0.0075 [+0.0056, +0.0094] (n=5) equivalent | +0.0133 [+0.0116, +0.0151] (n=5) equivalent | -0.0001 [-0.0019, +0.0017] (n=5) equivalent |

## RQ11. Does the best cooldown length shrink as the batch grows? (seeds 0–2)

Loss of each WSD cooldown minus the same batch's cosine (to 10%), mean over seeds.

| batch (tokens) | shape | 10% | 20% | 40% | 60% | 80% | best |
|---|---|---|---|---|---|---|---|
| 32 (8k) | linear | +0.0011 | -0.0148 | -0.0244 | -0.0241 | -0.0186 | 40% |
| 32 (8k) | sqrt | -0.0050 | -0.0191 | -0.0236 | -0.0164 | -0.0023 | 40% |
| 64 (16k) | linear | +0.0004 | -0.0121 | -0.0173 | -0.0137 | -0.0053 | 40% |
| 64 (16k) | sqrt | -0.0040 | -0.0142 | -0.0136 | -0.0023 | +0.0167 | 20% |
| 128 (32k) | linear | -0.0111 | -0.0244 | -0.0297 | -0.0253 | -0.0164 | 40% |
| 128 (32k) | sqrt | -0.0158 | -0.0265 | -0.0256 | -0.0126 | +0.0075 | 20% |
| 256 (64k) | linear | -0.0351 | -0.0459 | -0.0457 | -0.0351 | -0.0189 | 20% |
| 256 (64k) | sqrt | -0.0391 | -0.0462 | -0.0369 | -0.0135 | +0.0217 | 20% |

Δ(b) = loss(40% cooldown) − loss(20% cooldown) at each batch (negative = longer is better):
- linear: 32: -0.0096 [-0.0101, -0.0090] (n=3); 64: -0.0051 [-0.0054, -0.0049] (n=3); 128: -0.0054 [-0.0060, -0.0048] (n=3); 256: +0.0002 [-0.0001, +0.0005] (n=3)
  Δ(256) − Δ(32) = +0.0098 [+0.0091, +0.0104]; monotone in batch: no → reproduced
- sqrt: 32: -0.0045 [-0.0060, -0.0030] (n=3); 64: +0.0005 [+0.0003, +0.0007] (n=3); 128: +0.0009 [+0.0008, +0.0010] (n=3); 256: +0.0092 [+0.0087, +0.0097] (n=3)
  Δ(256) − Δ(32) = +0.0137 [+0.0122, +0.0153]; monotone in batch: yes → reproduced

## RQ13. Does the WSD-vs-cosine result depend on weight decay? (12k, seeds 0–2)

| weight decay | WSD sqrt 20% − cosine (to 10%) | verdict |
|---|---|---|
| 0 | -0.0341 [-0.0389, -0.0293] (n=3) | better |
| 0.1 | -0.0191 [-0.0234, -0.0148] (n=3) | better |
| 0.3 | -0.0265 [-0.0309, -0.0221] (n=3) | better |

## RQ14. The core claims at 12 × 768 (~124M parameters; 12k steps, seeds 0–2)

Best LRs: cosine 0.0006, WSD 0.0006 (ratio 1.00).

| comparison | difference | verdict |
|---|---|---|
| C2: WSD linear 20% − cosine | -0.0119 [-0.0155, -0.0082] (n=3) | equivalent |
| C3: sqrt 20% − linear 20% | -0.0026 [-0.0029, -0.0022] (n=3) | reproduced |
| side: cosine→0 − cosine→10% | +0.0029 [+0.0026, +0.0033] (n=3) | contradicted |
| WSD sqrt 20% − cosine→0 | -0.0173 [-0.0206, -0.0140] (n=3) | better |

## RQ15. A half-cosine cooldown vs linear and 1−sqrt (12k, seeds 0–4)

| cooldown | cos − sqrt | cos − linear | sqrt − linear |
|---|---|---|---|
| 20% | +0.0084 [+0.0080, +0.0087] (n=5) second lower | +0.0040 [+0.0038, +0.0043] (n=5) second lower | -0.0043 [-0.0045, -0.0042] (n=5) first lower |
| 40% | +0.0034 [+0.0032, +0.0037] (n=5) second lower | +0.0040 [+0.0037, +0.0043] (n=5) second lower | +0.0006 [+0.0002, +0.0010] (n=5) second lower |

## RQ16. Does warmup length change the WSD-vs-cosine verdict? (12k, seeds 0–2)

| warmup | WSD sqrt 20% − cosine | verdict | cosine − cosine(300) | WSD − WSD(300) |
|---|---|---|---|---|
| 100 | -0.0227 [-0.0238, -0.0215] (n=3) | better | +0.0059 [+0.0020, +0.0098] (n=3) | +0.0023 [-0.0048, +0.0095] (n=3) |
| 300 | -0.0191 [-0.0234, -0.0148] (n=3) | better | – | – |
| 1000 | -0.0145 [-0.0221, -0.0068] (n=3) | better | -0.0040 [-0.0132, +0.0052] (n=3) | +0.0006 [-0.0049, +0.0062] (n=3) |
| 3000 | -0.0029 [-0.0061, +0.0004] (n=3) | equivalent | -0.0113 [-0.0181, -0.0044] (n=3) | +0.0049 [-0.0008, +0.0107] (n=3) |

## RQ17. Four times longer: 48k steps (393M tokens; seeds 0–2)

| comparison | difference | verdict |
|---|---|---|
| C1: 48k cosine at 6k − cosine trained to 6k | +0.1849 [+0.1814, +0.1884] (n=3) | reproduced |
| C1: 48k cosine at 12k − cosine trained to 12k | +0.1960 [+0.1927, +0.1993] (n=3) | reproduced |
| C1: 48k cosine at 24k − cosine trained to 24k | +0.1598 [+0.1585, +0.1610] (n=3) | reproduced |
| C2: WSD linear 20% − cosine | -0.0329 [-0.0415, -0.0243] (n=3) | better |
| C3: sqrt 20% − linear 20% | -0.0074 [-0.0095, -0.0052] (n=3) | reproduced |
| WSD sqrt 20% − cosine→0 | +0.0127 [+0.0027, +0.0228] (n=3) | worse |
| WSD sqrt 20% − linear→0 | +0.0103 [-0.0008, +0.0214] (n=3) | inconclusive |

## RQ18. A second corpus: WikiText-103 (12k steps, seeds 0–2)

Best LRs: cosine 0.0024, WSD 0.0024 (ratio 1.00).

| comparison | difference | verdict |
|---|---|---|
| C2: WSD linear 20% − cosine | -0.0094 [-0.0176, -0.0011] (n=3) | equivalent |
| C3: sqrt 20% − linear 20% | -0.0134 [-0.0158, -0.0111] (n=3) | reproduced |
| side: cosine→0 − cosine→10% | -0.0241 [-0.0354, -0.0128] (n=3) | reproduced |
| WSD sqrt 20% − cosine→0 | +0.0013 [-0.0062, +0.0088] (n=3) | equivalent |
| WSD sqrt 20% − linear→0 | +0.0140 [+0.0079, +0.0200] (n=3) | equivalent |
| cooldown 40% − 20% (1−sqrt) | -0.0193 [-0.0231, -0.0155] (n=3) | first lower |

## RQ19. Extending a finished 12k run to 24k: re-warmed cosine vs WSD (seeds 0–2)

| re-warmup | rewarm − WSD sqrt 20% (24k) | verdict | rewarm − cosine trained for 24k | spike (nats) |
|---|---|---|---|---|
| 300 | +0.0352 [+0.0301, +0.0403] (n=3) | reproduced | +0.0112 [+0.0077, +0.0147] (n=3) | +0.3414 |
| 1200 | +0.0369 [+0.0299, +0.0439] (n=3) | reproduced | +0.0130 [+0.0110, +0.0150] (n=3) | +0.3334 |
