# Claims report

Peak LR: cosine 0.0024, WSD 0.0012. Differences are paired by seed, final validation loss (nats), mean [95% CI]. Equivalence margin ±0.02.

## C1. Cosine is only optimal when its cycle matches the training length

| length | mid-run checkpoint of 24k cosine − cosine trained to that length | verdict |
|---|---|---|
| 3000 | +0.1636 [+0.1515, +0.1757] (n=3) | reproduced |
| 6000 | +0.1685 [+0.1666, +0.1704] (n=3) | reproduced |
| 12000 | +0.1324 [+0.1303, +0.1344] (n=3) | reproduced |

## C2. Constant LR + 20% linear cooldown matches cosine at every length

| length | WSD linear 20% − cosine | verdict |
|---|---|---|
| 3000 | -0.0202 [-0.0238, -0.0166] (n=5) | better |
| 6000 | -0.0192 [-0.0235, -0.0148] (n=5) | better |
| 12000 | -0.0159 [-0.0189, -0.0130] (n=5) | equivalent |
| 24000 | -0.0182 [-0.0218, -0.0146] (n=5) | better |

## C3. A 1−sqrt cooldown beats linear, and the gap grows with length

| length | sqrt 20% − linear 20% | verdict | sqrt 20% − cosine |
|---|---|---|---|
| 3000 | -0.0012 [-0.0017, -0.0007] (n=5) | reproduced | -0.0214 [-0.0252, -0.0177] (n=5) |
| 6000 | -0.0028 [-0.0030, -0.0026] (n=5) | reproduced | -0.0220 [-0.0265, -0.0175] (n=5) |
| 12000 | -0.0043 [-0.0045, -0.0042] (n=5) | reproduced | -0.0203 [-0.0233, -0.0172] (n=5) |
| 24000 | -0.0058 [-0.0061, -0.0056] (n=5) | reproduced | -0.0240 [-0.0276, -0.0204] (n=5) |

Gap growth (gap at 24000 − gap at 3000; negative = gap grows): -0.0046 [-0.0052, -0.0040] (n=5) → reproduced

## C4. Cooldown length (at 12000 steps)

| cooldown | linear − cosine | sqrt − cosine |
|---|---|---|
| 5% | +0.0201 [+0.0153, +0.0248] (n=3) | +0.0132 [+0.0083, +0.0180] (n=3) |
| 10% | +0.0011 [-0.0035, +0.0057] (n=3) | -0.0050 [-0.0095, -0.0006] (n=3) |
| 20% | -0.0159 [-0.0189, -0.0130] (n=5) | -0.0203 [-0.0233, -0.0172] (n=5) |
| 40% | -0.0244 [-0.0293, -0.0195] (n=3) | -0.0236 [-0.0293, -0.0179] (n=3) |
| 60% | -0.0241 [-0.0298, -0.0185] (n=3) | -0.0164 [-0.0223, -0.0105] (n=3) |

linear: 10% beats cosine: inconclusive; 20% beats cosine: reproduced; 5% within ±0.02 of cosine: worse; 40% vs 20% -0.0096 [-0.0101, -0.0090] (n=3) → plateau: reproduced

sqrt: 10% beats cosine: reproduced; 20% beats cosine: reproduced; 5% within ±0.02 of cosine: equivalent; 40% vs 20% -0.0045 [-0.0060, -0.0030] (n=3) → plateau: reproduced

## C5. LR sensitivity and optimal peak LR (6000 steps, 2 seeds)

| peak LR | cosine | WSD linear 20% |
|---|---|---|
| 0.0003 | 1.9444 | 1.8667 |
| 0.0006 | 1.8565 | 1.8136 |
| 0.0012 | 1.8147 | 1.7937 |
| 0.0024 | 1.8118 | 1.7986 |
| 0.0048 | 1.8594 | 1.8482 |

Best WSD LR / best cosine LR = 0.50 (Hägele et al.: about 0.5).

## Cosine to 0 vs cosine to 10% (12000 steps)

cosine→0 − cosine→10%: -0.0122 [-0.0146, -0.0098] (n=3) → reproduced (Hägele et al.: annealing to zero lowers loss)
WSD linear 20% − cosine→0: -0.0026 [-0.0053, +0.0001] (n=3) → equivalent
WSD sqrt 20% − cosine→0: -0.0069 [-0.0097, -0.0041] (n=3) → equivalent

## C6. One constant-LR run + cooldowns replaces separate cosine runs

Covering lengths [3000, 6000, 12000, 24000] takes 45000 steps with separate cosine runs and 28200 steps with one trunk + 20% cooldowns (63% of the compute). Losses match at every length (from C2): yes.

## Validity check

Branched − from-scratch WSD (12000 steps, seed 0): +0.00000 nats.
