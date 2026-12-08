# Result tables

Written by `python analysis/make_tables.py --write` from the CSV files in `data/`. Do not edit by hand.

- Weights: ordinary = LEAF as released; BitLinear with β = β·sign(w) with a trained β; BitLinear without β = sign(w).
- Collapsed attention at a checkpoint: the attention block gives the same output for every jet.
- Collapsed run: attention is collapsed at the last saved checkpoint of the run.
- Spread over runs: mean ± standard deviation.

## Runs and FPGA designs

Per run, up to two designs were planned: its most accurate checkpoint, and its most accurate checkpoint under 40k estimated LUTs.

| Particles | Weights | Runs | FPGA designs built (up to 2 per run) |
|---|---|---|---|
| 32 | Ordinary | 39 | 41 of 41 |
| 32 | BitLinear with β | 30 | 39 of 39 |
| 32 | BitLinear without β | 9 | 10 of 11 (one design crashes Vivado) |
| 64 | Ordinary | 6 | 7 of 7 |
| 64 | BitLinear with β | 6 | 8 of 8 |
| 64 | BitLinear without β | 3 | 5 of 5 |

## Accuracy

Each run once, at its most accurate saved checkpoint (validation, 62,000 jets). Test accuracy (260,000 jets) is the bit-exact emulation of the FPGA design built from that checkpoint.

| Particles | Weights | Runs | Collapsed runs | Validation accuracy [%] | Test accuracy [%] | Of these, scored before the collapse |
|---|---|---|---|---|---|---|
| 32 | Ordinary | 39 | 1 of 39 | 79.33 ± 0.15 | 78.94 ± 0.13 | 1 |
| 32 | BitLinear with β | 30 | 5 of 30 | 78.43 ± 0.25 | 78.13 ± 0.22 | 3 |
| 32 | BitLinear without β | 9 | 9 of 9 | 72.52 ± 0.71 | 72.44 ± 0.66 | 0 |
| 64 | Ordinary | 6 | 1 of 6 | 81.13 ± 0.10 | 80.83 ± 0.11 | 1 |
| 64 | BitLinear with β | 6 | 5 of 6 | 80.22 ± 0.36 | 80.03 ± 0.30 | 1 |
| 64 | BitLinear without β | 3 | 3 of 3 | 75.12 ± 0.65 | 75.04 ± 0.59 | 0 |

## AUC

Test set, the FPGA design built from each run's most accurate checkpoint. Macro AUC = mean of the five one-vs-rest AUCs on softmax outputs.

- Left out: BitLinear with β, 32 particles, seed 119: 202,198 correct test jets when scored for the AUC, 202,197 in the build record.
- Not scored: BitLinear without β at 64 particles.

| Particles | Weights | Runs | Macro AUC | Collapsed runs scored before the collapse |
|---|---|---|---|---|
| 32 | Ordinary | 39 | 0.9510 ± 0.0006 | 1 |
| 32 | BitLinear with β | 29 | 0.9468 ± 0.0011 | 3 |
| 32 | BitLinear without β | 9 | 0.9165 ± 0.0049 | 0 |
| 64 | Ordinary | 6 | 0.9577 ± 0.0004 | 1 |
| 64 | BitLinear with β | 6 | 0.9535 ± 0.0018 | 1 |

## SCRAMJet's floor

At least 1 fraction bit on the attention activations; 32 particles, seeds 101 to 106, each trained with and without the floor. Runs collapsed at the last saved checkpoint:

| Weights | Without the floor | With the floor |
|---|---|---|
| BitLinear without β | 6 of 6 | 6 of 6 |
| Ordinary | 0 of 6 | 1 of 6 |

## Earlier: transformer trained with HGQ2

Before LEAF. Macro AUC on the 260,000 test jets, mean ± standard deviation over 3 seeds. FP32 = floating point; W8A8 = 8-bit weights and activations; W1A8, W1A6, W1A4 = binary weights with 8-, 6- and 4-bit activations.

| Particles | FP32 | W8A8 | W1A8 | W1A6 | W1A4 |
|---|---|---|---|---|---|
| 8 | 0.8864 ± 0.0005 | 0.8862 ± 0.0009 | 0.8712 ± 0.0016 | 0.8689 ± 0.0020 | 0.8534 ± 0.0012 |
| 16 | 0.9128 ± 0.0013 | 0.9124 ± 0.0014 | 0.8956 ± 0.0002 | 0.8910 ± 0.0009 | 0.8693 ± 0.0021 |
| 32 | 0.9374 ± 0.0017 | 0.9358 ± 0.0011 | 0.9052 ± 0.0079 | 0.9022 ± 0.0009 | 0.8833 ± 0.0013 |
| 64 | 0.9486 ± 0.0012 | 0.9448 ± 0.0011 | 0.9121 ± 0.0116 | 0.9136 ± 0.0061 | 0.9073 ± 0.0009 |
