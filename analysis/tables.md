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

| Particles | Weights | Runs | Macro AUC | Collapsed runs scored before the collapse |
|---|---|---|---|---|
| 32 | Ordinary | 39 | 0.9510 ± 0.0006 | 1 |
| 32 | BitLinear with β | 29 | 0.9468 ± 0.0011 | 3 |
| 32 | BitLinear without β | 9 | 0.9165 ± 0.0049 | 0 |
| 64 | Ordinary | 6 | 0.9577 ± 0.0004 | 1 |
| 64 | BitLinear with β | 6 | 0.9535 ± 0.0018 | 1 |
| 64 | BitLinear without β | 3 | 0.9263 ± 0.0015 | 0 |

## SCRAMJet's floor and 1-bit minimum

The floor: at least 1 fraction bit on the attention activations. The 1-bit minimum: at least 1 bit on the outputs of the attention's lookup tables, trained together with the floor. 32 particles, seeds 101 to 106. Runs collapsed at the last saved checkpoint:

| Weights | Without the floor | With the floor | With the floor and the 1-bit minimum |
|---|---|---|---|
| BitLinear without β | 6 of 6 | 6 of 6 | 6 of 6 |
| Ordinary | 0 of 6 | 1 of 6 | 0 of 6 |

## FPGA designs with the floor and the 1-bit minimum

Per run, up to two designs were planned, from the checkpoints the compiler converts: the most accurate one, and the most accurate one under 40k estimated LUTs. Last column: validation jets, of 62,000, whose predicted class differs between the converted design and the trained model.

- No checkpoint converted: BitLinear without β, seed 105 (9 saved).
- Not built: Ordinary, seed 104, epoch 2443.

| Weights | Seed | Epoch | Routed LUTs | Latency [ns] | Test accuracy [%] | Attention | Predictions differing from the trained model |
|---|---|---|---|---|---|---|---|
| BitLinear without β | 101 | 486 | 39,501 | 34.7 | 72.34 | collapsed | 0 |
| BitLinear without β | 102 | 1481 | 36,490 | 32.7 | 72.92 | collapsed | 0 |
| BitLinear without β | 103 | 2983 | 19,065 | 26.9 | 72.41 | collapsed | 692 |
| BitLinear without β | 104 | 993 | 36,897 | 34.2 | 71.63 | collapsed | 0 |
| BitLinear without β | 106 | 446 | 63,259 | 57.6 | 73.68 | working | 0 |
| BitLinear without β | 106 | 961 | 36,813 | 33.5 | 73.56 | collapsed | 0 |
| Ordinary | 101 | 965 | 284,578 | 114.2 | 78.96 | working | 1 |
| Ordinary | 102 | 967 | 324,787 | 135.6 | 78.97 | working | 14 |
| Ordinary | 103 | 992 | 311,464 | 115.0 | 78.82 | working | 80 |
| Ordinary | 105 | 887 | 312,832 | 148.0 | 79.02 | working | 0 |
| Ordinary | 106 | 1447 | 255,682 | 115.3 | 78.92 | working | 474 |

## FPGA designs with collapsed and with working attention

Built designs, by the attention of the checkpoint each was built from. Ranges over the designs.

| Particles | Weights | Attention | Designs | Routed LUTs | DSPs | Latency [ns] | Test accuracy [%] |
|---|---|---|---|---|---|---|---|
| 32 | Ordinary | collapsed | 1 | 38,350 | 0 | 40 | 78.44 |
| 32 | Ordinary | working | 40 | 42,580–322,908 | 0–143 | 51–135 | 78.44–79.22 |
| 32 | BitLinear with β | collapsed | 5 | 26,049–40,002 | 0 | 31–39 | 77.23–77.89 |
| 32 | BitLinear with β | working | 34 | 19,787–352,324 | 0–491 | 36–134 | 75.31–78.60 |
| 32 | BitLinear without β | collapsed | 10 | 22,541–50,639 | 0 | 28–39 | 71.57–73.41 |
| 64 | Ordinary | collapsed | 1 | 30,482 | 0 | 35 | 80.17 |
| 64 | Ordinary | working | 6 | 84,767–383,668 | 0 | 70–156 | 80.65–80.95 |
| 64 | BitLinear with β | collapsed | 5 | 37,238–49,045 | 0 | 34–41 | 79.66–79.99 |
| 64 | BitLinear with β | working | 3 | 28,762–390,869 | 0–309 | 37–135 | 79.52–80.61 |
| 64 | BitLinear without β | collapsed | 5 | 31,964–51,234 | 0 | 30–34 | 71.86–75.70 |

## Every FPGA design with collapsed attention

Checkpoint: the most accurate one of its run, the most accurate one under 40k estimated LUTs, or both.

| Particles | Weights | Seed | Epoch | Checkpoint | Routed LUTs | DSPs | Latency [ns] | Clock [ns] | Test accuracy [%] |
|---|---|---|---|---|---|---|---|---|---|
| 32 | Ordinary | 119 | 2896 | under 40k | 38,350 | 0 | 39.8 | 4.42 | 78.44 |
| 32 | BitLinear with β | 103 | 2485 | under 40k | 26,049 | 0 | 31.3 | 3.91 | 77.23 |
| 32 | BitLinear with β | 106 | 1964 | under 40k | 26,692 | 0 | 33.0 | 4.13 | 77.73 |
| 32 | BitLinear with β | 121 | 979 | under 40k | 33,395 | 0 | 35.0 | 4.37 | 77.54 |
| 32 | BitLinear with β | 130 | 772 | both | 39,710 | 0 | 34.1 | 4.26 | 77.78 |
| 32 | BitLinear with β | 114 | 967 | both | 40,002 | 0 | 39.1 | 4.34 | 77.89 |
| 32 | BitLinear without β | 108 | 2409 | both | 22,541 | 0 | 27.9 | 3.99 | 72.83 |
| 32 | BitLinear without β | 101 | 1242 | both | 25,465 | 0 | 31.3 | 3.91 | 71.88 |
| 32 | BitLinear without β | 102 | 2471 | both | 25,529 | 0 | 32.7 | 4.09 | 72.86 |
| 32 | BitLinear without β | 104 | 1012 | both | 38,041 | 0 | 34.9 | 4.36 | 73.24 |
| 32 | BitLinear without β | 103 | 971 | both | 38,118 | 0 | 35.5 | 4.44 | 71.99 |
| 32 | BitLinear without β | 107 | 960 | both | 38,175 | 0 | 37.2 | 4.14 | 71.97 |
| 32 | BitLinear without β | 105 | 958 | both | 41,735 | 0 | 36.8 | 4.09 | 71.57 |
| 32 | BitLinear without β | 106 | 694 | under 40k | 42,004 | 0 | 38.8 | 4.31 | 72.33 |
| 32 | BitLinear without β | 106 | 654 | most accurate | 45,382 | 0 | 36.6 | 4.07 | 73.41 |
| 32 | BitLinear without β | 109 | 739 | most accurate | 50,639 | 0 | 38.1 | 4.24 | 72.23 |
| 64 | Ordinary | 101 | 2953 | under 40k | 30,482 | 0 | 34.7 | 4.34 | 80.17 |
| 64 | BitLinear with β | 103 | 1297 | both | 37,238 | 0 | 36.1 | 4.52 | 79.99 |
| 64 | BitLinear with β | 104 | 1454 | under 40k | 39,843 | 0 | 37.0 | 4.62 | 79.66 |
| 64 | BitLinear with β | 106 | 1411 | both | 39,948 | 0 | 38.3 | 4.26 | 79.94 |
| 64 | BitLinear with β | 105 | 1434 | both | 41,055 | 0 | 34.4 | 4.30 | 79.72 |
| 64 | BitLinear with β | 104 | 898 | most accurate | 49,045 | 0 | 40.8 | 4.53 | 79.99 |
| 64 | BitLinear without β | 103 | 1478 | both | 31,964 | 0 | 34.0 | 4.25 | 74.85 |
| 64 | BitLinear without β | 101 | 2710 | under 40k | 33,838 | 0 | 30.0 | 3.75 | 74.98 |
| 64 | BitLinear without β | 102 | 1600 | under 40k | 35,904 | 0 | 32.2 | 4.03 | 71.86 |
| 64 | BitLinear without β | 101 | 1929 | most accurate | 43,958 | 0 | 33.6 | 4.20 | 75.70 |
| 64 | BitLinear without β | 102 | 1107 | most accurate | 51,234 | 0 | 33.5 | 4.19 | 74.58 |

## 8× size penalty: the comparison with these designs added

32 particles. Ordinary weights trained with the size penalty multiplied by 8 (seeds 101 to 106), added to the ordinary-weight designs; the BitLinear designs are those of the standard size penalty. A pair = a BitLinear design (with or without β) and an ordinary-weight design with at least as many routed LUTs, or at least as much latency. An exception = a pair in which the BitLinear design is not less accurate (equal test accuracy counts as an exception). The last three columns count the BitLinear-with-β designs that have an ordinary-weight design with the same or fewer routed LUTs, and those less accurate than the most accurate and than the least accurate of those.

| Ordinary-weight designs | Pairs by routed LUTs | Exceptions | Pairs by latency | Exceptions | BitLinear-with-β designs with one of the same size or smaller | Below the most accurate of those | Below the least accurate of those |
|---|---|---|---|---|---|---|---|
| Standard size penalty | 1,590 | 0 | 1,567 | 0 | 32 of 39 | 32 | 31 |
| Standard and 8× size penalty | 1,734 (144 with an 8× design) | 9 | 1,760 (193 with an 8× design) | 15 | 39 of 39 | 39 | 6 |

## Earlier: transformer trained with HGQ2

Before LEAF. Macro AUC on the 260,000 test jets, mean ± standard deviation over 3 seeds. FP32 = floating point; W8A8 = 8-bit weights and activations; W1A8, W1A6, W1A4 = binary weights with 8-, 6- and 4-bit activations.

| Particles | FP32 | W8A8 | W1A8 | W1A6 | W1A4 |
|---|---|---|---|---|---|
| 8 | 0.8864 ± 0.0005 | 0.8862 ± 0.0009 | 0.8712 ± 0.0016 | 0.8689 ± 0.0020 | 0.8534 ± 0.0012 |
| 16 | 0.9128 ± 0.0013 | 0.9124 ± 0.0014 | 0.8956 ± 0.0002 | 0.8910 ± 0.0009 | 0.8693 ± 0.0021 |
| 32 | 0.9374 ± 0.0017 | 0.9358 ± 0.0011 | 0.9052 ± 0.0079 | 0.9022 ± 0.0009 | 0.8833 ± 0.0013 |
| 64 | 0.9486 ± 0.0012 | 0.9448 ± 0.0011 | 0.9121 ± 0.0116 | 0.9136 ± 0.0061 | 0.9073 ± 0.0009 |
