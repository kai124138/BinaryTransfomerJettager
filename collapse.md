# Attention collapse

In some runs the attention block ends up giving the same output for every jet (all 62,000 validation jets), so it carries no information about the jet. A run counts as collapsed if that holds at its last saved checkpoint.

![Runs with attention collapsed](figures/collapsed_runs.png)

- Collapsed designs are fast: 28–41 ns, against 36–156 ns with working attention (standard size penalty).
- In 244 of 252 collapsed checkpoints the quantizers at the query, key and value inputs can only output 0. With working attention: 0 of 906.
- At 64 particles, ordinary and with β trained on different GPU models.
- With ordinary weights at an 8× size penalty, attention collapsed in 6 of 6 runs by the last saved checkpoint (0 of 6 at the standard penalty, same seeds).
- Cause: not known.

## On the FPGA

Built designs, split by whether the checkpoint they were built from has collapsed attention. alkaid (latency cutoff 4), Vivado 2023.2, XCU250. Ranges are over the designs.

<!-- collapsed-summary:start -->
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
<!-- collapsed-summary:end -->

![Test accuracy against routed LUTs](figures/accuracy_vs_luts.png)

Open markers are the collapsed designs. Each one:

<!-- collapsed-designs:start -->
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
<!-- collapsed-designs:end -->

Checkpoint = which checkpoint of the run was built: its most accurate one, its most accurate one under 40k estimated LUTs, or both. The rest of each design is in [`data/fpga_designs.csv`](data/fpga_designs.csv).

## Checkpoints

- A run trains for up to 3,000 epochs and saves a checkpoint whenever the model is on the front of validation accuracy against size (EBOPs, HGQ2's size estimate). That gives 4 to 31 checkpoints per run, 1,195 over the 93 runs.
- Most accurate checkpoint: behind the accuracy numbers and the first FPGA design.
- Most accurate checkpoint under 40k estimated LUTs: the second FPGA design.
- Last saved checkpoint (epoch 2,135 to 2,999): decides whether the run counts as collapsed.
- In 92 of 93 runs the most accurate checkpoint is saved before the last one, so a run can be scored before it collapsed: 4 runs at 32 particles, 2 at 64.

## SCRAMJet's floor and 1-bit minimum

SCRAMJet (arXiv:2611.00086) keeps at least 1 fraction bit on the attention activations (the floor) and at least 1 bit on the outputs of the attention's lookup tables (the 1-bit minimum). Same things in this recipe, 32 particles, seeds 101 to 106, collapsed runs:

<!-- floor:start -->
| Weights | Without the floor | With the floor | With the floor and the 1-bit minimum |
|---|---|---|---|
| BitLinear without β | 6 of 6 | 6 of 6 | 6 of 6 |
| Ordinary | 0 of 6 | 1 of 6 | 0 of 6 |
<!-- floor:end -->

- With the floor and the 1-bit minimum, attention is collapsed in 57 of 58 saved BitLinear-without-β checkpoints, and in 0 of 75 with ordinary weights.
- The minimum holds: every table output keeps at least 1 bit, in all 133 checkpoints. In the collapsed ones the softmax's exp table has 1 bit, so one non-zero output, as small as 2<sup>−70</sup>.
- The FPGA compiler (alkaid) converts only some checkpoints of these runs: 38 of 58 with BitLinear without β (none of seed 105), 22 of 75 with ordinary weights. 11 of 12 planned designs were built: all 6 of BitLinear without β (seed 106 gave two), 5 of 6 with ordinary weights (for seed 104 alkaid's test emulation stops).
- Converted designs can differ from the trained model: in 7 of 11 built designs at most 3 of the 62,000 validation predictions differ (BitLinear without β 5 of 6, ordinary weights 2 of 5); in the other 4, 14 to 692.
- One BitLinear-without-β design has working attention: seed 106, epoch 446, 63,259 routed LUTs, 57.6 ns, test 73.68 %.

![Test accuracy against routed LUTs, with the floor and the 1-bit minimum](figures/minimum_designs.png)

Grey: the same seeds without the floor. Each built design with the floor and the 1-bit minimum:

<!-- minimum-designs:start -->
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
<!-- minimum-designs:end -->

Not tested: the floor and the minimum on BitLinear with β.

## Where to look

- The test: [`code/tools/attention_test.py`](code/tools/attention_test.py)
- Per checkpoint: [`data/checkpoints.csv`](data/checkpoints.csv), [`data/quantizer_check.csv`](data/quantizer_check.csv), [`data/floor_runs.csv`](data/floor_runs.csv), [`data/minimum_runs.csv`](data/minimum_runs.csv)
- With the floor and the 1-bit minimum: [`data/minimum_designs.csv`](data/minimum_designs.csv), [`data/minimum_conversion.csv`](data/minimum_conversion.csv)
- Slides 8 and 12 in [`slides/slides.pdf`](slides/slides.pdf)
