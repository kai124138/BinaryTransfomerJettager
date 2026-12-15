# BitLinear in LEAF

BitLinear (BitNet's binary weights) in the lookup tables of LEAF, a transformer jet tagger for FPGAs.

At the standard size penalty, every BitLinear design is less accurate than every ordinary-weight design with at least as many routed LUTs, and than every one with at least as much latency.

![Test accuracy against routed LUTs](figures/accuracy_vs_luts.png)

![Test accuracy against latency](figures/accuracy_vs_latency.png)

<!-- tables:start -->
| Particles | Weights | Runs | Collapsed runs | Validation accuracy [%] | Test accuracy [%] | Of these, scored before the collapse |
|---|---|---|---|---|---|---|
| 32 | Ordinary | 39 | 1 of 39 | 79.33 ± 0.15 | 78.94 ± 0.13 | 1 |
| 32 | BitLinear with β | 30 | 5 of 30 | 78.43 ± 0.25 | 78.13 ± 0.22 | 3 |
| 32 | BitLinear without β | 9 | 9 of 9 | 72.52 ± 0.71 | 72.44 ± 0.66 | 0 |
| 64 | Ordinary | 6 | 1 of 6 | 81.13 ± 0.10 | 80.83 ± 0.11 | 1 |
| 64 | BitLinear with β | 6 | 5 of 6 | 80.22 ± 0.36 | 80.03 ± 0.30 | 1 |
| 64 | BitLinear without β | 3 | 3 of 3 | 75.12 ± 0.65 | 75.04 ± 0.59 | 0 |
<!-- tables:end -->

Mean ± std over runs, each at its most accurate [checkpoint](collapse.md#checkpoints). Test = bit-exact emulation of the built design.

Collapsed = the attention block gives the same output for every jet. More on that in [collapse.md](collapse.md).

- **Weights:** ordinary = LEAF as released; with β = β·sign(w), β trained; without β = sign(w)
- **Data:** hls4ml LHC jets, pT, η, φ per particle, 32 or 64 particles
- **FPGA:** alkaid (latency cutoff 4), Vivado 2023.2, XCU250
- **Conversion test** (converted design against trained model, 62,000 validation jets, pass = at most 3 predictions differ): 106 of 110 designs pass at the standard size penalty, 9 of 10 at 8×, 7 of 11 with SCRAMJet's 1-bit minimum

## 8× size penalty

![Test accuracy against routed LUTs and latency, with ordinary weights at an 8× size penalty](figures/penalty8x.png)

- **Run:** ordinary weights with the size penalty multiplied by 8, seeds 101–106, 32 particles. The BitLinear designs here are the standard-penalty ones.
- **Designs:** 10, 15,029–135,053 routed LUTs, 77.57–78.47 % test; 5 below 38,350 LUTs (the smallest ordinary-weight design at the standard penalty), 4 of them with working attention. The 15,029-LUT design (collapsed attention) fails the conversion test: 5 of 62,000 predictions differ.
- **Comparison:** with these designs added, 9 of 1,734 LUT pairs and 15 of 1,760 latency pairs are exceptions. Counted the other way, every BitLinear-with-β design has an ordinary-weight design of the same size or smaller that is more accurate, 39 of 39 (36 of 39 counting only the 8× designs that pass the conversion test).
- **Attention:** collapsed at the last saved checkpoint in 6 of 6 runs (0 of 6 at the standard penalty, same seeds).

## AUC

![Test macro AUC against routed LUTs](figures/auc_vs_luts.png)

<!-- auc:start -->
| Particles | Weights | Runs | Macro AUC | Collapsed runs scored before the collapse |
|---|---|---|---|---|
| 32 | Ordinary | 39 | 0.9510 ± 0.0006 | 1 |
| 32 | BitLinear with β | 29 | 0.9468 ± 0.0011 | 3 |
| 32 | BitLinear without β | 9 | 0.9165 ± 0.0049 | 0 |
| 64 | Ordinary | 6 | 0.9577 ± 0.0004 | 1 |
| 64 | BitLinear with β | 6 | 0.9535 ± 0.0018 | 1 |
| 64 | BitLinear without β | 3 | 0.9263 ± 0.0015 | 0 |
<!-- auc:end -->

Macro AUC on the test set (softmax outputs), the design built from each run's most accurate checkpoint. One BitLinear-with-β design at 32 particles is left out: its scoring pass differs from the build record by one jet.

## Earlier results

Before LEAF: a transformer trained with HGQ2 (2 encoder blocks, width 32, 4 heads), with floating-point, 8-bit and binary weights. Macro AUC on the 260,000 test jets, mean ± std over 3 seeds.

<img src="figures/earlier_hgq2_auc.png" width="520" alt="Macro AUC against number of particles for the transformer trained with HGQ2">

<!-- earlier:start -->
| Particles | FP32 | W8A8 | W1A8 | W1A6 | W1A4 |
|---|---|---|---|---|---|
| 8 | 0.8864 ± 0.0005 | 0.8862 ± 0.0009 | 0.8712 ± 0.0016 | 0.8689 ± 0.0020 | 0.8534 ± 0.0012 |
| 16 | 0.9128 ± 0.0013 | 0.9124 ± 0.0014 | 0.8956 ± 0.0002 | 0.8910 ± 0.0009 | 0.8693 ± 0.0021 |
| 32 | 0.9374 ± 0.0017 | 0.9358 ± 0.0011 | 0.9052 ± 0.0079 | 0.9022 ± 0.0009 | 0.8833 ± 0.0013 |
| 64 | 0.9486 ± 0.0012 | 0.9448 ± 0.0011 | 0.9121 ± 0.0116 | 0.9136 ± 0.0061 | 0.9073 ± 0.0009 |
<!-- earlier:end -->

W1 = binary weights; A8, A6, A4 = activation bits. Code and the rest of those results: [the earlier tree](https://github.com/kai124138/BinaryTransfomerJettager/tree/4c08c0e9e020a88ec5b368226884074f15c10131).

## Contents

| | |
|---|---|
| [`data/`](data/) | results as CSV: runs, checkpoints, FPGA designs |
| [`analysis/`](analysis/) | figures, tables and number checks, all from `data/` |
| [`code/`](code/) | BitLinear layers, patch for LEAF, tools |
| [`slides/`](slides/) | 13 slides |

## Usage

```
python analysis/check_results.py
python analysis/make_figures.py    # pip install -r requirements.txt
sh code/setup_leaf.sh              # fetches LEAF and applies the patch
```

## Status

Running: BitLinear with β at an 8× size penalty. Done: SCRAMJet's 1-bit minimum on the attention tables' outputs (results on [collapse.md](collapse.md#scramjets-floor-and-1-bit-minimum)), AUC without β at 64 particles, ordinary weights at an 8× size penalty, and the conversion test on every built design. FPGA numbers are after place and route; no RTL simulation.

## References

[LEAF](https://github.com/arianna-cox/LEAF_transformer) arXiv:2610.27078 · BitNet arXiv:2310.11453 · [HGQ2](https://github.com/calad0i/HGQ2) · SCRAMJet arXiv:2611.00086
