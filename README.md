# BitLinear in LEAF

BitLinear (BitNet's binary weights) in the lookup tables of LEAF, a transformer jet tagger for FPGAs.

Every BitLinear design is less accurate than every ordinary-weight design with at least as many routed LUTs, and than every one with at least as much latency.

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

In progress. Not done: RTL simulation, SCRAMJet's 1-bit minimum on the attention tables' outputs, AUC without β at 64 particles.

## References

[LEAF](https://github.com/arianna-cox/LEAF_transformer) arXiv:2610.27078 · BitNet arXiv:2310.11453 · [HGQ2](https://github.com/calad0i/HGQ2) · SCRAMJet arXiv:2611.00086
