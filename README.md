# BitLinear in LEAF

Work in progress. Code and data for testing whether binary weights (BitLinear, from BitNet) make LEAF, a lookup-table transformer jet tagger, smaller or faster on an FPGA.

**Result so far:** with BitLinear, LEAF is less accurate at 32 and 64 particles. Every BitLinear FPGA design is less accurate than every ordinary-weight design with at least as many routed LUTs, and than every one with at least as much latency.

![Test accuracy against routed LUTs](figures/accuracy_vs_luts.png)

One point per built design. Open markers: attention collapsed (the attention block gives the same output for every jet). Yellow: published designs from other build flows, not rebuilt here. The same plot against latency is in [`figures/`](figures/).

## Setup

- hls4ml LHC jet dataset, 5 classes, pT, η, φ per particle, first 32 or 64 particles.
- Weights inside LEAF's tables: ordinary (LEAF as released), BitLinear with β (β·sign(w), β trained), BitLinear without β (sign(w)).
- LEAF's training recipe. The two fixes to LEAF's release that every run uses are in [`code/README.md`](code/README.md).
- Per run, up to two checkpoints are built: the most accurate one, and the most accurate one under 40k estimated LUTs.
- alkaid (latency cutoff 4 for builds, 2 for estimates), Vivado 2023.2, XCU250, 1 ns clock requested (3.7–7.5 ns achieved).

## Accuracy

Mean ± standard deviation over runs, each run at its most accurate saved checkpoint (picked on 62,000 validation jets). Test is the bit-exact emulation of the FPGA design built from that checkpoint (260,000 jets). A run is collapsed if its attention is collapsed at the last saved checkpoint.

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

More tables (designs built, AUC, SCRAMJet's floor): [`analysis/tables.md`](analysis/tables.md). Slides: [`slides/slides.pdf`](slides/slides.pdf).

## Caveats

- For 4 collapsed runs at 32 particles and 2 at 64, the scored checkpoint is from before the collapse.
- The smallest ordinary-weight designs come from the one ordinary-weight run per particle count whose attention collapsed. Below 38,350 routed LUTs at 32 particles there is no ordinary-weight design.
- At 64 particles, ordinary weights and BitLinear with β trained on different GPU models, so every 64-particle comparison carries that difference.
- SCRAMJet's floor on the attention activations (at least 1 fraction bit) did not stop the collapse without β (6 of 6 runs). Their 1-bit minimum on the attention tables' outputs is not tested yet.
- Not done yet: RTL simulation, LUT counts of the SCRAMJet-floor runs, AUC for BitLinear without β at 64 particles, and one 32-particle design that crashes Vivado.

## What's here

- [`data/`](data/): the results as CSV (runs, checkpoints, FPGA designs), with a column guide
- [`analysis/`](analysis/): scripts that rebuild the figures and tables from `data/` and recheck the numbers
- [`code/`](code/): the BitLinear layers, a patch for LEAF, and the tools used. LEAF itself is not included; `code/setup_leaf.sh` fetches it. Lines taken from LEAF and HGQ2 are marked ([`code/README.md`](code/README.md)).
- [`slides/`](slides/): slides (PDF and Beamer source)

```
python analysis/check_results.py
pip install -r requirements.txt && python analysis/make_figures.py
```

## References

LEAF: arXiv:2610.27078, [code](https://github.com/arianna-cox/LEAF_transformer). BitNet: arXiv:2310.11453. [HGQ2](https://github.com/calad0i/HGQ2). SCRAMJet: arXiv:2611.00086. HGQ-LUT: arXiv:2604.22293. Alkaid: arXiv:2610.04808.
