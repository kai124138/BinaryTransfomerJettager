# BitLinear in LEAF: binary weights in a lookup-table transformer jet tagger

This repository holds the code, result data, figures and slides of a study that puts **BitLinear**, the binary-weight layer of BitNet, into **LEAF**, a transformer jet tagger whose dense layers are learned lookup tables built for FPGAs. The question: do binary weights make LEAF smaller or faster on an FPGA at the same accuracy?

**Result.** With BitLinear, LEAF is less accurate at 32 and 64 particles: every BitLinear FPGA design is less accurate than every ordinary-weight design with at least as many routed LUTs, and than every one with at least as much latency.

![Test accuracy against routed LUTs](figures/accuracy_vs_luts.png)

*Test accuracy against routed LUTs, every built design. Dashed lines join the best designs of each kind of weights. Open markers are designs with collapsed attention (explained below). Yellow markers are published designs from other build flows, not rebuilt here.*

## What was compared

| Weights | What each lookup table's small network uses during training |
|---|---|
| Ordinary | LEAF's weights as released |
| BitLinear with β | β·sign(w), with one trained β per small network per layer (BitLinear's β, not the HGQ size-penalty β) |
| BitLinear without β | sign(w) |

- **Task:** jet tagging on the hls4ml LHC jet dataset (5 classes; 3 features per particle: pT, η, φ), with the first 32 or 64 particles of each jet, which the dataset orders by pT.
- **Training:** LEAF's released code and recipe. The changes are the weights, a `--seed` option, and two fixes to the release that every run here uses ([`code/README.md`](code/README.md)). Within one kind of weights the runs differ in the random seed and in the GPU model they ran on ([`data/runs.csv`](data/runs.csv)).
- **FPGA designs:** for each run, its most accurate checkpoint and its most accurate one under 40k estimated LUTs were converted with alkaid and built with Vivado 2023.2 for an XCU250, with a 1 ns clock requested. Built designs use alkaid's latency cutoff 4; the LUT estimates use cutoff 2.
- **Accuracy:** validation accuracy (62,000 jets) is used to pick checkpoints. Test accuracy (260,000 jets) is the bit-exact emulation of the built design.
- **Collapsed attention:** at some checkpoints the attention block gives the same output for every jet, so it carries no information about the jet. A run is called collapsed if this holds at its last saved checkpoint.

## Results

Numbers over runs are mean ± standard deviation. The tables are written from [`data/`](data/) by [`analysis/make_tables.py`](analysis/make_tables.py); [`analysis/check_results.py`](analysis/check_results.py) recomputes them and the counts quoted on this page.

<!-- tables:start -->
### Runs and FPGA designs

Per run, up to two designs were planned: its most accurate checkpoint, and its most accurate checkpoint under 40k estimated LUTs.

| Particles | Weights | Runs | FPGA designs built (up to 2 per run) |
|---|---|---|---|
| 32 | Ordinary | 39 | 41 of 41 |
| 32 | BitLinear with β | 30 | 39 of 39 |
| 32 | BitLinear without β | 9 | 10 of 11 (one design crashes Vivado) |
| 64 | Ordinary | 6 | 7 of 7 |
| 64 | BitLinear with β | 6 | 8 of 8 |
| 64 | BitLinear without β | 3 | 5 of 5 |

### Accuracy

Each run once, at its most accurate saved checkpoint (validation, 62,000 jets). Test accuracy (260,000 jets) is the bit-exact emulation of the FPGA design built from that checkpoint.

| Particles | Weights | Runs | Collapsed runs | Validation accuracy [%] | Test accuracy [%] | Of these, scored before the collapse |
|---|---|---|---|---|---|---|
| 32 | Ordinary | 39 | 1 of 39 | 79.33 ± 0.15 | 78.94 ± 0.13 | 1 |
| 32 | BitLinear with β | 30 | 5 of 30 | 78.43 ± 0.25 | 78.13 ± 0.22 | 3 |
| 32 | BitLinear without β | 9 | 9 of 9 | 72.52 ± 0.71 | 72.44 ± 0.66 | 0 |
| 64 | Ordinary | 6 | 1 of 6 | 81.13 ± 0.10 | 80.83 ± 0.11 | 1 |
| 64 | BitLinear with β | 6 | 5 of 6 | 80.22 ± 0.36 | 80.03 ± 0.30 | 1 |
| 64 | BitLinear without β | 3 | 3 of 3 | 75.12 ± 0.65 | 75.04 ± 0.59 | 0 |

### AUC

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

### SCRAMJet's floor

At least 1 fraction bit on the attention activations; 32 particles, seeds 101 to 106, each trained with and without the floor. Runs collapsed at the last saved checkpoint:

| Weights | Without the floor | With the floor |
|---|---|---|
| BitLinear without β | 6 of 6 | 6 of 6 |
| Ordinary | 0 of 6 | 1 of 6 |
<!-- tables:end -->

### More figures

**Test accuracy against latency**, same designs as in the figure at the top.

![Test accuracy against latency](figures/accuracy_vs_latency.png)

**Best validation accuracy at a given size**, over every saved checkpoint, against the LUT count estimated by alkaid.

![Best validation accuracy against estimated LUTs](figures/pareto_fronts_checkpoints.png)

### What to keep in mind

- **Which checkpoint is scored.** Each run is scored at its most accurate saved checkpoint. For 4 collapsed runs at 32 particles and 2 at 64, that checkpoint is from before the attention collapsed.
- **Small designs.** At the smallest sizes, the ordinary-weight designs in the comparison come from the one ordinary-weight run per particle count whose attention collapsed. Below 38,350 routed LUTs at 32 particles no ordinary-weight design was built.
- **GPU models at 64 particles.** Ordinary weights and BitLinear with β were trained on different GPU models (A100-SXM4-80GB and A100-PCIE-40GB). This applies to every 64-particle comparison, including the result at the top.
- **Collapse counts.** With β against ordinary weights at 32 particles (5 of 30 against 1 of 39 runs) is too few runs to call a difference.
- **SCRAMJet.** SCRAMJet reports attention failing through "virtual channels": channels with zero bits that pass signal in training but are zero on the FPGA.
  - That was not found here. In the 1,158 checkpoints examined, the only quantizer element flagged as able to behave this way (in 97 of them) is the input of the softmax table, which receives only inputs ≥ 0 and outputs 0 for those in training and in inference. The 6 checkpoints run in both modes (2 of them with collapsed attention) gave the same predictions for all 62,000 validation jets.
  - In 244 of the 252 examined checkpoints with collapsed attention, the quantizers at the query, key and value inputs can only output 0 (0 of the 906 with working attention).
  - SCRAMJet's floor on the attention activations (at least 1 fraction bit) did not prevent the collapse without β (6 of 6 runs). Their 1-bit minimum on the attention tables' outputs was not tested, and BitLinear with β was not tested with the floor.
- **Published points** on the figures were built on other devices or with other tool versions ([`data/published_points.csv`](data/published_points.csv)).
- **No design met the 1 ns clock request**; the achieved clock periods are 3.7–7.5 ns.

### Not done

- RTL simulation of the designs (test accuracy is the bit-exact emulation).
- LUT counts of the SCRAMJet-floor runs, and SCRAMJet's 1-bit minimum on the attention tables' outputs.
- One 32-particle design (BitLinear without β) could not be built: Vivado crashes on it.
- Macro AUC for BitLinear without β at 64 particles.

## Repository layout

| Folder | Contents |
|---|---|
| [`data/`](data/) | The results as CSV files: every run, saved checkpoint and FPGA design, with a description of each column |
| [`analysis/`](analysis/) | Scripts that make every figure and table above from `data/`, and a check of the numbers |
| [`figures/`](figures/) | The figures above (PNG and PDF) |
| [`code/`](code/) | The BitLinear layers, the changes to LEAF's training code, and the tools used to score checkpoints, test the attention and convert models for the FPGA |
| [`slides/`](slides/) | A 13-slide summary (PDF and Beamer source) |

## Reproduce the figures and numbers

```
pip install -r requirements.txt
python analysis/check_results.py     # recomputes the tables and counts above from data/
python analysis/make_tables.py       # prints the tables
python analysis/make_figures.py      # rewrites figures/
```

These three scripts read only `data/`. Training and the FPGA builds were run for the study on a GPU cluster and with Vivado; they were not repeated from this repository. [`code/README.md`](code/README.md) gives the commands and settings, and says which files were run in the form published here.

## Code from other projects

- LEAF's files are not in this repository. [`code/setup_leaf.sh`](code/setup_leaf.sh) fetches them from LEAF's repository and applies [`code/leaf_bitlinear.patch`](code/leaf_bitlinear.patch).
  - The patch carries 55 unchanged and 4 removed lines of LEAF's files, which it needs to find its place.
  - Two tools ([`eval_val.py`](code/tools/eval_val.py), [`convert_noscore.py`](code/tools/convert_noscore.py)) restate the train/validation part of LEAF's data loading so that they never open the test file: 14 and 18 lines identical to LEAF's, marked where they occur.
- [`code/binleaf.py`](code/binleaf.py) and [`code/tools/binleaf_alkaid.py`](code/tools/binleaf_alkaid.py) contain methods adapted from HGQ2 (LGPL-3.0), marked where they occur.

## References

- LEAF (Lookup-table-aware Efficient Attention on FPGAs): arXiv:2610.27078; code: github.com/arianna-cox/LEAF_transformer
- BitNet (BitLinear): arXiv:2310.11453
- HGQ2: github.com/calad0i/HGQ2
- SCRAMJet: arXiv:2611.00086
- HGQ-LUT (JEDI-linear with lookup tables): arXiv:2604.22293
- Alkaid: arXiv:2610.04808
