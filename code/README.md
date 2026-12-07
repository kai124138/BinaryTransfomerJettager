# Code

BitLinear (the binary-weight layer of BitNet, arXiv 2310.11453) inside the lookup tables of LEAF (arXiv 2610.27078), plus the lower bound that SCRAMJet (arXiv 2611.00086) puts on its attention activations, tested in the same recipe.

LEAF's files (github.com/arianna-cox/LEAF_transformer) are not in this repository. `setup_leaf.sh` fetches them at the commit used and adds the two things below. LEAF text that is here: the 55 unchanged and 4 removed lines the patch needs to find its place, and the train/validation part of LEAF's data loading, restated in `tools/eval_val.py` and `tools/convert_noscore.py` (14 and 18 lines identical to LEAF's, marked) so that these two never open the test file.

## Files

| File | What it is |
|---|---|
| `binleaf.py` | The BitLinear table layers (ours). Argument `binary`: `'none'` = ordinary weights, `'sign'` = BitLinear without β (sign(w)), `'sign_beta'` = BitLinear with β (β·sign(w), one trained β per tiny network per layer). |
| `leaf_bitlinear.patch` | Patch for LEAF commit `221a55b`. Used by every run of the study, ordinary weights too: a `--seed` option and two fixes to the release. Used by the BitLinear and floor runs only: four model names in `jsc150/model.py`. The two fixes: `run_train.py` passed `hidden_dim == 8` and `projection_dim == 4`, i.e. booleans, as sizes; `run_test.py` imported a name that `model.py` does not have. |
| `setup_leaf.sh` | Clones LEAF at that commit, copies `binleaf.py` into `jsc150/`, applies the patch. |
| `tools/eval_val.py` | Checkpoint scorer: validation accuracy of every saved checkpoint, counted jet by jet. Never opens the test file. |
| `tools/attention_test.py` | Attention test: is the attention output identical for all validation jets, and does shuffling it between jets change any prediction. |
| `tools/quantizer_census.py` | Bit widths of every quantizer of a checkpoint; counts the elements that HGQ2 zeroes at inference. |
| `tools/compute_auc.py` | Per-class one-vs-rest AUC and their unweighted mean (macro AUC) from saved outputs. |
| `tools/binleaf_alkaid.py` | alkaid export handlers: BitLinear tables are written from the kernels the forward pass uses, not from the stored real-valued ones. |
| `tools/run_with_bitlinear.py` | Launcher that loads the patched LEAF code and those handlers, then runs one of the three scripts below. |
| `tools/convert_noscore.py` | Converts checkpoints for alkaid's LUT estimate without opening the test file. |
| `tools/convert_scored.py` | Converts checkpoints and scores the converted circuit on the test set. |
| `tools/regenerate_rtl.py` | Writes the RTL of one converted checkpoint again with a chosen latency cutoff and clock period. |
| `tools/alkaid_latfix.py`, `tools/input_kif_multi.py` | Two run-time additions every conversion used: a clamp for a negative latency estimate that makes alkaid 0.8.1 fail, and the input number format alkaid needs. |

Each file starts with what it measures and how to call it.

## Setup

```sh
sh setup_leaf.sh LEAF_transformer      # needs git and network access
```

Environment and dataset: as in LEAF's `readme.md`. Versions used: Python 3.13, HGQ2 0.2.0, alkaid 0.8.1, Keras 3.15.1 on JAX 0.11.2, quantizers 1.2.2, numpy 2.5.4, h5py 3.16.0; Vivado 2023.2.

## Training

One run per seed, from the LEAF folder:

```sh
python3 jsc150/run_train.py -i <data dir> -o <output dir> -n <32|64> -m <model> -d 8 --seed <seed>
```

| Weights | `-m` | Particles (`-n`) |
|---|---|---|
| ordinary weights | `LEAF_transformer` (LEAF's model function, unchanged) | 32, 64 |
| BitLinear with β | `LEAF_transformer_bitlinear_beta` | 32, 64 |
| BitLinear without β | `LEAF_transformer_bitlinear` | 32, 64 |
| ordinary weights, ≥ 1 fraction bit on the attention activations | `LEAF_transformer_floor` | 32 |
| BitLinear without β, same lower bound | `LEAF_transformer_bitlinear_floor` | 32 |

Everything else is `run_train.py`'s default: 3 features per particle, hidden size 8 (`-d 8`), batch 2,790, initial learning rate 3e-3, 3,000 epochs (stops earlier if EBOPs fall below 10,000). `--seed` changes the starting weights and the batch order; the train/validation split stays that of seed 42. The training job files this page was checked against use seeds 101 and up. A checkpoint is saved whenever a model is on the front of validation accuracy against EBOPs.

The "beta" printed in the training log is HGQ2's weight of the EBOPs term in the loss, not BitLinear's β.

## FPGA flow

All of it runs through the launcher, `python3 tools/run_with_bitlinear.py <LEAF dir> tools/<script> ...`:

1. `convert_noscore.py <LEAF dir> -d <folder holding only 150c-train.h5> -i <checkpoints> -o <out> -n <N> -j 1 --no-sw-test --no-hw-test`: alkaid's LUT estimate of every checkpoint (latency cutoff 2, `run_test.py`'s default).
2. Checkpoints are chosen from validation accuracy (`eval_val.py`) and that estimate: the most accurate one, and the most accurate one with an estimate of at most 40,000 LUTs.
3. `convert_scored.py <LEAF dir> -d <data dir> -i <chosen checkpoints> -o <projects> -n <N> -j 1 --no-hw-test`: test accuracy of the converted circuit (`comb_metric` in `metadata.json`); `--no-hw-test` skips the Verilator simulation.
4. `regenerate_rtl.py <project> <project>-c4 4 1.0 <data dir> nohw`: RTL at latency cutoff 4 with a 1 ns clock request (`nohw`: again no Verilator simulation).
5. Vivado 2023.2 on that project with the build script alkaid writes, after its device line `xcvu13p-flga2577-2-e` is replaced by `xcu250-figd2104-2L-e` (XCU250): `vivado -mode batch -nojournal -nolog -source build_vivado_prj.tcl`. Its reports land in `output_jsc/reports/` (for example `jsc_post_route_util.rpt`).

## What was run, and what was not

The study ran this code before it was tidied for reading. The tidied files differ from the files that ran only in names, comments, docstrings and the items below; this was checked file by file on the syntax trees (identical after applying the renames and the listed edits). The tidied files themselves have not been run, with two exceptions: `setup_leaf.sh` was run (clone, copy, patch; no training or conversion was started from its result), and `tools/compute_auc.py` was run again on the study's saved outputs and gave the stored numbers.

- Renamed. Files written by the study's runs use earlier names: mode 'scaled' (now 'sign_beta'), weight `bscale` (now `beta`), models LEAF_transformer_B1 / LEAF_transformer_B2 / LEAF_transformer_F / LEAF_transformer_B1_F (now `_bitlinear` / `_bitlinear_beta` / `_floor` / `_bitlinear_floor`). Checkpoints of the with-β runs hold the earlier mode and weight names, so by the code they load here only after those names are mapped; this was not tested.
- Left out of the patch: models of unrelated work that shared the files, and a "1-bit table inputs" variant that is not part of these results.
- The ordinary-weight runs were trained with a copy of the code that did not yet contain the BitLinear additions; `LEAF_transformer` and the training script are the same in both.
- `tools/eval_val.py`: an option that waited for a training job's exit record is removed; the `purpose` text it writes is reworded.
- `tools/compute_auc.py`: input and output paths are arguments (they were file names next to the script); the weight label and seed that were read from the study's run names are no longer written; the particle count of the validation entries is an argument (it was the constant 32); the texts `score`, `written_by` and `definition` it writes are reworded.
- Conversion scripts: the LEAF folder and the data folder are arguments (they were fixed paths); a second run-time fix, for Reshape layers, is left out because these models have none and it never acted; two log labels are reworded.
- Not included: the script that applies the choice in 2, the job files, and the wrappers that saved the outputs `compute_auc.py` reads.

`binleaf.py` and `tools/binleaf_alkaid.py` contain methods adapted from HGQ2 0.2.0 (github.com/calad0i/HGQ2, LGPL-3.0); each is marked where it occurs.
