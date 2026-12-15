# Data

Every number behind the figures and tables, as plain CSV files (UTF-8, comma-separated, one header row). An empty cell means "not available". `analysis/check_results.py` recomputes the numbers of the tables, and every claim listed in its output, from these files.

## Words and columns used in several files

- **particles**: particles per jet given to the model (32 or 64).
- **weights**: `ordinary` = LEAF as released; `BitLinear with beta` = β·sign(w) with a trained β; `BitLinear without beta` = sign(w).
- **seed**: random seed of the training run. Particles, weights and seed together name one run.
- **epoch**: training epoch at which a checkpoint was saved. A run saves a checkpoint whenever it reaches a new best validation accuracy for its size, so runs have different numbers of checkpoints.
- **Validation** = 62,000 jets, used to choose checkpoints. **Test** = 260,000 jets; every test number is the bit-exact emulation of the built FPGA design.
- **attention_collapsed** (yes/no): the attention block gives the same output for every one of the 62,000 validation jets, so it carries no information about the jet. A **collapsed run** has collapsed attention at its last saved checkpoint.
- **estimated_luts**: LUTs estimated by alkaid at latency cutoff 2, before Vivado (not a whole number). **routed_luts**: LUTs after place and route.
- Accuracy is in percent; latency and clock period are in ns.

## runs.csv: one row per training run (93 rows)

- `gpu_model`: GPU the run trained on; empty where it was not recorded (BitLinear without beta at 64 particles).
- `saved_checkpoints`, `last_saved_epoch`: number of saved checkpoints and the epoch of the last one.
- `collapsed`: yes if attention is collapsed at the last saved checkpoint.

## checkpoints.csv: one row per saved checkpoint (1,195 rows)

- `validation_correct`: correctly classified validation jets, of 62,000. `validation_accuracy_percent` is the same number in percent.
- `estimated_luts`: empty for one checkpoint (BitLinear with beta, 64 particles, seed 102, epoch 2709), which has no estimate.

## fpga_designs.csv: one row per planned FPGA design (111 rows, 110 built)

Per run, up to two checkpoints were built: the most accurate one, and the most accurate one with at most 40,000 estimated LUTs. Flow: alkaid at latency cutoff 4, then Vivado 2023.2 on an XCU250, with a 1 ns clock requested.

- `selection`: `most accurate checkpoint`, `most accurate checkpoint under 40k estimated LUTs`, or `both` when one checkpoint is both.
  - Three ordinary runs at 32 particles (seeds 125, 128, 138) have two checkpoints tied on validation accuracy; the one with fewer estimated LUTs was built.
- `built`: `no` for the one design that could not be built (Vivado crashed on it in two attempts); its measurements are empty.
- `routed_luts`, `dsps`: LUTs and DSP blocks after place and route.
- `estimated_luts`: the estimate stored with the build. It equals the value in `checkpoints.csv` except for one design (BitLinear with beta, 32 particles, seed 101, epoch 428), where the two records differ by 2 LUTs.
- `clock_period_ns`: clock period achieved. `latency_ns`: latency of the whole design (pipeline stages × clock period).
- `test_correct`: correctly classified test jets, of 260,000.
- `test_accuracy_percent`: test accuracy, exactly `test_correct` / 260,000 × 100.
- `predictions_differing_from_trained_model`: the conversion test. Validation jets, of 62,000, whose predicted class differs between the converted design (alkaid's emulation) and the trained model; a design passes with at most 3. Empty if not built.

## auc.csv: one row per scored design or checkpoint (191 rows)

- `dataset`: `test` rows score a built FPGA design on the test set (all 110 built designs: 90 at 32 particles, 20 at 64). `validation` rows score a checkpoint (the trained model, not an FPGA design) on the validation set; 32 particles only: each run's most accurate checkpoint, both checkpoints where two are tied.
- `macro_auc_softmax`: mean of the five one-vs-rest AUCs (gluon, quark, W, Z, top) on softmax outputs. `macro_auc_raw_outputs`: the same on the raw network outputs (logits).
- `correct_when_scored`: correctly classified jets in the scoring pass.
- `matches_build_record`: yes if `correct_when_scored` equals the number stored earlier (`test_correct` for test rows, `validation_correct` for validation rows). One test row differs by one jet and is left out of the AUC table.

## floor_runs.csv: one row per saved checkpoint of the floor comparison (271 rows)

SCRAMJet's floor = at least 1 fraction bit on the attention activations. 32 particles, seeds 101 to 106, ordinary weights and BitLinear without beta, each trained with and without the floor.

- `floor`: yes = trained with the floor. The rows with `no` are the same checkpoints as in `checkpoints.csv`.
- `restarted`: yes = the first attempt of this run was lost; the run was started again from epoch 0 with the same seed and settings, and only the second attempt is listed.
- Other columns as in `checkpoints.csv`. No FPGA design was built from the runs with the floor.

## minimum_runs.csv: one row per saved checkpoint with the floor and the 1-bit minimum (133 rows)

SCRAMJet's 1-bit minimum = at least 1 bit on the outputs of the attention's six lookup tables (query, key, value, output, and the softmax's exp and 1/sum tables), trained together with the floor. 32 particles, seeds 101 to 106, ordinary weights and BitLinear without beta.

- `restarted`: yes = earlier attempts of this run were lost (one for each BitLinear-without-beta run, two for ordinary seeds 104 to 106); the run was started again from epoch 0 with the same seed and settings. Lost attempts are never used.
- `smallest_table_output_bits`: smallest bit width over every element of the six table outputs.
- `exp_table_bits`, `exp_table_integer_bits`: bit width and integer bits of the softmax's exp table output (one element, no sign bit). At 1 bit its one non-zero output is 2^(integer bits − 1).
- Other columns as in `checkpoints.csv`.

## minimum_conversion.csv: one row per run with the floor and the 1-bit minimum (12 rows)

- `checkpoints_saved`: saved checkpoints of the run, as in `minimum_runs.csv`. `checkpoints_converted`: how many of them alkaid converts; on the others it stops with an error.

## minimum_designs.csv: one row per planned FPGA design with the floor and the 1-bit minimum (12 rows, 11 built)

Per run, the most accurate checkpoint and the most accurate one with at most 40,000 estimated LUTs, among the checkpoints alkaid converts (in every run where any converts, the most accurate saved checkpoint is among them). Same flow as `fpga_designs.csv`.

- BitLinear without beta, seed 105: no row, as alkaid converts none of its checkpoints.
- `built`: `no` for ordinary seed 104: its checkpoint converts, but alkaid's test emulation of it stops with an error. Its measurements are empty.
- `predictions_differing_from_trained_model`: validation jets, of 62,000, whose predicted class differs between the converted design (alkaid's emulation) and the trained model. Empty if not built.
- Other columns as in `fpga_designs.csv`.

## penalty8x_checkpoints.csv: one row per saved checkpoint at the 8× size penalty (94 rows)

Ordinary weights, 32 particles, seeds 101 to 106, trained with the size penalty (the weight of the EBOPs cost term in the loss, set by LEAF's schedule) multiplied by 8 at every epoch; the rest of the recipe as in the ordinary-weight runs of `checkpoints.csv`. There is no `particles` or `weights` column: every row is 32 particles, ordinary weights.

- `estimated_luts`: alkaid converts every checkpoint of these runs, so no cell is empty.
- Other columns as in `checkpoints.csv`.

## penalty8x_designs.csv: one row per planned FPGA design at the 8× size penalty (10 rows, all built)

Picks and flow as in `fpga_designs.csv`. No `particles` or `weights` column, as in `penalty8x_checkpoints.csv`.

- Columns as in `fpga_designs.csv`.
- Two builds (seeds 103 and 106) were started a second time after the first attempt stopped for reasons outside the build (no result was produced); only the second attempts exist.

## quantizer_check.csv: one row per examined checkpoint (1,158 rows)

All checkpoints of `checkpoints.csv` except the 37 of BitLinear without beta at 64 particles.

- `qkv_inputs_all_zero`: yes if every element of the quantizers at the query, key and value inputs can only output 0, in training and in inference.
- `has_virtual_element`: yes if some quantizer element outputs 0 in inference but not in training when probed with inputs of both signs (SCRAMJet's "virtual" channels). The only element ever flagged is the input of the softmax table, which receives only inputs ≥ 0 and outputs 0 for those in both modes.

## positive_control.csv: one row per test of the training-vs-inference check (14 rows)

Each row runs one checkpoint on the 62,000 validation jets twice, with the quantizers in inference mode and in training mode (batch normalization in inference mode both times), and counts the jets that differ.

- `saturation_mode`: saturation mode of the query, key and value input quantizers in HGQ2. `SAT_SYM` (symmetric) is the mode of this study; `SAT` is the mode of SCRAMJet's attention and was set here only for the test.
- `inputs_forced_to_zero_width`: which input elements were set to a total width of 0 bits for the test (`none` = as trained).
- `jets_attention_output_differs`, `jets_prediction_differs`: jets, of 62,000, whose attention output or predicted class differs between the two modes.

## published_points.csv: the published designs drawn on the figures (4 rows)

Numbers as published, not rebuilt here; the LUT counts of LEAF and the transformer are given in thousands. Our own designs use an XCU250, alkaid and Vivado 2023.2, so device and flow differ from some of these points.

- `model`, `particles`, `test_accuracy_percent`, `luts`, `latency_ns`: the plotted values.
- `device`, `flow`: FPGA and build flow; `flow` is empty where it is not known from the source. `source`: paper and table. `note`: remarks.

## earlier_hgq2_auc.csv: the transformer trained with HGQ2, before LEAF (60 rows)

One row per training run: 4 particle counts (8, 16, 32, 64) × 5 precisions × 3 seeds. Copied from this repository's earlier contents (commit `4c08c0e`, `results/pre_conference/auc_per_seed.csv`); only the column names were changed.

- `precision`: `FP32` = floating point; `W8A8` = 8-bit weights and activations; `W1A8`, `W1A6`, `W1A4` = binary weights with 8-, 6- and 4-bit activations.
- `macro_auc`: mean of the five one-vs-rest AUCs on the 260,000 test jets. `auc_gluon`, `auc_quark`, `auc_W`, `auc_Z`, `auc_top`: the five AUCs.
