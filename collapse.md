# Attention collapse

In some runs the attention block ends up giving the same output for every jet (all 62,000 validation jets), so it carries no information about the jet. A run counts as collapsed if that holds at its last saved checkpoint.

![Runs with attention collapsed](figures/collapsed_runs.png)

- Collapsed designs are fast: 28–41 ns, against 36–156 ns with working attention.
- In 244 of 252 collapsed checkpoints the quantizers at the query, key and value inputs can only output 0. With working attention: 0 of 906.
- At 64 particles, ordinary and with β trained on different GPU models.
- Cause: not known.

## Checkpoints

- A run trains for up to 3,000 epochs and saves a checkpoint whenever the model is on the front of validation accuracy against size (EBOPs, HGQ2's size estimate). That gives 4 to 31 checkpoints per run, 1,195 over the 93 runs.
- Most accurate checkpoint: behind the accuracy numbers and the first FPGA design.
- Most accurate checkpoint under 40k estimated LUTs: the second FPGA design.
- Last saved checkpoint (epoch 2,135 to 2,999): decides whether the run counts as collapsed.
- In 92 of 93 runs the most accurate checkpoint is saved before the last one, so a run can be scored before it collapsed: 4 runs at 32 particles, 2 at 64.

## SCRAMJet's floor

SCRAMJet (arXiv:2611.00086) keeps at least 1 fraction bit on the attention activations. Same thing in this recipe, 32 particles, seeds 101 to 106, collapsed runs:

| Weights | Without the floor | With the floor |
|---|---|---|
| BitLinear without β | 6 of 6 | 6 of 6 |
| Ordinary | 0 of 6 | 1 of 6 |

Not tested: their 1-bit minimum on the attention tables' outputs, and the floor on BitLinear with β.

## Where to look

- The test: [`code/tools/attention_test.py`](code/tools/attention_test.py)
- Per checkpoint: [`data/checkpoints.csv`](data/checkpoints.csv), [`data/quantizer_check.csv`](data/quantizer_check.csv), [`data/floor_runs.csv`](data/floor_runs.csv)
- Slides 8 and 12 in [`slides/slides.pdf`](slides/slides.pdf)
