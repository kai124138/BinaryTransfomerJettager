# Attention collapse

In some runs the attention block ends up giving the same output for every jet (all 62,000 validation jets), so it carries no information about the jet. A run counts as collapsed if that holds at its last saved checkpoint.

| Particles | Ordinary | BitLinear with β | BitLinear without β |
|---|---|---|---|
| 32 | 1 of 39 | 5 of 30 | 9 of 9 |
| 64 | 1 of 6 | 5 of 6 | 3 of 3 |

- Collapsed designs are fast: 28–41 ns, against 36–156 ns with working attention.
- In 244 of 252 collapsed checkpoints the quantizers at the query, key and value inputs can only output 0. With working attention: 0 of 906.
- At 64 particles, ordinary and with β trained on different GPU models.
- Cause: not known.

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
