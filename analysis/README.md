# Analysis

Three scripts turn the CSV files in `data/` into the figures, the tables and a list of checked claims. They read nothing else. Run them from anywhere:

```
python analysis/check_results.py        # standard library only
python analysis/make_tables.py --write  # standard library only
python analysis/make_figures.py         # needs the packages in requirements.txt
```

| Script | What it does |
|---|---|
| `check_results.py` | Recomputes the numbers of the tables, and each claim it lists, from the CSV files and compares them with the expected values. Prints one `PASS` or `FAIL` line per claim and exits with an error if any line fails. Also checks that `tables.md` and the tables in the top-level `README.md` and `collapse.md` are up to date. |
| `make_tables.py` | Prints nine tables as GitHub markdown: runs and FPGA designs, accuracy, AUC, SCRAMJet's floor and 1-bit minimum, the FPGA designs with the floor and the 1-bit minimum, two on the FPGA designs with collapsed attention, the comparison of BitLinear and ordinary-weight designs with the designs at an 8× size penalty added, and the earlier study (a transformer trained with HGQ2). With `--write` it also writes them to `analysis/tables.md`, and some of them into the top-level `README.md` (accuracy, AUC, earlier study) and `collapse.md` (collapsed designs, floor and 1-bit minimum). |
| `make_figures.py` | Writes the eight figures to `figures/` as PNG and PDF (`accuracy_vs_luts`, `accuracy_vs_latency`, `auc_vs_luts`, `pareto_fronts_checkpoints`, `collapsed_runs`, `earlier_hgq2_auc`, `minimum_designs`, `penalty8x`) and `figures/figure_values.txt`, which lists the Pareto fronts, the published points, every plotted point and the bars. |
| `common.py` | Reads the CSV files; used by the three scripts. |

Rules the scripts apply:

- A run's most accurate checkpoint is the saved checkpoint with the most correct validation jets (tied checkpoints: the one with fewer estimated LUTs).
- A run is collapsed if attention is collapsed at its last saved checkpoint.
- A Pareto front keeps the points that no other point beats with the same or a smaller cost (LUTs or latency).
- Spread over runs is mean ± standard deviation.
- A design passes the conversion test if at most 3 of its 62,000 validation predictions differ from the trained model's; `minimum_designs` marks the ones that do not.
- In the comparison with the 8× designs, a pair is a BitLinear design and an ordinary-weight design with at least as many routed LUTs (or as much latency); it is an exception if the BitLinear design has as many correct test jets or more.

The figures were made with Python 3.12 and the package versions in `requirements.txt`.
