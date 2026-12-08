#!/usr/bin/env python3
"""Print the result tables as GitHub markdown, computed from the CSV files in data/.

  runs and FPGA designs   how many runs were trained and how many of the planned FPGA designs were built
  accuracy                validation and test accuracy per kind of weights, with the number of collapsed runs
  AUC                     macro AUC on the test set
  SCRAMJet's floor        collapsed runs with and without the floor on the attention activations
  earlier                 macro AUC of the transformer trained with HGQ2, before LEAF

usage:  python analysis/make_tables.py            print the tables
        python analysis/make_tables.py --write    also write them to analysis/tables.md, and two of them into README.md
Standard library only.
"""
import re
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

OUTPUT = Path(__file__).resolve().parent / 'tables.md'
README = Path(__file__).resolve().parent.parent / 'README.md'
# README.md holds two of the tables, each between a pair of marker lines: (markers, first and last heading of its section)
START, END = '<!-- tables:start -->', '<!-- tables:end -->'
README_TABLES = (((START, END), ('## Accuracy', '## AUC')),
                 (('<!-- earlier:start -->', '<!-- earlier:end -->'), ('## Earlier', None)))


def mean_std(values, digits=2):
    return f'{statistics.mean(values):.{digits}f} ± {statistics.stdev(values):.{digits}f}'


def accuracy_stats(checkpoints, designs):
    """Per (particles, weights): number of runs, collapsed runs, each run's best validation accuracy, the test accuracy of
    the FPGA design built from each run's most accurate checkpoint, and the number of collapsed runs whose most accurate
    checkpoint is from before the collapse."""
    out = {}
    for n, w in C.GROUPS:
        runs = sorted(k for k in checkpoints if k[:2] == (n, w))
        validation, before = [], 0
        for k in runs:
            top = C.most_accurate(checkpoints[k])
            validation.append(top['accuracy'])
            before += C.run_collapsed(checkpoints[k]) and not top['collapsed']
        test = [d['accuracy'] for d in designs
                if d['built'] and (d['particles'], d['weights']) == (n, w) and d['selection'] in C.MOST_ACCURATE]
        assert len(test) == len(runs), (n, w, len(test), len(runs))
        out[(n, w)] = dict(runs=len(runs), collapsed=sum(C.run_collapsed(checkpoints[k]) for k in runs), before=before,
                           validation=validation, test=test)
    return out


def auc_stats(checkpoints, designs, auc):
    """Per (particles, weights): the test-set AUC of the FPGA design built from each run's most accurate checkpoint.
    Entries that do not match their build record are left out and returned separately."""
    selection = {(d['particles'], d['weights'], d['seed'], d['epoch']): d for d in designs}
    out, left_out = {}, []
    for e in auc:
        key = (e['particles'], e['weights'], e['seed'], e['epoch'])
        if e['dataset'] != 'test' or selection[key]['selection'] not in C.MOST_ACCURATE:
            continue
        if not e['matches']:
            left_out.append((e, selection[key]))
            continue
        run = checkpoints[key[:3]]
        here = next(c for c in run if c['epoch'] == e['epoch'])
        out.setdefault(key[:2], []).append(dict(softmax=e['softmax'], raw=e['raw'], before=C.run_collapsed(run) and not here['collapsed']))
    return {g: out[g] for g in C.GROUPS if g in out}, left_out


def design_counts(designs):
    """Per (particles, weights): (built, planned) FPGA designs."""
    out = {}
    for g in C.GROUPS:
        mine = [d for d in designs if (d['particles'], d['weights']) == g]
        out[g] = (sum(d['built'] for d in mine), len(mine))
    return out


def floor_counts(floor):
    """Per (weights, with the floor): (collapsed runs, runs)."""
    out = {}
    for (w, seed, with_floor), checkpoints in floor.items():
        c, n = out.get((w, with_floor), (0, 0))
        out[(w, with_floor)] = (c + C.run_collapsed(checkpoints), n + 1)
    return out


def design_rows(checkpoints, designs):
    stats, counts = accuracy_stats(checkpoints, designs), design_counts(designs)
    rows = []
    for n, w in C.GROUPS:
        built, planned = counts[(n, w)]
        # The one design that could not be built: Vivado crashed on it in two attempts (data/README.md).
        note = ' (one design crashes Vivado)' if planned - built == 1 else ''
        rows.append(f"| {n} | {C.LABEL[w]} | {stats[(n, w)]['runs']} | {built} of {planned}{note} |")
    return rows


def accuracy_rows(checkpoints, designs):
    rows = []
    for (n, w), s in accuracy_stats(checkpoints, designs).items():
        rows.append(f"| {n} | {C.LABEL[w]} | {s['runs']} | {s['collapsed']} of {s['runs']} | {mean_std(s['validation'])} | "
                    f"{mean_std(s['test'])} | {s['before']} |")
    return rows


def auc_rows(checkpoints, designs, auc):
    rows = []
    for (n, w), v in auc_stats(checkpoints, designs, auc)[0].items():
        rows.append(f"| {n} | {C.LABEL[w]} | {len(v)} | {mean_std([x['softmax'] for x in v], 4)} | {sum(x['before'] for x in v)} |")
    return rows


def floor_rows(floor):
    counts = floor_counts(floor)
    return [f"| {C.LABEL[w]} | {'{} of {}'.format(*counts[(w, False)])} | {'{} of {}'.format(*counts[(w, True)])} |"
            for w in ('BitLinear without beta', 'ordinary')]


def earlier_rows(earlier):
    return [f'| {n} | ' + ' | '.join(mean_std(earlier[(n, p)], 4) for p in C.PRECISIONS) + ' |' for n in C.EARLIER_PARTICLES]


def build():
    """The whole text of analysis/tables.md."""
    checkpoints, designs, auc, floor = C.load_checkpoints(), C.load_designs(), C.load_auc(), C.load_floor()
    left_out = auc_stats(checkpoints, designs, auc)[1]
    not_scored = [f'{C.LABEL[w]} at {n} particles' for n, w in C.GROUPS if (n, w) not in auc_stats(checkpoints, designs, auc)[0]]
    t = ['# Result tables', '',
         'Written by `python analysis/make_tables.py --write` from the CSV files in `data/`. Do not edit by hand.', '',
         '- Weights: ordinary = LEAF as released; BitLinear with β = β·sign(w) with a trained β; BitLinear without β = sign(w).',
         '- Collapsed attention at a checkpoint: the attention block gives the same output for every jet.',
         '- Collapsed run: attention is collapsed at the last saved checkpoint of the run.',
         '- Spread over runs: mean ± standard deviation.', '',
         '## Runs and FPGA designs', '',
         "Per run, up to two designs were planned: its most accurate checkpoint, and its most accurate checkpoint under 40k estimated LUTs.", '',
         '| Particles | Weights | Runs | FPGA designs built (up to 2 per run) |', '|---|---|---|---|']
    t += design_rows(checkpoints, designs)
    t += ['', '## Accuracy', '',
          'Each run once, at its most accurate saved checkpoint (validation, 62,000 jets). Test accuracy (260,000 jets) is the bit-exact '
          'emulation of the FPGA design built from that checkpoint.', '',
          '| Particles | Weights | Runs | Collapsed runs | Validation accuracy [%] | Test accuracy [%] | Of these, scored before the collapse |',
          '|---|---|---|---|---|---|---|']
    t += accuracy_rows(checkpoints, designs)
    t += ['', '## AUC', '',
          "Test set, the FPGA design built from each run's most accurate checkpoint. Macro AUC = mean of the five one-vs-rest AUCs on "
          'softmax outputs.', '']
    for e, d in left_out:
        t.append(f"- Left out: {C.LABEL[e['weights']]}, {e['particles']} particles, seed {e['seed']}: {e['correct']:,} correct test jets when "
                 f"scored for the AUC, {d['correct']:,} in the build record.")
    t += [f'- Not scored: {x}.' for x in not_scored]
    t += ['', '| Particles | Weights | Runs | Macro AUC | Collapsed runs scored before the collapse |', '|---|---|---|---|---|']
    t += auc_rows(checkpoints, designs, auc)
    t += ['', "## SCRAMJet's floor", '',
          'At least 1 fraction bit on the attention activations; 32 particles, seeds 101 to 106, each trained with and without the floor. '
          'Runs collapsed at the last saved checkpoint:', '',
          '| Weights | Without the floor | With the floor |', '|---|---|---|']
    t += floor_rows(floor)
    t += ['', '## Earlier: transformer trained with HGQ2', '',
          'Before LEAF. Macro AUC on the 260,000 test jets, mean ± standard deviation over 3 seeds. FP32 = floating point; W8A8 = 8-bit '
          'weights and activations; W1A8, W1A6, W1A4 = binary weights with 8-, 6- and 4-bit activations.', '',
          '| Particles | ' + ' | '.join(C.PRECISIONS) + ' |', '|---|' + '---|' * len(C.PRECISIONS)]
    t += earlier_rows(C.load_earlier())
    return '\n'.join(t) + '\n'


def readme_with_tables(text):
    """The text of the top-level README.md with the accuracy table and the earlier-results table of `text` (the text of
    tables.md), each between its pair of marker lines."""
    readme = README.read_text(encoding='utf-8')
    for (start, end), (first, last) in README_TABLES:
        section = text[text.index(first):text.index(last) if last else len(text)]
        table = '\n'.join(line for line in section.splitlines() if line.startswith('|'))
        head, rest = readme.split(start)
        readme = f'{head}{start}\n{table}\n{end}{rest.split(end)[1]}'
    return readme


def main():
    assert sys.argv[1:] in ([], ['--write']), 'usage: make_tables.py [--write]'
    text = build()
    sys.stdout.write(text)
    if sys.argv[1:] == ['--write']:
        OUTPUT.write_text(text, encoding='utf-8')
        README.write_text(readme_with_tables(text), encoding='utf-8')
        print(f'\nwritten: analysis/{OUTPUT.name} and the two tables in {README.name}', file=sys.stderr)


if __name__ == '__main__':
    main()
