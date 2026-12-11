#!/usr/bin/env python3
"""Print the result tables as GitHub markdown, computed from the CSV files in data/.

  runs and FPGA designs   how many runs were trained and how many of the planned FPGA designs were built
  accuracy                validation and test accuracy per kind of weights, with the number of collapsed runs
  AUC                     macro AUC on the test set
  SCRAMJet's floor        collapsed runs without the floor on the attention activations, with it, and with it and the 1-bit
                          minimum on the attention tables' outputs
  1-bit minimum designs   the FPGA designs built with the floor and the 1-bit minimum
  collapsed designs       LUTs, DSPs, latency and test accuracy of the FPGA designs with collapsed attention
  8x size penalty         at 32 particles, BitLinear designs against ordinary-weight designs of at least the same size or latency,
                          without and with the designs of ordinary weights trained at an 8x size penalty
  earlier                macro AUC of the transformer trained with HGQ2, before LEAF

usage:  python analysis/make_tables.py            print the tables
        python analysis/make_tables.py --write    also write them to analysis/tables.md, and some of them into README.md and collapse.md
Standard library only.
"""
import re
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

OUTPUT = Path(__file__).resolve().parent / 'tables.md'
ROOT = Path(__file__).resolve().parent.parent
README = ROOT / 'README.md'
COLLAPSE = ROOT / 'collapse.md'
# Pages that show some of the tables. Each table sits between a pair of marker lines, '<!-- NAME:start -->' and
# '<!-- NAME:end -->'; it is the table of the section of tables.md with the given heading.
PAGES = {README: (('tables', '## Accuracy'), ('auc', '## AUC'), ('earlier', '## Earlier: transformer trained with HGQ2')),
         COLLAPSE: (('collapsed-summary', '## FPGA designs with collapsed and with working attention'),
                    ('collapsed-designs', '## Every FPGA design with collapsed attention'),
                    ('floor', "## SCRAMJet's floor and 1-bit minimum"),
                    ('minimum-designs', '## FPGA designs with the floor and the 1-bit minimum'))}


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


def minimum_counts(minimum):
    """Per weights: (collapsed runs, runs) with the floor and the 1-bit minimum."""
    out = {}
    for (w, seed), checkpoints in minimum.items():
        c, n = out.get(w, (0, 0))
        out[w] = (c + C.run_collapsed(checkpoints), n + 1)
    return out


def floor_rows(floor, minimum):
    counts, both = floor_counts(floor), minimum_counts(minimum)
    return [f"| {C.LABEL[w]} | {'{} of {}'.format(*counts[(w, False)])} | {'{} of {}'.format(*counts[(w, True)])} | {'{} of {}'.format(*both[w])} |"
            for w in C.FLOOR_WEIGHTS]


def minimum_design_rows(designs):
    """Every built design with the floor and the 1-bit minimum, by kind of weights (floor-table order), seed and epoch."""
    g = sorted((d for d in designs if d['built']), key=lambda d: (C.FLOOR_WEIGHTS.index(d['weights']), d['seed'], d['epoch']))
    return [f"| {C.LABEL[d['weights']]} | {d['seed']} | {d['epoch']} | {d['luts']:,} | {d['latency']:.1f} | {d['accuracy']:.2f} | "
            f"{'collapsed' if d['collapsed'] else 'working'} | {d['differing']:,} |" for d in g]


def span(values, fmt):
    """'low–high' of the values, or the one value."""
    low, high = format(min(values), fmt), format(max(values), fmt)
    return low if low == high else f'{low}–{high}'


def collapsed_summary_rows(designs):
    """Per (particles, weights): the built designs with collapsed attention, then those with working attention."""
    rows = []
    for n, w in C.GROUPS:
        for collapsed in (True, False):
            g = [d for d in designs if d['built'] and (d['particles'], d['weights'], d['collapsed']) == (n, w, collapsed)]
            if g:
                rows.append(f"| {n} | {C.LABEL[w]} | {'collapsed' if collapsed else 'working'} | {len(g)} | "
                            f"{span([d['luts'] for d in g], ',d')} | {span([d['dsps'] for d in g], 'd')} | "
                            f"{span([d['latency'] for d in g], '.0f')} | {span([d['accuracy'] for d in g], '.2f')} |")
    return rows


CHECKPOINT = {'most accurate checkpoint': 'most accurate', 'most accurate checkpoint under 40k estimated LUTs': 'under 40k', 'both': 'both'}


def collapsed_design_rows(designs):
    """Every built design with collapsed attention, by particles, kind of weights and routed LUTs."""
    g = sorted((d for d in designs if d['built'] and d['collapsed']),
               key=lambda d: (d['particles'], C.WEIGHTS.index(d['weights']), d['luts']))
    return [f"| {d['particles']} | {C.LABEL[d['weights']]} | {d['seed']} | {d['epoch']} | {CHECKPOINT[d['selection']]} | {d['luts']:,} | "
            f"{d['dsps']} | {d['latency']:.1f} | {d['period']:.2f} | {d['accuracy']:.2f} |" for d in g]


def comparison(designs, extra=()):
    """32 particles, built designs; `extra` = more ordinary-weight designs (the 8x size penalty). Every BitLinear design (with and
    without beta) against every ordinary-weight design with at least as many routed LUTs, or as much latency: the pairs, those with
    an extra design, and the exceptions (the BitLinear design is not less accurate; equal numbers of correct test jets count as an
    exception). Then the with-beta designs that have an ordinary-weight design with the same or fewer routed LUTs, and how many of
    them are less accurate than the most accurate and than the least accurate of those."""
    built = [d for d in designs if d['built'] and d['particles'] == 32]
    ordinary = [(d, False) for d in built if d['weights'] == 'ordinary'] + [(d, True) for d in extra if d['built']]
    bitlinear = [d for d in built if d['weights'] != 'ordinary']
    out = {}
    for cost in ('luts', 'latency'):
        pairs = [(b, o, new) for b in bitlinear for o, new in ordinary if o[cost] >= b[cost]]
        out[cost] = (len(pairs), sum(new for _, _, new in pairs), sum(b['correct'] >= o['correct'] for b, o, _ in pairs))
    beta = [d for d in built if d['weights'] == 'BitLinear with beta']
    compared = [(b, [o for o, _ in ordinary if o['luts'] <= b['luts']]) for b in beta]
    compared = [(b, c) for b, c in compared if c]
    out['other way'] = (len(compared), len(beta), sum(b['correct'] < max(o['correct'] for o in c) for b, c in compared),
                        sum(b['correct'] < min(o['correct'] for o in c) for b, c in compared))
    return out


def penalty8x_rows(designs, penalty8x_designs):
    rows = []
    for name, extra in (('Standard size penalty', ()), ('Standard and 8× size penalty', penalty8x_designs)):
        c = comparison(designs, extra)

        def pairs(cost):
            n, new, _ = c[cost]
            return f'{n:,}' + (f' ({new:,} with an 8× design)' if extra else '')
        have, total, best, least = c['other way']
        rows.append(f"| {name} | {pairs('luts')} | {c['luts'][2]} | {pairs('latency')} | {c['latency'][2]} | {have} of {total} | {best} | {least} |")
    return rows


def earlier_rows(earlier):
    return [f'| {n} | ' + ' | '.join(mean_std(earlier[(n, p)], 4) for p in C.PRECISIONS) + ' |' for n in C.EARLIER_PARTICLES]


def build():
    """The whole text of analysis/tables.md."""
    checkpoints, designs, auc, floor = C.load_checkpoints(), C.load_designs(), C.load_auc(), C.load_floor()
    minimum, minimum_designs, conversion = C.load_minimum(), C.load_minimum_designs(), C.load_minimum_conversion()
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
    t += ['', "## SCRAMJet's floor and 1-bit minimum", '',
          'The floor: at least 1 fraction bit on the attention activations. The 1-bit minimum: at least 1 bit on the outputs of the '
          "attention's lookup tables, trained together with the floor. 32 particles, seeds 101 to 106. Runs collapsed at the last saved checkpoint:", '',
          '| Weights | Without the floor | With the floor | With the floor and the 1-bit minimum |', '|---|---|---|---|']
    t += floor_rows(floor, minimum)
    t += ['', '## FPGA designs with the floor and the 1-bit minimum', '',
          "Per run, up to two designs were planned, from the checkpoints the compiler converts: the most accurate one, and the most accurate one "
          'under 40k estimated LUTs. Last column: validation jets, of 62,000, whose predicted class differs between the converted design and the '
          'trained model.', '']
    t += [f"- No checkpoint converted: {C.LABEL[w]}, seed {s} ({n} saved)."
          for (w, s), (n, k) in sorted(conversion.items(), key=lambda x: (C.FLOOR_WEIGHTS.index(x[0][0]), x[0][1])) if k == 0]
    t += [f"- Not built: {C.LABEL[d['weights']]}, seed {d['seed']}, epoch {d['epoch']}." for d in minimum_designs if not d['built']]
    t += ['', '| Weights | Seed | Epoch | Routed LUTs | Latency [ns] | Test accuracy [%] | Attention | Predictions differing from the trained model |',
          '|---|---|---|---|---|---|---|---|']
    t += minimum_design_rows(minimum_designs)
    t += ['', '## FPGA designs with collapsed and with working attention', '',
          'Built designs, by the attention of the checkpoint each was built from. Ranges over the designs.', '',
          '| Particles | Weights | Attention | Designs | Routed LUTs | DSPs | Latency [ns] | Test accuracy [%] |', '|---|---|---|---|---|---|---|---|']
    t += collapsed_summary_rows(designs)
    t += ['', '## Every FPGA design with collapsed attention', '',
          'Checkpoint: the most accurate one of its run, the most accurate one under 40k estimated LUTs, or both.', '',
          '| Particles | Weights | Seed | Epoch | Checkpoint | Routed LUTs | DSPs | Latency [ns] | Clock [ns] | Test accuracy [%] |',
          '|---|---|---|---|---|---|---|---|---|---|']
    t += collapsed_design_rows(designs)
    t += ['', '## 8× size penalty: the comparison with these designs added', '',
          '32 particles. Ordinary weights trained with the size penalty multiplied by 8 (seeds 101 to 106), added to the ordinary-weight '
          'designs; the BitLinear designs are those of the standard size penalty. A pair = a BitLinear design (with or without β) and an '
          'ordinary-weight design with at least as many routed LUTs, or at least as much latency. An exception = a pair in which the '
          'BitLinear design is not less accurate (equal test accuracy counts as an exception). The last three columns count the BitLinear-'
          'with-β designs that have an ordinary-weight design with the same or fewer routed LUTs, and those less accurate than the most '
          'accurate and than the least accurate of those.', '',
          '| Ordinary-weight designs | Pairs by routed LUTs | Exceptions | Pairs by latency | Exceptions | BitLinear-with-β designs with one of the '
          'same size or smaller | Below the most accurate of those | Below the least accurate of those |', '|---|---|---|---|---|---|---|---|']
    t += penalty8x_rows(designs, C.load_penalty8x_designs())
    t += ['', '## Earlier: transformer trained with HGQ2', '',
          'Before LEAF. Macro AUC on the 260,000 test jets, mean ± standard deviation over 3 seeds. FP32 = floating point; W8A8 = 8-bit '
          'weights and activations; W1A8, W1A6, W1A4 = binary weights with 8-, 6- and 4-bit activations.', '',
          '| Particles | ' + ' | '.join(C.PRECISIONS) + ' |', '|---|' + '---|' * len(C.PRECISIONS)]
    t += earlier_rows(C.load_earlier())
    return '\n'.join(t) + '\n'


def page_with_tables(page, text):
    """The text of `page` (README.md or collapse.md) with its tables taken from `text` (the text of tables.md), each
    between its pair of marker lines."""
    out = page.read_text(encoding='utf-8')
    for name, heading in PAGES[page]:
        section = text[text.index(heading + '\n'):].split('\n## ')[0]
        table = '\n'.join(line for line in section.splitlines() if line.startswith('|'))
        start, end = f'<!-- {name}:start -->', f'<!-- {name}:end -->'
        head, rest = out.split(start)
        out = f'{head}{start}\n{table}\n{end}{rest.split(end)[1]}'
    return out


def main():
    assert sys.argv[1:] in ([], ['--write']), 'usage: make_tables.py [--write]'
    text = build()
    sys.stdout.write(text)
    if sys.argv[1:] == ['--write']:
        OUTPUT.write_text(text, encoding='utf-8')
        for page in PAGES:
            page.write_text(page_with_tables(page, text), encoding='utf-8')
        print(f'\nwritten: analysis/{OUTPUT.name} and the tables in ' + ', '.join(q.name for q in PAGES), file=sys.stderr)


if __name__ == '__main__':
    main()
