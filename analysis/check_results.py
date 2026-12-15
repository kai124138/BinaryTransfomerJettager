#!/usr/bin/env python3
"""Recompute the numbers of the tables and the claims listed below from the CSV files in data/, and compare each with
its expected value.

Each line of output is one claim: PASS or FAIL, a one-line description, and the recomputed value. The script exits
with a non-zero code if any line fails. It also checks that analysis/tables.md and the tables in README.md and collapse.md are up to date.

usage:  python analysis/check_results.py
Standard library only.
"""
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
import make_tables as T  # noqa: E402

ORD, BETA, NOBETA = C.WEIGHTS
results = []


def check(description, ok, detail=''):
    results.append(bool(ok))
    print(('PASS  ' if ok else 'FAIL  ') + description + (f': {detail}' if detail != '' else ''))


def expect(description, got, expected):
    check(description, got == expected, f'{got}' if got == expected else f'got {got}, expected {expected}')


def title(text):
    print(f'\n== {text}')


runs = C.load_runs()
checkpoints = C.load_checkpoints()
designs = C.load_designs()
built = [d for d in designs if d['built']]
auc = C.load_auc()
floor = C.load_floor()
quantizers = C.load_quantizer_check()
control = C.load_positive_control()
minimum = C.load_minimum()
minimum_designs = C.load_minimum_designs()
conversion = C.load_minimum_conversion()
penalty8x = C.load_penalty8x()
penalty8x_designs = C.load_penalty8x_designs()
stats = T.accuracy_stats(checkpoints, designs)


def keys(n, w):
    return sorted(k for k in checkpoints if k[:2] == (n, w))


def mean(n, w, which):
    return st.mean(stats[(n, w)][which])


def of(n, w):
    """Built designs of one kind of weights at one particle count."""
    return [d for d in built if (d['particles'], d['weights']) == (n, w)]


def estimated(n, w):
    """(estimated LUTs, validation accuracy, collapsed, seed) of every checkpoint that has an estimate."""
    return [(c['luts'], c['accuracy'], c['collapsed'], k[2]) for k in keys(n, w) for c in checkpoints[k] if c['luts'] is not None]


# ---------------------------------------------------------------------------------------------------------------------
title('The CSV files agree with each other')
check('runs.csv lists the same runs as checkpoints.csv, with the same number of checkpoints, last epoch and collapsed flag',
      sorted(runs) == sorted(checkpoints) and all(
          (r['saved'], r['last_epoch'], r['collapsed']) == (len(checkpoints[k]), checkpoints[k][-1]['epoch'], C.run_collapsed(checkpoints[k]))
          for k, r in runs.items()), f'{len(runs)} runs, {sum(len(v) for v in checkpoints.values())} checkpoints')
check('validation accuracy = correct validation jets / 62,000 in every row of checkpoints.csv and floor_runs.csv',
      all(c['accuracy'] == c['correct'] / (C.VALIDATION_JETS / 100) for v in list(checkpoints.values()) + list(floor.values()) for c in v))
check('test accuracy = correct test jets / 260,000 in every built design of fpga_designs.csv',
      all(d['accuracy'] == 100 * d['correct'] / C.TEST_JETS for d in built), f'{len(built)} designs')
by_epoch = {k + (c['epoch'],): c for k, v in checkpoints.items() for c in v}
check('every FPGA design is a saved checkpoint, with the same collapsed flag',
      all(by_epoch[(d['particles'], d['weights'], d['seed'], d['epoch'])]['collapsed'] == d['collapsed'] for d in designs), f'{len(designs)} designs')
other = [(d['estimate'], by_epoch[(d['particles'], d['weights'], d['seed'], d['epoch'])]['luts']) for d in designs
         if d['estimate'] != by_epoch[(d['particles'], d['weights'], d['seed'], d['epoch'])]['luts']]
check('the estimated LUTs of a design equal those of its checkpoint, except one design where the two records differ by 2 LUTs',
      len(other) == 1 and abs(other[0][0] - other[0][1]) == 2.0, str(other))
check('the rows of floor_runs.csv without the floor are the same checkpoints as in checkpoints.csv',
      all([(c['epoch'], c['correct'], c['collapsed']) for c in v] == [(c['epoch'], c['correct'], c['collapsed']) for c in checkpoints[(32, w, seed)]]
          for (w, seed, with_floor), v in floor.items() if not with_floor))
check('every checkpoint in quantizer_check.csv is in checkpoints.csv with the same collapsed flag; only the 37 checkpoints of BitLinear '
      'without beta at 64 particles were not examined',
      all(by_epoch[(q['particles'], q['weights'], q['seed'], q['epoch'])]['collapsed'] == q['collapsed'] for q in quantizers)
      and {k for k in by_epoch if k[:2] != (64, NOBETA)} == {(q['particles'], q['weights'], q['seed'], q['epoch']) for q in quantizers},
      f'{len(quantizers)} of {len(by_epoch)}')

# ---------------------------------------------------------------------------------------------------------------------
title('Runs and FPGA designs')
EXPECTED = ['| 32 | Ordinary | 39 | 41 of 41 |',
            '| 32 | BitLinear with β | 30 | 39 of 39 |',
            '| 32 | BitLinear without β | 9 | 10 of 11 (one design crashes Vivado) |',
            '| 64 | Ordinary | 6 | 7 of 7 |',
            '| 64 | BitLinear with β | 6 | 8 of 8 |',
            '| 64 | BitLinear without β | 3 | 5 of 5 |']
for (n, w), row, expected in zip(C.GROUPS, T.design_rows(checkpoints, designs), EXPECTED):
    expect(f'runs and designs table, {n} particles, {C.LABEL[w]}', row, expected)
check('only seeds 101 and up are used', min(k[2] for k in checkpoints) == 101)
expect('built designs: 90 at 32 particles and 20 at 64', (sum(d['particles'] == 32 for d in built), sum(d['particles'] == 64 for d in built)), (90, 20))
expect('status: 90 of 91 designs at 32 particles; at 64 particles 15 with ordinary weights and BitLinear with beta, 5 without beta',
       (sum(d['particles'] == 32 for d in built), sum(d['particles'] == 32 for d in designs), len(of(64, ORD)) + len(of(64, BETA)), len(of(64, NOBETA))),
       (90, 91, 15, 5))
missing = [(d['particles'], d['weights'], d['seed'], d['selection']) for d in designs if not d['built']]
expect('the one design not built: 32 particles, BitLinear without beta, seed 109, most accurate checkpoint under 40k estimated LUTs',
       missing, [(32, NOBETA, 109, 'most accurate checkpoint under 40k estimated LUTs')])
check('each run has one design from its most accurate checkpoint and at most one more', all(
    sum(d['selection'] in C.MOST_ACCURATE for d in designs if (d['particles'], d['weights'], d['seed']) == k) == 1
    and sum(1 for d in designs if (d['particles'], d['weights'], d['seed']) == k) <= 2 for k in checkpoints))
chosen = {}
for k, v in checkpoints.items():
    small = [c for c in v if c['luts'] is not None and c['luts'] <= 40000]
    first, second = C.most_accurate(v)['epoch'], C.most_accurate(small)['epoch'] if small else None
    chosen[k] = {first: 'both'} if first == second else {first: 'most accurate checkpoint'}
    if second is not None and second != first:
        chosen[k][second] = 'most accurate checkpoint under 40k estimated LUTs'
planned = {}
for d in designs:
    planned.setdefault((d['particles'], d['weights'], d['seed']), {})[d['epoch']] = d['selection']
check("the planned designs are each run's most accurate checkpoint and its most accurate one with at most 40,000 estimated LUTs "
      '(tied checkpoints: fewer estimated LUTs first)', planned == chosen, f'{len(planned)} runs, {len(designs)} designs')

# ---------------------------------------------------------------------------------------------------------------------
title('Accuracy')
EXPECTED = ['| 32 | Ordinary | 39 | 1 of 39 | 79.33 ± 0.15 | 78.94 ± 0.13 | 1 |',
            '| 32 | BitLinear with β | 30 | 5 of 30 | 78.43 ± 0.25 | 78.13 ± 0.22 | 3 |',
            '| 32 | BitLinear without β | 9 | 9 of 9 | 72.52 ± 0.71 | 72.44 ± 0.66 | 0 |',
            '| 64 | Ordinary | 6 | 1 of 6 | 81.13 ± 0.10 | 80.83 ± 0.11 | 1 |',
            '| 64 | BitLinear with β | 6 | 5 of 6 | 80.22 ± 0.36 | 80.03 ± 0.30 | 1 |',
            '| 64 | BitLinear without β | 3 | 3 of 3 | 75.12 ± 0.65 | 75.04 ± 0.59 | 0 |']
for (n, w), row, expected in zip(C.GROUPS, T.accuracy_rows(checkpoints, designs), EXPECTED):
    expect(f'accuracy table, {n} particles, {C.LABEL[w]}', row, expected)
expect('BitLinear with beta vs ordinary, means over runs',
       f"{mean(32, BETA, 'validation'):.2f} vs {mean(32, ORD, 'validation'):.2f} % (validation) and {mean(32, BETA, 'test'):.2f} vs "
       f"{mean(32, ORD, 'test'):.2f} % (test) at 32 particles; {mean(64, BETA, 'validation'):.2f} vs {mean(64, ORD, 'validation'):.2f} % and "
       f"{mean(64, BETA, 'test'):.2f} vs {mean(64, ORD, 'test'):.2f} % at 64",
       '78.43 vs 79.33 % (validation) and 78.13 vs 78.94 % (test) at 32 particles; 80.22 vs 81.13 % and 80.03 vs 80.83 % at 64')
gap_beta = [mean(n, ORD, s) - mean(n, BETA, s) for n in C.PARTICLES for s in ('validation', 'test')]
gap_nobeta = [mean(n, ORD, s) - mean(n, NOBETA, s) for n in C.PARTICLES for s in ('validation', 'test')]
expect('with beta 0.8–0.9 points lower, without beta 5.8–6.8 points lower than ordinary (validation and test, 32 and 64 particles)',
       (f'{min(gap_beta):.1f}–{max(gap_beta):.1f}', f'{min(gap_nobeta):.1f}–{max(gap_nobeta):.1f}'), ('0.8–0.9', '5.8–6.8'))
check('both kinds of BitLinear are less accurate than ordinary weights at 32 and 64 particles (validation and test means)',
      all(mean(n, w, s) < mean(n, ORD, s) for n in C.PARTICLES for w in (BETA, NOBETA) for s in ('validation', 'test')))
expect('collapsed runs whose most accurate checkpoint is from before the collapse: 4 at 32 particles, 2 at 64',
       tuple(sum(stats[(n, w)]['before'] for w in C.WEIGHTS) for n in C.PARTICLES), (4, 2))
never = [k[2] for k in keys(64, BETA) if C.run_collapsed(checkpoints[k]) and all(c['collapsed'] for c in checkpoints[k])]
expect('4 of the 5 collapsed with-beta runs at 64 particles had collapsed attention at every saved checkpoint (seeds)',
       (never, stats[(64, BETA)]['collapsed']), ([103, 104, 105, 106], 5))
expect('collapsed runs (32 / 64 particles): without beta 9 of 9 / 3 of 3; with beta 5 of 30 / 5 of 6; ordinary 1 of 39 / 1 of 6',
       [(stats[(n, w)]['collapsed'], stats[(n, w)]['runs']) for w in (NOBETA, BETA, ORD) for n in C.PARTICLES],
       [(9, 9), (3, 3), (5, 30), (5, 6), (1, 39), (1, 6)])
for (n, w), expected in (((32, ORD), '78.94-79.58 %'), ((32, BETA), '77.97-78.88 %'), ((64, ORD), '80.94-81.25 %'), ((64, BETA), '79.83-80.90 %')):
    v = stats[(n, w)]['validation']
    expect(f'range of the most accurate checkpoint per run (validation), {n} particles, {C.LABEL[w]}', f'{min(v):.2f}-{max(v):.2f} %', expected)
gpu = {w: sorted({runs[k]['gpu'] for k in keys(64, w)}) for w in C.WEIGHTS}
check('at 64 particles all 6 ordinary runs trained on an A100-SXM4 and all 6 with-beta runs on an A100-PCIe; no GPU recorded without beta',
      len(gpu[ORD]) == 1 and 'SXM4' in gpu[ORD][0] and len(gpu[BETA]) == 1 and 'PCIE' in gpu[BETA][0] and gpu[NOBETA] == ['']
      and (len(keys(64, ORD)), len(keys(64, BETA))) == (6, 6), str(gpu))
check('a GPU model is recorded for every run at 32 particles', all(runs[k]['gpu'] for k in runs if k[0] == 32))

# ---------------------------------------------------------------------------------------------------------------------
title('FPGA designs: accuracy at a given size and latency (standard size penalty)')
for n in C.PARTICLES:
    ordinary, bitlinear = of(n, ORD), of(n, BETA) + of(n, NOBETA)
    for cost, name in (('luts', 'routed LUTs'), ('latency', 'latency')):
        pairs = [(b, o) for b in bitlinear for o in ordinary if o[cost] >= b[cost]]
        check(f'{n} particles: every BitLinear design is less accurate than every ordinary design with at least as many {name}'
              if cost == 'luts' else f'{n} particles: every BitLinear design is less accurate than every ordinary design with at least as much {name}',
              pairs and all(b['accuracy'] < o['accuracy'] for b, o in pairs), f'{len(pairs)} pairs')
# counted the other way round: with-beta designs that have an ordinary design of the same size or smaller
EXPECTED = {32: dict(have=32, total=39, without_run=28, seed=119, below_least=31), 64: dict(have=7, total=8, without_run=2, seed=101, below_least=6)}
for n in C.PARTICLES:
    e, ordinary, beta = EXPECTED[n], of(n, ORD), of(n, BETA)
    compared = [(b, [o for o in ordinary if o['luts'] <= b['luts']]) for b in beta]
    compared = [(b, c) for b, c in compared if c]
    below_best = sum(b['accuracy'] < max(o['accuracy'] for o in c) for b, c in compared)
    below_least = sum(b['accuracy'] < min(o['accuracy'] for o in c) for b, c in compared)
    rest = [(b, [o for o in ordinary if o['luts'] <= b['luts'] and o['seed'] != e['seed']]) for b in beta]
    rest = [(b, c) for b, c in rest if c]
    expect(f"{n} particles: {e['have']} of {e['total']} with-beta designs have an ordinary design of the same size or smaller, all are below "
           f"the best of those; without the collapsed ordinary run (seed {e['seed']}) only {e['without_run']} have one",
           (len(compared), len(beta), below_best, len(rest)), (e['have'], e['total'], e['have'], e['without_run']))
    check(f'{n} particles: without the collapsed ordinary run, the with-beta designs that still have one are all below the best of those',
          all(b['accuracy'] < max(o['accuracy'] for o in c) for b, c in rest), f'{len(rest)} designs')
    expect(f'{n} particles: with-beta designs below even the least accurate ordinary design of the same size or smaller', below_least, e['below_least'])
    smallest = min(compared, key=lambda bc: bc[0]['luts'])
    best = max(smallest[1], key=lambda o: o['accuracy'])
    check(f"{n} particles: the comparison at the smallest size rests on the collapsed ordinary run (seed {e['seed']}), a design with collapsed attention",
          best['seed'] == e['seed'] and best['collapsed'] and runs[(n, ORD, e['seed'])]['collapsed'], f"{best['luts']} LUTs")
luts64 = sorted(d['luts'] for d in of(64, BETA))
check('64 particles: no with-beta design was built between 49k and 186k LUTs',
      not any(49045 < x < 186301 for x in luts64) and 49045 in luts64 and 186301 in luts64, str(luts64))
for n, expected in ((32, (7, 19787, 36843, 75.31, 77.73, 3)), (64, (1, 28762, 28762, 79.52, 79.52, 0))):
    alone = [b for b in of(n, BETA) if not any(o['luts'] <= b['luts'] for o in of(n, ORD))]
    expect(f'{n} particles: with-beta designs smaller than any ordinary design (number, LUTs from, to, accuracy from, to, collapsed)',
           (len(alone), min(b['luts'] for b in alone), max(b['luts'] for b in alone), round(min(b['accuracy'] for b in alone), 2),
            round(max(b['accuracy'] for b in alone), 2), sum(b['collapsed'] for b in alone)), expected)
expect('32 particles: the smallest ordinary design has 38,350 routed LUTs', min(d['luts'] for d in of(32, ORD)), 38350)
lat_collapsed = [d['latency'] for d in built if d['collapsed']]
lat_working = [d['latency'] for d in built if not d['collapsed']]
expect('latency: designs with collapsed attention 28–41 ns; with working attention 36–156 ns, 2 of these 83 under 50 ns',
       (round(min(lat_collapsed)), round(max(lat_collapsed)), round(min(lat_working)), round(max(lat_working)), sum(x < 50 for x in lat_working),
        len(lat_working)), (28, 41, 36, 156, 2, 83))
periods = [d['period'] for d in built]
expect('achieved clock period of the 110 built designs: 3.7–7.5 ns', (f'{min(periods):.1f}–{max(periods):.1f}', len(periods)), ('3.7–7.5', 110))
for n, expected in ((32, ('1.03–1.15', 90)), (64, ('0.99–1.11', 20))):
    ratio = [d['luts'] / d['estimate'] for d in built if d['particles'] == n]
    expect(f'{n} particles: routed LUTs / estimated LUTs over the built designs', (f'{min(ratio):.2f}–{max(ratio):.2f}', len(ratio)), expected)

# ---------------------------------------------------------------------------------------------------------------------
title('Best accuracy at a given size (checkpoints, validation accuracy vs estimated LUTs)')
for n, first in ((32, 35978), (64, 28426)):
    luts, accuracy, collapsed, seed = min(estimated(n, ORD))
    check(f'{n} particles: ordinary checkpoints begin at {first:,} estimated LUTs, a checkpoint with collapsed attention of the collapsed run',
          round(luts) == first and collapsed and runs[(n, ORD, seed)]['collapsed'], f'{luts:.0f} LUTs, seed {seed}')
beta64, ord64 = [p[:2] for p in estimated(64, BETA)], [p[:2] for p in estimated(64, ORD)]
meet = [x for x, a in beta64 if 60000 <= x <= 65000 and a > max(b for l, b in ord64 if l <= x)]
check('64 particles: the two fronts meet near 60k–65k estimated LUTs (with beta 80.48 % vs ordinary 80.46 %)',
      meet and round(max(a for x, a in beta64 if x <= max(meet)), 2) == 80.48 and round(max(b for l, b in ord64 if l <= max(meet)), 2) == 80.46,
      f'{len(meet)} with-beta checkpoints ahead')
low = sum(p[1] < 60 for g in C.GROUPS for p in C.pareto(estimated(*g)))
expect('checkpoints on a Pareto front with less than 60 % validation accuracy (outside the plotted range)', low, 5)
beta32, ord32 = [p[:2] for p in estimated(32, BETA)], [p[:2] for p in estimated(32, ORD)]
smallest = min(ord32)
expect('32 particles: best with-beta checkpoint below the smallest ordinary checkpoint, and that ordinary checkpoint [%]',
       (round(max(a for l, a in beta32 if l < smallest[0]), 2), round(smallest[1], 2)), (78.11, 78.57))
no_estimate = [k + (c['epoch'],) for k, v in checkpoints.items() for c in v if c['luts'] is None]
expect('checkpoints without a LUT estimate', no_estimate, [(64, BETA, 102, 2709)])

# ---------------------------------------------------------------------------------------------------------------------
title('AUC')
EXPECTED = ['| 32 | Ordinary | 39 | 0.9510 ± 0.0006 | 1 |',
            '| 32 | BitLinear with β | 29 | 0.9468 ± 0.0011 | 3 |',
            '| 32 | BitLinear without β | 9 | 0.9165 ± 0.0049 | 0 |',
            '| 64 | Ordinary | 6 | 0.9577 ± 0.0004 | 1 |',
            '| 64 | BitLinear with β | 6 | 0.9535 ± 0.0018 | 1 |',
            '| 64 | BitLinear without β | 3 | 0.9263 ± 0.0015 | 0 |']
scored, left_out = T.auc_stats(checkpoints, designs, auc)
expect('AUC table: every kind of weights is scored at 32 and 64 particles', list(scored), C.GROUPS)
for (n, w), row, expected in zip(scored, T.auc_rows(checkpoints, designs, auc), EXPECTED):
    expect(f'AUC table, {n} particles, {C.LABEL[w]}', row, expected)
raw_ord, raw_beta = [x['raw'] for x in scored[(64, ORD)]], [x['raw'] for x in scored[(64, BETA)]]
check('raw outputs instead of softmax: at 64 particles the means swap order', st.mean(raw_beta) > st.mean(raw_ord))
expect('raw outputs at 64 particles, means', f'with β {st.mean(raw_beta):.4f} vs ordinary {st.mean(raw_ord):.4f}', 'with β 0.8960 vs ordinary 0.8831')
expect('raw outputs at 64 particles, mean ± standard deviation',
       f'ordinary {st.mean(raw_ord):.4f} ± {st.stdev(raw_ord):.4f}, with beta {st.mean(raw_beta):.4f} ± {st.stdev(raw_beta):.4f}',
       'ordinary 0.8831 ± 0.0409, with beta 0.8960 ± 0.0212')
check('the spread between runs of the raw-output AUC at 64 particles is larger than the gap between the two means',
      min(st.stdev(raw_ord), st.stdev(raw_beta)) > st.mean(raw_beta) - st.mean(raw_ord))
expect('one scored design does not match its build record and is left out: BitLinear with beta, 32 particles, seed 119, one test jet more',
       [(e['particles'], e['weights'], e['seed'], e['correct'] - d['correct']) for e, d in left_out], [(32, BETA, 119, 1)])
check('every other AUC entry matches the stored number of correct jets', sum(not e['matches'] for e in auc) == 1, f'{len(auc)} entries')
expect('AUC entries: 110 on test (every built design: 90 at 32 particles, 20 at 64), 81 on validation',
       (sum(e['dataset'] == 'test' for e in auc), sum(e['dataset'] == 'test' and e['particles'] == 32 for e in auc),
        sum(e['dataset'] == 'validation' for e in auc)), (110, 90, 81))

# ---------------------------------------------------------------------------------------------------------------------
title('Attention collapse')
all64 = [c['collapsed'] for k in keys(64, NOBETA) for c in checkpoints[k]]
expect('64 particles without beta: attention collapsed in all 37 saved checkpoints of the 3 runs', (len(keys(64, NOBETA)), len(all64), all(all64)), (3, 37, True))
last = [r['last_epoch'] for r in runs.values()]
expect('the last saved checkpoint of a run is between epoch 2,135 and 2,999', (min(last), max(last)), (2135, 2999))
two = [sum(all(c['collapsed'] for c in checkpoints[k][-2:]) for k in keys(n, w)) for n, w in C.GROUPS]
expect('counting runs collapsed at their last two saved checkpoints gives the same six counts', two, [stats[g]['collapsed'] for g in C.GROUPS])

# ---------------------------------------------------------------------------------------------------------------------
title('Quantizers at the query, key and value inputs (SCRAMJet comparison)')
collapsed = [q for q in quantizers if q['collapsed']]
working = [q for q in quantizers if not q['collapsed']]
expect('all query/key/value inputs can only output 0: 244 of 252 checkpoints with collapsed attention, 0 of 906 with working attention',
       (sum(q['all_zero'] for q in collapsed), len(collapsed), sum(q['all_zero'] for q in working), len(working)), (244, 252, 0, 906))
others = [(q['particles'], q['weights'], q['seed']) for q in collapsed if not q['all_zero']]
check('the other 8 collapsed checkpoints: all 7 collapsed checkpoints of one with-beta run at 64 particles (seed 102) and 1 of another run',
      len(others) == 8 and others.count((64, BETA, 102)) == 7
      and sum(q['collapsed'] for q in quantizers if (q['particles'], q['weights'], q['seed']) == (64, BETA, 102)) == 7, str(sorted(set(others))))
expect('checkpoints with a virtual element: 97 of 1,158', (sum(q['virtual'] for q in quantizers), len(quantizers)), (97, 1158))

# ---------------------------------------------------------------------------------------------------------------------
title("SCRAMJet's floor (32 particles, seeds 101 to 106)")
EXPECTED = ['| BitLinear without β | 6 of 6 | 6 of 6 | 6 of 6 |', '| Ordinary | 0 of 6 | 1 of 6 | 0 of 6 |']
for name, row, expected in zip(('BitLinear without β', 'Ordinary'), T.floor_rows(floor, minimum), EXPECTED):
    expect(f'floor table, {name} (collapsed runs without the floor / with it / with it and the 1-bit minimum)', row, expected)
check('floor comparison: 6 runs with and 6 without the floor for each of the two kinds of weights, seeds 101 to 106',
      sorted(floor) == sorted((w, s, f) for w in (ORD, NOBETA) for s in range(101, 107) for f in (False, True)), f'{len(floor)} runs')
with_floor = [c['collapsed'] for (w, s, f), v in floor.items() if w == NOBETA and f for c in v]
expect('with the floor, attention is collapsed in all 69 saved checkpoints of the six BitLinear-without-beta runs', (len(with_floor), all(with_floor)), (69, True))
change = [C.most_accurate(floor[(ORD, s, True)])['accuracy'] - C.most_accurate(floor[(ORD, s, False)])['accuracy'] for s in range(101, 107)]
expect('ordinary weights with the floor: validation accuracy within 0.25 points of the same seed without it (smallest and largest change)',
       (f'{min(change):+.2f}', f'{max(change):+.2f}', max(abs(x) for x in change) < 0.25), ('-0.24', '+0.02', True))
expect('runs that are a second attempt: BitLinear without beta with the floor, seeds 101 to 103',
       sorted(k for k, v in floor.items() if v[0]['restarted']), [(NOBETA, s, True) for s in (101, 102, 103)])

# ---------------------------------------------------------------------------------------------------------------------
title("SCRAMJet's floor and 1-bit minimum (32 particles, seeds 101 to 106)")
min_ck = [c for v in minimum.values() for c in v]
check('minimum_runs.csv: 6 runs of each of the two kinds of weights, seeds 101 to 106; validation accuracy = correct jets / 62,000 in every row',
      sorted(minimum) == sorted((w, s) for w in C.FLOOR_WEIGHTS for s in range(101, 107))
      and all(c['accuracy'] == c['correct'] / (C.VALIDATION_JETS / 100) for c in min_ck), f'{len(minimum)} runs, {len(min_ck)} checkpoints')
expect('runs that are a restart (earlier attempts lost): every BitLinear-without-beta run, ordinary seeds 104 to 106',
       sorted(k for k, v in minimum.items() if all(c['restarted'] for c in v)),
       sorted([(NOBETA, s) for s in range(101, 107)] + [(ORD, s) for s in (104, 105, 106)]))
check('the restarted flag is the same in every checkpoint of a run', all(len({c['restarted'] for c in v}) == 1 for v in minimum.values()))
check('minimum_conversion.csv lists the same runs, with the number of checkpoints of minimum_runs.csv',
      sorted(conversion) == sorted(minimum) and all(conversion[k][0] == len(v) for k, v in minimum.items()), f'{len(conversion)} runs')
by_epoch_min = {k + (c['epoch'],): c for k, v in minimum.items() for c in v}
check('every design in minimum_designs.csv is a saved checkpoint, with the same collapsed flag',
      all(by_epoch_min[(d['weights'], d['seed'], d['epoch'])]['collapsed'] == d['collapsed'] for d in minimum_designs), f'{len(minimum_designs)} designs')
min_built = [d for d in minimum_designs if d['built']]
check('test accuracy = correct test jets / 260,000 in every built design of minimum_designs.csv',
      all(d['accuracy'] == 100 * d['correct'] / C.TEST_JETS for d in min_built), f'{len(min_built)} designs')
picked = {(d['weights'], d['seed']): d['epoch'] for d in minimum_designs if d['selection'] in C.MOST_ACCURATE}
check("every run with a converted checkpoint has one design from its most accurate saved checkpoint; the run without one has no design",
      sorted(picked) == sorted(k for k in minimum if conversion[k][1] > 0) and len(picked) == sum(d['selection'] in C.MOST_ACCURATE for d in minimum_designs)
      and all(C.most_accurate(minimum[k])['epoch'] == e for k, e in picked.items())
      and all(sum(c['correct'] == C.most_accurate(minimum[k])['correct'] for c in minimum[k]) == 1 for k in picked), f'{len(picked)} runs')
counts = T.minimum_counts(minimum)
expect('collapsed runs with the floor and the 1-bit minimum: BitLinear without beta 6 of 6, ordinary 0 of 6',
       (counts[NOBETA], counts[ORD]), ((6, 6), (0, 6)))
expect('counting runs collapsed at their last two saved checkpoints gives the same two counts',
       tuple(sum(all(c['collapsed'] for c in minimum[(w, s)][-2:]) for s in range(101, 107)) for w in (NOBETA, ORD)), (6, 0))
ck_nob, ck_ord = [c for k, v in minimum.items() if k[0] == NOBETA for c in v], [c for k, v in minimum.items() if k[0] == ORD for c in v]
expect('attention collapsed in 57 of 58 saved BitLinear-without-beta checkpoints and in 0 of 75 with ordinary weights',
       (sum(c['collapsed'] for c in ck_nob), len(ck_nob), sum(c['collapsed'] for c in ck_ord), len(ck_ord)), (57, 58, 0, 75))
expect('the one BitLinear-without-beta checkpoint with working attention (seed, epoch)',
       [k[1:] for k, c in by_epoch_min.items() if k[0] == NOBETA and not c['collapsed']], [(106, 446)])
expect('the minimum holds: the smallest table-output width is 1 bit in all 133 checkpoints',
       (len(min_ck), sorted({c['min_bits'] for c in min_ck})), (133, [1]))
exp_collapsed = [c for c in ck_nob if c['collapsed']]
expect('collapsed BitLinear-without-beta checkpoints: exp table at 1 bit, integer bits 0 down to -69',
       (sorted({c['exp_bits'] for c in exp_collapsed}), max(c['exp_integer_bits'] for c in exp_collapsed), min(c['exp_integer_bits'] for c in exp_collapsed)),
       ([1], 0, -69))
expect("so the exp table's one non-zero output, 2^(integer bits - bits), is between 2^-1 and 2^-70 there (exponents)",
       (max(c['exp_integer_bits'] - c['exp_bits'] for c in exp_collapsed), min(c['exp_integer_bits'] - c['exp_bits'] for c in exp_collapsed)), (-1, -70))
expect('checkpoints the compiler converts: 38 of 58 with BitLinear without beta, 22 of 75 with ordinary weights',
       tuple(sum(conversion[(w, s)][i] for s in range(101, 107)) for w in (NOBETA, ORD) for i in (1, 0)), (38, 58, 22, 75))
expect('runs with no converted checkpoint (weights, seed, saved checkpoints)', [k + (v[0],) for k, v in sorted(conversion.items()) if v[1] == 0],
       [(NOBETA, 105, 9)])
expect('planned designs 12, built 11: BitLinear without beta 6 of 6 (from 5 runs), ordinary 5 of 6',
       (len(minimum_designs), len(min_built), sum(d['built'] for d in minimum_designs if d['weights'] == NOBETA),
        sum(d['weights'] == NOBETA for d in minimum_designs), len({d['seed'] for d in minimum_designs if d['weights'] == NOBETA}),
        sum(d['built'] for d in minimum_designs if d['weights'] == ORD), sum(d['weights'] == ORD for d in minimum_designs)), (12, 11, 6, 6, 5, 5, 6))
expect('the design not built (weights, seed, epoch)', [(d['weights'], d['seed'], d['epoch']) for d in minimum_designs if not d['built']], [(ORD, 104, 2443)])
expect('BitLinear-without-beta designs with working attention: 1 of 6 (seed, epoch, routed LUTs, latency, test accuracy)',
       ([(d['seed'], d['epoch'], d['luts'], d['latency'], f"{d['accuracy']:.2f}") for d in min_built if d['weights'] == NOBETA and not d['collapsed']],
        sum(d['weights'] == NOBETA for d in min_built)), ([(106, 446, 63259, 57.577, '73.68')], 6))
close = [d for d in min_built if d['differing'] <= C.MAX_DIFFERING]
expect('built designs whose predictions differ from the trained model on at most 3 of 62,000 validation jets: 7 of 11; BitLinear without beta '
       '5 of 6, ordinary 2 of 5', (len(close), len(min_built), sum(d['weights'] == NOBETA for d in close), sum(d['weights'] == NOBETA for d in min_built),
                                   sum(d['weights'] == ORD for d in close), sum(d['weights'] == ORD for d in min_built)), (7, 11, 5, 6, 2, 5))
far = [d['differing'] for d in min_built if d['differing'] > C.MAX_DIFFERING]
expect('the other built designs: differing predictions (number of designs, fewest, most)', (len(far), min(far), max(far)), (4, 14, 692))
med = {w: st.median(C.most_accurate(minimum[(w, s)])['accuracy'] for s in range(101, 107)) for w in (NOBETA, ORD)}
expect('validation accuracy of the most accurate checkpoint, median over the 6 runs [%]: BitLinear without beta, ordinary',
       (f'{med[NOBETA]:.2f}', f'{med[ORD]:.2f}'), ('72.42', '79.36'))
EXPECTED = ['| BitLinear without β | 101 | 486 | 39,501 | 34.7 | 72.34 | collapsed | 0 |',
            '| BitLinear without β | 102 | 1481 | 36,490 | 32.7 | 72.92 | collapsed | 0 |',
            '| BitLinear without β | 103 | 2983 | 19,065 | 26.9 | 72.41 | collapsed | 692 |',
            '| BitLinear without β | 104 | 993 | 36,897 | 34.2 | 71.63 | collapsed | 0 |',
            '| BitLinear without β | 106 | 446 | 63,259 | 57.6 | 73.68 | working | 0 |',
            '| BitLinear without β | 106 | 961 | 36,813 | 33.5 | 73.56 | collapsed | 0 |',
            '| Ordinary | 101 | 965 | 284,578 | 114.2 | 78.96 | working | 1 |',
            '| Ordinary | 102 | 967 | 324,787 | 135.6 | 78.97 | working | 14 |',
            '| Ordinary | 103 | 992 | 311,464 | 115.0 | 78.82 | working | 80 |',
            '| Ordinary | 105 | 887 | 312,832 | 148.0 | 79.02 | working | 0 |',
            '| Ordinary | 106 | 1447 | 255,682 | 115.3 | 78.92 | working | 474 |']
got = T.minimum_design_rows(minimum_designs)
expect('table of the designs with the floor and the 1-bit minimum has 11 rows', len(got), len(EXPECTED))
for row, expected in zip(got, EXPECTED):
    expect('designs with the floor and the 1-bit minimum, ' + ', '.join(c.strip() for c in expected.split('|')[1:4]), row, expected)

# ---------------------------------------------------------------------------------------------------------------------
title('Positive control (training mode vs inference mode on the 62,000 validation jets)')
untouched = [r for r in control if (r['saturation'], r['forced']) == ('SAT_SYM', 'none')]
expect('checkpoints as trained: none of 6 changes any prediction or attention output between the two modes; 2 of them have collapsed attention',
       (len(untouched), sum(r['prediction_differs'] + r['attention_differs'] for r in untouched), sum(r['collapsed'] for r in untouched)), (6, 0, 2))
forced = sorted(r['prediction_differs'] for r in control if (r['saturation'], r['forced']) == ('SAT', 'all query/key/value inputs'))
expect("SCRAMJet's situation forced into a working checkpoint changes 17,878–28,247 of 62,000 predictions", forced, [17878, 28247])
same_mode = [r for r in control if (r['saturation'], r['forced']) == ('SAT_SYM', 'all query/key/value inputs')]
expect('the same zero-width inputs in the saturation mode of this study change no prediction', [r['prediction_differs'] for r in same_mode], [0, 0])

# ---------------------------------------------------------------------------------------------------------------------
title('FPGA designs with collapsed and with working attention')
SUMMARY = ['| 32 | Ordinary | collapsed | 1 | 38,350 | 0 | 40 | 78.44 |',
           '| 32 | Ordinary | working | 40 | 42,580–322,908 | 0–143 | 51–135 | 78.44–79.22 |',
           '| 32 | BitLinear with β | collapsed | 5 | 26,049–40,002 | 0 | 31–39 | 77.23–77.89 |',
           '| 32 | BitLinear with β | working | 34 | 19,787–352,324 | 0–491 | 36–134 | 75.31–78.60 |',
           '| 32 | BitLinear without β | collapsed | 10 | 22,541–50,639 | 0 | 28–39 | 71.57–73.41 |',
           '| 64 | Ordinary | collapsed | 1 | 30,482 | 0 | 35 | 80.17 |',
           '| 64 | Ordinary | working | 6 | 84,767–383,668 | 0 | 70–156 | 80.65–80.95 |',
           '| 64 | BitLinear with β | collapsed | 5 | 37,238–49,045 | 0 | 34–41 | 79.66–79.99 |',
           '| 64 | BitLinear with β | working | 3 | 28,762–390,869 | 0–309 | 37–135 | 79.52–80.61 |',
           '| 64 | BitLinear without β | collapsed | 5 | 31,964–51,234 | 0 | 30–34 | 71.86–75.70 |']
got = T.collapsed_summary_rows(designs)
expect('summary table has 10 rows (no design of BitLinear without beta has working attention)', len(got), len(SUMMARY))
for row, expected in zip(got, SUMMARY):
    expect('summary table, ' + ', '.join(c.strip() for c in expected.split('|')[1:4]), row, expected)
collapsed_built = [d for d in built if d['collapsed']]
expect('designs with collapsed attention: 27 of the 110 built designs, one table row each',
       (len(collapsed_built), len(built), len(T.collapsed_design_rows(designs))), (27, 110, 27))
expect('no design with collapsed attention uses a DSP block', sorted({d['dsps'] for d in collapsed_built}), [0])

# ---------------------------------------------------------------------------------------------------------------------
title('Earlier: transformer trained with HGQ2, before LEAF (macro AUC, test)')
earlier = C.load_earlier()
expect('60 runs: 4 particle counts x 5 precisions x 3 seeds', (len(earlier), sorted({len(v) for v in earlier.values()})), (20, [3]))
EARLIER = {8: '0.8864 ± 0.0005 | 0.8862 ± 0.0009 | 0.8712 ± 0.0016 | 0.8689 ± 0.0020 | 0.8534 ± 0.0012',
           16: '0.9128 ± 0.0013 | 0.9124 ± 0.0014 | 0.8956 ± 0.0002 | 0.8910 ± 0.0009 | 0.8693 ± 0.0021',
           32: '0.9374 ± 0.0017 | 0.9358 ± 0.0011 | 0.9052 ± 0.0079 | 0.9022 ± 0.0009 | 0.8833 ± 0.0013',
           64: '0.9486 ± 0.0012 | 0.9448 ± 0.0011 | 0.9121 ± 0.0116 | 0.9136 ± 0.0061 | 0.9073 ± 0.0009'}
for n, row in zip(C.EARLIER_PARTICLES, T.earlier_rows(earlier)):
    expect(f'earlier table, {n} particles (FP32, W8A8, W1A8, W1A6, W1A4)', row, f'| {n} | {EARLIER[n]} |')

# ---------------------------------------------------------------------------------------------------------------------
title('Ordinary weights at an 8× size penalty (32 particles, seeds 101 to 106)')
ck8 = [c for v in penalty8x.values() for c in v]
check('penalty8x_checkpoints.csv: 6 runs, seeds 101 to 106; validation accuracy = correct jets / 62,000 in every row; every checkpoint has a LUT estimate',
      sorted(penalty8x) == list(range(101, 107)) and all(c['accuracy'] == c['correct'] / (C.VALIDATION_JETS / 100) for c in ck8)
      and all(c['luts'] is not None for c in ck8), f'{len(penalty8x)} runs, {len(ck8)} checkpoints')
by_epoch8 = {(s, c['epoch']): c for s, v in penalty8x.items() for c in v}
check('every design in penalty8x_designs.csv is a saved checkpoint, with the same collapsed flag and the same estimated LUTs',
      all((by_epoch8[(d['seed'], d['epoch'])]['collapsed'], by_epoch8[(d['seed'], d['epoch'])]['luts']) == (d['collapsed'], d['estimate'])
          for d in penalty8x_designs), f'{len(penalty8x_designs)} designs')
built8 = [d for d in penalty8x_designs if d['built']]
check('test accuracy = correct test jets / 260,000 in every built design of penalty8x_designs.csv',
      all(d['accuracy'] == 100 * d['correct'] / C.TEST_JETS for d in built8), f'{len(built8)} designs')
chosen8 = {}
for s, v in penalty8x.items():
    small = [c for c in v if c['luts'] <= 40000]
    first, second = C.most_accurate(v)['epoch'], C.most_accurate(small)['epoch'] if small else None
    chosen8[s] = {first: 'both'} if first == second else {first: 'most accurate checkpoint'}
    if second is not None and second != first:
        chosen8[s][second] = 'most accurate checkpoint under 40k estimated LUTs'
planned8 = {}
for d in penalty8x_designs:
    planned8.setdefault(d['seed'], {})[d['epoch']] = d['selection']
check("the planned designs are each run's most accurate checkpoint and its most accurate one with at most 40,000 estimated LUTs",
      planned8 == chosen8, f'{len(planned8)} runs, {len(penalty8x_designs)} designs')
expect('designs: 10 planned, 10 built; routed LUTs 15,029–135,053; latency 26.2–92.9 ns; test accuracy 77.57–78.47 %',
       (len(penalty8x_designs), len(built8), T.span([d['luts'] for d in built8], ',d'), T.span([d['latency'] for d in built8], '.1f'),
        T.span([d['accuracy'] for d in built8], '.2f')), (10, 10, '15,029–135,053', '26.2–92.9', '77.57–78.47'))
smallest_ordinary = min(d['luts'] for d in of(32, ORD))
below = [d for d in built8 if d['luts'] < smallest_ordinary]
expect('designs below 38,350 routed LUTs (the smallest ordinary-weight design at the standard size penalty): 5, 4 of them with working attention',
       (smallest_ordinary, len(below), sum(not d['collapsed'] for d in below)), (38350, 5, 4))
expect('built designs from checkpoints with working attention: 9 of 10', (sum(not d['collapsed'] for d in built8), len(built8)), (9, 10))
same_seeds = [C.run_collapsed(checkpoints[(32, ORD, s)]) for s in range(101, 107)]
expect('collapsed runs (attention collapsed at the last saved checkpoint): 6 of 6; the same seeds at the standard size penalty: 0 of 6',
       (sum(C.run_collapsed(v) for v in penalty8x.values()), len(penalty8x), sum(same_seeds), len(same_seeds)), (6, 6, 0, 6))
before8, after8 = T.comparison(designs), T.comparison(designs, penalty8x_designs)
expect('the comparison at the standard size penalty, counted again: 1,590 pairs by routed LUTs, 1,567 by latency, no exception; '
       'with-beta designs with an ordinary-weight design of the same size or smaller 32 of 39, 32 below the most accurate, 31 below the least',
       (before8['luts'], before8['latency'], before8['other way']), ((1590, 0, 0), (1567, 0, 0), (32, 39, 32, 31)))
expect('with the 8× designs added, by routed LUTs: 1,734 pairs (144 with an 8× design), 9 exceptions', after8['luts'], (1734, 144, 9))
expect('with the 8× designs added, by latency: 1,760 pairs (193 with an 8× design), 15 exceptions', after8['latency'], (1760, 193, 15))
expect('with the 8× designs added, counted the other way: 39 of 39 with-beta designs have an ordinary-weight design of the same size or smaller; '
       '39 are below the most accurate of those, 6 below the least accurate', after8['other way'], (39, 39, 39, 6))
passing8 = T.comparison(designs, [d for d in penalty8x_designs if d['built'] and d['differing'] <= C.MAX_DIFFERING])
expect('the same, counting only the 8× designs that pass the conversion test: 36 of 39; 36 below the most accurate of those, 3 below the least accurate',
       passing8['other way'], (36, 39, 36, 3))
EXPECTED = ['| Standard size penalty | 1,590 | 0 | 1,567 | 0 | 32 of 39 | 32 | 31 |',
            '| Standard and 8× size penalty | 1,734 (144 with an 8× design) | 9 | 1,760 (193 with an 8× design) | 15 | 39 of 39 | 39 | 6 |']
got = T.penalty8x_rows(designs, penalty8x_designs)
expect('8× table has 2 rows', len(got), len(EXPECTED))
for row, expected in zip(got, EXPECTED):
    expect('8× table, ' + expected.split('|')[1].strip(), row, expected)

# ---------------------------------------------------------------------------------------------------------------------
title('Conversion test (converted design against trained model, 62,000 validation jets; pass = at most 3 predictions differ)')
check('fpga_designs.csv and penalty8x_designs.csv: every built design has a conversion test, the design not built has none',
      all((d['differing'] is not None) == d['built'] for d in designs + penalty8x_designs), f'{len(built) + len(built8)} built designs')
passed = {g: (sum(d['differing'] <= C.MAX_DIFFERING for d in of(*g)), len(of(*g))) for g in C.GROUPS}
expect('standard size penalty, designs that pass (32 particles: ordinary, with beta, without beta; then 64 particles)',
       [passed[g] for g in C.GROUPS], [(38, 41), (39, 39), (10, 10), (7, 7), (7, 8), (5, 5)])
expect('standard size penalty: 106 of 110 built designs pass', (sum(p for p, _ in passed.values()), len(built)), (106, 110))
expect('the four that fail (particles, weights, seed, epoch, predictions differing), all with working attention',
       [(d['particles'], d['weights'], d['seed'], d['epoch'], d['differing'], d['collapsed']) for d in built if d['differing'] > C.MAX_DIFFERING],
       [(32, ORD, 105, 1484, 15, False), (32, ORD, 109, 2432, 6, False), (32, ORD, 117, 2991, 5, False), (64, BETA, 102, 488, 5, False)])
expect('designs that pass with exactly 3 differing predictions (particles, weights, seed, epoch)',
       [(d['particles'], d['weights'], d['seed'], d['epoch']) for d in built if d['differing'] == C.MAX_DIFFERING], [(32, NOBETA, 106, 694)])
expect('8× size penalty: 9 of 10 built designs pass', (sum(d['differing'] <= C.MAX_DIFFERING for d in built8), len(built8)), (9, 10))
fail8 = [d for d in built8 if d['differing'] > C.MAX_DIFFERING]
expect('8× size penalty: the one that fails (seed, epoch, routed LUTs, collapsed attention, predictions differing)',
       [(d['seed'], d['epoch'], d['luts'], d['collapsed'], d['differing']) for d in fail8], [(106, 1978, 15029, True, 5)])
check('8× size penalty: it is the smallest design and the only one with collapsed attention',
      fail8 and fail8[0]['luts'] == min(d['luts'] for d in built8) and [d for d in built8 if d['collapsed']] == fail8)
expect('every built design in data/ has a conversion test: 110 at the standard size penalty, 10 at 8×, 11 with the floor and the 1-bit minimum',
       (sum(d['differing'] is not None for d in built), sum(d['differing'] is not None for d in built8),
        sum(d['differing'] is not None for d in min_built)), (110, 10, 11))

# ---------------------------------------------------------------------------------------------------------------------
title('Files')
check('analysis/tables.md is up to date (python analysis/make_tables.py --write)',
      T.OUTPUT.exists() and T.OUTPUT.read_text(encoding='utf-8') == T.build())
for page in T.PAGES:
    check(f'{page.name} shows the same tables as analysis/tables.md', page.read_text(encoding='utf-8') == T.page_with_tables(page, T.build()))

print(f'\n{sum(results)} of {len(results)} checks pass' + ('' if all(results) else f'; {len(results) - sum(results)} FAIL'))
sys.exit(0 if all(results) else 1)
