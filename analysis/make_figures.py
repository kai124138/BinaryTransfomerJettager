#!/usr/bin/env python3
"""Draw the figures from the CSV files in data/ and write them to figures/.

  accuracy_vs_luts.png|pdf           test accuracy vs routed LUTs (log x), one marker per built FPGA design, a dashed line
                                     through the Pareto designs of each kind of weights; published designs in yellow
  accuracy_vs_latency.png|pdf        the same designs against latency (linear x)
  auc_vs_luts.png|pdf                the same designs: macro AUC on the test set (softmax outputs) vs routed LUTs
  pareto_fronts_checkpoints.png|pdf  validation accuracy vs estimated LUTs: only the Pareto checkpoints of each kind of
                                     weights (all runs pooled), joined by dashed lines
  collapsed_runs.png|pdf             percent of runs whose attention is collapsed at the last saved checkpoint, one bar
                                     per kind of weights, with the number of runs written above each bar
  earlier_hgq2_auc.png|pdf           the earlier study (a transformer trained with HGQ2, before LEAF): macro AUC on the
                                     test set vs number of particles, one line per precision, mean and standard
                                     deviation over 3 seeds
  minimum_designs.png|pdf            32 particles: test accuracy vs routed LUTs (log x) of the designs built with SCRAMJet's
                                     floor and 1-bit minimum; in grey the designs of the same seeds without the floor; a
                                     black x where the design's predictions differ from the trained model on more than 3
                                     of the 62,000 validation jets
  penalty8x.png|pdf                  32 particles: test accuracy vs routed LUTs (left, log x) and vs latency (right) of the
                                     designs of accuracy_vs_luts and, in green, of ordinary weights trained at an 8x size
                                     penalty; a dashed Pareto line per series; no published points
  figure_values.txt                  the Pareto fronts, the published points, every plotted point, the bars, the
                                     earlier study's points and the points of minimum_designs and penalty8x, as text

Left panel 32 particles, right panel 64 (first four). Open marker = collapsed attention at that design or checkpoint
(first three, minimum_designs and penalty8x).

usage:  python analysis/make_figures.py
Needs matplotlib and mplhep (versions in requirements.txt).
"""
import statistics
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import mplhep as hep  # noqa: E402
from matplotlib.legend_handler import HandlerTuple  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

OUT = C.ROOT / 'figures'
# kind of weights: (legend text, colour, marker)
STYLE = {'ordinary': ('Ordinary weights', '#4D4D4D', 'o'),
         'BitLinear with beta': ('BitLinear with β', '#377EB8', 's'),
         'BitLinear without beta': ('BitLinear without β', '#D55E00', '^')}
PUBLISHED_MARKER = {'LEAF': '*', 'JEDI-linear LUT': 'D', 'Transformer': 'P'}
PUBLISHED_COLOUR = '#E6AB02'
COMPARISON_GREY = '#BDBDBD'   # minimum_designs: the designs of the same seeds without the floor
AUC_YLIM = {32: (0.905, 0.955), 64: (0.905, 0.962)}   # y range of the AUC graph, per particle count
HEADER = 'LEAF'   # bold text at the top left of every panel: the model all of these designs are
# The figures are drawn at the size they have on a 13.33 x 7.5 in slide, so these font sizes are the sizes on the slide.
W_IN, H_IN = 12.4, 4.9
RC = {'font.size': 15, 'axes.labelsize': 16, 'xtick.labelsize': 14, 'ytick.labelsize': 14, 'legend.fontsize': 14,
      'axes.linewidth': 1.3, 'xtick.major.size': 7, 'xtick.minor.size': 3.5, 'ytick.major.size': 7,
      'ytick.minor.size': 3.5, 'xtick.major.width': 1.2, 'ytick.major.width': 1.2}
SIZE = dict(head=15, s=42, s_star=280, s_pub=130, mlw=1.3, plw=1.5, ms=8, ms_tri=9, ms_star=14, ms_d=8, ms_p=10, mew=1.5, llw=1.5,
            s_x=110, ms_x=10, s_8x=60, ms_8x=9)
LUT_XLIM, LUT_XTICKS, YLIM = (1.5e4, 5e5), [2e4, 5e4, 1e5, 2e5, 5e5], {32: (71.0, 80.0), 64: (71.0, 81.5)}


def legend(fig, published=True):
    z = SIZE
    h = [plt.Line2D([], [], marker='o', ls='--', color='#4D4D4D', markersize=z['ms'], lw=z['llw'], label='Ordinary weights'),
         plt.Line2D([], [], marker='s', ls='--', color='#377EB8', markersize=z['ms'], lw=z['llw'], label='BitLinear with β'),
         plt.Line2D([], [], marker='^', ls='--', color='#D55E00', markerfacecolor='white', markeredgewidth=z['mew'], markersize=z['ms_tri'],
                    lw=z['llw'], label='BitLinear without β (all collapsed)'),
         plt.Line2D([], [], marker='o', ls='', color='#777777', markerfacecolor='white', markeredgewidth=z['mew'], markersize=z['ms'],
                    label='open: attention collapsed')]
    p = []
    if published:
        p = [plt.Line2D([], [], marker='*', ls='', markerfacecolor=PUBLISHED_COLOUR, markeredgecolor='black', markersize=z['ms_star'],
                        label='LEAF (published)'),
             plt.Line2D([], [], marker='D', ls='', markerfacecolor=PUBLISHED_COLOUR, markeredgecolor='black', markersize=z['ms_d'],
                        label='JEDI-linear LUT (published)'),
             plt.Line2D([], [], marker='P', ls='', markerfacecolor=PUBLISHED_COLOUR, markeredgecolor='black', markersize=z['ms_p'],
                        label='Transformer (published)')]
    fig.legend(handles=h + p, loc='lower center', ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.005), columnspacing=1.2, handletextpad=0.4)


def draw_panels(series, fname, xlabel, set_label, ylims, published=None, logx=True, xlim=None, xticks=None, ylabel=None, yfmt='.2f'):
    """series[particles][weights] = list of (x, y, collapsed). One dashed Pareto line per kind of weights.
    published[particles] = list of (model, x, y). ylabel: text of the y axis (default: accuracy in percent); yfmt: how y
    is written in the text lines. Returns the text lines describing what was drawn."""
    plt.style.use(hep.style.CMS)
    plt.rcParams.update(RC)
    z = SIZE
    fig, axes = plt.subplots(1, 2, figsize=(W_IN, H_IN))
    fronts, points = [], []
    for ax, n in zip(axes, C.PARTICLES):
        for w, (lab, col, mk) in STYLE.items():
            pts = series[n].get(w, [])
            if not pts:
                continue
            for x, y, collapsed in pts:
                ax.scatter(x, y, marker=mk, s=z['s'], color='white' if collapsed else col, edgecolors=col, linewidths=z['mlw'], zorder=3)
                points.append(f"{fname} {n} {w}: {x!r} {y:.4f} {'collapsed' if collapsed else 'working'}")
            fr = C.pareto(pts)
            ax.plot([p[0] for p in fr], [p[1] for p in fr], ls='--', lw=z['plw'], color=col, zorder=2)
            fronts.append(f'{fname} {n} {w}: {len(pts)} points; Pareto '
                          + ', '.join(f'{p[0]:.0f}:{p[1]:{yfmt}}{"(collapsed)" if p[2] else ""}' for p in fr))
        if published:
            for model, x, y in published[n]:
                mk = PUBLISHED_MARKER[model]
                ax.scatter(x, y, marker=mk, s=z['s_star'] if mk == '*' else z['s_pub'], color=PUBLISHED_COLOUR, edgecolors='black',
                           linewidths=z['mlw'], zorder=5)
        if logx:
            ax.set_xscale('log')
        if xlim:
            ax.set_xlim(*xlim)
        if xticks:
            ax.xaxis.set_major_locator(FixedLocator(xticks))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v / 1000:.0f}k' if v >= 1000 else f'{v:.0f}'))
            ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_ylim(*ylims[n])
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel or f'{set_label} accuracy [%]')
        hep.label.exp_label(exp=HEADER, llabel=set_label, rlabel=f'{n} particles', loc=0, fontsize=z['head'], ax=ax)
    legend(fig, bool(published))
    f = OUT / fname
    fig.tight_layout(rect=(0, 0.13, 1, 1), w_pad=2.0)
    fig.savefig(f, dpi=220)
    fig.savefig(f.with_suffix('.pdf'), metadata={'CreationDate': None})
    plt.close(fig)
    print(f'written: figures/{fname} and .pdf')
    return fronts, points


def draw_collapsed_runs(checkpoints, fname='collapsed_runs.png'):
    """One bar per kind of weights: percent of its runs that are collapsed (attention collapsed at the last saved
    checkpoint), with 'k of n runs' above the bar. Returns the text lines describing the bars."""
    plt.style.use(hep.style.CMS)
    plt.rcParams.update(RC)
    fig, axes = plt.subplots(1, 2, figsize=(W_IN, H_IN), sharey=True)
    lines = []
    for ax, n in zip(axes, C.PARTICLES):
        for i, (w, (lab, col, _)) in enumerate(STYLE.items()):
            runs = [v for k, v in sorted(checkpoints.items()) if k[:2] == (n, w)]
            k = sum(C.run_collapsed(v) for v in runs)
            percent = 100 * k / len(runs)
            ax.bar(i, percent, width=0.6, color=col, zorder=3)
            ax.text(i, percent + 2.5, f'{k} of {len(runs)} runs', ha='center', va='bottom', fontsize=RC['font.size'])
            lines.append(f'{fname} {n} {w}: {k} of {len(runs)} runs, {percent:.1f} %')
        ax.set_xticks(range(len(STYLE)))
        ax.set_xticklabels([lab.replace('BitLinear ', 'BitLinear\n').replace('Ordinary ', 'Ordinary\n') for lab, _, _ in STYLE.values()])
        ax.tick_params(axis='x', which='both', length=0)
        ax.set_xlim(-0.6, len(STYLE) - 0.4)
        ax.set_ylim(0, 115)
        hep.label.exp_label(exp=HEADER, llabel='', rlabel=f'{n} particles', loc=0, fontsize=SIZE['head'], ax=ax)
    axes[0].set_ylabel('Runs with attention collapsed [%]')
    f = OUT / fname
    fig.tight_layout(w_pad=2.0)
    fig.savefig(f, dpi=220)
    fig.savefig(f.with_suffix('.pdf'), metadata={'CreationDate': None})
    plt.close(fig)
    print(f'written: figures/{fname} and .pdf')
    return lines


# precision of the earlier study: (legend text, colour, marker)
EARLIER_STYLE = {'FP32': ('FP32 (floating point)', '#4D4D4D', 'o'),
                 'W8A8': ('W8A8 (8-bit weights)', '#377EB8', 's'),
                 'W1A8': ('W1A8 (binary weights)', '#D55E00', '^'),
                 'W1A6': ('W1A6', '#E6AB02', 'D'),
                 'W1A4': ('W1A4', '#984EA3', 'v')}


def draw_earlier(earlier, fname='earlier_hgq2_auc.png'):
    """One line per precision: mean macro AUC over the seeds against the number of particles, error bar = standard
    deviation over the seeds. Returns the text lines describing the points."""
    plt.style.use(hep.style.CMS)
    plt.rcParams.update(RC)
    fig, ax = plt.subplots(figsize=(6.6, 4.9))
    lines = []
    for p in C.PRECISIONS:
        lab, col, mk = EARLIER_STYLE[p]
        mean = [statistics.mean(earlier[(n, p)]) for n in C.EARLIER_PARTICLES]
        std = [statistics.stdev(earlier[(n, p)]) for n in C.EARLIER_PARTICLES]
        ax.errorbar(C.EARLIER_PARTICLES, mean, yerr=std, marker=mk, ms=SIZE['ms'], lw=SIZE['plw'], color=col, capsize=3, label=lab)
        lines += [f'{fname} {n} {p}: {m:.4f} +- {s:.4f}' for n, m, s in zip(C.EARLIER_PARTICLES, mean, std)]
    ax.set_xscale('log', base=2)
    ax.xaxis.set_major_locator(FixedLocator(C.EARLIER_PARTICLES))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:.0f}'))
    ax.xaxis.set_minor_locator(FixedLocator([]))
    ax.set_xlim(6.5, 80)
    ax.set_xlabel('Particles')
    ax.set_ylabel('Macro AUC')
    ax.legend(loc='upper left', frameon=False, fontsize=RC['legend.fontsize'] - 2)
    hep.label.exp_label(exp='Transformer', llabel='Test', rlabel='HGQ2', loc=0, fontsize=SIZE['head'], ax=ax)
    f = OUT / fname
    fig.tight_layout()
    fig.savefig(f, dpi=220)
    fig.savefig(f.with_suffix('.pdf'), metadata={'CreationDate': None})
    plt.close(fig)
    print(f'written: figures/{fname} and .pdf')
    return lines


def draw_minimum(designs, without, fname='minimum_designs.png'):
    """32 particles, test accuracy against routed LUTs: the built designs with the floor and the 1-bit minimum (colour of the
    kind of weights; open = attention collapsed; a black x = predictions differ from the trained model on more than 3 of the
    62,000 validation jets) and, in grey, the built designs of the same seeds without the floor. Returns the text lines
    describing the points."""
    plt.style.use(hep.style.CMS)
    plt.rcParams.update(RC)
    z = SIZE
    fig, ax = plt.subplots(figsize=(W_IN, H_IN))
    lines = []
    for d in without:
        mk = STYLE[d['weights']][2]
        ax.scatter(d['luts'], d['accuracy'], marker=mk, s=z['s'], color='white' if d['collapsed'] else COMPARISON_GREY, edgecolors=COMPARISON_GREY,
                   linewidths=z['mlw'], zorder=2)
        lines.append(f"{fname} 32 {d['weights']} seed {d['seed']} epoch {d['epoch']} without the floor: {d['luts']!r} {d['accuracy']:.4f} "
                     f"{'collapsed' if d['collapsed'] else 'working'}")
    for d in designs:
        _, col, mk = STYLE[d['weights']]
        ax.scatter(d['luts'], d['accuracy'], marker=mk, s=z['s'], color='white' if d['collapsed'] else col, edgecolors=col, linewidths=z['mlw'], zorder=3)
        if d['differing'] > C.MAX_DIFFERING:
            ax.scatter(d['luts'], d['accuracy'], marker='x', s=z['s_x'], color='black', linewidths=z['mlw'], zorder=2.5)   # under the marker
        lines.append(f"{fname} 32 {d['weights']} seed {d['seed']} epoch {d['epoch']}: {d['luts']!r} {d['accuracy']:.4f} "
                     f"{'collapsed' if d['collapsed'] else 'working'}, {d['differing']} of {C.VALIDATION_JETS} predictions differ")
    ax.set_xscale('log')
    ax.set_xlim(*LUT_XLIM)
    ax.xaxis.set_major_locator(FixedLocator(LUT_XTICKS))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v / 1000:.0f}k' if v >= 1000 else f'{v:.0f}'))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_ylim(*YLIM[32])
    ax.set_xlabel('Routed LUTs')
    ax.set_ylabel('Test accuracy [%]')

    def header():
        return hep.label.exp_label(exp=HEADER, llabel='Test', rlabel='32 particles', loc=0, fontsize=z['head'], ax=ax)
    # The header's parts are placed for the axes' size at the time of the call: lay out with it first, then place it again.
    first = header()
    fig.tight_layout(rect=(0, 0, 0.66, 1))
    for t in first:
        if t is not None:
            t.remove()
    header()
    # grey legend markers drawn as the grey points are: ordinary all working (filled), BitLinear without beta all collapsed (open)
    grey = tuple(plt.Line2D([], [], marker=STYLE[w][2], ls='', color=COMPARISON_GREY, markeredgewidth=z['mew'],
                            markerfacecolor='white' if all(d['collapsed'] for d in without if d['weights'] == w) else COMPARISON_GREY,
                            markersize=z['ms_tri'] if STYLE[w][2] == '^' else z['ms'])
                 for w in ('ordinary', 'BitLinear without beta'))
    h = [plt.Line2D([], [], marker='o', ls='', color=STYLE['ordinary'][1], markersize=z['ms'], label='Ordinary weights'),
         plt.Line2D([], [], marker='^', ls='', color=STYLE['BitLinear without beta'][1], markersize=z['ms_tri'], label='BitLinear without β'),
         plt.Line2D([], [], marker='o', ls='', color='#777777', markerfacecolor='white', markeredgewidth=z['mew'], markersize=z['ms'],
                    label='open: attention collapsed'),
         plt.Line2D([], [], marker='x', ls='', color='black', markeredgewidth=z['mew'], markersize=z['ms_x'],
                    label=f'differs from the trained model\n(> {C.MAX_DIFFERING} of {C.VALIDATION_JETS:,} jets)')]
    handles, labels = h + [grey], [x.get_label() for x in h] + ['same seeds without the floor']
    fig.legend(handles=handles, labels=labels, loc='center left', bbox_to_anchor=(0.67, 0.5), frameon=False, handletextpad=0.4,
               title='With the floor and the 1-bit minimum', title_fontsize=RC['legend.fontsize'], alignment='left',
               handler_map={tuple: HandlerTuple(ndivide=None)})
    f = OUT / fname
    fig.savefig(f, dpi=220)
    fig.savefig(f.with_suffix('.pdf'), metadata={'CreationDate': None})
    plt.close(fig)
    print(f'written: figures/{fname} and .pdf')
    return lines


# the designs of ordinary weights trained at an 8x size penalty: (legend text, colour, marker)
PENALTY8X_STYLE = ('Ordinary weights, 8× size penalty', '#009E73', 'X')


def draw_penalty8x(built, extra, fname='penalty8x.png'):
    """32 particles, test accuracy against routed LUTs (left, log x) and against latency (right): the built designs of
    accuracy_vs_luts (same colours and markers) and the built designs of ordinary weights trained at an 8x size penalty, with a
    dashed line through the Pareto designs of each series; open marker = collapsed attention. No published points. Returns the
    text lines describing the Pareto fronts and the points."""
    plt.style.use(hep.style.CMS)
    plt.rcParams.update(RC)
    z = SIZE
    fig, axes = plt.subplots(1, 2, figsize=(W_IN, H_IN))
    series = [(w, STYLE[w], [d for d in built if (d['particles'], d['weights']) == (32, w)]) for w in C.WEIGHTS]
    series.append(('ordinary, 8x size penalty', PENALTY8X_STYLE, [d for d in extra if d['built']]))
    fronts, points = [], []
    for ax, (cost, xlabel) in zip(axes, (('luts', 'Routed LUTs'), ('latency', 'Latency [ns]'))):
        panel = f"{fname} {'routed LUTs' if cost == 'luts' else 'latency'} 32"
        for name, (lab, col, mk), ds in series:
            pts = [(d[cost], d['accuracy'], d['collapsed']) for d in ds]
            for x, y, collapsed in pts:
                ax.scatter(x, y, marker=mk, s=z['s_8x'] if mk == PENALTY8X_STYLE[2] else z['s'], color='white' if collapsed else col,
                           edgecolors=col, linewidths=z['mlw'], zorder=4 if mk == PENALTY8X_STYLE[2] else 3)
                points.append(f"{panel} {name}: {x!r} {y:.4f} {'collapsed' if collapsed else 'working'}")
            fr = C.pareto(pts)
            ax.plot([p[0] for p in fr], [p[1] for p in fr], ls='--', lw=z['plw'], color=col, zorder=2)
            fronts.append(f'{panel} {name}: {len(pts)} points; Pareto '
                          + ', '.join(f'{p[0]:.0f}:{p[1]:.2f}{"(collapsed)" if p[2] else ""}' for p in fr))
        if cost == 'luts':
            ax.set_xscale('log')
            ax.set_xlim(1e4, 5e5)   # wider than accuracy_vs_luts: the smallest 8x design has 15,029 routed LUTs
            ax.xaxis.set_major_locator(FixedLocator([1e4, 2e4, 5e4, 1e5, 2e5, 5e5]))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v / 1000:.0f}k' if v >= 1000 else f'{v:.0f}'))
            ax.xaxis.set_minor_formatter(NullFormatter())
        else:
            ax.set_xlim(20, 165)
        ax.set_ylim(*YLIM[32])
        ax.set_xlabel(xlabel)
        ax.set_ylabel('Test accuracy [%]')
        hep.label.exp_label(exp=HEADER, llabel='Test', rlabel='32 particles', loc=0, fontsize=z['head'], ax=ax)
    lab8, col8, mk8 = PENALTY8X_STYLE
    h = [plt.Line2D([], [], marker='o', ls='--', color=STYLE['ordinary'][1], markersize=z['ms'], lw=z['llw'], label='Ordinary weights'),
         plt.Line2D([], [], marker=mk8, ls='--', color=col8, markersize=z['ms_8x'], lw=z['llw'], label=lab8),
         plt.Line2D([], [], marker='s', ls='--', color=STYLE['BitLinear with beta'][1], markersize=z['ms'], lw=z['llw'], label='BitLinear with β'),
         plt.Line2D([], [], marker='^', ls='--', color=STYLE['BitLinear without beta'][1], markerfacecolor='white', markeredgewidth=z['mew'],
                    markersize=z['ms_tri'], lw=z['llw'], label='BitLinear without β (all collapsed)'),
         plt.Line2D([], [], marker='o', ls='', color='#777777', markerfacecolor='white', markeredgewidth=z['mew'], markersize=z['ms'],
                    label='open: attention collapsed')]
    fig.legend(handles=h, loc='lower center', ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.005), columnspacing=1.2, handletextpad=0.4)
    f = OUT / fname
    fig.tight_layout(rect=(0, 0.13, 1, 1), w_pad=2.0)
    fig.savefig(f, dpi=220)
    fig.savefig(f.with_suffix('.pdf'), metadata={'CreationDate': None})
    plt.close(fig)
    print(f'written: figures/{fname} and .pdf')
    return fronts + points


def main():
    OUT.mkdir(exist_ok=True)
    built = [d for d in C.load_designs() if d['built']]
    checkpoints = C.load_checkpoints()
    published = C.load_published()

    def per_kind(cost):
        return {n: {w: [(d[cost], d['accuracy'], d['collapsed']) for d in built if (d['particles'], d['weights']) == (n, w)] for w in C.WEIGHTS}
                for n in C.PARTICLES}

    def pub(cost):
        return {n: [(p['model'], p[cost], p['accuracy']) for p in published if p['particles'] == n] for n in C.PARTICLES}

    fronts, points = [], []
    ylim = {32: (71.0, 80.0), 64: (71.0, 81.5)}
    f, p = draw_panels(per_kind('luts'), 'accuracy_vs_luts.png', 'Routed LUTs', 'Test', ylim, published=pub('luts'), xlim=(1.5e4, 5e5),
                       xticks=[2e4, 5e4, 1e5, 2e5, 5e5])
    fronts += f; points += p
    f, p = draw_panels(per_kind('latency'), 'accuracy_vs_latency.png', 'Latency [ns]', 'Test', ylim, published=pub('latency'), logx=False,
                       xlim=(20, 165))
    fronts += f; points += p
    # macro AUC (softmax) of the built designs on the test set; designs whose scoring pass does not match the build record are left out
    scored = {(e['particles'], e['weights'], e['seed'], e['epoch']): e['softmax'] for e in C.load_auc() if e['dataset'] == 'test' and e['matches']}
    auc = {n: {w: [(d['luts'], scored[k], d['collapsed']) for d in built
                   for k in [(d['particles'], d['weights'], d['seed'], d['epoch'])] if k[:2] == (n, w) and k in scored] for w in C.WEIGHTS}
           for n in C.PARTICLES}
    f, p = draw_panels(auc, 'auc_vs_luts.png', 'Routed LUTs', 'Test', AUC_YLIM, xlim=(1.5e4, 5e5), xticks=[2e4, 5e4, 1e5, 2e5, 5e5],
                       ylabel='Test macro AUC', yfmt='.4f')
    fronts += f; points += p
    # every saved checkpoint that has a LUT estimate, all runs of a kind pooled; only its Pareto front is drawn
    pooled = {n: {w: [(c['luts'], c['accuracy'], c['collapsed']) for k, v in sorted(checkpoints.items()) if k[:2] == (n, w)
                      for c in v if c['luts'] is not None] for w in C.WEIGHTS} for n in C.PARTICLES}
    front = {n: {w: C.pareto(p) for w, p in pooled[n].items()} for n in C.PARTICLES}
    f, p = draw_panels(front, 'pareto_fronts_checkpoints.png', 'LUTs (compiler estimate)', 'Validation', {32: (60.0, 80.0), 64: (60.0, 82.0)},
                       xlim=(8e3, 5e5), xticks=[1e4, 2e4, 5e4, 1e5, 2e5, 5e5])
    fronts += f; points += p

    text = ['# Values drawn in the figures. Written by analysis/make_figures.py from the CSV files in data/.',
            '# Section 1, Pareto fronts. One line per figure, particle count and kind of weights:',
            '#   number of plotted points; then the front as x:accuracy, with (collapsed) where attention is collapsed.',
            '#   x = routed LUTs, latency in ns, or estimated LUTs. In pareto_fronts_checkpoints.png only the front is plotted.']
    text += fronts
    text += ['# Section 2, published points (yellow markers): figure, particles, model, x, test accuracy in percent.']
    for fname, cost in (('accuracy_vs_luts.png', 'luts'), ('accuracy_vs_latency.png', 'latency')):
        text += [f"{fname} {q['particles']} {q['model']}: {q[cost]!r} {q['accuracy']:.1f}" for q in published]
    text += ['# Section 3, every plotted point: figure, particles, weights: x, accuracy in percent, attention.']
    text += points
    text += ['# Section 4, collapsed runs (bars): figure, particles, weights: collapsed runs of all runs, bar height in percent.']
    text += draw_collapsed_runs(checkpoints)
    text += ['# Section 5, earlier study (transformer trained with HGQ2): figure, particles, precision: mean +- standard deviation of the macro AUC over 3 seeds.']
    text += draw_earlier(C.load_earlier())
    # the designs built with the floor and the 1-bit minimum, and the designs of the same runs' seeds without the floor
    seeds = set(C.load_minimum())
    without = [d for d in built if d['particles'] == 32 and (d['weights'], d['seed']) in seeds]
    text += ['# Section 6, designs with the floor and the 1-bit minimum (minimum_designs.png, 32 particles): weights, seed, epoch: routed LUTs, '
             'test accuracy in percent, attention, validation predictions that differ from the trained model; grey points marked "without the floor".']
    text += draw_minimum([d for d in C.load_minimum_designs() if d['built']], without)
    text += ['# Section 7, ordinary weights at an 8x size penalty (penalty8x.png, 32 particles): figure, panel (routed LUTs or latency), '
             'particles, series: first the Pareto fronts (number of plotted points; the front as x:accuracy, with (collapsed) where attention '
             'is collapsed), then every plotted point (x, test accuracy in percent, attention). The series "ordinary" is the standard size penalty.']
    text += draw_penalty8x(built, C.load_penalty8x_designs())
    (OUT / 'figure_values.txt').write_text('\n'.join(text) + '\n', encoding='utf-8')
    print('written: figures/figure_values.txt')


if __name__ == '__main__':
    main()
