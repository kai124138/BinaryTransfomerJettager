"""Loaders shared by the analysis scripts.

Everything here reads only the CSV files in data/ (see data/README.md) and uses only the Python standard library.
"""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / 'data'

PARTICLES = (32, 64)
WEIGHTS = ('ordinary', 'BitLinear with beta', 'BitLinear without beta')
GROUPS = [(n, w) for n in PARTICLES for w in WEIGHTS]
# Names as printed in the tables.
LABEL = {'ordinary': 'Ordinary', 'BitLinear with beta': 'BitLinear with β', 'BitLinear without beta': 'BitLinear without β'}
MOST_ACCURATE = ('most accurate checkpoint', 'both')
# The two kinds of weights of the floor and 1-bit minimum runs, in table order.
FLOOR_WEIGHTS = ('BitLinear without beta', 'ordinary')
VALIDATION_JETS = 62000
# The conversion test: a converted design passes (gives the trained model's predictions) if they differ on at most this many validation jets.
MAX_DIFFERING = 3
# The earlier study (a transformer trained with HGQ2, before LEAF): particle counts and precisions, in table order.
EARLIER_PARTICLES = (8, 16, 32, 64)
PRECISIONS = ('FP32', 'W8A8', 'W1A8', 'W1A6', 'W1A4')
TEST_JETS = 260000


def rows(name):
    with open(DATA / name, newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def yes(text):
    assert text in ('yes', 'no'), text
    return text == 'yes'


def number(text, kind=float):
    """A number, or None for an empty cell."""
    return None if text == '' else kind(text)


def load_runs():
    """{(particles, weights, seed): run} from runs.csv."""
    out = {}
    for r in rows('runs.csv'):
        out[(int(r['particles']), r['weights'], int(r['seed']))] = dict(
            gpu=r['gpu_model'], saved=int(r['saved_checkpoints']), last_epoch=int(r['last_saved_epoch']), collapsed=yes(r['collapsed']))
    return out


def load_checkpoints():
    """{(particles, weights, seed): [checkpoint, ...] in order of epoch} from checkpoints.csv."""
    out = {}
    for r in rows('checkpoints.csv'):
        out.setdefault((int(r['particles']), r['weights'], int(r['seed'])), []).append(dict(
            epoch=int(r['epoch']), correct=int(r['validation_correct']), accuracy=float(r['validation_accuracy_percent']),
            luts=number(r['estimated_luts']), collapsed=yes(r['attention_collapsed'])))
    for v in out.values():
        v.sort(key=lambda c: c['epoch'])
    return out


def load_designs():
    """All planned FPGA designs from fpga_designs.csv, in file order; measurements are None where not built."""
    out = []
    for r in rows('fpga_designs.csv'):
        out.append(dict(
            particles=int(r['particles']), weights=r['weights'], seed=int(r['seed']), epoch=int(r['epoch']), selection=r['selection'],
            built=yes(r['built']), luts=number(r['routed_luts'], int), estimate=number(r['estimated_luts']), dsps=number(r['dsps'], int),
            latency=number(r['latency_ns']), period=number(r['clock_period_ns']), correct=number(r['test_correct'], int),
            accuracy=number(r['test_accuracy_percent']), collapsed=yes(r['attention_collapsed']),
            differing=number(r['predictions_differing_from_trained_model'], int)))
    return out


def load_auc():
    return [dict(particles=int(r['particles']), weights=r['weights'], seed=int(r['seed']), epoch=int(r['epoch']), dataset=r['dataset'],
                 softmax=float(r['macro_auc_softmax']), raw=float(r['macro_auc_raw_outputs']), correct=int(r['correct_when_scored']),
                 matches=yes(r['matches_build_record'])) for r in rows('auc.csv')]


def load_floor():
    """{(weights, seed, floor yes/no as bool): [checkpoint, ...] in order of epoch} from floor_runs.csv."""
    out = {}
    for r in rows('floor_runs.csv'):
        out.setdefault((r['weights'], int(r['seed']), yes(r['floor'])), []).append(dict(
            epoch=int(r['epoch']), correct=int(r['validation_correct']), accuracy=float(r['validation_accuracy_percent']),
            collapsed=yes(r['attention_collapsed']), restarted=yes(r['restarted'])))
    for v in out.values():
        v.sort(key=lambda c: c['epoch'])
    return out


def load_minimum():
    """{(weights, seed): [checkpoint, ...] in order of epoch} from minimum_runs.csv (the floor and the 1-bit minimum)."""
    out = {}
    for r in rows('minimum_runs.csv'):
        out.setdefault((r['weights'], int(r['seed'])), []).append(dict(
            epoch=int(r['epoch']), correct=int(r['validation_correct']), accuracy=float(r['validation_accuracy_percent']),
            collapsed=yes(r['attention_collapsed']), restarted=yes(r['restarted']), min_bits=int(r['smallest_table_output_bits']),
            exp_bits=int(r['exp_table_bits']), exp_integer_bits=int(r['exp_table_integer_bits'])))
    for v in out.values():
        v.sort(key=lambda c: c['epoch'])
    return out


def load_minimum_designs():
    """All planned FPGA designs from minimum_designs.csv, in file order; measurements are None where not built."""
    return [dict(weights=r['weights'], seed=int(r['seed']), epoch=int(r['epoch']), selection=r['selection'], built=yes(r['built']),
                 luts=number(r['routed_luts'], int), estimate=number(r['estimated_luts']), dsps=number(r['dsps'], int),
                 latency=number(r['latency_ns']), period=number(r['clock_period_ns']), correct=number(r['test_correct'], int),
                 accuracy=number(r['test_accuracy_percent']), collapsed=yes(r['attention_collapsed']),
                 differing=number(r['predictions_differing_from_trained_model'], int))
            for r in rows('minimum_designs.csv')]


def load_minimum_conversion():
    """{(weights, seed): (checkpoints saved, checkpoints converted by the compiler)} from minimum_conversion.csv."""
    return {(r['weights'], int(r['seed'])): (int(r['checkpoints_saved']), int(r['checkpoints_converted'])) for r in rows('minimum_conversion.csv')}


def load_penalty8x():
    """{seed: [checkpoint, ...] in order of epoch} from penalty8x_checkpoints.csv (ordinary weights, 8x size penalty, 32 particles)."""
    out = {}
    for r in rows('penalty8x_checkpoints.csv'):
        out.setdefault(int(r['seed']), []).append(dict(
            epoch=int(r['epoch']), correct=int(r['validation_correct']), accuracy=float(r['validation_accuracy_percent']),
            luts=number(r['estimated_luts']), collapsed=yes(r['attention_collapsed'])))
    for v in out.values():
        v.sort(key=lambda c: c['epoch'])
    return out


def load_penalty8x_designs():
    """All planned FPGA designs from penalty8x_designs.csv, in file order, in the form of load_designs() (32 particles, ordinary
    weights); measurements are None where not built."""
    return [dict(particles=32, weights='ordinary', seed=int(r['seed']), epoch=int(r['epoch']), selection=r['selection'], built=yes(r['built']),
                 luts=number(r['routed_luts'], int), estimate=number(r['estimated_luts']), dsps=number(r['dsps'], int),
                 latency=number(r['latency_ns']), period=number(r['clock_period_ns']), correct=number(r['test_correct'], int),
                 accuracy=number(r['test_accuracy_percent']), collapsed=yes(r['attention_collapsed']),
                 differing=number(r['predictions_differing_from_trained_model'], int))
            for r in rows('penalty8x_designs.csv')]


def load_quantizer_check():
    return [dict(particles=int(r['particles']), weights=r['weights'], seed=int(r['seed']), epoch=int(r['epoch']),
                 collapsed=yes(r['attention_collapsed']), all_zero=yes(r['qkv_inputs_all_zero']), virtual=yes(r['has_virtual_element']))
            for r in rows('quantizer_check.csv')]


def load_positive_control():
    return [dict(particles=int(r['particles']), weights=r['weights'], seed=int(r['seed']), epoch=int(r['epoch']),
                 collapsed=yes(r['attention_collapsed']), saturation=r['saturation_mode'], forced=r['inputs_forced_to_zero_width'],
                 attention_differs=int(r['jets_attention_output_differs']), prediction_differs=int(r['jets_prediction_differs']))
            for r in rows('positive_control.csv')]


def load_published():
    return [dict(model=r['model'], particles=int(r['particles']), accuracy=float(r['test_accuracy_percent']), luts=int(r['luts']),
                 latency=float(r['latency_ns']), device=r['device'], flow=r['flow'], source=r['source']) for r in rows('published_points.csv')]


def load_earlier():
    """{(particles, precision): [macro AUC of each seed]} from earlier_hgq2_auc.csv."""
    out = {}
    for r in rows('earlier_hgq2_auc.csv'):
        out.setdefault((int(r['particles']), r['precision']), []).append(float(r['macro_auc']))
    return out


def most_accurate(checkpoints):
    """The saved checkpoint with the most correct validation jets. If two are tied: the one with fewer estimated LUTs,
    then the earlier one (the rule by which the FPGA designs were chosen)."""
    return min(checkpoints, key=lambda c: (-c['correct'], float('inf') if c.get('luts') is None else c['luts'], c['epoch']))


def run_collapsed(checkpoints):
    """A run is collapsed if attention is collapsed at its last saved checkpoint."""
    return checkpoints[-1]['collapsed']


def pareto(points):
    """Points (x, y, ...) that no other point beats with the same or a smaller x; in order of x."""
    front, best = [], -1.0
    for p in sorted(points, key=lambda p: (p[0], -p[1])):
        if p[1] > best:
            front.append(p)
            best = p[1]
    return front
