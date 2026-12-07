"""Macro AUC: per-class one-vs-rest ROC AUC and their unweighted mean, from saved model outputs.

What it measures. Per class k (g, q, w, z, t): the ROC AUC of "class k against the other four",
sklearn.metrics.roc_auc_score(y == k, score[:, k]); macro AUC = unweighted mean of the five (the averaging SCRAMJet
reports, arXiv 2611.00086). Two scores are computed, and both are stored:
  *_raw_outputs : the five raw outputs (logits; the models have no softmax at the output);
  *_softmax     : softmax probabilities of the five outputs.
Diagnostic: macro_auc_raw_centred = raw outputs minus each jet's mean over its five outputs.
Every top-1 count is recomputed here and compared with the stored count; a difference is recorded, never dropped.

Inputs (written beforehand by the conversion and scoring runs; this script only reads them):
  test entries        --test-allow: tab-separated list(s), one row per built circuit, with the columns run, n, epoch,
                      roles, ckpt, sha256, val_count, cost, keras_metric, comb_metric, keras_count, test_count
                      (optional: build_tag, run_complete). For each row, <test-dir>/<run>/e<epoch>/ holds
                      auc_outputs.npz (y, keras, comb = labels, Keras outputs and the converted circuit's bit-exact
                      emulation outputs on the test set), check.json and metadata.json. Score = the `comb` outputs,
                      the same outputs whose top-1 count is the stored test accuracy.
  validation entries  --val-list: tab-separated list(s) with the columns run, ckpt, sha256, stored_count, epoch,
                      reported, n_tied, estimate. For each row, <val-dir>/<run>/<checkpoint name without .keras>.npz
                      holds y and logits (Keras model.predict on the validation jets) and <val-dir>/<run>.json is
                      that run's eval_val.py output. Score = the logits.

usage: python compute_auc.py --out auc-results.json [--test-allow LIST.tsv [...] --test-dir DIR]
                             [--val-list LIST.tsv [...] --val-dir DIR --val-particles 32]
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

CLASSES = ['g', 'q', 'w', 'z', 't']


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read_tsv(p):
    lines = Path(p).read_text().splitlines()
    head = lines[0].split('\t')
    return [dict(zip(head, l.split('\t'))) for l in lines[1:] if l.strip()]


def aucs(y, s):
    per = {c: float(roc_auc_score(y == k, s[:, k])) for k, c in enumerate(CLASSES)}
    return per, float(np.mean(list(per.values())))


def softmax(z):
    z = np.asarray(z, dtype=np.float64)
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


def entry(run, n, epoch, set_name, y, s, stored, extra):
    y = np.asarray(y).astype(np.int64)
    top1 = int((np.argmax(s, axis=-1) == y).sum())
    per, mac = aucs(y, s)
    per_sm, mac_sm = aucs(y, softmax(s))
    s64 = np.asarray(s, dtype=np.float64)
    _, mac_c = aucs(y, s64 - s64.mean(-1, keepdims=True))
    e = dict(run=run, particles=n, epoch=epoch, set=set_name,
             n=int(len(y)), top1_count=top1, stored_count=stored, top1_equals_stored=top1 == stored,
             accuracy_pct=100.0 * top1 / len(y), per_class_auc_raw_outputs=per, macro_auc_raw_outputs=mac,
             per_class_auc_softmax=per_sm, macro_auc_softmax=mac_sm, macro_auc_raw_centred=mac_c,
             jets_per_class={c: int((y == k).sum()) for k, c in enumerate(CLASSES)})
    e.update(extra)
    return e


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--test-allow', nargs='*', default=[], help='list(s) of built circuits (tab-separated)')
    ap.add_argument('--test-dir', default='.', help='folder holding <run>/e<epoch>/auc_outputs.npz')
    ap.add_argument('--val-list', nargs='*', default=[], help='list(s) of checkpoints (tab-separated)')
    ap.add_argument('--val-dir', default='.', help='folder holding <run>/<checkpoint>.npz and <run>.json')
    ap.add_argument('--val-particles', type=int, default=32, help='particle count written into the validation entries')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    res, missing = [], []
    for r in [x for f in a.test_allow for x in read_tsv(f)]:
        d = Path(a.test_dir) / r['run'] / f"e{r['epoch']}"
        if not (d / 'auc_outputs.npz').exists():
            missing.append(f"test {r['run']} e{r['epoch']}: no outputs")
            continue
        z = np.load(d / 'auc_outputs.npz')
        chk = json.loads((d / 'check.json').read_text())
        meta = json.loads((d / 'metadata.json').read_text())
        k_top1 = int((np.argmax(z['keras'], axis=-1) == z['y']).sum())
        e = entry(r['run'], int(r['n']), int(r['epoch']), 'test', z['y'], z['comb'], int(r['test_count']), dict(
            score='converted circuit, bit-exact emulation outputs (comb.predict), as the stored test accuracy',
            roles=r['roles'], ckpt=r['ckpt'], ckpt_sha256=r['sha256'], val_count=int(r['val_count']),
            cost_equals_build=repr(meta['cost']) == r['cost'], comb_metric_equals_build=repr(meta['comb_metric']) == r['comb_metric'],
            keras_metric_equals_build=repr(meta['keras_metric']) == r['keras_metric'],
            keras_top1_count=k_top1, build_keras_count=int(r['keras_count']), cluster_check_ok=bool(chk.get('ok')),
            cluster_macro_numpy=chk.get('macro_numpy_comb'), outputs_sha256=sha256(d / 'auc_outputs.npz'),
            keras_macro_auc_raw_outputs=aucs(z['y'].astype(np.int64), z['keras'])[1],
            keras_macro_auc_softmax=aucs(z['y'].astype(np.int64), softmax(z['keras']))[1]))
        e['cluster_numpy_equals_sklearn'] = abs(e['macro_auc_raw_outputs'] - (chk.get('macro_numpy_comb') or -1)) < 1e-12
        if 'build_tag' in r:   # lists with a build_tag column: which build attempt, and whether every circuit of the run is built
            e.update(build_attempt=r['build_tag'], run_complete=r['run_complete'] == 'yes',
                     cluster_checks={k: bool(v) for k, v in (chk.get('checks') or {}).items()})
        res.append(e)
    for r in [x for f in a.val_list for x in read_tsv(f)]:
        stem = r['ckpt'][:-len('.keras')]
        f = Path(a.val_dir) / r['run'] / f'{stem}.npz'
        jf = Path(a.val_dir) / f"{r['run']}.json"
        if not f.exists() or not jf.exists():
            missing.append(f"validation {r['run']} e{r['epoch']}: no outputs")
            continue
        z = np.load(f)
        rec = [c for c in json.loads(jf.read_text())['checkpoints'] if c['ckpt'] == r['ckpt']][0]
        e = entry(r['run'], a.val_particles, int(r['epoch']), 'validation', z['y'], z['logits'], int(r['stored_count']), dict(
            score='Keras logits (model.predict, batch 2790), as the stored validation counts',
            reported=r['reported'], n_tied=int(r['n_tied']), estimate=float(r['estimate']), ckpt=r['ckpt'],
            ckpt_sha256=r['sha256'], ckpt_sha256_in_job_record=rec['sha256'] == r['sha256'],
            job_count=rec['n_correct'], outputs_sha256=sha256(f)))
        res.append(e)
    doc = dict(written_by='compute_auc.py', classes=CLASSES,
               definition=('per class k: sklearn roc_auc_score(y == k, score[:, k]); macro = unweighted mean of the 5 '
                           '(the averaging SCRAMJet reports, arXiv 2611.00086). '
                           '*_raw_outputs: score = raw outputs (logits); *_softmax: score = softmax '
                           'probabilities. Both reported; macro_auc_raw_centred: diagnostic, '
                           'raw outputs minus each jet\'s mean over its 5 outputs'),
               n_entries=len(res), missing=missing,
               all_top1_equal_stored=all(e['top1_equals_stored'] for e in res), entries=res)
    Path(a.out).write_text(json.dumps(doc, indent=1) + '\n')
    print(f'{len(res)} entries, missing {len(missing)}, all top-1 counts equal stored: {doc["all_top1_equal_stored"]}')
    for e in res:
        if not e['top1_equals_stored']:
            print('MISMATCH', e['run'], e['epoch'], e['set'], e['top1_count'], e['stored_count'])


if __name__ == '__main__':
    main()
