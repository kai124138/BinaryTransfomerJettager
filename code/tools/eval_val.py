"""Checkpoint scorer: validation accuracy of every saved checkpoint of a training run, recounted jet by jet.

What it measures. LEAF's run_train.py saves a checkpoint whenever a model is on the front of validation accuracy
against EBOPs (HGQ2's resource estimate), and writes the validation accuracy into the file name with 3 decimals only.
This script reloads every checkpoint, predicts the validation jets with Keras (model.predict, batch 2790 = training's
validation batch, argmax over the five outputs) and counts the correct jets as integers: n_correct of n_val.

Validation only. The script never opens the test file. load_val() below re-states the train/validation part of
get_data in LEAF's jsc150/data.py and reads only 150c-train.h5; in addition h5py.File is wrapped so that opening any
file whose name contains 'test' raises. The split is the one run_train.py makes: numpy seeded with 42 right before the
shuffle, last 10 % of the shuffled training file = 62,000 validation jets (the same jets for every --seed).

Each run is scored with the code that trained it: --code points at that code's jsc150/ folder, whose model.py is
imported first (it registers the BitLinear layers and sets the matmul precision exactly as in training).

Per checkpoint the output holds n_correct, n_val, val_acc = n_correct / n_val, the sha256 of the file and, from the
file name, epoch, EBOPs, the 3-decimal validation accuracy, training accuracy and validation loss; per run also the
most accurate checkpoint ('best') and the software versions.

usage: python eval_val.py --code <LEAF>/jsc150 --runs-dir <dir> --data <dir> --out <dir> [--n 8] RUN [RUN ...]
  <runs-dir>/<RUN>/ holds the .keras checkpoints of one run; --n = number of particles the run was trained with
  -> <out>/<RUN>.json (never overwritten)
"""
import argparse
import hashlib
import json
import os
import platform
import re
import sys
import time
from pathlib import Path

NAME = re.compile(r'^epoch=(\d+)-val_acc=([\d.]+)-train_acc=([\d.]+)-ebops=(\d+)-val_loss=([\d.]+)\.keras$')
VAL_BATCH = 2790          # run_train.py: Dataset(X_val, y_val, 2790, ...)


def guard_test_file():
    """Make any attempt to open the test file fail (belt and braces: load_val never asks for it)."""
    import h5py
    orig = h5py.File

    class ValidationOnlyFile(orig):
        def __init__(self, name, *a, **k):
            if 'test' in os.path.basename(str(name)).lower():
                raise RuntimeError(f'VALIDATION ONLY: refusing to open {name}')
            super().__init__(name, *a, **k)

    h5py.File = ValidationOnlyFile


def load_val(data_dir, n_constituents, val_size=0.1):
    """The train/validation part of get_data(data_dir, n_constituents, ptetaphi=True) in LEAF's jsc150/data.py
    (github.com/arianna-cox/LEAF_transformer, commit 221a55b), re-stated line for line without the test file.
    There the test file never enters the normalisation or the shuffle, so leaving it out gives the same X_val, y_val."""
    import h5py
    import numpy as np
    with h5py.File(Path(data_dir) / '150c-train.h5') as f:
        X_train_val = np.array(f['feature'][:, :n_constituents]).astype(np.float16)
        y_train_val = np.array(f['label'])
    X_train_val = X_train_val.astype(np.float32)
    y_train_val = y_train_val.astype(np.int32)
    X_train_val = X_train_val[..., [5, 8, 11]]
    X_train_val *= X_train_val[..., :1] >= 2
    scale = np.std(X_train_val, axis=(0, 1), keepdims=True)
    shift = np.mean(X_train_val, axis=(0, 1), keepdims=True)
    X_train_val = (X_train_val - shift) / scale
    X_train_val = X_train_val.astype(np.float16)
    np.random.seed(42)                       # run_train.py seeds numpy with 42 right before get_data
    order = np.arange(len(X_train_val))
    np.random.shuffle(order)
    X_train_val, y_train_val = X_train_val[order], y_train_val[order]
    n_train = int((1 - val_size) * len(X_train_val))
    return X_train_val[n_train:], y_train_val[n_train:]


def import_code(code_dir):
    """Put the training code first on the path and import its model.py (registers the custom layers)."""
    code_dir = str(Path(code_dir).resolve())
    sys.path.insert(0, code_dir)
    import model  # noqa: F401
    assert Path(model.__file__).resolve().parent == Path(code_dir), (model.__file__, code_dir)
    return model


def score(ck, Xv, yv):
    import keras
    import numpy as np
    m = keras.models.load_model(ck, compile=False)
    pred = np.asarray(m.predict(Xv, batch_size=VAL_BATCH, verbose=0)).argmax(-1)
    return int((pred == yv).sum())


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--code', required=True, help='the jsc150/ folder of the code that trained these runs')
    ap.add_argument('--runs-dir', required=True)
    ap.add_argument('--data', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--n', type=int, default=8)
    ap.add_argument('--code-tar-sha256', default=None, help='recorded in the output only')
    ap.add_argument('runs', nargs='+')
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    # checks before any scoring: checkpoints present, file names as expected, no output overwritten
    blocked = []
    for run in a.runs:
        if not sorted(Path(a.runs_dir, run).glob('*.keras')):
            blocked.append(f'{run}: no checkpoints in {Path(a.runs_dir, run)}')
        if (out / f'{run}.json').exists():
            blocked.append(f'{run}: {out / f"{run}.json"} exists; outputs are never overwritten')
        for ck in sorted(Path(a.runs_dir, run).glob('*.keras')):
            if not NAME.match(ck.name):
                blocked.append(f'{run}: unexpected checkpoint name {ck.name}')
    if blocked:
        print('EVALVAL_BLOCKED, nothing scored:\n  ' + '\n  '.join(blocked), flush=True)
        sys.exit(3)

    os.environ.setdefault('KERAS_BACKEND', 'jax')
    guard_test_file()
    model = import_code(a.code)
    import h5py
    import hgq
    import jax
    import keras
    import numpy as np
    t0 = time.time()
    Xv, yv = load_val(a.data, a.n)
    n_val = int(len(yv))
    print(f'validation split: {n_val} jets, X {Xv.shape} {Xv.dtype}, label counts {np.bincount(yv).tolist()} '
          f'({time.time() - t0:.0f} s)', flush=True)
    try:
        prec = str(jax.config.jax_default_matmul_precision)
    except Exception as e:  # noqa: BLE001 (recorded only)
        prec = f'unreadable: {e!r}'
    env = dict(python=platform.python_version(), keras=keras.__version__, jax=jax.__version__, hgq=getattr(hgq, '__version__', '?'),
               numpy=np.__version__, h5py=h5py.__version__, host=platform.node(), backend=keras.backend.backend(),
               matmul_precision=prec)
    for run in a.runs:
        started = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
        res = []
        for ck in sorted(Path(a.runs_dir, run).glob('*.keras')):
            ep, nva, nta, eb, nvl = NAME.match(ck.name).groups()
            t1 = time.time()
            c = score(ck, Xv, yv)
            va = c / n_val
            res.append(dict(ckpt=ck.name, sha256=sha256(ck), epoch=int(ep), ebops=int(eb), name_val_acc=nva,
                            name_train_acc=nta, name_val_loss=nvl, n_correct=c, n_val=n_val, val_acc=va,
                            name_matches_3dp=f'{va:.3f}' == nva, name_within_rounding=abs(va - float(nva)) <= 0.0005 + 1e-12))
            print(f'{run} {ck.name}: {c}/{n_val} = {va:.6f} (name {nva}; {time.time() - t1:.0f} s)', flush=True)
        top = max(r['n_correct'] for r in res)
        ties = [r for r in res if r['n_correct'] == top]
        best = min(ties, key=lambda r: (r['ebops'], r['epoch']))   # among equal counts: lower EBOPs, then lower epoch
        doc = dict(run=run, n=a.n, purpose='validation accuracy of every saved checkpoint; the test set is never read',
                   code_dir=str(Path(a.code).resolve()), model_py=str(Path(model.__file__).resolve()),
                   code_tar_sha256=a.code_tar_sha256, eval_script_sha256=sha256(__file__), runs_dir=str(Path(a.runs_dir).resolve()),
                   data_dir=str(Path(a.data).resolve()), split='150c-train.h5, np.random.seed(42) shuffle, last 10 % (run_train.py)',
                   n_val=n_val, predict_batch=VAL_BATCH, env=env, started_utc=started,
                   ended_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), test_set_read=False,
                   n_checkpoints=len(res), best=best, best_ties=[r['ckpt'] for r in ties], checkpoints=res)
        tmp = out / f'.{run}.json.tmp'
        tmp.write_text(json.dumps(doc, indent=1))
        tmp.rename(out / f'{run}.json')
        bad = [r['ckpt'] for r in res if not r['name_within_rounding']]
        print(f'EVALVAL_RUN_DONE {run}: {len(res)} checkpoints, best {best["n_correct"]}/{n_val} = {best["val_acc"]:.6f} '
              f'(epoch {best["epoch"]}, EBOPs {best["ebops"]}); outside file-name rounding: {len(bad)} {bad}', flush=True)
    print('EVALVAL_DONE', flush=True)


if __name__ == '__main__':
    main()
