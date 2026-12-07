"""Attention test: is the attention output the same for every jet, and does swapping it between jets change a prediction?
VALIDATION jets only.

What it measures. The LEAF transformer is replayed layer by layer (training=False) with the checkpoint's own layer
objects:
  x = emb(inp); a = attention(x, x); r = add(x, a); f = ff2(ff1(r)); y = add(r, f); logits = head2(head1(pool(y)))
and `a` (the attention block's output, after its output quantizer) is replaced by:
  none     : unchanged (must reproduce model.predict's correct count exactly; checked)
  shuffle  : a of another jet (fixed permutation of the validation jets, numpy default_rng(0))
  mean     : the per-(particle position, channel) mean of a over the validation jets (a constant; may be off the
             quantizer grid)
Per checkpoint it writes:
  attn_output_variation   n_distinct_rows = number of distinct attention outputs over the validation jets (1 = the
                          attention output is identical for every jet); max and mean standard deviation over jets
  none / shuffle / mean   n_correct and val_acc under each replacement; for shuffle and mean also
                          n_changed_predictions = jets whose predicted class differs from the unchanged replay
  delta_shuffle_pts, delta_mean_pts   change of validation accuracy in percentage points
  off                     True when n_distinct_rows == 1 AND shuffle changes no prediction
  sha256, layer_kinds     the checkpoint file's hash and its layer class names

The layer checks hold for ordinary-weight and BitLinear checkpoints alike (binleaf.QDenseTB subclasses QDenseT;
binleaf.QMultiHeadAttentionTB subclasses HGQ2's QMultiHeadAttentionT).

Validation split and test-file guard come from eval_val.py (load_val, guard_test_file). The test file is never opened.

usage: KERAS_BACKEND=jax python attention_test.py --code <LEAF>/jsc150 --evalval <folder holding eval_val.py>
           --data <dir> --n 32|64 --out out.json CKPT [CKPT ...]
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

BATCH = 2790


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--code', required=True)
    ap.add_argument('--evalval', required=True)
    ap.add_argument('--data', required=True)
    ap.add_argument('--n', type=int, required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('ckpts', nargs='+')
    a = ap.parse_args()
    os.environ.setdefault('KERAS_BACKEND', 'jax')
    sys.path.insert(0, str(Path(a.evalval).resolve()))
    import eval_val
    eval_val.guard_test_file()
    eval_val.import_code(a.code)
    import keras
    import numpy as np
    from hgq.layers import QAdd, QGlobalAveragePooling1D
    from hgq.layers.attn.mha import QMultiHeadAttention
    from hgq.layers.table.dense import QDenseT

    Xv, yv = eval_val.load_val(a.data, a.n)
    n = len(yv)
    perm = np.random.default_rng(0).permutation(n)
    res = []
    for ck in a.ckpts:
        m = keras.models.load_model(ck, compile=False)
        assert tuple(m.inputs[0].shape[1:]) == (a.n, 3) == tuple(Xv.shape[1:]), (ck, m.inputs[0].shape, Xv.shape)
        L = [l for l in m.layers if not isinstance(l, keras.layers.InputLayer)]
        kinds = [type(l).__name__ for l in L]
        emb, att, add0, ff1, ff2, add1, pool, h1, h2 = L
        assert isinstance(att, QMultiHeadAttention) and isinstance(add0, QAdd) and isinstance(pool, QGlobalAveragePooling1D)
        assert all(isinstance(t, QDenseT) for t in (emb, ff1, ff2, h1, h2)), kinds

        def batches(f):
            return np.concatenate([np.asarray(f(i, min(i + BATCH, n))) for i in range(0, n, BATCH)])

        X = batches(lambda i, j: emb(Xv[i:j], training=False))
        A = batches(lambda i, j: att(X[i:j], X[i:j], training=False))

        def rest(Ain):
            def f(i, j):
                r = add0([X[i:j], Ain[i:j]], training=False)
                y = add1([r, ff2(ff1(r, training=False), training=False)], training=False)
                return h2(h1(pool(y, training=False), training=False), training=False)
            return batches(f).argmax(-1)

        pred_model = np.asarray(m.predict(Xv, batch_size=BATCH, verbose=0)).argmax(-1)
        c_model = int((pred_model == yv).sum())
        out = dict(ckpt=Path(ck).name, run=Path(ck).parent.name, n_val=n, n_correct_model_predict=c_model)
        out['sha256'] = sha256(ck)
        out['layer_kinds'] = kinds
        Am = np.broadcast_to(A.mean(axis=0, keepdims=True), A.shape)
        preds = {}
        for nm, Ain in (('none', A), ('shuffle', A[perm]), ('mean', Am)):
            p = rest(Ain)
            preds[nm] = p
            c = int((p == yv).sum())
            out[nm] = dict(n_correct=c, val_acc=c / n)
        for nm in ('shuffle', 'mean'):
            out[nm]['n_changed_predictions'] = int((preds[nm] != preds['none']).sum())
        out['replay_equals_predict'] = out['none']['n_correct'] == c_model
        out['replay_vs_predict_changed_predictions'] = int((preds['none'] != pred_model).sum())   # jets where the replay differs from model.predict
        flat = A.reshape(n, -1)
        out['attn_output_variation'] = dict(n_distinct_rows=int(len(np.unique(flat, axis=0))), max_std_over_jets=float(flat.std(0).max()),
                                            mean_std_over_jets=float(flat.std(0).mean()))
        out['delta_shuffle_pts'] = 100 * (out['shuffle']['val_acc'] - out['none']['val_acc'])
        out['delta_mean_pts'] = 100 * (out['mean']['val_acc'] - out['none']['val_acc'])
        out['off'] = out['attn_output_variation']['n_distinct_rows'] == 1 and out['shuffle']['n_changed_predictions'] == 0
        print(json.dumps(out), flush=True)
        res.append(out)
        keras.backend.clear_session()
    Path(a.out).write_text(json.dumps(dict(test_set_read=False, split='eval_val.load_val (run_train.py split, 62,000 jets)',
                                            n_particles=a.n,
                                            shuffle_seed='numpy default_rng(0).permutation', results=res), indent=1))


if __name__ == '__main__':
    main()
