"""Quantizer census: the bit widths of every quantizer of a checkpoint, attention path first.

What it measures. Only weights are read for the widths; the only forward calls are on the quantizers themselves, with
a fixed probe input (no data, no batch norm, no model call). No data file is opened.

For every quantizer (HGQ2 `Quantizer` layer) of the model:
  role          attention-path quantizers by attribute: query/key/value/output tables x {iq (input, KIF datalane),
                toq (table output, KBI table), oq (output, KIF datalane)}; softmax {oq, exp_iq, exp_oq, inv_iq, inv_oq,
                iq if enabled}; mha oq if enabled. Everything else in the model is 'other' (listed by path).
  k, i, f       the quantizer's own `kif` (for KBI f = b - i), broadcast to its full element shape.
  counts per quantizer (n = elements):
    sum_le0      k+i+f <= 0: the elements HGQ2 zeroes at inference only (HGQ2 0.2.0,
                 hgq/quantizer/internal/fixed_point_quantizer.py, call). SCRAMJet (arXiv 2611.00086) calls such
                 channels virtual channels.
    sign_only    k = 1 and i+f = 0 (one sign bit, no integer or fraction bit).
    zero_inf     probe: the element outputs 0 for every probe value in inference mode (training=False).
    zero_train   probe: the same in training mode (training=True).
    virtual      zero_inf and not zero_train: zeroed at inference, carries a value in training (measured, not derived).
    k1, mean_i_plus_f, min_i, min_f    number of sign bits, and a summary of the integer and fraction bits.
  probe: 2 x 241 values +-2^(e/4), e = -120..120 (2^-30 .. 2^30), plus 0, fed to the quantizer with the batch axis as the
  probe axis and every other axis at the quantizer's own element shape (homogeneous_axis = (0,) in this recipe; asserted).
  Quantizers in WRAP mode would change their own integer bits in a training call; the script asserts none is WRAP.

usage: KERAS_BACKEND=jax JAX_PLATFORMS=cpu python quantizer_census.py --code <LEAF>/jsc150
           --evalval <folder holding eval_val.py> --out out.jsonl CKPT [CKPT ...]
(eval_val.py is used only for import_code, which puts the training code first on the path, and guard_test_file.)
One JSON line per checkpoint is appended to --out.
"""
import argparse
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

NAME = re.compile(r'epoch=(\d+)-val_acc=([\d.]+)-train_acc=([\d.]+)-ebops=(\d+)-val_loss=([\d.]+)\.keras$')


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as fh:
        for b in iter(lambda: fh.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--code', required=True)
    ap.add_argument('--evalval', required=True)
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
    from keras import ops
    from hgq.layers.attn.mha import QMultiHeadAttention
    from hgq.quantizer import Quantizer

    ex = 2.0 ** (np.arange(-120, 121) / 4.0)
    probe = np.concatenate([[0.0], ex, -ex]).astype('float32')
    P = len(probe)

    def np_(x):
        return np.asarray(ops.convert_to_numpy(x), dtype=np.float64)

    def stats(qlayer):
        q = qlayer.quantizer
        assert q.overflow_mode in ('SAT', 'SAT_SYM'), (qlayer.path, q.overflow_mode)
        k, i, f = (np_(v) for v in q.kif)
        shape = np.broadcast_shapes(k.shape, i.shape, f.shape)
        assert shape[0] == 1, (qlayer.path, shape)
        k, i, f = (np.broadcast_to(v, shape) for v in (k, i, f))
        x = np.broadcast_to(probe.reshape((P,) + (1,) * (len(shape) - 1)), (P,) + shape[1:]).astype('float32')
        yi = np_(qlayer(x, training=False))
        yt = np_(qlayer(x, training=True))
        nz_i = (yi != 0).any(axis=0)
        nz_t = (yt != 0).any(axis=0)
        s = (k + i + f)[0]
        kk, ii, ff = k[0], i[0], f[0]
        return dict(
            path=qlayer.path, qtype=type(q).__name__.replace('FixedPointQuantizer', ''), overflow=q.overflow_mode,
            round=q.round_mode, shape=list(shape), n=int(s.size),
            sum_le0=int((s <= 0).sum()), sign_only=int(((kk == 1) & (ii + ff == 0)).sum()),
            zero_inf=int((~nz_i).sum()), zero_train=int((~nz_t).sum()), virtual=int(((~nz_i) & nz_t).sum()),
            train_ne_inf_values=int((yi != yt).any(axis=0).sum()),
            k1=int((kk == 1).sum()), mean_i_plus_f=float((ii + ff).mean()), min_i=float(ii.min()), min_f=float(ff.min()),
        )

    with open(a.out, 'a') as fo:
        for ck in a.ckpts:
            t0 = time.time()
            m = keras.models.load_model(ck, compile=False)
            atts = [l for l in m.layers if isinstance(l, QMultiHeadAttention)]
            assert len(atts) == 1, [type(l).__name__ for l in m.layers]
            att = atts[0]
            roles = {}

            def add(role, ql):
                if ql is None:
                    return
                assert isinstance(ql, Quantizer), (role, type(ql))
                assert id(ql) not in roles, role
                roles[id(ql)] = role

            for nm, sub in (('query', att._query_dense), ('key', att._key_dense), ('value', att._value_dense),
                            ('output', att._output_dense)):
                add(f'{nm}_iq', sub.iq)
                add(f'{nm}_toq', sub.toq)
                add(f'{nm}_oq', sub.oq if sub.enable_oq else None)
            sm = att._softmax
            add('softmax_iq', sm.iq if sm.enable_iq else None)
            add('softmax_oq', sm.oq if sm.enable_oq else None)
            add('softmax_exp_iq', sm.exp_table.iq if sm.exp_table.enable_iq else None)
            add('softmax_exp_oq', sm.exp_table.oq if sm.exp_table.enable_oq else None)
            add('softmax_inv_iq', sm.inv_table.iq if sm.inv_table.enable_iq else None)
            add('softmax_inv_oq', sm.inv_table.oq if sm.inv_table.enable_oq else None)
            add('mha_oq', att.oq if att.enable_oq else None)
            # every Quantizer in the model, attention sublayers included (some are not reached by _flatten_layers)
            allq = {}
            for l in m._flatten_layers(include_self=False, recursive=True):
                if isinstance(l, Quantizer):
                    allq[id(l)] = l
            for sub in (att._query_dense, att._key_dense, att._value_dense, att._output_dense, att._softmax,
                        sm.exp_table, sm.inv_table):
                for l in sub._flatten_layers(include_self=True, recursive=True):
                    if isinstance(l, Quantizer):
                        allq[id(l)] = l
            att_ids = set(roles)
            missing = [allq[i].path for i in allq if i not in att_ids and allq[i].path.startswith(att.name + '/')]
            assert not missing, ('attention quantizers without a role', missing)
            assert all(i in allq for i in att_ids), 'role quantizer not found in model walk'
            rec = dict(ckpt=Path(ck).name, run=Path(ck).parent.name, sha256=sha256(ck))
            mt = NAME.search(Path(ck).name)
            rec['epoch'] = int(mt.group(1)) if mt else None
            rec['attention'] = {roles[i]: stats(allq[i]) for i in sorted(att_ids, key=lambda j: roles[j])}
            rec['other'] = [stats(allq[i]) for i in allq if i not in att_ids]
            rec['n_quantizers'] = len(allq)
            rec['seconds'] = round(time.time() - t0, 2)
            fo.write(json.dumps(rec) + '\n')
            fo.flush()
            print(f"{rec['run']} {rec['epoch']} {len(allq)} quantizers {rec['seconds']} s", flush=True)
            del m
            keras.backend.clear_session()


if __name__ == '__main__':
    main()
