"""Regenerate one converted checkpoint's RTL with a chosen latency cutoff and clock period.

    python run_with_bitlinear.py LEAF_DIR regenerate_rtl.py BASE_PROJECT OUT_DIR LATENCY_CUTOFF CLOCK_PERIOD DATA_DIR [nohw]
    BASE_PROJECT = a project folder written by convert_scored.py (it holds model.keras and metadata.json)
    The study used LATENCY_CUTOFF 4 and CLOCK_PERIOD 1.0 (ns); OUT_DIR is the project Vivado then built.

The same alkaid calls as LEAF's run_test.py -> test_utils.convert_and_test (HWConfig(1, -1, -1), hard_dc 2,
clock_uncertainty 0), with the input format and the latency clamp of convert_scored.py. Only latency_cutoff and
clock_period may differ from run_test.py's defaults (2 and 1.0 ns).
Then the function is checked on the full test set: the accuracy of alkaid's software model is written to metadata.json
('comb_metric') and, unless `nohw` is given, the Verilator model of the RTL is run as well and its outputs are compared
with the software model's ('hw_sw_identical').
"""
import json
import os
import sys

os.environ['KERAS_BACKEND'] = 'jax'
os.environ['JAX_PLATFORMS'] = 'cpu'
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import keras  # noqa: E402
import numpy as np  # noqa: E402

import alkaid_latfix  # noqa: E402
from input_kif_multi import input_kif_multi  # noqa: E402
import model as _leaf_model  # noqa: E402,F401
from alkaid.codegen import RTLModel  # noqa: E402
from alkaid.converter import trace_model  # noqa: E402
from alkaid.trace import HWConfig, trace  # noqa: E402
from data import get_data  # noqa: E402


base, out, lc, cp = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4])
data_dir = sys.argv[5]
NOHW = len(sys.argv) > 6 and sys.argv[6] == 'nohw'
alkaid_latfix.apply()
m = keras.models.load_model(os.path.join(base, 'model.keras'), compile=False)
N = int(m.inputs[0].shape[1])   # particle count from the model
(_Xt, _), (_Xv, _), (Xte, yte) = get_data(data_dir, N, True)
AMAX = float(max(np.max(np.abs(_Xt.astype(np.float32))), np.max(np.abs(_Xv.astype(np.float32)))))   # train+val, as convert_scored.py
del _Xt, _Xv
kif, _ = input_kif_multi(m, AMAX)
inp, outv = trace_model(m, hwconf=HWConfig(1, -1, -1), solver_options={'hard_dc': 2}, inputs_kif=kif)
comb = trace(inp, outv)
rtl = RTLModel(comb, out, 'jsc', latency_cutoff=lc, clock_period=cp, clock_uncertainty=0.0)
rtl.write()

with open(os.path.join(out, 'metadata.json')) as f:
    meta = json.load(f)
with open(os.path.join(base, 'metadata.json')) as f:
    bmeta = json.load(f)
print(f'inputs_kif {kif}  lc {lc}  cp {cp}  latency {meta["latency"]} cycles (base {bmeta["latency"]})  '
      f'cost {meta["cost"]:.1f} (base {bmeta["cost"]:.1f})  max_comb_delay {meta["max_comb_delay"]:.3f} '
      f'(base {bmeta["max_comb_delay"]:.3f})  latency clamp hits {alkaid_latfix.hits()}', flush=True)

Xte = np.asarray(Xte, dtype=np.float32)
yte = np.asarray(yte)
truth = yte if yte.ndim == 1 else np.argmax(yte, axis=-1)  # LEAF's metric compares argmax(pred) with integer labels
c_pred = comb.predict(Xte, n_threads=4)
c_acc = float(np.mean(np.argmax(c_pred, -1) == truth))
if NOHW:
    h_acc, same = None, None
else:
    rtl._compile(openmp=False, nproc=4)
    h_pred = rtl.predict(Xte)
    h_acc = float(np.mean(np.argmax(h_pred, -1) == truth))
    same = bool(np.array_equal(c_pred, h_pred))
meta.update(comb_metric=c_acc, hw_metric=h_acc, hw_sw_identical=same, latency_cutoff=lc,
            base_project=os.path.abspath(base), base_hw_metric=bmeta.get('hw_metric'))
with open(os.path.join(out, 'metadata.json'), 'w') as f:
    json.dump(meta, f)
print(f'test acc: software {c_acc:.5f}  chip {h_acc if h_acc is None else round(h_acc, 5)}  identical {same}  base {bmeta.get("hw_metric") or bmeta.get("comb_metric")}', flush=True)
print('GEN_RTL_DONE', out, flush=True)
