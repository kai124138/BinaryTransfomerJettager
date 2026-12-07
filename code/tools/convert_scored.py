"""Convert checkpoints with LEAF's own jsc150/run_test.py and score the converted circuits on the TEST set.

    python run_with_bitlinear.py LEAF_DIR convert_scored.py LEAF_DIR <run_test.py arguments>     (use -j 1)
    e.g. ... -d <data dir> -i <folder of .keras checkpoints> -o <output dir> -n 32 -j 1 --no-hw-test

run_test.py runs as released (plus the import fix of leaf_bitlinear.patch): every .keras in -i is traced on train+val,
converted by alkaid, scored on the test set (Keras = 'keras_metric'; alkaid's bit-exact software model of the circuit
= 'comb_metric'; Verilator simulation of the RTL = 'hw_metric', skipped with --no-hw-test) and written as an RTL
project under -o with its numbers in <project>/metadata.json ('cost' = alkaid's LUT estimate). Latency cutoff and clock
period are run_test.py's defaults (2 and 1.0 ns) unless given.

Two additions around it, applied to every conversion:
  - input format (input_kif_multi.py): alkaid is given the chip's input number format;
  - latency clamp (alkaid_latfix.py): negative latency estimates are clamped at 0 (acts only where alkaid would crash);
    how often it acted is printed at the end.
"""
import os
import runpy
import sys

os.environ['KERAS_BACKEND'] = 'jax'
here = os.path.dirname(os.path.abspath(__file__))
code = sys.argv[1]
script = os.path.join(code, 'jsc150', 'run_test.py')
sys.argv = [script] + sys.argv[2:]
sys.path.insert(0, os.path.join(code, 'jsc150'))
sys.path.insert(0, here)

import numpy as np  # noqa: E402

import alkaid_latfix  # noqa: E402
from input_kif_multi import input_kif_multi  # noqa: E402
import test_utils  # noqa: E402
from alkaid.converter import trace_model as _trace_model  # noqa: E402
from data import get_data  # noqa: E402

alkaid_latfix.apply()
a = sys.argv
data_dir, n = a[a.index('-d') + 1], int(a[a.index('-n') + 1])
(Xt, _), (Xv, _), _ = get_data(data_dir, n, True)   # only for the input range (train + val); run_test reloads its own
AMAX = max(float(np.max(np.abs(Xt.astype(np.float32)))), float(np.max(np.abs(Xv.astype(np.float32)))))
del Xt, Xv


def trace_model(model, **kw):
    kif, n_q = input_kif_multi(model, AMAX)
    print(f'inputs_kif={kif} from {n_q} raw-input quantizers (max |x| train+val {AMAX})', flush=True)
    return _trace_model(model, inputs_kif=kif, **kw)


test_utils.trace_model = trace_model   # convert_and_test looks the name up in test_utils at call time
runpy.run_path(script, run_name='__main__')
print('latency clamp hits', alkaid_latfix.hits(), flush=True)
