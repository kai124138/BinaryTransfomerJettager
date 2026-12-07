"""Convert checkpoints for their LUT estimate WITHOUT opening the test file.

    python run_with_bitlinear.py LEAF_DIR convert_noscore.py LEAF_DIR <run_test.py arguments> --no-sw-test --no-hw-test
    (use -j 1; -d may point at a folder that holds only 150c-train.h5)

The same conversion as convert_scored.py (LEAF's run_test.py, input format, latency clamp), with these differences:
  - test-file guard: h5py.File is wrapped so that opening any file whose base name contains 'test' raises; every h5py
    open is printed as 'H5OPEN <path>', so the log lists every data file this process opened;
  - train/val-only data: data.get_data is replaced, before run_test.py imports it, by get_data_trainval below, which
    returns (None, None) for the test part. The test file never enters get_data's normalisation or shuffle, so X_train
    and X_val are unchanged; run_test.py uses them only to trace value ranges (train, then val), so the traced model is
    unchanged. The LUT estimate ('cost' in metadata.json) is written before any test scoring would happen;
  - the caller must pass --no-sw-test --no-hw-test (the script refuses to run without both), so run_test.py writes the
    RTL and metadata.json and returns without touching the test set.
In the study this gave the LUT estimate of every saved checkpoint; checkpoints were then chosen from validation
accuracy and that estimate.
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

# --- refuse to run unless both test-scoring switches are off -----------------------------------------------------------
if '--no-sw-test' not in sys.argv or '--no-hw-test' not in sys.argv:
    sys.exit('NOSCORE_BLOCKED: --no-sw-test and --no-hw-test are both required')

# --- test-file guard (active for the whole process) --------------------------------------------------------------------
import h5py  # noqa: E402

H5OPENS = []
_orig_h5 = h5py.File


class ValidationOnlyFile(_orig_h5):
    def __init__(self, name, *a, **k):
        H5OPENS.append(str(name))
        print(f'H5OPEN {name}', flush=True)
        if 'test' in os.path.basename(str(name)).lower():
            raise RuntimeError(f'NO-TEST GUARD: refusing to open {name}')
        super().__init__(name, *a, **k)


h5py.File = ValidationOnlyFile

# --- train/val-only get_data -------------------------------------------------------------------------------------------
import numpy as np  # noqa: E402

import data as _data  # noqa: E402  (jsc150/data.py; `import h5py as h5` there is the module object patched above)


def get_data_trainval(data_path, n_constituents, ptetaphi, val_size=0.1):
    """The train/validation part of get_data in LEAF's jsc150/data.py (github.com/arianna-cox/LEAF_transformer, commit
    221a55b), re-stated line for line without the test file; returns (None, None) in place of the test arrays."""
    from pathlib import Path
    data_path = Path(data_path)
    with h5py.File(data_path / '150c-train.h5') as f:
        X_train_val = np.array(f['feature'][:, :n_constituents]).astype(np.float16)
        y_train_val = np.array(f['label'])
    X_train_val = X_train_val.astype(np.float32)
    y_train_val = y_train_val.astype(np.int32)
    if ptetaphi:
        X_train_val = X_train_val[..., [5, 8, 11]]
        X_train_val *= X_train_val[..., :1] >= 2
    scale = np.std(X_train_val, axis=(0, 1), keepdims=True)
    shift = np.mean(X_train_val, axis=(0, 1), keepdims=True)
    X_train_val = (X_train_val - shift) / scale
    X_train_val = X_train_val.astype(np.float16)
    order = np.arange(len(X_train_val))
    np.random.shuffle(order)
    X_train_val, y_train_val = X_train_val[order], y_train_val[order]
    n_train = int((1 - val_size) * len(X_train_val))
    X_train, X_val = X_train_val[:n_train], X_train_val[n_train:]
    y_train, y_val = y_train_val[:n_train], y_train_val[n_train:]
    return (X_train, y_train), (X_val, y_val), (None, None)


_data.get_data = get_data_trainval
# -----------------------------------------------------------------------------------------------------------------------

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
print(f'NOSCORE_H5OPENS {H5OPENS}', flush=True)
print('NOSCORE_DONE', flush=True)
