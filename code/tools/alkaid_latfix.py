"""Clamp for a negative latency estimate in alkaid (met with alkaid 0.8.1, the version used here).

LEAF's run_test.py converts with HWConfig(1, -1, -1), whose carry size is -1, and alkaid's surrogate latency formulas
(alkaid.trace.passes.surrogate, cost_lat_add and cost_lat_mul) floor-divide by that carry size. For a wide
activation x activation product (e.g. 11-bit x 6-bit operands in the attention) cost_lat_mul then returns a NEGATIVE
latency increment, the product gets a lower latency than its operand, and trace() fails with a KeyError because it
orders variables by latency. Such a model cannot be converted at all.

Fix: clamp the latency increment of cost_lat_mul and cost_lat_add at 0. Wherever alkaid already works (every increment
>= 0) this changes nothing; it only affects the cases that would crash. The conversion scripts apply it to every
conversion and print how often it acted (hits()). Patched by module attribute at run time, never by editing the
installed package.

usage: import alkaid_latfix; alkaid_latfix.apply()   ...   alkaid_latfix.hits()
"""
import alkaid.trace.passes.surrogate as _S

_ORIG = {'cost_lat_add': _S.cost_lat_add, 'cost_lat_mul': _S.cost_lat_mul}
_HITS = {'cost_lat_add': 0, 'cost_lat_mul': 0}


def _clamped(name):
    orig = _ORIG[name]

    def f(*a, **k):
        c, lat = orig(*a, **k)
        if lat < 0:
            _HITS[name] += 1
            lat = 0.0
        return c, lat
    f.__name__ = name
    return f


def apply() -> dict:
    _S.cost_lat_add = _clamped('cost_lat_add')
    _S.cost_lat_mul = _clamped('cost_lat_mul')
    return {'patched': sorted(_ORIG), 'module': _S.__file__}


def hits() -> dict:
    return dict(_HITS)
