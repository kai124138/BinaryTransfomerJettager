"""alkaid export handlers for the BitLinear table layers of binleaf.py.

Why they are needed. HGQ2's table handlers (hgq/_alkaid_keras_plugin/table.py, gather_weights_and_activation and
_QEinsumDenseTable._gather_layer_weights) rebuild every table from `layer.get_weights()` of the tiny network, i.e. from
the STORED real-valued kernels. BitLinear layers train those kernels but run the forward pass on sign(w) (without beta)
or beta * sign(w) (with beta), so the chip tables must be computed from those.

Importing this module registers three handlers in alkaid's keras handler registry (alkaid's own HandlerRegMeta does the
registration when the classes are created; nothing in alkaid or HGQ2 is edited or patched):
  QDenseTB              -> _QDenseTableB         (HGQ2 _QDenseTable, unchanged code, fed the forward kernels)
  QEinsumDenseTB        -> _QEinsumDenseTableB   (HGQ2 _QEinsumDenseTable, unchanged code, fed the forward kernels)
  QMultiHeadAttentionTB -> _QMHATB               (HGQ2 _QMHAT; its query/key/value/output tables go through the
                                                  handler registered for their class, see below)
How the forward kernels reach HGQ2's code: during one handler call, `self.op` is a _TableView of the layer. The view
returns every attribute of the real layer, except `module`, whose layers return `export_weights(layer)` from
get_weights(): BinaryEinsumDense.export_weights() = [sign(w) (* beta), bias] in numpy, exactly the numbers the Keras
forward pass uses (multiplying by +-1 is exact). Plain EinsumDense layers (binary='none') return their own weights.
alkaid dispatches on the exact class (alkaid/converter/builtin/keras/main.py: _registry[op.__class__]), so without
this module a QDenseTB model does not convert at all (no silent fallback). The attention layer is different: HGQ2's
_QMHAT builds `_QEinsumDenseTable(op._query_dense)` directly, which would accept a QEinsumDenseTB (isinstance) and
silently use the stored kernels; hence _QMHATB below, whose call is HGQ2's with that one lookup changed.

Code adapted from another project: _QMHATB.call is adapted from HGQ2 0.2.0 (github.com/calad0i/HGQ2, LGPL-3.0),
hgq/_alkaid_keras_plugin/attn.py, _QMHAT.call (marked again at the method).

usage: with this folder and <LEAF>/jsc150 on sys.path, `import binleaf_alkaid` before converting
(run_with_bitlinear.py does both). stats() returns how many table layers and tiny-network layers went through it.
"""
import numpy as np
from alkaid.converter.builtin.keras.layers._base import _registry
from alkaid.trace import FVArray
from hgq._alkaid_keras_plugin._base import mirror_quantizer
from hgq._alkaid_keras_plugin.attn import _QMHAT
from hgq._alkaid_keras_plugin.table import _QDenseTable, _QEinsumDenseTable

from binleaf import BinaryEinsumDense, QDenseTB, QEinsumDenseTB, QMultiHeadAttentionTB

_STATS = {'table_layers': 0, 'binarized_tiny_layers': 0, 'sign': 0, 'sign_beta': 0}


def stats():
    return dict(_STATS)


def reset_stats():
    for k in _STATS:
        _STATS[k] = 0


def export_weights(layer):
    """[kernel, bias...] of one tiny-network layer as the Keras forward pass uses them."""
    if isinstance(layer, BinaryEinsumDense):
        _STATS['binarized_tiny_layers'] += 1
        _STATS[layer.binary] += 1
        return layer.export_weights()
    return layer.get_weights()


class _EinsumView:
    def __init__(self, layer):
        self.name = layer.name
        self.activation = layer.activation
        self._weights = export_weights(layer)

    def get_weights(self):
        return [np.array(w, copy=True) for w in self._weights]


class _ModuleView:
    def __init__(self, module):
        self.layers = [_EinsumView(layer) for layer in module.layers]


class _TableView:
    """A table layer as HGQ2's handler reads it: all attributes are the real layer's, except `module`."""

    def __init__(self, op):
        object.__setattr__(self, '_op', op)
        object.__setattr__(self, 'module', _ModuleView(op.module))

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, '_op'), name)


class _ForwardKernels:
    """Mixin: run the HGQ2 handler's call with self.op replaced by a _TableView for the duration of the call."""

    def call(self, *args, **kwargs):
        op = self.op
        _STATS['table_layers'] += 1
        self.op = _TableView(op)
        try:
            return super().call(*args, **kwargs)  # type: ignore[misc]
        finally:
            self.op = op


class _QDenseTableB(_ForwardKernels, _QDenseTable):
    handles = (QDenseTB,)


class _QEinsumDenseTableB(_ForwardKernels, _QEinsumDenseTable):
    handles = (QEinsumDenseTB,)


def _table(layer, x):
    """The registered handler of this table layer's exact class (QEinsumDenseTB -> _QEinsumDenseTableB, QEinsumDenseT
    -> HGQ2's _QEinsumDenseTable)."""
    return _registry[type(layer)](layer)(x)['final'][0]


class _QMHATB(_QMHAT):
    handles = (QMultiHeadAttentionTB,)

    def _table_qkv_proj(self, query, key, value, op):
        return _table(op._query_dense, query), _table(op._key_dense, key), _table(op._value_dense, value)

    def call(
        self,
        query: FVArray,
        value: None | FVArray = None,
        key: None | FVArray = None,
        query_mask=None,
        value_mask=None,
        key_mask=None,
        attention_mask=None,
        return_attention_scores=False,
        use_causal_mask=False,
    ):
        # Adapted from HGQ2 0.2.0 (github.com/calad0i/HGQ2, LGPL-3.0), hgq/_alkaid_keras_plugin/attn.py, _QMHAT.call,
        # line for line. The only change: the output table goes through _table() instead of a hard-wired
        # _QEinsumDenseTable.
        op: QMultiHeadAttentionTB = self.op

        value = query if value is None else value
        key = value if key is None else key

        _attention_mask = self._compute_attention_mask(
            query,
            value,
            query_mask=query_mask,
            value_mask=value_mask,
            key_mask=key_mask,
            attention_mask=attention_mask,
            use_causal_mask=use_causal_mask,
        )

        query, key, value = self._table_qkv_proj(query, key, value, op)
        attention_output, attention_scores = self._compute_attention(op, query, key, value, _attention_mask)
        attention_output = _table(op._output_dense, attention_output)

        if op.enable_oq:
            attention_output = mirror_quantizer(op.oq, attention_output)

        if return_attention_scores:
            return attention_output, attention_scores
        return attention_output


assert _registry[QDenseTB] is _QDenseTableB and _registry[QEinsumDenseTB] is _QEinsumDenseTableB
assert _registry[QMultiHeadAttentionTB] is _QMHATB
