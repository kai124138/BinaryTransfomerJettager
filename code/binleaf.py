"""BitLinear layers for the lookup tables of LEAF.

BitLinear is the binary-weight layer of BitNet (arXiv 2310.11453): the forward pass uses sign(w), optionally times a
trained factor beta, while a real-valued weight w is stored and trained. This file puts BitLinear inside the tables of
LEAF, a lookup-table transformer jet tagger (arXiv 2610.27078, github.com/arianna-cox/LEAF_transformer), whose table
layers come from HGQ2 (github.com/calad0i/HGQ2).

A LEAF table is a tiny network per connection (1 input -> d_hl tanh units -> 1 output; two keras EinsumDense layers in
`layer.module`). After training it is written out as a lookup table; only the table reaches the chip.

The three table layers below take one extra argument, `binary`:

'none'       Ordinary weights. The layer is HGQ2's own: _build_module / _make_table_dense return HGQ2's result.
'sign'       BitLinear without beta. In every tiny network (both layers) the forward pass uses sign(w): +1 for w >= 0,
             else -1 (exactly). Gradient straight through: forward sign(w), backward identity (the same stop_gradient
             construction HGQ2's quantizers use for rounding). The stored real-valued kernels are clipped to [-1, 1]
             after each optimizer update (kernel_constraint = hgq.constraints.MinMax(-1, 1); Keras applies variable
             constraints after every update).
'sign_beta'  BitLinear with beta. As 'sign', times one trained positive number beta per tiny network per layer: the
             kernel used in the forward pass is beta * sign(w). beta is a variable stored as is (no exp/softplus, so
             the export reads exactly the number the forward pass multiplies by). It starts at mean |w| of that tiny
             network's layer right after the kernel initializer has run, and is kept positive by a projection after
             each update: constraint hgq.constraints.Min(BETA_FLOOR), BETA_FLOOR = 1e-6. Shape of beta = kernel shape
             with its trailing hidden-unit axes set to 1 (HGQ2 puts the hidden axes last in both QDenseT and
             QEinsumDenseT modules: 2 trailing axes in the first layer, 1 in the output layer).

Unchanged for every value of `binary`: biases, batch norm, all quantizers, the cost term (EBOPs), the initializers.

Two things named beta. The beta of this file (BinaryEinsumDense.beta) is BitLinear's factor on sign(w). HGQ2 also has a
`beta`, the weight of the EBOPs cost term in the loss, which its BetaScheduler sets on HGQ2 layers through their `_beta`
variable and which the training log prints. They are unrelated; BinaryEinsumDense has no `_beta`.

QLayerMeta note. HGQ2 wraps `cls.call` (EBOPs loss + output quantizer) once per class, on first instantiation, by
attribute lookup. A subclass that only inherits `call` would wrap the parent's already-wrapped call whenever the parent
was instantiated first (EBOPs loss added twice). Each subclass therefore defines `call` and delegates to the parent's
unwrapped function (inspect.unwrap), so it is wrapped exactly once, by its own class.

Chip export. HGQ2's export code (hgq/_alkaid_keras_plugin/table.py) reads `get_weights()` of the tiny networks, i.e. the
stored real-valued kernels. tools/binleaf_alkaid.py registers alkaid handlers for the classes below that give HGQ2's
table code the kernels of the forward pass (BinaryEinsumDense.export_weights) instead.

Code adapted from other projects (each place is marked again where it occurs):
  - QDenseTB._build_module, QEinsumDenseTB._build_module and QMultiHeadAttentionTB._make_table_dense are adapted from
    HGQ2 0.2.0 (github.com/calad0i/HGQ2, LGPL-3.0): hgq/layers/table/dense.py (QDenseT._build_module,
    QEinsumDenseT._build_module) and hgq/layers/attn/mha.py (QMultiHeadAttentionT._make_table_dense).
  - BinaryEinsumDense.call follows keras.layers.EinsumDense.call (Keras 3, Apache-2.0).

Names in files written by the study's runs. Those runs used earlier names for the same things; this file was renamed
afterwards and nothing else in it was changed:
  mode 'scaled' (now 'sign_beta'), weight `bscale` (now `beta`), models LEAF_transformer_B1 / LEAF_transformer_B2
  (now LEAF_transformer_bitlinear / LEAF_transformer_bitlinear_beta).
Checkpoints saved by the with-beta runs hold the earlier mode and weight names, so by the code they load with this file
only after those names are mapped (not tested). This file in its renamed form has not been run.
"""

import inspect
import string

import keras
import numpy as np
from keras import ops
from keras.saving import register_keras_serializable

from hgq.constraints import Min, MinMax
from hgq.layers import QDenseT, QMultiHeadAttentionT
from hgq.layers.table import QEinsumDenseT

BINARY_MODES = ('none', 'sign', 'sign_beta')
BETA_FLOOR = 1e-6  # lower bound of beta, enforced after every optimizer update


def sign_pm1(w):
    """+1 for w >= 0, -1 otherwise (ops.sign would give 0 at 0)."""
    w = ops.convert_to_tensor(w)
    return ops.where(w >= 0, ops.ones_like(w), -ops.ones_like(w))


def sign_pm1_np(w):
    """numpy twin of sign_pm1, used by the export."""
    w = np.asarray(w)
    return np.where(w >= 0, np.ones_like(w), -np.ones_like(w))


def sign_ste(w):
    """Straight-through sign. Forward: sign_pm1(w), exactly +-1 (w - stop_gradient(w) is exactly 0). Backward: identity."""
    w = ops.convert_to_tensor(w)
    return ops.stop_gradient(sign_pm1(w)) + (w - ops.stop_gradient(w))


@register_keras_serializable(package='binleaf')
class BinaryEinsumDense(keras.layers.EinsumDense):
    """One layer of a tiny network with a BitLinear kernel: sign(w) ('sign') or beta * sign(w) ('sign_beta').

    n_hidden_axes: number of trailing kernel axes that belong to ONE tiny network's layer (its hidden units); the
    leading axes index the tiny networks. 2 for the first/middle layers ('iodD' / ...hidden_in hidden_out), 1 for the
    output layer ('iod' / ...hidden_in). `self.kernel` stays the stored real-valued kernel (saved, loaded, clipped).
    """

    def __init__(self, *args, binary='sign', n_hidden_axes=1, **kwargs):
        if binary not in ('sign', 'sign_beta'):
            raise ValueError(f'BinaryEinsumDense: binary must be sign or sign_beta, got {binary!r}')
        if kwargs.get('kernel_constraint') is None:
            kwargs['kernel_constraint'] = MinMax(-1.0, 1.0)
        super().__init__(*args, **kwargs)
        self.binary = binary
        self.n_hidden_axes = int(n_hidden_axes)

    def build(self, input_shape):
        super().build(input_shape)
        if self.binary == 'sign_beta':
            k = self._kernel
            nh = self.n_hidden_axes
            self.beta = self.add_weight(
                name='beta',
                shape=tuple(k.shape[:-nh]) + (1,) * nh,
                initializer='ones',
                constraint=Min(BETA_FLOOR),
                dtype=self.dtype,
                trainable=True,
            )
            # start value: mean |w| of this tiny network's layer, from the kernel the initializer just drew
            self.beta.assign(ops.mean(ops.abs(k), axis=tuple(range(len(k.shape) - nh, len(k.shape))), keepdims=True))

    def effective_kernel(self):
        """The kernel the forward pass uses: sign(w) ('sign') or beta * sign(w) ('sign_beta')."""
        w = sign_ste(self.kernel)
        if self.binary == 'sign_beta':
            w = w * self.beta
        return w

    def call(self, inputs, training=None):
        # Follows keras.layers.EinsumDense.call (Keras 3, Apache-2.0) with self.kernel replaced by the effective
        # kernel; nothing else changed.
        x = ops.einsum(self.equation, inputs, self.effective_kernel())
        if self.bias is not None:
            x = ops.add(x, self.bias)
        if self.activation is not None:
            x = self.activation(x)
        return x

    def export_weights(self):
        """[effective kernel, bias (if any)] in numpy: exactly the numbers the forward pass uses (+-1 * beta is exact)."""
        k = np.asarray(ops.convert_to_numpy(self.kernel))
        w = sign_pm1_np(k)
        if self.binary == 'sign_beta':
            w = w * np.asarray(ops.convert_to_numpy(self.beta))
        out = [w]
        if self.bias is not None:
            out.append(np.asarray(ops.convert_to_numpy(self.bias)))
        return out

    @property
    def variable_serialization_spec(self):
        # EinsumDense saves/loads only the variables named here (kernel, bias); add beta
        spec = dict(super().variable_serialization_spec)
        if self.binary == 'sign_beta':
            spec[None] = list(spec[None]) + ['beta']
        return spec

    def get_config(self):
        config = super().get_config()
        config.update({'binary': self.binary, 'n_hidden_axes': self.n_hidden_axes})
        return config


def _check_mode(binary):
    if binary not in BINARY_MODES:
        raise ValueError(f'binary must be one of {BINARY_MODES}, got {binary!r}')
    return binary


@register_keras_serializable(package='binleaf')
class QDenseTB(QDenseT):
    """HGQ2 QDenseT whose tiny networks are BinaryEinsumDense layers (binary='sign'/'sign_beta'); 'none' = QDenseT."""

    def __init__(self, n_out: int, binary: str = 'none', **kwargs):
        super().__init__(n_out, **kwargs)
        self.binary = _check_mode(binary)

    def _build_module(self, n_in: int):
        if self.binary == 'none':
            return super()._build_module(n_in)
        # Adapted from HGQ2 0.2.0 (github.com/calad0i/HGQ2, LGPL-3.0), hgq/layers/table/dense.py,
        # QDenseT._build_module. Change: keras.layers.EinsumDense -> BinaryEinsumDense.
        layers = []
        _shape = (n_in, self.n_out, self.d_hl)
        bias_axes = 'ioD' if self.use_bias else None
        for _ in range(self.n_hl):
            layers.append(
                BinaryEinsumDense(
                    '...iod,iodD->...ioD',
                    _shape,
                    self.subnn_activation,
                    bias_axes=bias_axes,
                    binary=self.binary,
                    n_hidden_axes=2,
                )
            )
        bias_axes = 'io' if self.use_bias else None
        l_out = BinaryEinsumDense(
            '...iod,iod->...io', (n_in, self.n_out), 'linear', bias_axes=bias_axes, binary=self.binary, n_hidden_axes=1
        )
        layers.append(l_out)
        module = keras.models.Sequential(layers)
        return module

    def call(self, x, training=None):
        # see "QLayerMeta note" at the top of the file
        return inspect.unwrap(QDenseT.call)(self, x, training=training)

    def get_config(self):
        config = super().get_config()
        config['binary'] = self.binary
        return config


@register_keras_serializable(package='binleaf')
class QEinsumDenseTB(QEinsumDenseT):
    """HGQ2 QEinsumDenseT whose tiny networks are BinaryEinsumDense layers; 'none' = QEinsumDenseT."""

    def __init__(self, equation: str, output_shape, binary: str = 'none', **kwargs):
        super().__init__(equation, output_shape, **kwargs)
        self.binary = _check_mode(binary)

    def _build_module(self, presum_idxs: str, presum_shape: tuple, weight_idxs: str):
        if self.binary == 'none':
            return super()._build_module(presum_idxs, presum_shape, weight_idxs)
        # Adapted from HGQ2 0.2.0 (github.com/calad0i/HGQ2, LGPL-3.0), hgq/layers/table/dense.py,
        # QEinsumDenseT._build_module. Change: keras.layers.EinsumDense -> BinaryEinsumDense.
        layers = []
        labels = iter(sorted(set(string.ascii_letters) - set(presum_idxs) - set(weight_idxs)))
        hidden_in = next(labels)
        hidden_out = next(labels)
        hidden_in_dim = 1
        for _ in range(self.n_hl):
            bias_axes = f'{weight_idxs}{hidden_out}' if self.bias_axes is not None and not self.enable_bn else None
            eq = f'{presum_idxs}{hidden_in},{weight_idxs}{hidden_in}{hidden_out}->{presum_idxs}{hidden_out}'
            layers.append(
                BinaryEinsumDense(
                    eq,
                    output_shape=presum_shape[1:] + (self.d_hl,),
                    activation=self.subnn_activation,
                    bias_axes=bias_axes,
                    binary=self.binary,
                    n_hidden_axes=2,
                )
            )
            hidden_in_dim = self.d_hl
            hidden_in, hidden_out = hidden_out, hidden_in

        bias_axes = weight_idxs if self.bias_axes is not None and not self.enable_bn else None
        layers.append(
            BinaryEinsumDense(
                f'{presum_idxs}{hidden_in},{weight_idxs}{hidden_in}->{presum_idxs}',
                output_shape=presum_shape[1:],
                activation='linear',
                bias_axes=bias_axes,
                binary=self.binary,
                n_hidden_axes=1,
            )
        )

        module = keras.models.Sequential(layers)
        module.build(presum_shape + (hidden_in_dim,))
        return module

    def call(self, x, training=None):
        # see "QLayerMeta note" at the top of the file
        return inspect.unwrap(QEinsumDenseT.call)(self, x, training=training)

    def get_config(self):
        config = super().get_config()
        config['binary'] = self.binary
        return config


@register_keras_serializable(package='binleaf')
class QMultiHeadAttentionTB(QMultiHeadAttentionT):
    """HGQ2 QMultiHeadAttentionT whose query/key/value/output tables are QEinsumDenseTB; 'none' = QMultiHeadAttentionT."""

    def __init__(self, num_heads, key_dim, binary: str = 'none', **kwargs):
        super().__init__(num_heads, key_dim, **kwargs)
        self.binary = _check_mode(binary)

    def _make_table_dense(self, equation: str, output_shape, bias_axes, name: str, *, enable_iq: bool, enable_oq: bool):
        if self.binary == 'none':
            return super()._make_table_dense(equation, output_shape, bias_axes, name, enable_iq=enable_iq, enable_oq=enable_oq)
        # Adapted from HGQ2 0.2.0 (github.com/calad0i/HGQ2, LGPL-3.0), hgq/layers/attn/mha.py,
        # QMultiHeadAttentionT._make_table_dense. Change: QEinsumDenseT -> QEinsumDenseTB (and its `binary` argument).
        return QEinsumDenseTB(
            equation=equation,
            output_shape=output_shape,
            bias_axes=bias_axes,
            n_hl=self._table_n_hl,
            d_hl=self._table_d_hl,
            subnn_activation=self._table_subnn_activation,
            toq_conf=self._qkvo_toq_conf,
            parallelization_factor=self.parallelization_factor,
            batch_norm=self._table_batch_norm,
            bn_center=self._table_bn_args['center'],
            bn_scale=self._table_bn_args['scale'],
            bn_momentum=self._table_bn_args['momentum'],
            bn_epsilon=self._table_bn_args['epsilon'],
            table_idxs=self._table_spec,
            name=name,
            dtype=self.dtype_policy,
            enable_iq=enable_iq,
            iq_conf=self._qkvo_iq_conf,
            enable_oq=enable_oq,
            oq_conf=self._qkvo_oq_conf,
            enable_ebops=self.enable_ebops,
            beta0=self._beta0.clone(),
            binary=self.binary,
        )

    def call(
        self,
        query,
        value=None,
        key=None,
        query_mask=None,
        value_mask=None,
        key_mask=None,
        attention_mask=None,
        return_attention_scores=False,
        training=None,
        use_causal_mask=False,
    ):
        # see "QLayerMeta note" at the top of the file
        return inspect.unwrap(QMultiHeadAttentionT.call)(
            self,
            query,
            value=value,
            key=key,
            query_mask=query_mask,
            value_mask=value_mask,
            key_mask=key_mask,
            attention_mask=attention_mask,
            return_attention_scores=return_attention_scores,
            training=training,
            use_causal_mask=use_causal_mask,
        )

    def get_config(self):
        config = super().get_config()
        config['binary'] = self.binary
        return config
