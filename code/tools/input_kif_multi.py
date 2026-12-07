"""Input number format handed to alkaid when a checkpoint is converted.

LEAF's call to alkaid's trace_model passes no input format, and alkaid then refuses the saturating quantizer LEAF puts
on the raw inputs. This module supplies one: inputs_kif = (1, I, F) with I the integer bits of max |x| over train+val
and F = (finest fractional bits of any quantizer applied to raw input values) + 1, so every on-chip rounding of the
input is exact.

The quantizers are found by walking the graph from the model input (through value-preserving Reshape layers) and
collecting every quantizer that sees raw input values. A LEAF transformer has one, the embedding table's.

usage: kif, n_quantizers = input_kif_multi(model, max_abs_input)
"""
import keras
import numpy as np


def _raw_input_quantizers(model):
    raw = {id(t) for t in model.inputs}
    found = []
    for layer in model.layers:
        for node in getattr(layer, '_inbound_nodes', []):
            ins = list(node.input_tensors)
            hit = [k for k, t in enumerate(ins) if id(t) in raw]
            if not hit:
                continue
            if isinstance(layer, keras.layers.Reshape):
                raw.update(id(t) for t in node.output_tensors)
                continue
            iq = getattr(layer, 'iq', None)
            if iq is None:
                continue
            if hasattr(iq, 'quantizers'):  # MultipleQuantizers: one per input
                found += [iq[k] for k in hit]
            else:
                found.append(iq)
    return found


def input_kif_multi(model, amax):
    qs = _raw_input_quantizers(model)
    assert qs, 'no quantizer found on the raw inputs'
    i_bits = int(np.floor(np.log2(amax))) + 1 if amax > 0 else 0
    f_max = max(int(np.max(np.asarray(q.quantizer.kif[2]))) for q in qs)
    return (1, i_bits, f_max + 1), len(qs)
