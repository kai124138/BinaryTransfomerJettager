"""Launcher: run a conversion script with the patched LEAF code and the BitLinear export handlers loaded.

    python run_with_bitlinear.py LEAF_DIR TOOL.py ARGS...
    (LEAF_DIR = the folder made by setup_leaf.sh; TOOL = convert_noscore.py, convert_scored.py or regenerate_rtl.py)

What it adds, and nothing else:
  1. LEAF_DIR/jsc150 (model.py, binleaf.py, data.py, ...) and this folder (binleaf_alkaid.py, ...) go on sys.path;
  2. `model` and `data` are imported from LEAF_DIR/jsc150 BEFORE the tool runs, so every later `import model` /
     `from data import ...` in the tool gets these modules. model.py imports binleaf.py, which registers the BitLinear
     layers with Keras;
  3. `import binleaf_alkaid` registers the alkaid handlers for the BitLinear layers. Ordinary-weight checkpoints
     (HGQ2's own classes) go through the same launcher; for them the handlers are never called.
Then the tool runs as __main__ with its own argv (runpy), exactly as `python TOOL.py ARGS...` would run it.
At the end it prints which files `model`, `data` and `binleaf_alkaid` came from and the handlers' counts.
"""
import os
import runpy
import sys

os.environ['KERAS_BACKEND'] = 'jax'   # the tools set this themselves; here it must precede the keras import below
leaf = os.path.abspath(sys.argv[1])   # LEAF_DIR
sys.path.insert(0, os.path.join(leaf, 'jsc150'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import data  # noqa: E402,F401
import model  # noqa: E402,F401
import binleaf_alkaid  # noqa: E402

tool = os.path.abspath(sys.argv[2])
sys.argv = [tool] + sys.argv[3:]
print(f'BINLEAF_PLUGIN tool={tool} model={model.__file__} data={data.__file__} binleaf_alkaid={binleaf_alkaid.__file__}', flush=True)
runpy.run_path(tool, run_name='__main__')
print(f'BINLEAF_PLUGIN_END model={sys.modules["model"].__file__} data={sys.modules["data"].__file__} '
      f'handler={binleaf_alkaid.stats()}', flush=True)
