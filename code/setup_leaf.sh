#!/bin/sh
# Get LEAF at the commit this study used and add the BitLinear code to it.
#
#   sh setup_leaf.sh [TARGET_DIR]        (default: ./LEAF_transformer; the folder must not exist yet)
#
# What it does:
#   1. clones github.com/arianna-cox/LEAF_transformer into TARGET_DIR and checks out the commit below;
#   2. copies binleaf.py (the BitLinear layers) into TARGET_DIR/jsc150/;
#   3. applies leaf_bitlinear.patch (changes jsc150/model.py, jsc150/run_train.py, jsc150/run_test.py).
# LEAF's own files are not part of this repository; they come from LEAF's repository in the first of these.
# LEAF_REPO may point at another copy of the LEAF repository (for example a local mirror).
set -eu

COMMIT=221a55bb4a5cecddb4d69291b8e3f4c706bb7e85
REPO=${LEAF_REPO:-https://github.com/arianna-cox/LEAF_transformer.git}
HERE=$(cd "$(dirname "$0")" && pwd)
TARGET=${1:-LEAF_transformer}

if [ -e "$TARGET" ]; then
  echo "setup_leaf.sh: $TARGET already exists; remove it or give another folder" >&2
  exit 1
fi

git clone --quiet "$REPO" "$TARGET"
git -C "$TARGET" checkout --quiet "$COMMIT"
if [ "$(git -C "$TARGET" rev-parse HEAD)" != "$COMMIT" ]; then
  echo "setup_leaf.sh: could not check out LEAF commit $COMMIT" >&2
  exit 1
fi

cp "$HERE/binleaf.py" "$TARGET/jsc150/binleaf.py"
git -C "$TARGET" apply --check "$HERE/leaf_bitlinear.patch"
git -C "$TARGET" apply "$HERE/leaf_bitlinear.patch"

cat <<EOF
LEAF $COMMIT is in $TARGET, with binleaf.py and leaf_bitlinear.patch applied.

Next (see README.md in the folder of this script, and LEAF's readme.md for the environment and the dataset):
  cd $TARGET
  python3 jsc150/run_train.py -i <data dir> -o <output dir> -n 32 -m LEAF_transformer_bitlinear_beta -d 8 --seed 101
Model names added by the patch:
  LEAF_transformer_bitlinear_beta    BitLinear with beta
  LEAF_transformer_bitlinear         BitLinear without beta
  LEAF_transformer_floor             ordinary weights, at least 1 fraction bit on the attention activations
  LEAF_transformer_bitlinear_floor   BitLinear without beta, same lower bound
LEAF's own LEAF_transformer is the model with ordinary weights.
EOF
