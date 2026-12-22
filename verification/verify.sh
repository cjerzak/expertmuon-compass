#!/usr/bin/env bash
# Run from any directory. All generated build files live under verification/.lake.
set -euo pipefail
cd "$(dirname "$0")"
export LEAN_NUM_THREADS="${LEAN_NUM_THREADS:-4}"
export PYTHONPATH="$PWD/../src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 JAX_PLATFORMS=cpu JAX_ENABLE_COMPILATION_CACHE=false
python_bin="${PYTHON:-python3}"

# Read the existing Python implementation without updating tracked files.
mkdir -p .lake/build
"$python_bin" jax_bridge/export.py
"$python_bin" jax_bridge/test_trace.py
"$python_bin" jax_bridge/observe.py --live .lake/build/Live.lean

# Ask Lake for ordinary Lean objects. In particular request the olean facet
# of the two precompiled literal/elementary helpers, never the x86 shared library.
lake build Compass \
  +NumLean.Mathlib.Rounding.Approx:olean \
  +NumLean.Mathlib.Rounding.SumTree:olean \
  +NumLean.Mathlib.Rounding.BinaryFormat:olean \
  +NumLean.Scalar.Internal.FastLiterals:olean \
  +NumLean.Scalar.Internal.ElementaryCalls:olean \
  +NumLean.Scalar.Internal.FloatModel:olean \
  +NumLean.Scalar.Internal.HexLiteral:olean \
  +NumLean.Scalar.Real:olean \
  +NumLean.Scalar.ScalarOf:olean \
  +NumLean.Rounding.Internal.IEEE.OfIEEEBinary:olean \
  +NumLean.Rounding.Internal.IEEE.Literals:olean \
  +NumLean.Rounding.Internal.IEEE.Model.Pack:olean \
  +NumLean.Rounding.ElementaryFnLemmas:olean \
  +NumLean.Rounding.ScalarLemmas:olean \
  +Mathlib.Analysis.Real.Pi.Bounds:olean \
  +Mathlib.Tactic.IntervalCases:olean

LEAN_PATH="$(lake env printenv LEAN_PATH)"
export LEAN_PATH
num=.lake/packages/NumLean
lib="$num/.lake/build/lib/lean"
# The pinned package precompiles x86 code for its executable kernels. Elaborate
# these nine downstream IEEE modules as Lean proofs only, in dependency order.
# No source changes, C code, FFI calls, or native evaluations are needed.
for part in \
    Scalar/Float32 Scalar/Complex32 Scalar/Float64 Scalar/Complex64 \
    Rounding/Internal/Float64 Rounding/Internal/Float32 \
    Rounding/Internal/Instances Rounding/ScalarInstances Rounding/Internal/IEEE/OfBits
do
    echo "Elaborating NumLean/$part"
    mkdir -p "$lib/NumLean/$(dirname "$part")"
    lean -Dbackward.do.legacy=false --root="$num" \
        -o "$lib/NumLean/$part.olean" "$num/NumLean/$part.lean"
done

for mod in NumLeanBridge IEEE Coefficients Underflow Observations
do
    echo "Checking $mod"
    lean -DautoImplicit=false -DwarningAsError=true \
        -o ".lake/build/lib/lean/$mod.olean" "$mod.lean"
done

# A backend may legitimately produce other last bits. If the observations
# differ, prove the same bounds against the new words in a separate file.
if ! cmp -s .lake/build/Live.lean Observations.lean; then
    echo "Different CPU output words detected. Checking the live certificates."
    lean -DautoImplicit=false -DwarningAsError=true .lake/build/Live.lean
fi
lean -DautoImplicit=false -DwarningAsError=true Audit.lean
LEAN_NUM_THREADS=2 leanchecker Compass NumLeanBridge IEEE Coefficients Underflow Observations
echo "Lean kernel replay and JAX checks passed."
