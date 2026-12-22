# Lean verification of ExpertMuon Compass

This directory checks the mathematical claims in the manuscript and connects them to the existing [JAX implementation](../src/expertmuon_compass/jax.py) and [shared reductions](../src/expertmuon_compass/_core.py). It contains no additional optimizer backend and adds no dependencies to the Python package.

Lean proves the main perturbation theorem, all three supporting lemmas, and the five-step rectangular Newton–Schulz proposition. It also proves that the **real interpretation** of the exported packed JAX step agrees with the mathematics. Separate proofs check conditional roundoff bounds and specific CPU output words.

Start with [Results and implications for the paper](RESULTS.md) for the improved constants, a counterexample concerning singular-value spacing, and the limits of floating-point claims. [The generated Lean code](Compass/Jax/Generated.lean) is a short, readable view of the traced computation.

## Run the checks

Use Git, Bash, Lean's `elan` toolchain manager with `lake` on your path, and a CPU build of Python 3.13. The first run downloads dependencies. From the repository root, run

```bash
cd verification
python3.13 -m venv .venv
.venv/bin/python -m pip install -r jax_bridge/requirements.txt
lake exe cache get
PYTHON="$PWD/.venv/bin/python" ./verify.sh
```

The expected final line is `Lean kernel replay and JAX checks passed.` The checks write build products and live proof obligations under `verification/.lake/`. They leave the checked-in traces and certificates intact. To build the mathematical development and check the committed real trace without running Python or building the IEEE proofs, use `lake build Compass` from this directory.

The pinned [Lean toolchain](lean-toolchain) is 4.37.0-rc2. The [Lake manifest](lake-manifest.json) fixes mathlib, [SciLean](https://github.com/scilean/SciLean/tree/ed6cc845fc5fcc94f4c592868ea86fea4f94b2c3) and SciLean's [NumLean dependency](https://github.com/scilean/NumLean/tree/1163ea8676ec5d88cf1b14af1abc073c6ff6801c). The [CPU requirements](jax_bridge/requirements.txt) pin JAX, jaxlib, NumPy and Optax. The reference run used Python 3.13.12 on macOS arm64.

## Guide to the proofs

| Phase | Main statements | Source |
| --- | --- | --- |
| 1 · Scalars and geometry | Positive factors, mean one, inactive clamps, row energy, direction, singular-value ratios, attenuation under nonpositive alignment | [Factors](Compass/Factors.lean), [GateMean](Compass/GateMean.lean), [Rows](Compass/Rows.lean), [Geometry](Compass/Geometry.lean) |
| 2 · Perturbations | The three lemmas on normalization, the radius map and regularized cosine. `Compass.paper_bound` gives the theorem as printed | [Scores](Compass/Scores.lean), [Radius](Compass/Radius.lean), [Stability](Compass/Stability.lean) |
| 3 · Improved bounds | Sharp radius constants, the quintic's invariant interval, positivity, derivative bounds and iteration sensitivity | [Sharpness](Compass/Sharpness.lean), [AboveFloor](Compass/AboveFloor.lean), [AboveFloorSharp](Compass/AboveFloorSharp.lean), [Polynomial](Compass/Polynomial.lean), [IterateSlope](Compass/IterateSlope.lean) |
| 4 · Matrices | `Compass.NS.five`, the sharper `tight_bound`, optimality and the gradient-to-update estimate | [NewtonSchulz](Compass/NewtonSchulz.lean), [TightBound](Compass/TightBound.lean), [Optimal](Compass/Optimal.lean), [Gradient](Compass/Gradient.lean) |
| 5 · Existing JAX kernel | `Compass.Jax.packed_nominal`, `packed_stability`, `packed_residual`, IEEE error bounds and CPU certificates | [Packed](Compass/Jax/Packed.lean), [Stability](Compass/Jax/Stability.lean), [Residual](Compass/Jax/Residual.lean), [NumLeanBridge](NumLeanBridge.lean), [IEEE](IEEE.lean), [Observations](Observations.lean) |

[Compass.lean](Compass.lean) imports the real development. [Audit.lean](Audit.lean) inspects every project declaration in the imported modules, rejects unsafe declarations and dependencies on axioms outside `propext`, `Classical.choice` and `Quot.sound`, and requires the headline theorems and CPU certificates. This includes detection of proof placeholders. The theorem count includes auxiliary results. [verify.sh](verify.sh) also uses `leanchecker` to replay the project modules in Lean's kernel against their imports.

The pinned NumLean package normally precompiles native code that uses x86-specific compiler options and instructions. The verification script requests Lean objects and elaborates nine NumLean dependencies in order, avoiding those native kernels on arm64. The mathematical proofs use SciLean's SVD and NumLean's rounding theorems and bit decoders. No dependency source patches or native computation shortcuts are required.

## Where the JAX proof begins and ends

1. [trace_ir.py](jax_bridge/trace_ir.py) calls `jax.make_jaxpr` on `compass_factors`, the batched `_orthogonalize`, and `expert_muon_compass(...).update` with and without a peak rate. It follows the dataflow to the factors, additive update and momentum. It checks live primitives, literal bits, named axes, the five-step scan, the absence of counter dependence, and the precision and axes of each matrix product. Standalone calls are recovered only by matching their typed subgraphs inside the full step.
2. [export.py](jax_bridge/export.py) lifts the supported graph to real numbers. Floating casts become identities, counts become exact numbers, reductions become finite sums, and the nominal decimal constants are used. The actual binary32 polynomial words are retained separately. The batch, output and input axes are abstracted from witnesses with distinct nonsingleton dimensions. [traces.json](jax_bridge/traces.json) records the versions and fingerprints of the live typed graphs before the real interpretation.
3. The exporter checks four programs on ten shapes with x64 off and on, for **80 traces**. Six shapes cover both orientations of the paper's three distinct expert sizes, with abstract inputs to avoid allocating large arrays. Lean proves the resulting definitions for arbitrary finite dimensions under the stated hypotheses. The sampled traces check the axis generalization. The Python exporter and JAX tracing machinery remain trusted for the connection to the Python source.
4. [test_trace.py](jax_bridge/test_trace.py) exercises graph rejection, fingerprints, precision modes, masks, square and singleton dimensions, eager and JIT calls. [observe.py](jax_bridge/observe.py) runs six concrete CPU inputs in all four JIT and x64 combinations, checking **176 output entries**. It emits Lean inputs from the same arrays and Lean statements for the observed finite words. Duplicate observations share a proof. If live CPU words differ, the script checks the live statements under the same tolerances in `.lake/build/Live.lean`.

The traced scope is one packed, nonempty FP32 leaf of shape `[experts, out, in]` with an explicit Boolean mask, FP32 momentum and parameters, scalar rate, default Muon Nesterov momentum 0.95, five steps, output axis −2, both Compass factors, and weight decay 0.01. The rate is constant or supplied with a positive peak. The row strength is clipped to [0, 1]. The mask can be empty. An average over active experts requires at least one active expert. Active counts must be representable when interpreting the finite execution.

Both modes perform row reductions in FP32. With x64 enabled, JAX converts the matrix dot products and norms to FP64 for family scoring and normalization, then returns FP32 factors. The real proof abstracts those conversions. The finite results depend on their own explicit assumptions or particular observed words.

This scope excludes callable schedules and step-count evolution, arbitrary pytrees, the separate shared-matrix and NorMuon paths, other dtypes, distributed collectives, training trajectories, PyTorch and GPU execution. No proof here establishes correctness of Python, the trace translator, XLA lowering, hardware arithmetic, or all floating-point executions.

## Updating the evidence

Normal checks fail on changes to the generated real program, graph fingerprints, package versions or sample inputs. Inspect the reported differences before accepting an intentional change. To regenerate artifacts from this checkout after review, run from `verification/`

```bash
export PYTHONPATH="$PWD/../src"
export JAX_PLATFORMS=cpu JAX_ENABLE_COMPILATION_CACHE=false
.venv/bin/python jax_bridge/export.py --write
.venv/bin/python jax_bridge/observe.py --write
git diff -- Compass/Jax/Generated.lean Compass/Jax/Samples.lean Observations.lean jax_bridge/traces.json
PYTHON="$PWD/.venv/bin/python" ./verify.sh
```

The two `--write` commands only refresh the corresponding artifacts. An updated graph still has to satisfy the Lean proofs. A different platform's last bits can be checked without replacing the reference CPU observations.
