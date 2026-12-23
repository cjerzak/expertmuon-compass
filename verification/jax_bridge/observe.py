"""Run small CPU witnesses and emit proof obligations, never a tolerance-based verdict."""

from __future__ import annotations

import argparse
from collections import defaultdict
from itertools import product
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from trace_ir import factors, packed, require


def cases():
    x = jnp.ones((1, 1, 1), dtype=jnp.float32)
    on = jnp.array([True])
    scale = jnp.asarray(0.125, dtype=jnp.float32)
    yield "step", packed, (x, jnp.zeros_like(x), x, on, scale, 2 * scale)
    wide = jnp.asarray([[[4, 0, 0, 0], [0, 3, 0, 0]]], dtype=jnp.float32)
    for name, m in (("wide", wide), ("tall", wide.swapaxes(-1, -2))):
        yield name, packed, (jnp.zeros_like(m), m, jnp.ones_like(m), on, scale)
    o = jnp.asarray([[3, 4], [3, 4], [3, 4]], dtype=jnp.float32)[..., None]
    g = jnp.asarray([[4, -3], [3, 4], [99, 99]], dtype=jnp.float32)[..., None]
    strength = jnp.asarray(1.0, dtype=jnp.float32)
    yield "gates", factors, (o, g, jnp.array([True, True, False]), strength)
    yield "floor", factors, (x * 2.0**-55, jnp.zeros_like(x), on, strength)
    yield "tiny", factors, (x * 2.0**-80, jnp.zeros_like(x), on, strength)


# The input arrays are the source of both the Lean term and the live call.
# All floating-point inputs have finite, exactly expressible dyadic values.
HERE = Path(__file__).resolve().parent
SAMPLES = HERE.parent / "Compass" / "Jax" / "Samples.lean"
REFERENCE = HERE.parent / "Observations.lean"
MATRICES = {"wide", "tall"}
TOLERANCES = {
    "step": ("0.0000001", "0"),
    "gates": ("0.000000000001", "0.0000001", "0", "0.0000001", "0.0000001", "0"),
    "floor": ("0", "0.00000001"),
    "tiny": ("0", "0"),
}


def lean_literal(x):
    if isinstance(x, (list, tuple)):
        return "![" + ", ".join(lean_literal(a) for a in x) + "]"
    if isinstance(x, bool):
        return str(x).lower()
    p, q = float(x).as_integer_ratio()
    return str(p) if q == 1 else f"({p} / {q})"


def emit_input(x):
    data = np.asarray(x)
    if data.ndim == 3:
        if np.all(data == data.flat[0]):
            return f"(fun _ => Matrix.of fun _ _ => {lean_literal(data.flat[0])})"
        return f"(fun e => Matrix.of fun i j => {lean_literal(data.tolist())} e i j)"
    if data.ndim == 1:
        return lean_literal(data.tolist())
    require(data.ndim == 0, "unexpected argument")
    return lean_literal(data.item())


def samples():
    lines = [
        "module",
        "",
        "public import Compass.Jax.Generated",
        "",
        "/-! Exact input values of the small CPU checks, emitted by jax_bridge/observe.py. -/",
        "",
        "@[expose] public section",
        "noncomputable section",
        "namespace Compass.Jax.Samples",
    ]
    for name, fn, args in cases():
        e, m, n = args[0].shape
        inputs = list(map(emit_input, args))
        if fn is packed:
            op = "packed"
            if len(args) == 6:
                inputs = inputs[:-1] + [f"(scheduledStrength {inputs[-2]} {inputs[-1]})"]
            else:
                require(len(args) == 5, "unexpected rate inputs")
                inputs.append("constantStrength")
        else:
            require(fn is factors, "unknown sample")
            op = "factors"
        lines.extend(
            [
                "",
                f"def {name} := {op} (E := Fin {e}) (m := {m}) (n := {n}) (nominal {m} {n})",
                *["  " + a for a in inputs],
            ]
        )
    return "\n".join(lines) + "\n\nend Compass.Jax.Samples\n"


def matrix_proofs(records):
    """Group complete output matrices, preserving correlations among words."""
    lines = []
    for (name, side), outputs in records.items():
        for index, words in enumerate(sorted(outputs)):
            rows = [", ".join(f"0x{w:08x}" for w in row) for row in words]
            matrix = ";\n      ".join(rows)
            m, n = len(words), len(words[0])
            transpose = "Matrix.transpose_apply, " if name == "tall" else ""
            target = (
                "centerDelta, applied, Matrix.add_apply, Matrix.of_apply"
                if side == 1
                else "centerBuffer"
            )
            lines.extend(
                [
                    f"theorem observed_{name}_{side}_{index} :",
                    f"    let data : Matrix (Fin {m}) (Fin {n}) UInt32 :=",
                    f"      !![{matrix}]",
                    f"    ObservedMatrix data ({name}.{side} 0) 0.0000002 := by",
                    "  intro data",
                    f"  apply certify_matrix data {name}_{side}",
                    "  · intro i j",
                    "    fin_cases i <;> fin_cases j <;> norm_num [data, FiniteWord, UInt32.toNat_ofNat]",
                    "  · simp only [frob_sq, Fin.sum_univ_succ, Matrix.sub_apply, decoded, Matrix.of_apply]",
                    f"    simp only [{transpose}Matrix.smul_apply, {target}]",
                    "    norm_num [data, tile, NumLean.Float32.Lemmas.toReal_ofBits,",
                    "      bitsValue32, UInt32.toNat_ofNat]",
                    "",
                ]
            )
    return lines


def obligations():
    outputs = defaultdict(set)
    matrices = defaultdict(set)
    paths = {}
    pairs = set()
    count = 0
    for x64, jit in product((False, True), repeat=2):
        with jax.enable_x64(x64):
            for name, fn, args in cases():
                result = (jax.jit(fn) if jit else fn)(*args)
                require(len(result) == 2, "unexpected result structure")
                pos = 0
                for side, array in enumerate(result, 1):
                    a = np.asarray(array)
                    expected = args[0].shape if fn is packed else args[0].shape[:1]
                    require(
                        a.shape == expected and a.dtype == np.float32 and np.isfinite(a).all(),
                        f"{name} needs finite binary32 output of shape {expected}",
                    )
                    if name in MATRICES:
                        require(len(a) == 1 and fn is packed, "expected one packed matrix")
                        matrices[name, side].add(
                            tuple(tuple(map(int, row)) for row in a[0].view(np.uint32))
                        )
                        count += a.size
                        continue
                    if name == "gates" and side == 1:
                        pairs.add(tuple(map(int, a.view(np.uint32)[:2])))
                    for indices in np.ndindex(a.shape):
                        expr = f"{name}.{side} " + " ".join(map(str, indices))
                        key = (name, pos)
                        require(paths.setdefault(key, expr) == expr, "result ordering changed")
                        outputs[key].add(int(a.view(np.uint32)[indices]))
                        count += 1
                        pos += 1
                if name not in MATRICES:
                    require(pos == len(TOLERANCES[name]), "missing observations")
    require(set(matrices) == set(product(MATRICES, (1, 2))), "missing matrix observations")
    print(f"Observed {count} CPU outputs with jit and x64 on and off.")
    lines = [
        "module",
        "",
        "public import Underflow",
        "public import Compass.Jax.Rectangular",
        "",
        "/-! Generated by jax_bridge/observe.py. Each distinct output word has its own proof. -/",
        "",
        "public section",
        "namespace Compass.Jax.Samples",
        "open Compass.Rounding NumLean",
        "open scoped Matrix.Norms.Frobenius",
        "",
    ]
    lines.extend(matrix_proofs(matrices))
    for (name, i), words in outputs.items():
        for word in sorted(words):
            bits = f"0x{word:08x}"
            if name == "tiny" and i == 1:
                lines.extend(
                    [
                        f"theorem observed_tiny_gap_{word:08x} :",
                        f"    Observed {bits} 1 0 ∧ 0.999 < |toReal (Float32.ofBits {bits}) - tiny.2 0| := by",
                        f"  apply tiny_gap {bits}",
                        "  · norm_num [FiniteWord, UInt32.toNat_ofNat]",
                        "  · norm_num [bitsValue32, UInt32.toNat_ofNat]",
                        "",
                    ]
                )
                continue
            lines.extend(
                [
                    f"theorem observed_{name}_{i}_{word:08x} :",
                    f"    Observed {bits} ({paths[name, i]}) {TOLERANCES[name][i]} := by",
                    f"  apply certify {bits} {name}_{i}",
                    "  · norm_num [FiniteWord, UInt32.toNat_ofNat]",
                    "  · norm_num [bitsValue32, UInt32.toNat_ofNat, abs_le]",
                    "",
                ]
            )
    for a, b in sorted(pairs):
        lines.extend(
            [
                f"theorem observed_mean_{a:08x}_{b:08x} :",
                f"    let avg := (toReal (Float32.ofBits 0x{a:08x}) + toReal (Float32.ofBits 0x{b:08x})) / 2",
                "    avg ≠ 1 ∧ |avg - 1| < 0.0000001 := by",
                "  norm_num [NumLean.Float32.Lemmas.toReal_ofBits, bitsValue32, UInt32.toNat_ofNat]",
                "",
            ]
        )
    return "\n".join(lines) + "end Compass.Jax.Samples\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--write", action="store_true", help="update checked-in samples and CPU reference proofs"
    )
    group.add_argument(
        "--live",
        type=Path,
        help="emit proofs for the current backend, allowing different rounded bits",
    )
    args = parser.parse_args()
    require(jax.default_backend() == "cpu", "set JAX_PLATFORMS=cpu for these witnesses")
    data = samples()
    code = obligations()
    if args.write:
        SAMPLES.write_text(data, encoding="utf-8")
        REFERENCE.write_text(code, encoding="utf-8")
        return
    require(SAMPLES.read_text(encoding="utf-8") == data, "sample inputs changed")
    if args.live:
        args.live.write_text(code, encoding="utf-8")
    else:
        require(
            REFERENCE.read_text(encoding="utf-8") == code,
            "observed words differ from the reference CPU",
        )


if __name__ == "__main__":
    main()
