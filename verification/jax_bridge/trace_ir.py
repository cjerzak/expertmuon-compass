"""Read the live, pure part of the public JAX program. No optimizer arithmetic here.

An axis name is inferred only from traces with distinct nonsingleton sizes. We
retrace on fresh shapes, with and without x64. The Lean proofs are polymorphic
in the resulting named axes. This is translation validation of sampled traces,
not a proof that every Python specialization has the same trace.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
import hashlib
import json
import math

import jax
import jax.numpy as jnp
from jax.extend import core
import numpy as np

from expertmuon_compass import jax as implementation


# Strings are exact decimals for the generated Lean model. The trace reader
# checks the bits obtained by rounding the same Python values at each dtype.
NOMINAL = {
    "linear": "3.4445",
    "cubic": "-4.7750",
    "quintic": "2.0315",
    "nsEps": "0.0000001",
    "cosEps": "0.000000000001",
    "scoreEps": "0.000001",
    "floorSq": "0.000000000000000000000000000001",
    "beta": "0.95",
    "decay": "0.01",
}
SHAPE_FACTOR = "0.2"


def require(condition, message):
    if not condition:
        raise ValueError(message)


# Intern nodes, so graph comparison and reuse do not expand shared subgraphs.
@dataclass(frozen=True, eq=False)
class Node:
    op: str
    shape: str
    dtype: str
    args: tuple[Node, ...]
    param: tuple


node = cache(Node)


def topo(roots):
    """Dependency order, with one occurrence per distinct expression."""
    seen = set()

    def visit(x):
        if x not in seen:
            seen.add(x)
            for a in x.args:
                yield from visit(a)
            yield x

    for root in roots:
        yield from visit(root)


def digest(roots):
    """Include dtypes, literal bit patterns, dimension numbers and dataflow."""
    ids = {x: i for i, x in enumerate(topo(roots))}
    body = [[x.op, x.shape, x.dtype, [ids[a] for a in x.args], x.param] for x in ids]
    data = json.dumps([body, [ids[x] for x in roots]], separators=(",", ":"))
    return hashlib.sha256(data.encode()).hexdigest()


def tensors(shape):
    x = jax.ShapeDtypeStruct(shape, jnp.float32)
    mask = jax.ShapeDtypeStruct(shape[:1], jnp.bool_)
    rate = jax.ShapeDtypeStruct((), jnp.float32)
    return x, mask, rate


def packed(g, momentum, weights, active, lr, peak=None):
    """Observe the existing packed Optax step. Rates are scalars, not callables."""
    tx = implementation.expert_muon_compass(lr, peak_lr=peak)
    state = implementation._State(jnp.zeros((), jnp.int32), momentum, None)
    delta, after = tx.update(g, state, weights, active=active)
    return delta, after.momentum


def factors(o, g, active, strength):
    return implementation.compass_factors(o, g, active=active, row_strength=strength)


def orth(source):
    return jax.vmap(implementation._orthogonalize, in_axes=(0, None))(source, 5)


def programs(shape):
    x, mask, rate = tensors(shape)
    inputs = (x, x, x, mask, rate)
    names = ("g", "mom", "params", "active", "lr")
    return {
        "orth": (orth, ("source",), (x,)),
        "factors": (factors, ("o", "g", "active", "strength"), (x, x, mask, rate)),
        "scheduled": (packed, (*names, "peak"), (*inputs, rate)),
        "constant": (packed, names, inputs),
    }


class Reader:
    def __init__(self, shape):
        e, m, n = shape
        require(min(shape) > 1 and len(set(shape)) == 3, "ambiguous witness dimensions")
        self.axes = {1: "1", e: "E", m: "R", n: "C"}
        # Accept a constant only if its bits agree with the indicated decimal
        # at the Jaxpr dtype. The paper constants enter the lifted real model.
        self.literals = {
            "zero": 0,
            "one": 1,
            "shapeScale": float(SHAPE_FACTOR) * math.sqrt(max(m, n)),
            "rows": m,
            **{name: float(value) for name, value in NOMINAL.items()},
        }

    def shape(self, x):
        return "".join(self.axes[int(i)] for i in x.aval.shape)

    def literal(self, v):
        dtype = np.dtype(v.aval.dtype)
        require(
            not self.shape(v) and dtype.name in {"float32", "float64", "int32", "int64"},
            "unexpected literal",
        )
        value = np.asarray(v.val, dtype=dtype)
        require(value.ndim == 0, "array literal")
        bits = value.tobytes()
        names = [
            name
            for name, x in self.literals.items()
            if (dtype.kind == "f" or isinstance(x, int))
            and np.asarray(x, dtype=dtype).tobytes() == bits
        ]
        require(len(names) == 1, f"unknown or ambiguous {dtype} literal {value!r}")
        # Stable across host endianness.
        return node(
            "literal",
            "",
            dtype.name,
            (),
            (names[0], value.astype(dtype.newbyteorder(">")).tobytes().hex()),
        )

    def program(self, closed, names):
        graph = closed.jaxpr
        inputs = tuple(
            node("input", self.shape(v), str(v.aval.dtype), (), (name,))
            for v, name in zip(graph.invars, names, strict=True)
        )
        return self.read(closed, inputs, tuple(range(len(graph.outvars))))

    def read(self, closed, arguments, selected):
        graph = closed.jaxpr
        require(not graph.effects and not graph.constvars, "effects or captured arrays")
        env = dict(zip(graph.invars, arguments, strict=True))
        producers = {out: eq for eq in graph.eqns for out in eq.outvars}

        def get(v):
            if isinstance(v, core.Literal):
                return self.literal(v)
            if v in env:
                return env[v]
            eq = producers[v]
            op, p = eq.primitive.name, eq.params
            shape, dtype = self.shape(v), str(v.aval.dtype)
            require(
                dtype in {"int32", "int64", "float32", "float64", "bool"}, f"unexpected {dtype}"
            )
            args = tuple(get(a) for a in eq.invars)
            attr = ()
            if op == "jit":
                require(not p.get("compiler_options_kvs"), "jit compiler options")
                (result,) = self.read(p["jaxpr"], args, (eq.outvars.index(v),))
                require((result.shape, result.dtype) == (shape, dtype), "jit shape or type")
                env[v] = result
                return result
            if op == "sqrt":
                require(p.get("accuracy") is None, "custom square root accuracy")
            elif op == "mul":
                require(p.get("out_dtype") is None, "custom multiplication dtype")
            elif op == "scan":
                # The unused induction variable may not affect the matrix.
                require(
                    len(args) == len(eq.outvars) == 2
                    and v is eq.outvars[1]
                    and args[0].op == "literal"
                    and args[0].param[0] == "zero"
                    and args[0].dtype in {"int32", "int64"}
                    and args[1].shape == shape
                    and args[1].dtype == dtype == "float32"
                    and p["length"] == 5
                    and not p["reverse"]
                    and p["unroll"] == 1,
                    "unsupported scan signature",
                )
                counter = node("counter", "", args[0].dtype, (), ())
                cell = node("cell", shape, dtype, (), ())
                (body,) = self.read(p["jaxpr"], (counter, cell), (1,))
                require(counter not in set(topo([body])), "index-dependent loop")
                require((body.shape, body.dtype) == (shape, dtype), "scan carry")
                args = (args[1], body)
                attr = (int(p["length"]),)
            elif op == "dot_general":
                dims = tuple(
                    tuple(tuple(map(int, ax)) for ax in pair) for pair in p["dimension_numbers"]
                )
                require(dims == (((2,), (1,)), ((0,), (0,))), "not batch matmul")
                require(
                    p["precision"] == (jax.lax.Precision.HIGHEST,) * 2, "matmul precision changed"
                )
                require(
                    str(p["preferred_element_type"]) == dtype == "float32"
                    and all(x.dtype == dtype for x in args),
                    "matmul dtype",
                )
                attr = dims
            elif op == "transpose":
                attr = tuple(map(int, p["permutation"]))
                require(attr == (0, 2, 1), "unsupported transpose")
            elif op == "broadcast_in_dim":
                attr = tuple(map(int, p["broadcast_dimensions"]))
                require(len(attr) == len(args[0].shape), "broadcast axes")
                require(
                    all(
                        d == "1" or d == shape[i] for d, i in zip(args[0].shape, attr, strict=True)
                    ),
                    "broadcast size",
                )
            elif op == "reduce_sum":
                attr = tuple(map(int, p["axes"]))
                require(attr == tuple(sorted(set(attr))), "unordered reduction axes")
                require("1" not in args[0].shape, "singleton reduction")
            elif op == "convert_element_type":
                src = args[0].dtype
                require(
                    shape == args[0].shape
                    and (
                        (src.startswith("float") and dtype.startswith("float"))
                        or (src.startswith("int") and dtype.startswith(("int", "float")))
                        or (src == "bool" and dtype.startswith("int"))
                    ),
                    f"unsupported cast {src} to {dtype}",
                )
            elif op == "select_n":
                require(len(args) == 3 and args[0].dtype == "bool", "nonboolean select")
            elif op not in {"add", "sub", "neg", "div", "max", "min", "gt", "and"}:
                raise ValueError(f"unsupported live Jaxpr primitive {op}")
            env[v] = node(op, shape, dtype, args, attr)
            return env[v]

        return tuple(get(graph.outvars[i]) for i in selected)


def factor_out(roots, pattern, label, names):
    """Recover calls only by matching the entire standalone graph, including casts.

    Every wildcard is a typed input. Shared variables must be identical nodes.
    This avoids emitting copies of the same proof for calls inside tx.update.
    """
    possible = list(topo(roots))
    binding = {}

    def matches(p, x, env):
        if (p.shape, p.dtype) != (x.shape, x.dtype):
            return False
        if p.op == "input":
            return env.setdefault(p.param[0], x) is x
        return (
            (p.op, p.param) == (x.op, x.param)
            and len(p.args) == len(x.args)
            and all(matches(a, b, env) for a, b in zip(p.args, x.args, strict=True))
        )

    found = []
    for p in pattern:
        candidates = []
        for x in possible:
            env = binding.copy()
            if matches(p, x, env):
                candidates.append((x, env))
        require(len(candidates) == 1, f"{label}: found {len(candidates)} subgraphs")
        x, binding = candidates[0]
        found.append(x)
    require(set(binding) == set(names), f"{label}: missing arguments")
    leaves = tuple(binding[k] for k in names)
    calls = {x: node(label, x.shape, x.dtype, leaves, (i,)) for i, x in enumerate(found)}

    @cache
    def replace(x):
        if x in calls:
            return calls[x]
        return node(x.op, x.shape, x.dtype, tuple(map(replace, x.args)), x.param)

    return tuple(map(replace, roots))


def trace(shape, x64):
    reader = Reader(shape)
    with jax.enable_x64(x64):
        specs = programs(shape)
        graphs = {
            name: reader.program(jax.make_jaxpr(fn)(*args), names)
            for name, (fn, names, args) in specs.items()
        }
    fingerprints = {name: digest(outputs) for name, outputs in graphs.items()}
    for name in ("scheduled", "constant"):
        for part in ("factors", "orth"):
            graphs[name] = factor_out(graphs[name], graphs[part], part, specs[part][1])
    return graphs, fingerprints
