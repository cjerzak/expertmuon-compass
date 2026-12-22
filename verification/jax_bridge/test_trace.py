"""Regression and rejection tests for the Jaxpr boundary and the live kernel."""

from __future__ import annotations

import unittest

import jax
import jax.numpy as jnp
import numpy as np

from export import Emit, program_code
from trace_ir import Reader, digest, factor_out, factors, packed, programs, tensors, topo, trace

SHAPE = (2, 3, 5)


class ReaderTests(unittest.TestCase):
    def read_one(self, fn):
        x, _, _ = tensors(SHAPE)
        return Reader(SHAPE).program(jax.make_jaxpr(fn)(x), ("x",))

    def test_reject_ambiguous_witnesses(self):
        for shape in ((2, 3, 3), (2, 2, 3), (2, 1, 3)):
            with self.subTest(shape=shape), self.assertRaisesRegex(ValueError, "ambiguous"):
                Reader(shape)

    def test_reject_unmodeled_live_code(self):
        with self.assertRaisesRegex(ValueError, "unsupported live .*sin"):
            self.read_one(jnp.sin)
        with self.assertRaisesRegex(ValueError, "literal"):
            self.read_one(lambda x: x * 3.4446)
        with self.assertRaisesRegex(ValueError, "not batch matmul|matmul precision"):
            self.read_one(lambda x: jnp.matmul(x, x.swapaxes(1, 2), precision="default"))
        captured = jnp.arange(np.prod(SHAPE), dtype=jnp.float32).reshape(SHAPE)
        with self.assertRaisesRegex(ValueError, "captured arrays"):
            self.read_one(lambda x: x + captured)

    def test_unused_pure_code_does_not_affect_outputs(self):
        def with_dead_code(x):
            jnp.sin(x)
            return x

        self.assertEqual(self.read_one(with_dead_code), self.read_one(lambda x: x))

    def test_iteration_count_and_counter_independence(self):
        with self.assertRaisesRegex(ValueError, "scan signature"):
            self.read_one(lambda x: jax.lax.fori_loop(0, 4, lambda _, y: y + 1.0, x))
        with self.assertRaisesRegex(ValueError, "index-dependent"):
            self.read_one(lambda x: jax.lax.fori_loop(0, 5, lambda i, y: y + i, x))

    def test_reject_partial_or_inconsistent_calls(self):
        pattern = self.read_one(lambda x: x + x)
        x, _, _ = tensors(SHAPE)
        mismatch = Reader(SHAPE).program(jax.make_jaxpr(lambda x, y: x + y)(x, x), ("x", "y"))
        with self.assertRaisesRegex(ValueError, "0 subgraphs"):
            factor_out(mismatch, pattern, "double", ("x",))
        graphs, _ = trace(SHAPE, False)
        with self.assertRaisesRegex(ValueError, "0 subgraphs"):
            factor_out(graphs["constant"], graphs["orth"], "orth", ("source",))

    def test_digest_detects_sign_and_output_order(self):
        fn, names, args = programs(SHAPE)["constant"]
        reader = Reader(SHAPE)
        original = reader.program(jax.make_jaxpr(fn)(*args), names)

        def flipped(*inputs):
            delta, mom = fn(*inputs)
            return -delta, mom

        changed = reader.program(jax.make_jaxpr(flipped)(*args), names)
        self.assertNotEqual(digest(original), digest(changed))
        self.assertNotEqual(digest(original), digest(original[::-1]))

    def test_boolean_select_order(self):
        self.assertEqual(Emit.element("select_n", ["b", "x", "y"]), "if b then y else x")

    def test_precision_and_orientation(self):
        low, digests = trace(SHAPE, False)
        high, high_digests = trace(SHAPE, True)
        self.assertNotEqual(digests["factors"], high_digests["factors"])
        self.assertEqual(program_code(low, False), program_code(high, False))
        for graphs, dtype in ((low, "float32"), (high, "float64")):
            family, radius = graphs["factors"]
            self.assertEqual((family.dtype, radius.dtype), ("float32", "float32"))
            means = [a.dtype for a in topo([family]) if a.op == "div" and not a.shape]
            self.assertEqual(means, [dtype, dtype])
            self.assertEqual({a.dtype for a in topo([radius]) if a.op == "reduce_sum"}, {"float32"})
        tall, _ = trace((2, 5, 3), False)
        for graphs, expected in ((low, "ERC"), (tall, "ECR")):
            (loop,) = (a for a in topo(graphs["orth"]) if a.op == "scan")
            self.assertEqual(loop.shape, expected)


class KernelTests(unittest.TestCase):
    """These checks call the existing implementation. No reference optimizer."""

    def test_eager_and_compiled_masks_and_shapes(self):
        compiled = jax.jit(packed)
        for x64 in (False, True):
            with jax.enable_x64(x64):
                rate = jnp.asarray(0.125, dtype=jnp.float32)
                for shape in ((3, 2, 5), (3, 5, 2), (3, 3, 3), (3, 1, 1)):
                    x = jnp.arange(np.prod(shape), dtype=jnp.float32).reshape(shape) / 16
                    g = x.at[0].set(0.0)
                    m = x + 1
                    p = x - 1
                    for mask, peak in (
                        ([True, False, True], None),
                        ([False] * 3, 2 * rate),
                        ([True] * 3, 2 * rate),
                    ):
                        with self.subTest(x64=x64, shape=shape, active=mask):
                            active = np.asarray(mask)
                            args = g, m, p, jnp.asarray(active), rate, peak
                            eager = packed(*args)
                            jit = compiled(*args)
                            for a, b in zip(eager, jit, strict=True):
                                self.assertEqual(a.dtype, jnp.float32)
                                self.assertEqual(b.dtype, jnp.float32)
                                self.assertTrue(np.isfinite(a).all() and np.isfinite(b).all())
                                np.testing.assert_allclose(a, b, atol=3e-6, rtol=3e-5)
                            for delta, after in (eager, jit):
                                np.testing.assert_array_equal(delta[~active], 0)
                                np.testing.assert_array_equal(after[~active], m[~active])
                                if mask[0]:
                                    # An active expert can have zero gradient and nonzero momentum.
                                    self.assertTrue(np.any(after[0] != m[0]))
                                    self.assertTrue(np.any(delta[0] != 0))

    def test_rate_and_all_inactive(self):
        x = jnp.ones(SHAPE, dtype=jnp.float32)
        off = jnp.zeros(2, dtype=jnp.bool_)
        on = ~off
        rate = jnp.asarray(0.125, dtype=jnp.float32)
        for f in (factors, jax.jit(factors)):
            for value in f(x, x, off, rate):
                np.testing.assert_array_equal(value, 1)
        for f in (packed, jax.jit(packed)):
            delta, mom = f(x, x, x, on, 0 * rate)
            np.testing.assert_array_equal(delta, 0)
            self.assertTrue(np.all(mom != x))
            constant = f(x, x, x, on, rate)
            peak = f(x, x, x, on, rate, rate)
            for a, b in zip(constant, peak, strict=True):
                np.testing.assert_allclose(a, b, atol=1e-7)


if __name__ == "__main__":
    unittest.main()
