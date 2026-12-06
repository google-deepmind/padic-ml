# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Unit tests for PArray and p-adic operations in ops module."""

import itertools
from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np
import padic_ml as pml
from padic_ml import ops

array = pml.array


class OpsTest(absltest.TestCase):
  """Tests for PArray dataclass and p-adic operations."""

  def test_absolute(self):
    # |9|_3 = 3^{-2} = 1/9
    nine = array(jnp.array(9), p=3)
    self.assertAlmostEqual(nine.abs(), 1.0 / 9.0)
    self.assertAlmostEqual(ops.absolute(nine), 1.0 / 9.0)

    # |5|_3 = 3^{-0} = 1
    five = array(jnp.array(5), p=3)
    self.assertAlmostEqual(five.abs(), 1.0)
    self.assertAlmostEqual(ops.absolute(five), 1.0)

    # |0|_3 = 0.0
    zero = array(jnp.array(0), p=3)
    self.assertAlmostEqual(zero.abs(), 0.0)
    self.assertAlmostEqual(ops.absolute(zero), 0.0)

  def test_absolute_dtype_x64(self):
    """|x|_p preserves the input bitwidth instead of upcasting to float64.

    Deliberately runs under `jax.enable_x64(True)`: in JAX's default x32 mode
    float64 is unreachable, so asserting a float32 result would be vacuous.
    """
    with jax.enable_x64(True):
      arr32 = array(jnp.array([9, 0, 5], dtype=jnp.int32), p=3)
      self.assertEqual(ops.absolute(arr32).dtype, jnp.float32)

      arr64 = array(jnp.array([9, 0, 5], dtype=jnp.int64), p=3)
      self.assertEqual(ops.absolute(arr64).dtype, jnp.float64)

  def test_is_padic(self):
    a = array(jnp.array([1, 2]), log_radius=jnp.array([-1.0, -2.0]), p=2)
    np.testing.assert_array_equal(a.is_padic(), jnp.array([False, False]))
    np.testing.assert_array_equal(ops.is_padic(a), jnp.array([False, False]))

    b = array(jnp.array([1, 2]), log_radius=jnp.array([3.0, -jnp.inf]), p=3)
    np.testing.assert_array_equal(b.is_padic(), jnp.array([False, True]))
    np.testing.assert_array_equal(ops.is_padic(b), jnp.array([False, True]))

    # Default log_radius is -inf, so is_padic is True.
    c = array(jnp.array([1, 2]), p=3)
    np.testing.assert_array_equal(c.is_padic(), jnp.array(True))
    np.testing.assert_array_equal(ops.is_padic(c), jnp.array(True))

  def test_add(self):
    # Scalar translation: center translated, log_radius unchanged
    a = array(5, log_radius=-2.0, p=3)
    res_scalar = a + 4
    self.assertEqual(res_scalar.unit, 1)
    self.assertEqual(res_scalar.valuation, 2)
    self.assertEqual(res_scalar.log_radius, -2.0)

    res_scalar_fn = ops.add(a, 4)
    self.assertEqual(res_scalar_fn.unit, 1)
    self.assertEqual(res_scalar_fn.valuation, 2)
    self.assertEqual(res_scalar_fn.log_radius, -2.0)

    # Left scalar addition:
    res_left = 4 + a
    self.assertEqual(res_left.unit, 1)
    self.assertEqual(res_left.valuation, 2)
    self.assertEqual(res_left.log_radius, -2.0)

    # Point + Disk translation:
    b = array(3, log_radius=-jnp.inf, p=3)
    res_point = a + b
    self.assertEqual(res_point.unit, 8)
    self.assertEqual(res_point.valuation, 0)
    self.assertEqual(res_point.log_radius, -2.0)

    # Two positive radii disks should raise NotImplementedError:
    c = array(3, log_radius=-1.0, p=3)
    with self.assertRaises(NotImplementedError):
      _ = a + c
    with self.assertRaises(NotImplementedError):
      ops.add(a, c)

  def test_commutativity(self):
    """Addition is commutative: a+b == b+a in unit, valuation, and log_radius."""
    a = array(5, log_radius=-2.0, p=3)
    b = array(3, log_radius=-jnp.inf, p=3)
    ab = a + b
    ba = b + a
    np.testing.assert_allclose(ab.log_radius, ba.log_radius)
    np.testing.assert_allclose(ab.unit, ba.unit)
    np.testing.assert_allclose(ab.valuation, ba.valuation)

  def test_mul_cross_terms(self):
    """Verify that mul accounts for cross terms in radius."""
    x = array(1, log_radius=-2.0, p=3)
    y = array(1, log_radius=-3.0, p=3)
    f = x * y
    # max(v_1*(-1)+rho_2, v_2*(-1)+rho_1, rho_1 +rho_2) = max(-3,-2,-5) = -2.0
    self.assertAlmostEqual(f.log_radius, -2.0)
    self.assertEqual(f.unit, 1)
    self.assertEqual(f.valuation, 0)

    # Scalar multiplication:
    f_scalar = x * 9  # v_3(9) = 2 -> rho - v = -2 - 2 = -4.0
    self.assertEqual(f_scalar.unit, 1)
    self.assertEqual(f_scalar.valuation, 2)
    self.assertAlmostEqual(f_scalar.log_radius, -4.0)

    f_scalar_left = 9 * x
    self.assertEqual(f_scalar_left.unit, 1)
    self.assertEqual(f_scalar_left.valuation, 2)
    self.assertAlmostEqual(f_scalar_left.log_radius, -4.0)

    # Pre-decomposed Z[1/p] multiplication
    frac_a = array(unit=2, valuation=-3, p=3)  # 2/27
    frac_b = array(unit=5, valuation=2, p=3)  # 45
    prod = frac_a * frac_b
    self.assertEqual(prod.unit, 10)
    self.assertEqual(prod.valuation, -1)
    self.assertTrue(jnp.isneginf(prod.log_radius))

  def test_power(self):
    """Verify that pow accounts for cross terms in radius."""
    # c=1, rho=-2.0
    x = array(1, log_radius=-2.0, p=3)
    f = x**2
    # Correct radius: max(log|2c| + rho, 2*rho) = max(0 - 2, -4) = -2.0
    self.assertAlmostEqual(f.log_radius, -2.0)
    self.assertEqual(f.unit, 1)
    self.assertEqual(f.valuation, 0)

    # Power with non-trivial unit and valuation: 45 = 5 * 3^2
    a = array(45, log_radius=-1.0, p=3)
    a2 = a**2
    self.assertEqual(a2.unit, 25)
    self.assertEqual(a2.valuation, 4)

    a3 = a**3
    self.assertEqual(a3.unit, 125)
    self.assertEqual(a3.valuation, 6)

  def test_zero_edge_cases(self):
    """Verify operations involving exact zeros (u=0, v=0)."""
    zero = array(0, p=3)
    five = array(5, p=3)

    # Zero * Non-zero PArray
    mul_zero = zero * five
    self.assertEqual(mul_zero.unit, 0)
    self.assertEqual(mul_zero.valuation, 0)
    self.assertTrue(jnp.isneginf(mul_zero.log_radius))

    # Non-zero * Scalar 0
    scalar_zero = five * 0
    self.assertEqual(scalar_zero.unit, 0)
    self.assertEqual(scalar_zero.valuation, 0)
    self.assertTrue(jnp.isneginf(scalar_zero.log_radius))

    # Zero + Non-zero PArray
    add_zero = zero + five
    self.assertEqual(add_zero.unit, 5)
    self.assertEqual(add_zero.valuation, 0)

    # Power of zero
    pow_zero = zero**2
    self.assertEqual(pow_zero.unit, 0)
    self.assertEqual(pow_zero.valuation, 0)

  def test_cancellation_cases(self):
    """Verify p-adic cancellation dynamics in addition and multiplication."""
    # --- Addition Cancellation (valuation jumps) ---
    # 1 + 2 = 3 at p=3: valuation jumps from 0 to 1
    a = array(1, p=3)
    b = array(2, p=3)
    sum_ab = a + b
    self.assertEqual(sum_ab.unit, 1)
    self.assertEqual(sum_ab.valuation, 1)

    # 5 + 4 = 9 = 1 * 3^2 at p=3: valuation jumps from 0 to 2
    c = array(5, p=3)
    d = array(4, p=3)
    sum_cd = c + d
    self.assertEqual(sum_cd.unit, 1)
    self.assertEqual(sum_cd.valuation, 2)

    # Complete cancellation to exact 0: 5 + (-5) = 0
    neg_c = array(-5, p=3)
    sum_zero = c + neg_c
    self.assertEqual(sum_zero.unit, 0)
    self.assertEqual(sum_zero.valuation, 0)

    # --- Multiplication: Euclid's lemma guarantees NO cancellation ---
    # (4 * 3^1) * (5 * 3^2) = 20 * 3^3 = 540
    m1 = array(12, p=3)  # u=4, v=1
    m2 = array(45, p=3)  # u=5, v=2
    prod = m1 * m2  # u=20, v=3
    self.assertEqual(prod.unit, 20)
    self.assertEqual(prod.valuation, 3)

  def test_neg_and_sub(self):
    a = array(5, log_radius=-2.0, p=3)
    neg_a = -a
    self.assertEqual(neg_a.unit, -5)
    self.assertEqual(neg_a.valuation, 0)
    self.assertEqual(neg_a.log_radius, -2.0)
    self.assertEqual(ops.neg(a).unit, -5)
    self.assertEqual(ops.neg(a).valuation, 0)

    diff = a - 2
    self.assertEqual(diff.unit, 1)
    self.assertEqual(diff.valuation, 1)
    self.assertEqual(diff.log_radius, -2.0)

    diff_fn = ops.sub(a, 2)
    self.assertEqual(diff_fn.unit, 1)
    self.assertEqual(diff_fn.valuation, 1)
    self.assertEqual(diff_fn.log_radius, -2.0)

  def test_to_expansion(self):
    exp = ops.to_expansion(14, p=3, terms=4)
    self.assertEqual(exp, '...0112')


_INTERIOR_VALUES = (-81, -27, -8, -1, 0, 1, 8, 27, 81)

# Offline-computed (unit, valuation) pairs for _INTERIOR_VALUES per prime.
_EXPECTED_INTERIOR_DECOMPOSITIONS = {
    2: (
        (-81, -27, -1, -1, 0, 1, 1, 27, 81),
        (0, 0, 3, 0, 0, 0, 3, 0, 0),
    ),
    3: (
        (-1, -1, -8, -1, 0, 1, 8, 1, 1),
        (4, 3, 0, 0, 0, 0, 0, 3, 4),
    ),
    5: (_INTERIOR_VALUES, (0,) * 9),
    7: (_INTERIOR_VALUES, (0,) * 9),
}

# Offline-computed (unit, valuation) pairs for
# (info.min, info.min + 1, info.min + 2, info.min // 2, info.max - 1, info.max)
# keyed by (bitwidth, p).
_EXPECTED_ENDPOINT_DECOMPOSITIONS = {
    (32, 2): (
        (-1, -2147483647, -1073741823, -1, 1073741823, 2147483647),
        (31, 0, 1, 30, 1, 0),
    ),
    (32, 3): (
        (
            -2147483648,
            -2147483647,
            -238609294,
            -1073741824,
            238609294,
            2147483647,
        ),
        (0, 0, 2, 0, 2, 0),
    ),
    (32, 5): (
        (
            -2147483648,
            -2147483647,
            -2147483646,
            -1073741824,
            2147483646,
            2147483647,
        ),
        (0, 0, 0, 0, 0, 0),
    ),
    (32, 7): (
        (
            -2147483648,
            -2147483647,
            -306783378,
            -1073741824,
            306783378,
            2147483647,
        ),
        (0, 0, 1, 0, 1, 0),
    ),
    (64, 2): (
        (
            -1,
            -9223372036854775807,
            -4611686018427387903,
            -1,
            4611686018427387903,
            9223372036854775807,
        ),
        (63, 0, 1, 62, 1, 0),
    ),
    (64, 3): (
        (
            -9223372036854775808,
            -9223372036854775807,
            -3074457345618258602,
            -4611686018427387904,
            3074457345618258602,
            9223372036854775807,
        ),
        (0, 0, 1, 0, 1, 0),
    ),
    (64, 5): (
        (
            -9223372036854775808,
            -9223372036854775807,
            -9223372036854775806,
            -4611686018427387904,
            9223372036854775806,
            9223372036854775807,
        ),
        (0, 0, 0, 0, 0, 0),
    ),
    (64, 7): (
        (
            -9223372036854775808,
            -188232082384791343,
            -9223372036854775806,
            -4611686018427387904,
            9223372036854775806,
            188232082384791343,
        ),
        (0, 2, 0, 0, 0, 2),
    ),
}


class DecomposeTest(parameterized.TestCase):
  """Tests for decompose edge cases and fori_loop bound assumptions."""

  def test_max_representable_power_int32(self):
    """Validates the fori_loop bound adapts to int32 dtype."""
    max_v = ops._max_valuation(3, jnp.dtype(jnp.int32))
    val = 3**max_v
    u, v = ops.decompose(jnp.array(val, dtype=jnp.int32), p=3)
    np.testing.assert_array_equal(u, jnp.array(1, dtype=jnp.int32))
    np.testing.assert_array_equal(v, jnp.array(max_v, dtype=jnp.int32))

  def test_max_representable_power_int64(self):
    """Validates fori_loop bound for int64 using jax.enable_x64 context."""
    with jax.enable_x64():
      max_v = ops._max_valuation(3, jnp.dtype(jnp.int64))
      val = 3**max_v
      u, v = ops.decompose(jnp.array(val, dtype=jnp.int64), p=3)
      np.testing.assert_array_equal(u, jnp.array(1, dtype=jnp.int64))
      np.testing.assert_array_equal(v, jnp.array(max_v, dtype=jnp.int64))

  def test_coprime_to_p(self):
    """Value coprime to p should have valuation 0."""
    u, v = ops.decompose(jnp.array(7), p=3)
    np.testing.assert_array_equal(u, jnp.array(7))
    np.testing.assert_array_equal(v, jnp.array(0))

  def test_batch_mixed_valuations(self):
    """Validates vectorized decomposition across varied elements."""
    x = jnp.array([1, 3, 3**5, 0, -(3**3)])
    u, v = ops.decompose(x, p=3)
    np.testing.assert_array_equal(u, jnp.array([1, 1, 1, 0, -1]))
    np.testing.assert_array_equal(v, jnp.array([0, 1, 5, 0, 3]))

  def test_max_valuation_values(self):
    """Verifies _max_valuation returns correct bounds for known cases."""
    # -2^63 is representable in int64, requiring 63 divisions by 2.
    self.assertEqual(ops._max_valuation(2, jnp.dtype(jnp.int64)), 63)
    # -2^31 is representable in int32, requiring 31 divisions by 2.
    self.assertEqual(ops._max_valuation(2, jnp.dtype(jnp.int32)), 31)
    # 3^39 fits in int64; 3^40 does not.
    self.assertEqual(ops._max_valuation(3, jnp.dtype(jnp.int64)), 39)

  @parameterized.product(
      x64=(False, True), p=(2, 3, 5, 7), compiled=(False, True)
  )
  def test_signed_endpoints_and_neighbours(self, x64, p, compiled):
    with jax.enable_x64(x64):
      dtype = jnp.asarray(0).dtype
      info = np.iinfo(dtype)
      values = np.array(
          [
              info.min,
              info.min + 1,
              info.min + 2,
              info.min // 2,
              *_INTERIOR_VALUES,
              info.max - 1,
              info.max,
          ],
          dtype=dtype,
      )
      end_u, end_v = _EXPECTED_ENDPOINT_DECOMPOSITIONS[(info.bits, p)]
      int_u, int_v = _EXPECTED_INTERIOR_DECOMPOSITIONS[p]
      expected_u = [*end_u[:4], *int_u, *end_u[4:]]
      expected_v = [*end_v[:4], *int_v, *end_v[4:]]
      function = lambda x: ops.decompose(x, p)
      if compiled:
        function = jax.jit(function)
      unit, valuation = function(jnp.asarray(values))
      np.testing.assert_array_equal(unit, expected_u)
      np.testing.assert_array_equal(valuation, expected_v)
      self.assertEqual(unit.dtype, dtype)
      self.assertEqual(valuation.dtype, dtype)
      for x, u, v in zip(values, np.asarray(unit), np.asarray(valuation)):
        self.assertEqual(int(u) * p ** int(v), int(x))
        self.assertTrue(int(u) == 0 or int(u) % p != 0)

  @parameterized.product(x64=(False, True), p=(2, 3, 5))
  def test_public_constructor_and_absolute_value(self, x64, p):
    with jax.enable_x64(x64):
      dtype = jnp.asarray(0).dtype
      info = np.iinfo(dtype)
      value = jnp.asarray(info.min, dtype=dtype)
      expected_u, expected_v = (-1, info.bits - 1) if p == 2 else (info.min, 0)
      for constructor in (
          lambda x: pml.array(x, log_radius=-2.0, p=p),
          jax.jit(lambda x: pml.array(x, log_radius=-2.0, p=p)),
      ):
        result = constructor(value)
        self.assertEqual(int(result.unit), expected_u)
        self.assertEqual(int(result.valuation), expected_v)
        self.assertEqual(int(result.center), int(value))
        np.testing.assert_allclose(result.abs(), float(p) ** -expected_v)
        self.assertEqual(float(result.log_radius), -2.0)

  @parameterized.product(x64=(False, True), p=(2, 3))
  def test_batched_and_empty_inputs(self, x64, p):
    with jax.enable_x64(x64):
      dtype = jnp.asarray(0).dtype
      low = jnp.iinfo(dtype).min
      values = jnp.array([[low, 0, 1], [low + 1, -(p**3), p**3]], dtype=dtype)
      direct = ops.decompose(values, p)
      batched = jax.jit(jax.vmap(lambda x: ops.decompose(x, p)))(values)
      for actual, expected in zip(batched, direct):
        np.testing.assert_array_equal(actual, expected)
        self.assertEqual(actual.shape, values.shape)
      for shape in ((0,), (2, 0)):
        result = jax.jit(lambda x: ops.decompose(x, p))(
            jnp.empty(shape, dtype=dtype)
        )
        for component in result:
          self.assertEqual(component.shape, shape)
          self.assertEqual(component.dtype, values.dtype)

  @parameterized.parameters(2, 3, 5, 7)
  def test_every_int8_value_matches_exact_reference(self, p):
    # A deliberately explicit narrow input tests its complete finite domain.
    values = np.arange(-128, 128, dtype=np.int8)
    unit, valuation = jax.jit(lambda x: ops.decompose(x, p))(
        jnp.asarray(values)
    )
    self.assertEqual(unit.dtype, values.dtype)
    self.assertEqual(valuation.dtype, values.dtype)
    # Exact Python-int check: in int8 arithmetic 2**7 wraps to -128, so the
    # wrong decomposition (u, v) = (1, 7) of -128 would pass.
    u, v, x = (np.asarray(a).tolist() for a in (unit, valuation, values))
    self.assertEqual([ui * p**vi for ui, vi in zip(u, v)], x)
    unit, valuation = np.asarray(unit), np.asarray(valuation)
    np.testing.assert_array_equal(valuation >= 0, True)
    np.testing.assert_array_equal(unit[values == 0], 0)
    np.testing.assert_array_equal(valuation[values == 0], 0)
    np.testing.assert_array_equal(unit[values != 0] % p != 0, True)

  def test_x64_enabled_preserves_explicit_int32_dtype(self):
    with jax.enable_x64(True):
      values = jnp.array([-(2**31), 0, 1], dtype=jnp.int32)
      unit, valuation = jax.jit(lambda x: ops.decompose(x, 2))(values)
      self.assertEqual(unit.dtype, values.dtype)
      self.assertEqual(valuation.dtype, values.dtype)
      np.testing.assert_array_equal(unit, [-1, 0, 1])
      np.testing.assert_array_equal(valuation, [31, 0, 0])


class BitwidthTest(parameterized.TestCase):
  """No operation may introduce a 64-bit intermediate for a 32-bit PArray.

  A silent float64 upcast (classically from `jnp.float_`, which is float64
  under x64) stays numerically correct while doubling memory traffic, and f64
  is emulated on TPU. No correctness test would catch it, hence this
  white-box scan of the traced jaxpr.

  These run under `jax.enable_x64(True)` on purpose: in the default x32 mode
  float64 is unreachable, so the assertion would hold vacuously.

  `neg` and `sub` are omitted because they are defined as `mul(a, -1)` and
  `add(a, -b)`, so they are covered transitively. `is_padic` returns bool and
  `to_expansion` is pure Python.
  """

  @parameterized.named_parameters(
      ('absolute', ops.absolute),
      ('mul', lambda x: ops.mul(x, x)),
      ('power', lambda x: ops.power(x, 3)),
  )
  def test_no_64bit_intermediates(self, op_fn):
    with jax.enable_x64(True):
      arr32 = array(jnp.array([9, 0, 5], dtype=jnp.int32), p=3)
      jaxpr = jax.make_jaxpr(op_fn)(arr32)
      eqn_vars = itertools.chain.from_iterable(
          (*eqn.invars, *eqn.outvars) for eqn in jaxpr.jaxpr.eqns
      )
      eqn_dtypes = {v.aval.dtype for v in eqn_vars}
      const_dtypes = {c.dtype for c in jaxpr.consts}
      self.assertEmpty(
          (eqn_dtypes | const_dtypes) & {jnp.float64, jnp.int64},
          f'64-bit types in a 32-bit jaxpr: eqns={eqn_dtypes},'
          f' consts={const_dtypes}',
      )


if __name__ == '__main__':
  absltest.main()
