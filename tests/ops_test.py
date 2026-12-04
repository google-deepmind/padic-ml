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
import math

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np
import padic_ml as pml
from padic_ml import ops


class OpsTest(absltest.TestCase):
  """Tests for PArray dataclass and p-adic operations."""

  def test_absolute(self):
    # |9|_3 = 3^{-2} = 1/9
    nine = pml.array(9, p=3)
    self.assertAlmostEqual(ops.absolute(nine), 1.0 / 9.0)

    # |5|_3 = 3^{-0} = 1
    five = pml.array(5, p=3)
    self.assertAlmostEqual(ops.absolute(five), 1.0)

    # |0|_3 = 0.0
    zero = pml.array(0, p=3)
    self.assertAlmostEqual(ops.absolute(zero), 0.0)

    # |2/27|_3 = 3^3 = 27
    frac = pml.array(unit=2, valuation=-3, p=3)
    self.assertAlmostEqual(ops.absolute(frac), 27.0)

  def test_absolute_is_disk_seminorm(self):
    """ops.absolute(D(c, r)) = max(|c|_p, r) across integer storage widths."""

    def check(x, expected):
      for result in (ops.absolute(x), abs(x)):
        self.assertEqual(result.dtype, jnp.float32)
        np.testing.assert_allclose(result, expected, rtol=1e-6)

    for dtype in INT_DTYPES:
      with self.subTest(dtype=jnp.dtype(dtype).name):
        # p=3: D(0, 1) has seminorm 1 while its center norm is 0;
        # D(1, 1) = D(0, 1) has the same seminorm; in D(9, 1/3) the radius
        # dominates |9|_3 = 1/9, in D(9, 1/81) the center does; an exact point
        # gives |c|_p; the truncated zero D(0, 1/9) reports its bound 1/9.
        check(
            pml.array(
                jnp.asarray([0, 1, 9, 9, 5, 0], dtype=dtype),
                log_radius=[0.0, 0.0, -1.0, -4.0, -jnp.inf, -2.0],
                p=3,
            ),
            [1.0, 1.0, 1 / 3, 1 / 9, 1.0, 1 / 9],
        )
        # Negative valuations with radii: D(1/3, 9) gives 9, D(2/27, 1)
        # gives 27.
        check(
            pml.array(
                unit=jnp.asarray([1, 2], dtype=dtype),
                valuation=[-1, -3],
                log_radius=[2.0, 0.0],
                p=3,
            ),
            [9.0, 27.0],
        )
        # A radius that is not a power of p: the seminorm is the supremum over
        # C_p, so D(0, 1/2) gives 1/2.
        check(pml.array(jnp.asarray(0, dtype=dtype), radius=0.5, p=3), 0.5)
        # A NaN log_radius propagates, and +inf gives inf.
        check(
            pml.array(
                jnp.asarray([1, 1], dtype=dtype),
                log_radius=[jnp.nan, jnp.inf],
                p=3,
            ),
            [jnp.nan, jnp.inf],
        )

  def test_ispadic(self):
    a = pml.array([1, 2], log_radius=[-1.0, -2.0], p=2)
    np.testing.assert_array_equal(ops.ispadic(a), jnp.array([False, False]))

    b = pml.array([1, 2], log_radius=[3.0, -jnp.inf], p=3)
    np.testing.assert_array_equal(ops.ispadic(b), jnp.array([False, True]))

    # Default log_radius is -inf, so ispadic is True.
    c = pml.array([1, 2], p=3)
    np.testing.assert_array_equal(ops.ispadic(c), jnp.array(True))

  def test_add(self):
    # Scalar translation: center translated, log_radius unchanged
    a = pml.array(5, log_radius=-2.0, p=3)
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
    b = pml.array(3, log_radius=-jnp.inf, p=3)
    res_point = a + b
    self.assertEqual(res_point.unit, 8)
    self.assertEqual(res_point.valuation, 0)
    self.assertEqual(res_point.log_radius, -2.0)

  def test_add_mismatched_primes_raises(self):
    with self.assertRaises(ValueError):
      _ = pml.array(5, p=3) + pml.array(3, p=5)

  def test_add_and_subtract_disk_identities(self):
    with self.subTest('positive_radius_disks'):
      # D(5, 1/9) + D(3, 1/3) = D(8, 1/3) at p = 3.
      a = pml.array(5, log_radius=-2.0, p=3)
      c = pml.array(3, log_radius=-1.0, p=3)
      for res in (a + c, ops.add(a, c)):
        np.testing.assert_array_equal(res.unit, 8)
        np.testing.assert_array_equal(res.valuation, 0)
        np.testing.assert_array_equal(res.log_radius, -1.0)

    with self.subTest('negative_valuation_disks'):
      # D(1/3, 1/9) + D(2/3, 1/27) = D(1, 1/9) at p = 3.
      total = pml.array(unit=1, valuation=-1, log_radius=-2.0, p=3) + pml.array(
          unit=2, valuation=-1, log_radius=-3.0, p=3
      )
      np.testing.assert_array_equal(total.unit, 1)
      np.testing.assert_array_equal(total.valuation, 0)
      np.testing.assert_array_equal(total.log_radius, -2.0)

    with self.subTest('negative_valuation_and_int'):
      # 2/27 + 1 = 29/27 at p = 3.
      frac = pml.array(unit=2, valuation=-3, p=3) + 1
      np.testing.assert_array_equal(frac.unit, 29)
      np.testing.assert_array_equal(frac.valuation, -3)
      self.assertTrue(ops.ispadic(frac))

    with self.subTest('identical_disk_subtraction'):
      # Independent disk subtraction D(1, 1/3) - D(1, 1/3) = D(0, 1/3).
      disk = pml.array(1, log_radius=-1.0, p=3)
      diff = disk - disk
      np.testing.assert_array_equal(diff.unit, 0)
      np.testing.assert_array_equal(diff.valuation, 0)
      np.testing.assert_array_equal(diff.log_radius, -1.0)
      self.assertFalse(ops.ispadic(diff))

  def test_add_zero_operand_defers_valuation(self):
    # 3**40 exceeds int32, so adding 0 (stored with valuation 0) to 3**40 must
    # not rescale 3**40 down to valuation 0.
    high = pml.array(unit=jnp.int32(1), valuation=jnp.int32(40), p=3)
    for log_r in (-jnp.inf, -2.0):
      with self.subTest(log_radius=log_r):
        zero = pml.array(jnp.int32(0), log_radius=log_r, p=3)
        for res in (zero + high, high + zero):
          np.testing.assert_array_equal(res.unit, 1)
          np.testing.assert_array_equal(res.valuation, 40)
          np.testing.assert_array_equal(res.log_radius, log_r)

  def test_add_large_valuation_gap_widens_disk(self):
    with self.subTest('int32_gap_beyond_k'):
      # In int32 at p = 3 (K = 19), 3**20 overflows int32 to a negative value.
      # Here ops.add drops the 3**20 term modulo 3**19 and widens the radius to
      # 3**-19.
      one = pml.array(jnp.int32(1), p=3)
      high = pml.array(unit=jnp.int32(1), valuation=jnp.int32(20), p=3)
      for res in (one + high, high + one):
        np.testing.assert_array_equal(res.unit, 1)
        np.testing.assert_array_equal(res.valuation, 0)
        np.testing.assert_array_equal(res.log_radius, -19.0)

    with self.subTest('int8_gap_above_dtype_max'):
      # In int8, the valuation gap 100 - (-50) = 150 overflows int8 to -106.
      # Here ops.add clamps the gap before shifting, dropping the 3**100 term
      # and widening log_radius to -(-50 + 4) = 46.
      pos_v = pml.array(unit=jnp.int8(1), valuation=jnp.int8(100), p=3)
      neg_v = pml.array(unit=jnp.int8(2), valuation=jnp.int8(-50), p=3)
      for res in (pos_v + neg_v, neg_v + pos_v):
        np.testing.assert_array_equal(res.unit, 2)
        np.testing.assert_array_equal(res.valuation, -50)
        np.testing.assert_array_equal(res.log_radius, 46.0)

  def test_add_batched_mixed_points_and_disks(self):
    # Tests four batched cases: disk + disk, point + point, exact zero + disk,
    # and point + disk (7 + D(2, 1/3) = D(1 * 3**2, 1/3)).
    a = pml.array(
        [5, 1, 0, 7], log_radius=[-2.0, -jnp.inf, -jnp.inf, -jnp.inf], p=3
    )
    b = pml.array([2, 2, 4, 2], log_radius=[-1.0, -jnp.inf, -3.0, -1.0], p=3)

    res = ops.add(a, b)

    np.testing.assert_array_equal(res.unit, [7, 1, 4, 1])
    np.testing.assert_array_equal(res.valuation, [0, 1, 0, 2])
    np.testing.assert_array_equal(res.log_radius, [-1.0, -jnp.inf, -3.0, -1.0])

  def test_add_and_subtract_broadcast_shapes(self):
    col = pml.array([[1], [5]], log_radius=[[-1.0], [-jnp.inf]], p=3)
    row = pml.array([2, 3, 4], log_radius=[-2.0, -jnp.inf, -1.0], p=3)

    with self.subTest(op='add'):
      added = col + row
      self.assertEqual(added.shape, (2, 3))
      np.testing.assert_array_equal(added.unit, [[1, 4, 5], [7, 8, 1]])
      np.testing.assert_array_equal(added.valuation, [[1, 0, 0], [0, 0, 2]])
      np.testing.assert_array_equal(
          added.log_radius, [[-1.0, -1.0, -1.0], [-2.0, -jnp.inf, -1.0]]
      )

    with self.subTest(op='subtract'):
      diff = col - row
      self.assertEqual(diff.shape, (2, 3))
      np.testing.assert_array_equal(diff.unit, [[-1, -2, -1], [1, 2, 1]])
      np.testing.assert_array_equal(diff.valuation, [[0, 0, 1], [1, 0, 0]])
      np.testing.assert_array_equal(
          diff.log_radius, [[-1.0, -1.0, -1.0], [-2.0, -jnp.inf, -1.0]]
      )

  def test_commutativity(self):
    """Addition is commutative: a+b == b+a in unit, valuation, and log_radius."""
    a = pml.array(5, log_radius=-2.0, p=3)
    b = pml.array(3, log_radius=-jnp.inf, p=3)
    ab = a + b
    ba = b + a
    np.testing.assert_allclose(ab.log_radius, ba.log_radius)
    np.testing.assert_allclose(ab.unit, ba.unit)
    np.testing.assert_allclose(ab.valuation, ba.valuation)

  def test_multiply_cross_terms(self):
    """Verify that multiply accounts for cross terms in radius."""
    x = pml.array(1, log_radius=-2.0, p=3)
    y = pml.array(1, log_radius=-3.0, p=3)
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
    frac_a = pml.array(unit=2, valuation=-3, p=3)  # 2/27
    frac_b = pml.array(unit=5, valuation=2, p=3)  # 45
    prod = frac_a * frac_b
    self.assertEqual(prod.unit, 10)
    self.assertEqual(prod.valuation, -1)
    self.assertTrue(jnp.isneginf(prod.log_radius))

  def test_multiply_exact_by_whole_line(self):
    # Log radius +inf is the whole line K, -inf an exact value.
    line = pml.array(0, log_radius=jnp.inf, p=3)
    zero = pml.array(0, p=3)
    nine = pml.array(9, p=3)
    for a, b in ((zero, line), (line, zero)):
      # 0 K = {0}: the exact zero.
      f = a * b
      self.assertEqual(f.unit, 0)
      np.testing.assert_array_equal(f.log_radius, -np.inf)
    for a, b in ((nine, line), (line, nine)):
      # 9 K = K: radius |9|_3 * inf = inf.
      f = a * b
      np.testing.assert_array_equal(f.log_radius, np.inf)
    # matmul takes the same radius rule: [0, 9] @ [K, 1] = 0 K + 9 = 9 exact.
    row = pml.array(jnp.asarray([[0, 9]]), p=3)
    column = pml.array(
        jnp.asarray([[0], [1]]), log_radius=[[jnp.inf], [-jnp.inf]], p=3
    )
    f = ops.matmul(row, column)
    np.testing.assert_array_equal(f.unit, [[1]])
    np.testing.assert_array_equal(f.valuation, [[2]])
    np.testing.assert_array_equal(f.log_radius, [[-np.inf]])
    # A finite-radius disk times the whole line is the whole line even when its
    # center is 0 (3**-1 * inf = inf).
    f = pml.array(0, log_radius=-1.0, p=3) * line
    np.testing.assert_array_equal(f.log_radius, np.inf)

  def test_power(self):
    """Verify that pow accounts for cross terms in radius."""
    # c=1, rho=-2.0
    x = pml.array(1, log_radius=-2.0, p=3)
    f = x**2
    # Correct radius: max(log|2c| + rho, 2*rho) = max(0 - 2, -4) = -2.0
    self.assertAlmostEqual(f.log_radius, -2.0)
    self.assertEqual(f.unit, 1)
    self.assertEqual(f.valuation, 0)

    # Power with non-trivial unit and valuation: 45 = 5 * 3^2
    a = pml.array(45, log_radius=-1.0, p=3)
    a2 = a**2
    self.assertEqual(a2.unit, 25)
    self.assertEqual(a2.valuation, 4)

    a3 = a**3
    self.assertEqual(a3.unit, 125)
    self.assertEqual(a3.valuation, 6)

    # Radius of the cube of a ball. The distance from an arbitrary point to
    # the center is |(1 + t)**3 - 1|_3 = |3t + 3t**2 + t**3|_3. If
    # |t|_3 <= 1/9, it is determined by the term with maximum norm
    # |3t|_3 = 1/27, so log_radius is -3. (Note the dependence on the
    # coefficient 3 from the binomial expansion.)
    cube = pml.array(1, log_radius=-2.0, p=3) ** 3
    self.assertEqual(cube.unit, 1)
    self.assertAlmostEqual(cube.log_radius, -3.0)

  def test_power_edge_exponents(self):
    x = pml.array(5, log_radius=-1.0, p=3)

    one = x**0
    self.assertEqual(one.unit, 1)
    self.assertEqual(one.valuation, 0)
    np.testing.assert_array_equal(one.log_radius, -np.inf)

    same = x**1
    self.assertEqual(same.unit, 5)
    self.assertEqual(same.log_radius, -1.0)

    nan_disk = pml.array(5, log_radius=jnp.nan, p=3)
    self.assertTrue(jnp.isnan((nan_disk**1).log_radius))

    with self.assertRaises(ValueError):
      _ = x**-1

  def test_zero_edge_cases(self):
    """Verify operations involving exact zeros (u=0, v=0)."""
    zero = pml.array(0, p=3)
    five = pml.array(5, p=3)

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
    a = pml.array(1, p=3)
    b = pml.array(2, p=3)
    sum_ab = a + b
    self.assertEqual(sum_ab.unit, 1)
    self.assertEqual(sum_ab.valuation, 1)

    # 5 + 4 = 9 = 1 * 3^2 at p=3: valuation jumps from 0 to 2
    c = pml.array(5, p=3)
    d = pml.array(4, p=3)
    sum_cd = c + d
    self.assertEqual(sum_cd.unit, 1)
    self.assertEqual(sum_cd.valuation, 2)

    # Complete cancellation to exact 0: 5 + (-5) = 0
    neg_c = pml.array(-5, p=3)
    sum_zero = c + neg_c
    self.assertEqual(sum_zero.unit, 0)
    self.assertEqual(sum_zero.valuation, 0)

    # --- Multiplication: Euclid's lemma guarantees NO cancellation ---
    # (4 * 3^1) * (5 * 3^2) = 20 * 3^3 = 540
    m1 = pml.array(12, p=3)  # u=4, v=1
    m2 = pml.array(45, p=3)  # u=5, v=2
    prod = m1 * m2  # u=20, v=3
    self.assertEqual(prod.unit, 20)
    self.assertEqual(prod.valuation, 3)

  def test_negative_and_subtract(self):
    a = pml.array(5, log_radius=-2.0, p=3)
    neg_a = -a
    self.assertEqual(neg_a.unit, -5)
    self.assertEqual(neg_a.valuation, 0)
    self.assertEqual(neg_a.log_radius, -2.0)
    self.assertEqual(ops.negative(a).unit, -5)
    self.assertEqual(ops.negative(a).valuation, 0)

    diff = a - 2
    self.assertEqual(diff.unit, 1)
    self.assertEqual(diff.valuation, 1)
    self.assertEqual(diff.log_radius, -2.0)

    diff_fn = ops.subtract(a, 2)
    self.assertEqual(diff_fn.unit, 1)
    self.assertEqual(diff_fn.valuation, 1)
    self.assertEqual(diff_fn.log_radius, -2.0)

  def test_to_expansion(self):
    exp = ops.to_expansion(14, p=3, terms=4)
    self.assertEqual(exp, '...0112')


# Integer dtypes available in this run, as in JAX's own test suite: int64 only
# under JAX_ENABLE_X64=1. The widest is the default; the narrower ones check
# that width is preserved rather than promoted.
INT_DTYPES = tuple(
    d
    for d in (jnp.int8, jnp.int16, jnp.int32, jnp.int64)
    if jax.dtypes.canonicalize_dtype(d) == jnp.dtype(d)
)
# Value tests run at the default widths (int32, and int64 under x64); limit
# tests run at the narrowest and widest dtypes.
_DEFAULT_DTYPES = (
    (jnp.int32, jnp.int64) if jax.config.jax_enable_x64 else (jnp.int32,)
)
_BOUND_DTYPES = (
    jnp.int8,
    jnp.int64 if jax.config.jax_enable_x64 else jnp.int32,
)


class IntOperandTest(parameterized.TestCase):
  """A Python int operand takes the dtype of the PArray, as in JAX."""

  @parameterized.parameters(*INT_DTYPES)
  def test_python_int_operand_keeps_dtype(self, dtype):
    x = pml.array(jnp.asarray(5, dtype=dtype), p=3)
    cases = (
        ('add_right', lambda: x + 4),
        ('add_left', lambda: 4 + x),
        ('sub_right', lambda: x - 2),
        ('sub_left', lambda: 2 - x),
        ('mul_right', lambda: x * 2),
        ('mul_left', lambda: 2 * x),
        ('neg', lambda: -x),
        ('mul_power_of_p', lambda: x * 9),
    )
    for name, call in cases:
      with self.subTest(op=name):
        result = call()
        self.assertEqual(result.unit.dtype, dtype)
        self.assertEqual(result.valuation.dtype, dtype)
        self.assertEqual(result.log_radius.dtype, jnp.float32)

  @parameterized.named_parameters(
      ('add_right', lambda a, b: a + b),
      ('add_left', lambda a, b: b + a),
      ('sub_right', lambda a, b: a - b),
      ('sub_left', lambda a, b: b - a),
      ('mul_right', lambda a, b: a * b),
      ('mul_left', lambda a, b: b * a),
  )
  def test_python_int_operand_beyond_dtype_raises(self, op):
    # Converting 1000 and 2**20 to int8 without checking would wrap them to -24
    # and 0.
    x = pml.array(jnp.asarray(5, dtype=jnp.int8), p=3)
    for big in (128, -129, 1000, 2**20):
      with self.subTest(big=big), self.assertRaises(OverflowError):
        op(x, big)

  @parameterized.named_parameters(
      ('python_int', False),
      ('int8_array', True),
  )
  def test_subtract_dtype_minimum_does_not_wrap(self, as_array):
    # In int8, -(-128) wraps to -128 in integer arithmetic and +128 overflows
    # int8 as a Python int; negating after decomposition gives +1 * 2**7.
    zero = pml.array(jnp.asarray(0, dtype=jnp.int8), p=2)
    subtrahend = jnp.int8(-128) if as_array else -128

    diff = zero - subtrahend

    self.assertEqual(diff.dtype, jnp.int8)
    np.testing.assert_array_equal(diff.unit, 1)
    np.testing.assert_array_equal(diff.valuation, 7)
    np.testing.assert_array_equal(diff.log_radius, -np.inf)

  @parameterized.named_parameters(
      ('rsub_operator', lambda x: 2 - x, -1, 1, -2.0),
      ('sub_operator_control', lambda x: x - 2, 1, 1, -2.0),
      ('ops_add', lambda x: ops.add(4, x), 1, 2, -2.0),
      ('ops_multiply', lambda x: ops.multiply(9, x), 5, 2, -4.0),
      ('ops_subtract', lambda x: ops.subtract(14, x), 1, 2, -2.0),
      ('ops_subtract_control', lambda x: ops.subtract(x, 14), -1, 2, -2.0),
  )
  def test_int_first_operands(self, op, unit, valuation, log_radius):
    x = pml.array(jnp.asarray(5, dtype=jnp.int8), log_radius=-2.0, p=3)

    result = op(x)

    self.assertEqual(result.dtype, jnp.int8)
    np.testing.assert_array_equal(result.unit, unit)
    np.testing.assert_array_equal(result.valuation, valuation)
    np.testing.assert_array_equal(result.log_radius, log_radius)

  @parameterized.named_parameters(
      ('add_arrays', lambda: ops.add(jnp.array([1, 2]), jnp.array([3, 4]))),
      ('multiply_ints', lambda: ops.multiply(1, 2)),
      ('subtract_ints', lambda: ops.subtract(1, 2)),
  )
  def test_both_int_operands_raise(self, call):
    with self.assertRaises(ValueError):
      call()

  @parameterized.named_parameters(
      # Decomposed in int8 (K = 4 digits for p = 3), 100 would reduce to
      # D(19, 3**-4).
      dict(
          testcase_name='add_reduces_in_narrow',
          p=3,
          dtype=jnp.int16,
          op=lambda x, y: x + y,
          x_center=0,
          y_center=100,
          expected=100,
      ),
      dict(
          testcase_name='radd_reduces_in_narrow',
          p=3,
          dtype=jnp.int16,
          op=lambda x, y: y + x,
          x_center=0,
          y_center=100,
          expected=100,
      ),
      dict(
          testcase_name='sub_reduces_in_narrow',
          p=3,
          dtype=jnp.int16,
          op=lambda x, y: x - y,
          x_center=0,
          y_center=100,
          expected=-100,
      ),
      dict(
          testcase_name='rsub_reduces_in_narrow',
          p=3,
          dtype=jnp.int16,
          op=lambda x, y: y - x,
          x_center=0,
          y_center=100,
          expected=100,
      ),
      dict(
          testcase_name='mul_reduces_in_narrow',
          p=3,
          dtype=jnp.int16,
          op=lambda x, y: x * y,
          x_center=1,
          y_center=100,
          expected=100,
      ),
      # No base-131 digit fits in int8, so converting 1 to a PArray at int8
      # raises ValueError.
      dict(
          testcase_name='add_no_narrow_digit',
          p=131,
          dtype=jnp.int32,
          op=lambda x, y: x + y,
          x_center=0,
          y_center=1,
          expected=1,
      ),
      dict(
          testcase_name='mul_no_narrow_digit',
          p=131,
          dtype=jnp.int32,
          op=lambda x, y: y * x,
          x_center=1,
          y_center=1,
          expected=1,
      ),
  )
  def test_narrower_int_array_operand_widens(
      self, p, dtype, op, x_center, y_center, expected
  ):
    x = pml.array(jnp.asarray(x_center, dtype=dtype), p=p)

    result = op(x, jnp.int8(y_center))

    self.assertEqual(result.dtype, dtype)
    np.testing.assert_array_equal(result.center, expected)
    np.testing.assert_array_equal(result.log_radius, -np.inf)

  def test_mixed_dtype_parray_operands_widen_to_common_dtype(self):
    narrow = pml.array(jnp.int8(5), log_radius=-2.0, p=3)
    wide = pml.array(jnp.int16(100), log_radius=-3.0, p=3)
    cases = (
        ('add', lambda: ops.add(narrow, wide), 35, 1, -2.0),
        ('multiply', lambda: ops.multiply(narrow, wide), 500, 0, -2.0),
        ('subtract', lambda: ops.subtract(wide, narrow), 95, 0, -2.0),
    )
    for name, call, unit, valuation, log_radius in cases:
      with self.subTest(op=name):
        result = call()
        self.assertEqual(result.dtype, jnp.int16)
        self.assertEqual(result.valuation.dtype, jnp.int16)
        np.testing.assert_array_equal(result.unit, unit)
        np.testing.assert_array_equal(result.valuation, valuation)
        np.testing.assert_array_equal(result.log_radius, log_radius)

  def test_weak_int_beyond_narrow_dtype_truncates_not_wraps(self):
    # In int8 at p = 3 (K = 4, M = 81, B = 80), oversized weakly typed integer
    # tracers (such as Python ints passed to jax.jit) decompose at their wider
    # width and reduce modulo 81 with widened log_radius instead of wrapping.
    pa8 = pml.array(jnp.asarray(5, dtype=jnp.int8), p=3)
    zero8 = pml.array(jnp.asarray(0, dtype=jnp.int8), p=3)

    # 200 == 38 (mod 81), -200 == 43 (mod 81), 600 = 200 * 3**1 -> (38, 1, -5),
    # 243 = 1 * 3**5 and -243 = -1 * 3**5 fit in int8 exactly.
    cases = (
        ('add_pos_jit', lambda: jax.jit(ops.add)(pa8, 200), 43, 0, -4.0),
        (
            'add_pos_operator_jit',
            lambda: jax.jit(lambda a, b: a + b)(pa8, 200),
            43,
            0,
            -4.0,
        ),
        ('add_pos_left_jit', lambda: jax.jit(ops.add)(200, pa8), 43, 0, -4.0),
        (
            'add_pos_weak_array',
            lambda: ops.add(pa8, jnp.asarray(200)),
            43,
            0,
            -4.0,
        ),
        (
            'add_pos_exact_pow',
            lambda: jax.jit(ops.add)(zero8, 243),
            1,
            5,
            -np.inf,
        ),
        (
            'add_pos_nonzero_val_reduced',
            lambda: jax.jit(ops.add)(zero8, 600),
            38,
            1,
            -5.0,
        ),
        ('add_neg_jit', lambda: jax.jit(ops.add)(pa8, -200), 16, 1, -4.0),
        (
            'add_neg_weak_array',
            lambda: ops.add(pa8, jnp.asarray(-200)),
            16,
            1,
            -4.0,
        ),
        (
            'add_neg_exact_pow',
            lambda: jax.jit(ops.add)(zero8, -243),
            -1,
            5,
            -np.inf,
        ),
        ('mul_pos_jit', lambda: jax.jit(ops.multiply)(pa8, 200), 28, 0, -4.0),
        (
            'mul_pos_left_jit',
            lambda: jax.jit(ops.multiply)(200, pa8),
            28,
            0,
            -4.0,
        ),
        (
            'mul_pos_exact_pow',
            lambda: jax.jit(ops.multiply)(pa8, 243),
            5,
            5,
            -np.inf,
        ),
        ('mul_neg_jit', lambda: jax.jit(ops.multiply)(pa8, -200), 53, 0, -4.0),
        (
            'mul_neg_exact_pow',
            lambda: jax.jit(ops.multiply)(pa8, -243),
            -5,
            5,
            -np.inf,
        ),
        ('sub_pos_jit', lambda: jax.jit(ops.subtract)(pa8, 200), -11, 1, -4.0),
        (
            'sub_pos_left_jit',
            lambda: jax.jit(ops.subtract)(200, pa8),
            11,
            1,
            -4.0,
        ),
        (
            'sub_pos_exact_pow',
            lambda: jax.jit(ops.subtract)(zero8, 243),
            -1,
            5,
            -np.inf,
        ),
        ('sub_neg_jit', lambda: jax.jit(ops.subtract)(pa8, -200), -38, 0, -4.0),
        (
            'sub_neg_exact_pow',
            lambda: jax.jit(ops.subtract)(zero8, -243),
            1,
            5,
            -np.inf,
        ),
    )
    for name, call, unit, valuation, log_radius in cases:
      with self.subTest(case=name):
        got = call()
        self.assertEqual(got.dtype, jnp.int8)
        self.assertEqual(got.valuation.dtype, jnp.int8)
        np.testing.assert_array_equal(got.unit, jnp.int8(unit))
        np.testing.assert_array_equal(got.valuation, jnp.int8(valuation))
        np.testing.assert_array_equal(got.log_radius, jnp.float32(log_radius))

  @parameterized.named_parameters(
      ('python_bool', lambda: True),
      ('bool', lambda: jnp.bool_(True)),
      ('bool_array', lambda: jnp.array([True, False])),
      ('uint8', lambda: jnp.uint8(1)),
      ('uint16_array', lambda: jnp.array([1, 2], dtype=jnp.uint16)),
      ('host_int64_array', lambda: np.array([2**40])),
  )
  def test_non_signed_or_host_array_operand_raises(self, make_operand):
    # Python bool is rejected in _coerce_parrays; non-signed and host arrays
    # fail jt.Int type checking before any widening.
    x = pml.array(jnp.asarray(0, dtype=jnp.int16), p=3)
    operand = make_operand()
    for name, op in (
        ('add', ops.add),
        ('multiply', ops.multiply),
        ('subtract', ops.subtract),
    ):
      with self.subTest(op=name), self.assertRaises(TypeError):
        op(x, operand)


# Every public op, with a case for each static branch. JitTest runs each entry
# under jax.jit and jax.vmap, checks that the results match eager, and checks
# that every traced dtype is x.dtype, float32, or bool.
_OP_CASES = (
    ('array', lambda x: pml.array(x.center, log_radius=x.log_radius, p=x.p)),
    (
        'array_unit_valuation',
        lambda x: pml.array(
            unit=x.unit, valuation=x.valuation, log_radius=x.log_radius, p=x.p
        ),
    ),
    ('absolute', ops.absolute),
    ('ispadic', ops.ispadic),
    ('add', lambda x: x + x),
    ('add_int', lambda x: x + 4),
    ('subtract', lambda x: x - x),
    ('subtract_int', lambda x: x - 2),
    ('rsubtract_int', lambda x: 2 - x),
    ('multiply', lambda x: x * x),
    ('multiply_int', lambda x: x * -1),
    ('negative', lambda x: -x),
    ('power_0', lambda x: x**0),
    ('power_1', lambda x: x**1),
    ('power_2', lambda x: x**2),
    ('power_3', lambda x: x**3),
    # The cases below act on trailing axes only, so that vmap over the
    # leading axis gives the same result as the unbatched call.
    ('sum', lambda x: ops.sum(ops.stack([x, x, -x], axis=-1), axis=-1)),
    (
        'sum_keepdims',
        lambda x: ops.sum(ops.stack([x, x], axis=-1), axis=-1, keepdims=True),
    ),
    (
        'sum_multi_axis',
        lambda x: ops.sum(ops.stack([x, x], axis=-1)[..., None], axis=(-2, -1)),
    ),
    ('sum_size_1_axis', lambda x: ops.sum(x[..., None], axis=-1)),
    ('sum_no_axes', lambda x: ops.sum(x, axis=())),
    (
        'matmul',
        lambda x: ops.matmul(
            ops.stack([x, x], axis=-1)[..., None, :],
            ops.stack([x, -x], axis=-1)[..., :, None],
        ),
    ),
    (
        'matmul_int',
        lambda x: ops.stack([x, x], axis=-1) @ jnp.asarray([1, 2], x.dtype),
    ),
    (
        'rmatmul_int',
        lambda x: jnp.asarray([1, 2], x.dtype)
        @ ops.stack([x, x], axis=-1)[..., None],
    ),
    ('where', lambda x: ops.where(x.unit > 1, x, -x)),
    ('where_int', lambda x: ops.where(x.unit > 0, x, 7)),
    (
        'concatenate',
        lambda x: ops.concatenate([x[..., None], -x[..., None]], axis=-1),
    ),
    ('stack', lambda x: ops.stack([x, -x], axis=-1)),
    ('reshape', lambda x: ops.reshape(x, (*x.shape, 1))),
    ('reshape_method', lambda x: x.reshape(*x.shape, 1, 1)),
    (
        'transpose',
        lambda x: ops.transpose(
            ops.stack([x, -x], axis=-1)[..., None],
            (*range(x.ndim), x.ndim + 1, x.ndim),
        ),
    ),
    ('transpose_none', ops.transpose),
)


def _traced_dtypes(jaxpr) -> set[np.dtype]:
  """Dtypes of constants and equation operands, including nested jaxprs."""
  # Skips Python scalars passed into JAX's own jitted functions (e.g.
  # `jnp.remainder`): weakly typed scalars of the default int or float dtype,
  # which take the other operand's dtype.
  python_scalar = {jnp.asarray(0).dtype, jnp.asarray(0.0).dtype}
  dtypes = {c.dtype for c in jaxpr.consts}
  for eqn in jaxpr.jaxpr.eqns:
    dtypes.update(v.aval.dtype for v in eqn.outvars)
    dtypes.update(
        v.aval.dtype
        for v in eqn.invars
        if not (
            v.aval.weak_type
            and not v.aval.shape
            and v.aval.dtype in python_scalar
        )
    )
    for param in eqn.params.values():
      for sub in param if isinstance(param, tuple) else (param,):
        if hasattr(sub, 'jaxpr'):
          dtypes |= _traced_dtypes(sub)
  return dtypes


class JitTest(parameterized.TestCase):
  """Every public op runs under `jit` and `vmap` and preserves operand dtypes.

  Models built from these ops must compile, batch, and avoid silent dtype
  promotions (such as float64 or int32 intermediates from narrower inputs) to
  run efficiently on accelerators. `_OP_CASES` lists one case per op and static
  branch.
  """

  @parameterized.named_parameters(*_OP_CASES)
  def test_jit_and_vmap_match_eager_and_keep_dtypes(self, op_fn):
    # The last element carries a NaN log_radius (valuation overflow) so that its
    # propagation is checked under both transforms; assert_array_equal treats
    # NaNs in the same position as equal.
    for dtype in INT_DTYPES:
      x = pml.array(
          jnp.array([9, 0, 5, 1], dtype=dtype),
          log_radius=[-2.0, -jnp.inf, -1.0, jnp.nan],
          p=3,
      )
      expected = op_fn(x)
      # Every op that returns a disk or a seminorm propagates the NaN element
      # to every output entry computed from it.
      if isinstance(expected, pml.PArray):
        self.assertTrue(jnp.all(jnp.isnan(expected.log_radius[-1])))
      elif isinstance(expected, jax.Array) and jnp.issubdtype(
          expected.dtype, jnp.floating
      ):
        self.assertTrue(jnp.all(jnp.isnan(expected[-1])))
      for transformed in (jax.jit(op_fn), jax.jit(jax.vmap(op_fn))):
        actual = transformed(x)
        self.assertEqual(
            jax.tree.structure(actual), jax.tree.structure(expected)
        )
        for got, want in zip(
            jax.tree.leaves(actual), jax.tree.leaves(expected)
        ):
          self.assertEqual(got.dtype, want.dtype)
          np.testing.assert_array_equal(got, want)

      allowed = {x.dtype, x.log_radius.dtype, jnp.dtype(bool)}
      for fn in (op_fn, jax.vmap(op_fn)):
        self.assertContainsSubset(
            _traced_dtypes(jax.make_jaxpr(fn)(x)), allowed
        )


# Hand-derived (digits, bound) tables so limit tests do not query pml.pinfo as
# their own oracle.
_INT8_DIGITS_AND_BOUND = {
    2: (7, 127),
    3: (4, 80),
    13: (1, 12),
}
_P3_DIGITS = {
    jnp.int8: 4,
    jnp.int16: 9,
    jnp.int32: 19,
    jnp.int64: 39,
}


class DtypeLimitsTest(parameterized.TestCase):
  """Tests unit reduction and radius widening outside pinfo bounds [-B, B]."""

  @parameterized.product(dtype=INT_DTYPES, p=(2, 3, 13))
  def test_multiply_at_bound(self, dtype, p):
    # Exact Python-int reference for unit pairs whose product leaves [-B, B].
    # Across (2, 3, 13) and INT_DTYPES, this covers K = 1 (p = 13 in int8),
    # even K, odd K, and p = 2 (where 2**K exceeds iinfo.max).
    k = pml.pinfo(p, dtype).digits
    modulus = p**k
    bound = modulus - 1

    # Coprime units adjacent to bound and near p**K / 2 exercise carries
    # across the p**(K // 2) half-width split.
    near_bound = bound - (2 if p == 2 else 1)
    half_modulus = modulus // 2 + 1
    if half_modulus % p == 0:
      half_modulus += 1
    pairs = (
        (bound, bound),
        (bound, -bound),
        (-bound, -bound),
        (bound, near_bound),
        (near_bound, near_bound),
        (half_modulus, half_modulus),
    )

    a, b = (
        pml.array(unit=jnp.asarray(col, dtype=dtype), valuation=0, p=p)
        for col in zip(*pairs)
    )
    result = a * b

    self.assertEqual(result.dtype, dtype)
    self.assertEqual(
        np.asarray(result.unit).tolist(), [x * y % modulus for x, y in pairs]
    )
    np.testing.assert_array_equal(result.valuation, 0)
    np.testing.assert_array_equal(result.log_radius, -k)

  @parameterized.parameters(*INT_DTYPES)
  def test_square_radius_covers_binomial_expansion_and_unit_reduction(
      self, dtype
  ):
    # D(B, r)**2 has center B**2 == 1 (mod 3**K), so unit reduction contributes
    # radius 3**-K while the binomial expansion contributes
    # max(|2B|_3 * r, r**2) = r. At r = 3**-(K + 5), 3**-K dominates; at
    # r = 1/3, the binomial radius dominates.
    k = _P3_DIGITS[dtype]
    unit = jnp.asarray(3**k - 1, dtype=dtype)

    # Negative control: in fixed-width arithmetic, B * B overflows dtype to an
    # integer that is not congruent to 1 modulo 3**K.
    self.assertNotEqual(int(unit * unit) % 3**k, 1)

    for log_radius, expected in ((-(k + 5), -k), (-1, -1)):
      x = pml.array(unit, log_radius=log_radius, p=3)
      for square in (x * x, x**2):
        self.assertEqual(square.dtype, dtype)
        self.assertEqual(square.unit, 1)
        self.assertEqual(square.valuation, 0)
        self.assertEqual(square.log_radius, expected)

  @parameterized.parameters(*INT_DTYPES)
  def test_cube_unit_reduction_and_valuation_overflow(self, dtype):
    # D(B, r)**3 at p = 3 has B**3 == B (mod 3**K), so unit reduction
    # contributes log_radius -K while the binomial expansion contributes
    # max(log_r - 1, 2 * log_r - 1, 3 * log_r) from v_3(comb(3, 1)) = 1.
    k = _P3_DIGITS[dtype]
    bound = 3**k - 1
    u_bound = jnp.asarray(bound, dtype=dtype)
    u_near = jnp.asarray(bound - 1, dtype=dtype)

    # Negative controls: fixed-width cubing wraps to wrong residues mod 3**K.
    self.assertNotEqual(int(u_bound * u_bound * u_bound) % 3**k, bound)
    self.assertNotEqual(int(u_near * u_near * u_near) % 3**k, bound - 7)

    with self.subTest('bound_cube_radii'):
      for log_radius, expected in ((-(k + 5), -k), (-1, -2.0)):
        cube = pml.array(u_bound, log_radius=log_radius, p=3) ** 3
        self.assertEqual(cube.dtype, dtype)
        np.testing.assert_array_equal(cube.unit, bound)
        np.testing.assert_array_equal(cube.valuation, 0)
        np.testing.assert_array_equal(cube.log_radius, expected)

    with self.subTest('accumulator_unit_reduction'):
      # (B - 1)**2 == 4 (mod 3**K), and 4 * (B - 1) exceeds B as well, reducing
      # in the odd-bit multiply to (-2)**3 == B - 7 (mod 3**K).
      cube_near = pml.array(u_near, log_radius=-(k + 5), p=3) ** 3
      self.assertEqual(cube_near.dtype, dtype)
      np.testing.assert_array_equal(cube_near.unit, bound - 7)
      np.testing.assert_array_equal(cube_near.valuation, 0)
      np.testing.assert_array_equal(cube_near.log_radius, -k)

    with self.subTest('valuation_overflow'):
      # 2 * (max // 2) fits in dtype, so high**2 stays exact, while
      # 3 * (max // 2) overflows in the odd-bit multiply and sets NaN.
      half_max = jnp.iinfo(dtype).max // 2
      v_half = jnp.asarray(half_max, dtype=dtype)
      self.assertLess(int(v_half + v_half + v_half), 0)

      high = pml.array(unit=jnp.asarray(1, dtype=dtype), valuation=v_half, p=3)
      square = high**2
      np.testing.assert_array_equal(square.unit, 1)
      np.testing.assert_array_equal(square.valuation, 2 * half_max)
      np.testing.assert_array_equal(square.log_radius, -np.inf)

      cube_overflow = high**3
      self.assertEqual(cube_overflow.dtype, dtype)
      self.assertTrue(jnp.isnan(cube_overflow.log_radius))
      self.assertTrue(jnp.isnan(ops.absolute(cube_overflow)))

  @parameterized.parameters(2, 3, 13)
  def test_every_int8_product(self, p):
    # Exhaustive check of all 256 x 256 int8 pairs against Python ints across
    # odd K = 7 (p = 2), even K = 4 (p = 3), and single-digit K = 1 (p = 13).
    k, bound = _INT8_DIGITS_AND_BOUND[p]
    values = np.arange(-128, 128, dtype=np.int8)
    grid_x, grid_y = np.meshgrid(values, values, indexing='ij')

    product = ops.multiply(
        pml.array(jnp.asarray(grid_x), p=p),
        pml.array(jnp.asarray(grid_y), p=p),
    )
    self.assertEqual(product.dtype, jnp.int8)

    # For x * y = ref_u * p**ref_v with ref_u coprime to p (or 0), the result is
    # exact when |ref_u| <= B, and otherwise has radius p**-(ref_v + K) with
    # unit congruent to ref_u modulo p**K.
    columns = (
        grid_x,
        grid_y,
        product.unit,
        product.valuation,
        product.log_radius,
    )
    failures = []
    for x, y, u, v, log_r in zip(
        *(np.asarray(c).ravel().tolist() for c in columns)
    ):
      ref_u, ref_v = x * y, 0
      while ref_u != 0 and ref_u % p == 0:
        ref_u, ref_v = ref_u // p, ref_v + 1
      if abs(ref_u) <= bound:
        ok = (u, v, log_r) == (ref_u, ref_v, -math.inf)
      else:
        ok = (
            v == ref_v
            and log_r == -(ref_v + k)
            and abs(u) <= bound
            and u % p != 0
            and (u - ref_u) % p**k == 0
        )
      if not ok:
        failures.append((x, y, u, v, log_r))
    self.assertEqual(failures, [])

  @parameterized.parameters(2, 3, 13)
  def test_every_int8_sum(self, p):
    # Exhaustive check of all 256 x 256 int8 sums against Python ints across
    # odd K = 7 (p = 2), even K = 4 (p = 3), and single-digit K = 1 (p = 13).
    digits, bound = _INT8_DIGITS_AND_BOUND[p]
    values = np.arange(-128, 128, dtype=np.int8)
    grid_x, grid_y = np.meshgrid(values, values, indexing='ij')

    total = ops.add(
        pml.array(jnp.asarray(grid_x), p=p),
        pml.array(jnp.asarray(grid_y), p=p),
    )
    self.assertEqual(total.dtype, jnp.int8)

    # Sums with x, y, and x + y in [-B, B] must stay exact; sums where a shared
    # factor of p keeps the unit in [-B, B] may also stay exact. Any widened
    # result must be a canonical disk containing x + y with integer log_radius
    # in [-2K, -K].
    columns = (
        grid_x,
        grid_y,
        total.unit,
        total.valuation,
        total.log_radius,
    )
    failures = []
    for x, y, u, v, log_r in zip(
        *(np.asarray(c).ravel().tolist() for c in columns)
    ):
      ref_u, ref_v = x + y, 0
      while ref_u != 0 and ref_u % p == 0:
        ref_u, ref_v = ref_u // p, ref_v + 1
      if abs(x) <= bound and abs(y) <= bound and abs(x + y) <= bound:
        ok = (u, v, log_r) == (ref_u, ref_v, -math.inf)
      elif log_r == -math.inf:
        ok = (u, v) == (ref_u, ref_v) and abs(u) <= bound
      else:
        neg_log_r = int(-log_r)
        canonical_center = (u == 0 and v == 0) or (
            u % p != 0 and 0 <= v < neg_log_r
        )
        ok = (
            log_r.is_integer()
            and -2 * digits <= log_r <= -digits
            and abs(u) <= bound
            and canonical_center
            and (u * p**v - (x + y)) % p**neg_log_r == 0
        )
      if not ok:
        failures.append((x, y, u, v, log_r))
    self.assertEqual(failures, [])

  def test_multiply_valuation_overflow_sets_nan_log_radius(self):
    # An int8 valuation lies in [-128, 127]. The sums below hit 127, 128,
    # -128, and -129; the two outside [-128, 127] set log_radius to NaN.
    ones = jnp.ones(4, dtype=jnp.int8)
    x = pml.array(unit=ones, valuation=[63, 64, -64, -64], p=2)
    y = pml.array(unit=ones, valuation=[64, 64, -64, -65], p=2)

    product = x * y

    np.testing.assert_array_equal(product.valuation[::2], [127, -128])
    np.testing.assert_array_equal(
        product.log_radius, [-jnp.inf, jnp.nan, -jnp.inf, jnp.nan]
    )

  def test_add_valuation_overflow_sets_nan_log_radius(self):
    # 1 * 3**127 + 2 * 3**127 = 1 * 3**128 overflows int8's valuation maximum
    # (127), whereas 1 * 3**127 + 1 * 3**127 = 2 * 3**127 stays at 127.
    add_a = pml.array(
        unit=jnp.asarray([1, 1], dtype=jnp.int8), valuation=[127, 127], p=3
    )
    add_b = pml.array(
        unit=jnp.asarray([1, 2], dtype=jnp.int8), valuation=[127, 127], p=3
    )

    total = add_a + add_b

    np.testing.assert_array_equal(total.unit[0], 2)
    np.testing.assert_array_equal(total.valuation[0], 127)
    np.testing.assert_array_equal(total.log_radius, [-jnp.inf, jnp.nan])

  def test_nan_log_radius_propagates_through_ops(self):
    # (2**100)**2 overflows int8's valuation; NaN log_radius propagates through
    # subsequent arithmetic and ops.absolute.
    big = pml.array(unit=jnp.int8(1), valuation=100, p=2)
    square = big * big
    cases = (
        ('mul', square),
        ('pow_2_from_valid', big**2),
        ('add_int', square + 3),
        ('radd_int', 3 + square),
        ('mul_int', square * 3),
        ('pow_2', square**2),
        ('pow_0', square**0),
    )
    for name, result in cases:
      with self.subTest(op=name):
        self.assertTrue(jnp.isnan(result.log_radius))
        self.assertTrue(jnp.isnan(ops.absolute(result)))

  @parameterized.parameters(*INT_DTYPES)
  def test_disk_centered_at_zero_drops_center_cross_terms(self, dtype):
    # D(0, r) has unit = 0 and center norm |0|_3 = 0 even though valuation is
    # pinned to 0. Thus D(0, r) * D(d, s) has radius max(|d|_3 * r, r * s),
    # D(0, r) + D(d, s) has radius max(r, s), and D(0, r)**m has radius r**m.
    k = _P3_DIGITS[dtype]
    zero_disk = pml.array(jnp.asarray(0, dtype=dtype), log_radius=-k, p=3)
    one_disk = pml.array(jnp.asarray(1, dtype=dtype), log_radius=-1, p=3)

    for name, result, expected_unit, expected_log_radius in (
        ('mul_one_disk', zero_disk * one_disk, 0, -k),
        ('mul_self', zero_disk * zero_disk, 0, -2 * k),
        ('add_self', zero_disk + zero_disk, 0, -k),
        ('add_one_disk', zero_disk + one_disk, 1, -1.0),
        ('pow_2', zero_disk**2, 0, -2 * k),
        ('pow_3', zero_disk**3, 0, -3 * k),
    ):
      with self.subTest(op=name):
        np.testing.assert_array_equal(result.unit, expected_unit)
        np.testing.assert_array_equal(result.log_radius, expected_log_radius)

  @parameterized.parameters(*INT_DTYPES)
  def test_zero_residue_is_not_exact_zero(self, dtype):
    k = _P3_DIGITS[dtype]
    bound = 3**k - 1

    with self.subTest('exact_cancellation'):
      exact_zero = pml.array(jnp.asarray(5, dtype=dtype), p=3) + pml.array(
          jnp.asarray(-5, dtype=dtype), p=3
      )
      np.testing.assert_array_equal(exact_zero.unit, 0)
      np.testing.assert_array_equal(exact_zero.valuation, 0)
      self.assertTrue(ops.ispadic(exact_zero))
      np.testing.assert_array_equal(ops.absolute(exact_zero), 0.0)

    with self.subTest('overflow_to_zero_residue'):
      # (3**K - 1) + 1 = 3**K exceeds B = 3**K - 1 and reduces to residue 0
      # modulo 3**K: the disk D(0, 3**-K), whose seminorm is 3**-K.
      mod_zero = pml.array(jnp.asarray(bound, dtype=dtype), p=3) + pml.array(
          jnp.asarray(1, dtype=dtype), p=3
      )
      np.testing.assert_array_equal(mod_zero.unit, 0)
      np.testing.assert_array_equal(mod_zero.valuation, 0)
      np.testing.assert_array_equal(mod_zero.log_radius, -k)
      self.assertFalse(ops.ispadic(mod_zero))

    with self.subTest('widened_self_subtraction'):
      reduced = pml.array(jnp.asarray(bound + 2, dtype=dtype), p=3)
      diff = reduced - reduced
      np.testing.assert_array_equal(diff.unit, 0)
      np.testing.assert_array_equal(diff.valuation, 0)
      np.testing.assert_array_equal(diff.log_radius, -k)
      self.assertFalse(ops.ispadic(diff))

  def test_large_literal_polynomial(self):
    # Each hidden entry fits in int32; the output polynomial overflows int32
    # and reduces modulo 3**19 (K = 19 for int32 at p = 3).
    hidden_value = 4 * 6560**2
    polynomial = 2 * 6560 * hidden_value**2
    w1 = pml.array(jnp.full((2, 4), 6560, dtype=jnp.int32), p=3)
    w2 = pml.array(jnp.full((2,), 6560, dtype=jnp.int32), p=3)
    x = pml.array(jnp.full((4,), 6560, dtype=jnp.int32), p=3)

    products = w1 * x
    cols = [jax.tree.map(lambda a, j=j: a[:, j], products) for j in range(4)]
    hidden = cols[0] + cols[1] + cols[2] + cols[3]
    terms = w2 * (hidden**2)
    rows = [jax.tree.map(lambda a, i=i: a[i], terms) for i in range(2)]
    out = rows[0] + rows[1]

    with self.subTest('reduces_mod_p_to_k'):
      np.testing.assert_array_equal(hidden.unit, [hidden_value, hidden_value])
      np.testing.assert_array_equal(hidden.valuation, [0, 0])
      np.testing.assert_array_equal(hidden.log_radius, [-jnp.inf, -jnp.inf])

      self.assertEqual(out.dtype, jnp.int32)
      np.testing.assert_array_equal(out.unit, polynomial % 3**19)
      np.testing.assert_array_equal(out.valuation, 0)
      np.testing.assert_array_equal(out.log_radius, -19.0)

    with self.subTest('wider_disk_keeps_low_digits'):
      out_at_r = out + pml.array(jnp.int32(0), log_radius=-8.0, p=3)
      np.testing.assert_array_equal(out_at_r.unit, polynomial % 3**19)
      np.testing.assert_array_equal(out_at_r.valuation, 0)
      np.testing.assert_array_equal(out_at_r.log_radius, -8.0)


class OneSidedMaxTest(absltest.TestCase):
  """Tangents of log radii take the maximum over tied candidates."""

  def _radius_tangent(self, fn, log_radii, tangents):
    """Tangent of fn's output log radius with respect to input log radii."""
    _, tangent = jax.jvp(
        fn,
        (jnp.asarray(log_radii, jnp.float32),),
        (jnp.asarray(tangents, jnp.float32),),
    )
    return tangent

  def test_add_one_sided_tangent_at_equal_radii(self):
    # D(0, r_1) + D(0, r_2) has radius max(r_1, r_2). At equal radii r_1 = r_2
    # = 1 (log_r = [0, 0]), raising the first log-radius grows the sum at rate
    # 1 while lowering it alone leaves the sum unchanged.
    def sum_log_radius(log_r):
      a = pml.array(0, log_radius=log_r[0], p=3)
      b = pml.array(0, log_radius=log_r[1], p=3)
      return ops.add(a, b).log_radius

    np.testing.assert_array_equal(
        self._radius_tangent(sum_log_radius, [0, 0], [1, 0]), 1.0
    )
    np.testing.assert_array_equal(
        self._radius_tangent(sum_log_radius, [0, 0], [-1, 0]), 0.0
    )
    np.testing.assert_array_equal(
        self._radius_tangent(sum_log_radius, [0, 0], [-1, -1]), -1.0
    )
    np.testing.assert_array_equal(
        self._radius_tangent(sum_log_radius, [0, -1], [-1, 0]), -1.0
    )

    # In int8 at p = 3 (K = 4, bound = 80), 50 + 50 = 100 reduces modulo 81
    # with constant reduction log_radius -4.0. At log_r = [-4.0, -4.0], both
    # operand log radii and the reduction log_radius tie at -4.0.
    def reduced_sum_log_radius(log_r):
      a = pml.array(jnp.int8(50), log_radius=log_r[0], p=3)
      b = pml.array(jnp.int8(50), log_radius=log_r[1], p=3)
      return ops.add(a, b).log_radius

    np.testing.assert_array_equal(
        self._radius_tangent(reduced_sum_log_radius, [-4.0, -4.0], [1.0, 0.0]),
        1.0,
    )
    np.testing.assert_array_equal(
        self._radius_tangent(
            reduced_sum_log_radius, [-4.0, -4.0], [-1.0, -2.0]
        ),
        0.0,
    )

  def test_array_unit_reduction_tie(self):
    # In int8 at p = 3, K = 4 and bound = 80, so unit = 82 reduces modulo 81
    # and widens log_radius to max(log_r, -4.0).
    reduced_log_radius = lambda log_r: pml.array(
        unit=jnp.int8(82), valuation=jnp.int8(0), log_radius=log_r, p=3
    ).log_radius
    at_tie = (jnp.float32(-4.0),)

    primal_up, tan_up = jax.jvp(reduced_log_radius, at_tie, (jnp.float32(1.0),))
    primal_dn, tan_dn = jax.jvp(
        reduced_log_radius, at_tie, (jnp.float32(-1.0),)
    )

    self.assertEqual(primal_up, -4.0)
    self.assertEqual(tan_up, 1.0)
    self.assertEqual(primal_dn, -4.0)
    self.assertEqual(tan_dn, 0.0)

  def test_multiply_one_sided_tangent(self):
    # D(1, r_1) * D(1, r_2) has log_radius max(log_r_2, log_r_1,
    # log_r_1 + log_r_2). At [-1, -1] the cross terms tie above -2, so up takes
    # the larger tangent while down takes 0; at [-1, -2] log_r_1 wins.
    def prod_log_radius(log_r):
      a = pml.array(1, log_radius=log_r[0], p=3)
      b = pml.array(1, log_radius=log_r[1], p=3)
      return ops.multiply(a, b).log_radius

    self.assertEqual(
        self._radius_tangent(prod_log_radius, [-1.0, -1.0], [1.0, 0.0]), 1.0
    )
    self.assertEqual(
        self._radius_tangent(prod_log_radius, [-1.0, -1.0], [-1.0, 0.0]), 0.0
    )
    self.assertEqual(
        self._radius_tangent(prod_log_radius, [-1.0, -2.0], [2.0, 5.0]), 2.0
    )

    # In int8 at p = 3 (K = 4, bound = 80), 10 * 10 = 100 reduces modulo 81
    # with constant reduction log_radius -4.0. At log_r = [-4.0, -4.0], both
    # cross terms and the reduction log_radius tie at -4.0.
    def reduced_prod_log_radius(log_r):
      a = pml.array(jnp.int8(10), log_radius=log_r[0], p=3)
      b = pml.array(jnp.int8(10), log_radius=log_r[1], p=3)
      return ops.multiply(a, b).log_radius

    self.assertEqual(
        self._radius_tangent(reduced_prod_log_radius, [-4.0, -4.0], [3.0, 1.0]),
        3.0,
    )
    self.assertEqual(
        self._radius_tangent(
            reduced_prod_log_radius, [-4.0, -4.0], [-1.0, -2.0]
        ),
        0.0,
    )

  def test_power_at_tie_of_binomial_terms(self):
    # D(1, r)**2 at p = 3 has radius max(|2| r, r**2) = max(r, r**2). At r = 1
    # (log_r = 0) the terms log_r and 2 * log_r tie: up gives rate max(1, 2) = 2
    # and down gives max(-1, -2) = -1. At log_r = -1 the linear term wins.
    def square_log_radius(log_r):
      return ops.power(pml.array(1, log_radius=log_r[0], p=3), 2).log_radius

    self.assertEqual(self._radius_tangent(square_log_radius, [0.0], [1.0]), 2.0)
    self.assertEqual(
        self._radius_tangent(square_log_radius, [0.0], [-1.0]), -1.0
    )
    self.assertEqual(
        self._radius_tangent(square_log_radius, [-1.0], [1.0]), 1.0
    )

  def test_reverse_mode_raises_not_implemented(self):
    # Ops using one-sided tie maxima support forward-mode jacfwd and reject
    # reverse-mode grad, vjp, jacrev, and hessian.
    cases = (
        (
            'array',
            lambda r: pml.array(
                unit=jnp.int8(82), valuation=jnp.int8(0), log_radius=r, p=3
            ).log_radius,
            jnp.float32(-4.0),
            1.0,
        ),
        (
            'absolute',
            lambda r: ops.absolute(pml.array(1, log_radius=r, p=3)),
            jnp.float32(0.0),
            math.log(3.0),
        ),
        (
            'add',
            lambda r: ops.add(
                pml.array(1, log_radius=r, p=3),
                pml.array(1, log_radius=-1.0, p=3),
            ).log_radius,
            jnp.float32(-1.0),
            1.0,
        ),
        (
            'subtract',
            lambda r: ops.subtract(
                pml.array(1, log_radius=r, p=3),
                pml.array(1, log_radius=-1.0, p=3),
            ).log_radius,
            jnp.float32(-1.0),
            1.0,
        ),
        (
            'multiply',
            lambda r: ops.multiply(
                pml.array(1, log_radius=r, p=3), pml.array(1, log_radius=r, p=3)
            ).log_radius,
            jnp.float32(-1.0),
            1.0,
        ),
        (
            'power',
            lambda r: ops.power(pml.array(1, log_radius=r, p=3), 2).log_radius,
            jnp.float32(0.0),
            2.0,
        ),
    )
    for name, fn, at_tie, expected_slope in cases:
      with self.subTest(op=name):
        self.assertAlmostEqual(jax.jacfwd(fn)(at_tie), expected_slope, places=5)
        for reverse_call in (
            lambda f=fn, x=at_tie: jax.grad(f)(x),
            lambda f=fn, x=at_tie: jax.vjp(f, x)[1](jnp.float32(1.0)),
            lambda f=fn, x=at_tie: jax.jacrev(f)(x),
            lambda f=fn, x=at_tie: jax.hessian(f)(x),
        ):
          with self.assertRaises(NotImplementedError):
            reverse_call()

  def test_absolute_one_sided_tangent_at_tie(self):
    # At D(1, 1) with p = 3, |1|_3 = 1 = r (tie at log_radius = 0.0): moving
    # log_radius up grows p**log_r at rate ln(3), while moving it down keeps
    # |1|_3.
    abs_of_disk = lambda log_r: ops.absolute(
        pml.array(jnp.int32(1), log_radius=log_r, p=3)
    )

    primal_up, tan_up = jax.jvp(
        abs_of_disk, (jnp.float32(0.0),), (jnp.float32(1.0),)
    )
    primal_dn, tan_dn = jax.jvp(
        abs_of_disk, (jnp.float32(0.0),), (jnp.float32(-1.0),)
    )

    self.assertAlmostEqual(primal_up, 1.0, places=6)
    self.assertAlmostEqual(primal_dn, 1.0, places=6)
    self.assertAlmostEqual(tan_up, math.log(3.0), places=5)
    self.assertEqual(tan_dn, 0.0)

    # Exact zero (-inf, -inf) gives primal 0 and tangent 0; D(0, 3**-2) (-inf,
    # -2.0) takes the disk tangent.
    abs_around_zero = lambda log_r: ops.absolute(
        pml.array(jnp.int32(0), log_radius=log_r, p=3)
    )

    p_zero, t_zero = jax.jvp(
        abs_around_zero, (jnp.float32(-jnp.inf),), (jnp.float32(7.0),)
    )
    p_disk, t_disk = jax.jvp(
        abs_around_zero, (jnp.float32(-2.0),), (jnp.float32(1.0),)
    )

    self.assertEqual(p_zero, 0.0)
    self.assertEqual(t_zero, 0.0)
    self.assertAlmostEqual(p_disk, 1.0 / 9.0, places=6)
    self.assertAlmostEqual(t_disk, math.log(3.0) / 9.0, places=6)

  def test_whole_line_disk_jvp(self):
    # jax.debug_nans(True) raises if any intermediate op produces NaN (such as
    # -inf + inf in log_r1 + log_r2), even when jnp.where later discards it.
    # 9 * D(0, +inf) and D(0, +inf) + 1 give (+inf, 1.0), and 0 * D(0, +inf)
    # gives (-inf, 0.0).
    with jax.debug_nans(True):
      for fn, expected_primal, expected_tangent in (
          (
              lambda log_r: ops.multiply(
                  pml.array(9, p=3), pml.array(0, log_radius=log_r, p=3)
              ).log_radius,
              jnp.inf,
              1.0,
          ),
          (
              lambda log_r: ops.add(
                  pml.array(0, log_radius=log_r, p=3), pml.array(1, p=3)
              ).log_radius,
              jnp.inf,
              1.0,
          ),
          (
              lambda log_r: ops.multiply(
                  pml.array(0, p=3), pml.array(0, log_radius=log_r, p=3)
              ).log_radius,
              -jnp.inf,
              0.0,
          ),
      ):
        primal, tangent = jax.jvp(
            fn, (jnp.float32(jnp.inf),), (jnp.float32(1.0),)
        )
        self.assertEqual(primal, expected_primal)
        self.assertEqual(tangent, expected_tangent)


def _assert_fields(x: pml.PArray, unit, valuation, log_radius) -> None:
  """Asserts that the stored fields of `x` equal the given values."""
  np.testing.assert_array_equal(x.unit, unit)
  np.testing.assert_array_equal(x.valuation, valuation)
  np.testing.assert_array_equal(x.log_radius, log_radius)


def _eqn_primitives(eqn) -> set[str]:
  """Collects the primitive name of `eqn` and of the jaxprs nested in it."""
  names = {eqn.primitive.name}
  for param in eqn.params.values():
    for sub in param if isinstance(param, tuple) else (param,):
      if hasattr(sub, 'jaxpr'):
        names |= _traced_primitives(sub)
  return names


def _traced_primitives(jaxpr) -> set[str]:
  """Collects primitive names inside a ClosedJaxpr, including nested calls."""
  return set().union(*(_eqn_primitives(eqn) for eqn in jaxpr.jaxpr.eqns))


class SumTest(parameterized.TestCase):
  """Tests for `ops.sum`."""

  @parameterized.product(dtype=_DEFAULT_DTYPES)
  def test_sum_matches_literals(self, dtype):
    x = pml.array(
        jnp.array([[1, 2, 3], [4, 5, 9]], dtype=dtype),
        log_radius=[[-2.0, -jnp.inf, -1.0], [-3.0, -4.0, -jnp.inf]],
        p=3,
    )
    # Columns: 1 + 4 = 5, 2 + 5 = 7, 3 + 9 = 12 = 4 * 3**1.
    # Rows: 1 + 2 + 3 = 6 = 2 * 3**1, 4 + 5 + 9 = 18 = 2 * 3**2.
    # All entries: 24 = 8 * 3**1.
    cases = (
        (0, (1, 3), [5, 7, 4], [0, 0, 1], [-2.0, -4.0, -1.0]),
        (-1, (2, 1), [2, 2], [1, 2], [-1.0, -3.0]),
        (None, (1, 1), 8, 1, -1.0),
    )
    for axis, keepdims_shape, unit, valuation, log_radius in cases:
      with self.subTest(axis=axis):
        got = ops.sum(x, axis=axis)
        self.assertEqual(got.dtype, dtype)
        _assert_fields(got, unit, valuation, log_radius)
        got_kd = ops.sum(x, axis=axis, keepdims=True)
        self.assertEqual(got_kd.shape, keepdims_shape)

  def test_sum_over_size_zero_axis_is_exact_zero(self):
    got = ops.sum(pml.array(jnp.empty((2, 0), dtype=jnp.int32), p=3), axis=1)
    self.assertEqual(got.shape, (2,))
    _assert_fields(got, 0, 0, -jnp.inf)

  def test_sum_0d_returns_input(self):
    x = pml.array(jnp.int32(5), log_radius=-1.0, p=3)
    for axis in (None, ()):
      with self.subTest(axis=axis):
        got = ops.sum(x, axis=axis)
        self.assertEqual(got.shape, ())
        self.assertEqual(got.dtype, jnp.int32)
        _assert_fields(got, 5, 0, -1.0)

  def test_sum_negative_valuations(self):
    # 1 * 3**-2 + 1 = 10 * 3**-2, and 1 * 3**-1 + 2 * 3**-1 = 1.
    x = pml.array(
        unit=jnp.array([[1, 1], [1, 2]], dtype=jnp.int32),
        valuation=jnp.array([[-2, 0], [-1, -1]], dtype=jnp.int32),
        p=3,
    )
    _assert_fields(ops.sum(x, axis=1), [10, 1], [-2, 0], -jnp.inf)

  def test_sum_multi_axis_capacity_widening(self):
    # Each entry sums 3 * 50 = 150 ones; 150 = 69 (mod 81) and 69 = 23 * 3**1,
    # with log_radius widened to -4 (K = 4 for p = 3 in int8). The add tests
    # cover the p = 2 and K = 1 regimes.
    x = pml.array(jnp.ones((3, 2, 50), jnp.int8), p=3)
    got = ops.sum(x, axis=(0, 2))
    self.assertEqual(got.shape, (2,))
    _assert_fields(got, [23, 23], [1, 1], [-4.0, -4.0])

  @parameterized.product(dtype=_BOUND_DTYPES)
  def test_sum_capacity_widening_and_nan(self, dtype):
    k = _P3_DIGITS[dtype]
    bound = 3**k - 1
    # [B, 1] sums to 3**K, which leaves [-B, B]: unit 0 and log_radius -K.
    s = ops.sum(pml.array(jnp.asarray([bound, 1], dtype=dtype), p=3))
    self.assertEqual(s.dtype, dtype)
    _assert_fields(s, 0, 0, -k)

    nan_in = pml.array(
        jnp.asarray([1, 2], dtype=dtype), log_radius=[-1.0, jnp.nan], p=3
    )
    self.assertTrue(jnp.isnan(ops.sum(nan_in).log_radius))

  def test_sum_valuation_overflow_sets_nan(self):
    # 1 * 3**127 + 2 * 3**127 = 1 * 3**128 overflows the int8 valuation, while
    # 1 * 3**127 + 1 * 3**127 = 2 * 3**127 fits.
    def sum_at_127(units):
      v = jnp.asarray([127, 127], jnp.int8)
      x = pml.array(unit=jnp.asarray(units, jnp.int8), valuation=v, p=3)
      return ops.sum(x)

    self.assertTrue(jnp.isnan(sum_at_127([1, 2]).log_radius))
    _assert_fields(sum_at_127([1, 1]), 2, 127, -jnp.inf)

  def test_sum_one_sided_tangents(self):

    def sum_tangent(log_r, d_log_r):
      def sum_log_radius(log_r):
        x = pml.array(jnp.zeros(log_r.shape, jnp.int32), log_radius=log_r, p=3)
        return ops.sum(x).log_radius

      return jax.jvp(sum_log_radius, (log_r,), (d_log_r,))[1]

    tie = jnp.array([0.0, 0.0, -1.0], jnp.float32)
    d_tie = jnp.array([1.0, -2.0, 5.0], jnp.float32)
    d_neg = jnp.array([-1.0, -3.0, 5.0], jnp.float32)
    for name, fn in (('eager', sum_tangent), ('jit', jax.jit(sum_tangent))):
      with self.subTest(name):
        # Entries 0 and 1 tie at 0.0: max(1.0, -2.0) = 1.0, and
        # max(-1.0, -3.0) = -1.0 when both tangents are negative.
        np.testing.assert_array_equal(fn(tie, d_tie), 1.0)
        np.testing.assert_array_equal(fn(tie, d_neg), -1.0)
    # Negative control: jnp.max averages the tied tangents to -0.5.
    _, builtin_tangent = jax.jvp(jnp.max, (tie,), (d_tie,))
    np.testing.assert_array_equal(builtin_tangent, -0.5)

    # Tie against the capacity-widening floor (-K = -4 for 80 + 1 in int8):
    # shrinking below -4 is blocked (max(-1.0, 0.0) = 0.0), growing gives 1.0.
    def sum_wide(log_r):
      x = pml.array(jnp.array([80, 1], jnp.int8), log_radius=log_r, p=3)
      return ops.sum(x).log_radius

    at_floor = jnp.array([-4.0, -jnp.inf], jnp.float32)
    for d_log_r, expected in ((-1.0, 0.0), (1.0, 1.0)):
      d = jnp.array([d_log_r, 0.0], jnp.float32)
      _, tangent = jax.jvp(sum_wide, (at_floor,), (d,))
      np.testing.assert_array_equal(tangent, expected)


class MatmulTest(parameterized.TestCase):
  """Tests for `ops.matmul`."""

  @staticmethod
  def _explicit_matmul(lhs: pml.PArray, rhs: pml.PArray) -> pml.PArray:
    """Reference 1-D/2-D matmul by `ops.multiply` and sequential `ops.add`."""
    lhs_2d = lhs if lhs.ndim == 2 else lhs[None, :]
    rhs_2d = rhs if rhs.ndim == 2 else rhs[:, None]
    terms = ops.multiply(lhs_2d[:, :, None], rhs_2d[None, :, :])
    out = terms[:, 0]
    for k in range(1, terms.shape[1]):
      out = ops.add(out, terms[:, k])
    if lhs.ndim == 1:
      out = out[0]
    if rhs.ndim == 1:
      out = out[..., 0]
    return out

  @parameterized.product(dtype=_DEFAULT_DTYPES)
  def test_matmul_matches_literals(self, dtype):
    # 1-D @ 1-D: 2 * 1 + 3 * 4 + (-1) * 2 = 12 = 4 * 3**1. The log radius is
    # the largest of |a_k| r_bk, |b_k| r_ak and r_ak r_bk: -2 from
    # |a_2| r_b2 = |3|_3 * 3**-1 when only b is a disk, and -1 from
    # |b_3| r_a3 = |2|_3 * 3**-1 once a is a disk.
    a_int = jnp.array([2, 3, -1], dtype=dtype)
    a_pa = pml.array(a_int, log_radius=[-2.0, -jnp.inf, -1.0], p=3)
    b_int = jnp.array([1, 4, 2], dtype=dtype)
    b_pa = pml.array(b_int, log_radius=[-3.0, -1.0, -2.0], p=3)
    cases = (
        ('int_disk', a_int, b_pa, -2.0),
        ('disk_disk', a_pa, b_pa, -1.0),
        ('disk_int', a_pa, b_int, -1.0),
    )
    for name, lhs, rhs, log_radius in cases:
      with self.subTest(name):
        got = ops.matmul(lhs, rhs)
        self.assertEqual(got.dtype, dtype)
        _assert_fields(got, 4, 1, log_radius)

  def test_matmul_batched_and_vector_operands(self):
    # Broadcast batch dims (2, 1, 2, 3) @ (1, 3, 3, 2) -> (2, 3, 2, 2).
    a = pml.array(
        jnp.arange(12, dtype=jnp.int32).reshape(2, 1, 2, 3) - 4,
        log_radius=jnp.full((2, 1, 2, 3), -2.0, jnp.float32),
        p=3,
    )
    b = pml.array(
        jnp.arange(18, dtype=jnp.int32).reshape(1, 3, 3, 2) - 5,
        log_radius=jnp.full((1, 3, 3, 2), -1.0, jnp.float32),
        p=3,
    )
    got = ops.matmul(a, b)
    self.assertEqual(got.shape, (2, 3, 2, 2))
    for i, j in np.ndindex(2, 3):
      ref = self._explicit_matmul(a[i, 0], b[0, j])
      _assert_fields(got[i, j], ref.unit, ref.valuation, ref.log_radius)

    # A 1-D right operand becomes a column, which is then squeezed out.
    v = pml.asarray(jnp.array([1, 0, 2], jnp.int32), p=3)
    ref = self._explicit_matmul(a[0, 0], v)
    got = ops.matmul(a[0, 0], v)
    self.assertEqual(got.shape, (2,))
    _assert_fields(got, ref.unit, ref.valuation, ref.log_radius)

    # 1-D operands against batched 3-D tensors broadcast batch axes and squeeze.
    got_left = ops.matmul(v, b[0])
    self.assertEqual(got_left.shape, (3, 2))
    for j in range(3):
      ref = self._explicit_matmul(v, b[0, j])
      _assert_fields(got_left[j], ref.unit, ref.valuation, ref.log_radius)

    got_right = ops.matmul(a[:, 0], v)
    self.assertEqual(got_right.shape, (2, 2))
    for i in range(2):
      ref = self._explicit_matmul(a[i, 0], v)
      _assert_fields(got_right[i], ref.unit, ref.valuation, ref.log_radius)

  def test_matmul_empty_contraction_is_exact_zero(self):
    got = ops.matmul(
        pml.array(jnp.ones((2, 0), dtype=jnp.int16), p=3),
        jnp.ones((0, 3), dtype=jnp.int16),
    )
    self.assertEqual(got.shape, (2, 3))
    self.assertEqual(got.dtype, jnp.int16)
    _assert_fields(got, 0, 0, -jnp.inf)

  @parameterized.product(dtype=_BOUND_DTYPES)
  def test_matmul_capacity_widening(self, dtype):
    k = _P3_DIGITS[dtype]
    bound = 3**k - 1
    # Product widening: [B, 0] @ [B, 1]^T = B**2 = 1 (mod 3**K) since
    # B = -1 (mod 3**K), with log_radius -K.
    a = pml.array(jnp.asarray([[bound, 0]], dtype=dtype), p=3)
    b = pml.array(jnp.asarray([[bound], [1]], dtype=dtype), p=3)
    prod_wide = ops.matmul(a, b)
    self.assertEqual(prod_wide.dtype, dtype)
    _assert_fields(prod_wide, [[1]], [[0]], [[-k]])

    # Sum widening: [B, 1] @ [1, 1]^T = 3**K = 0 (mod 3**K), log_radius -K.
    sum_wide = ops.matmul(
        jnp.asarray([[bound, 1]], dtype=dtype),
        pml.array(jnp.asarray([[1], [1]], dtype=dtype), p=3),
    )
    _assert_fields(sum_wide, [[0]], [[0]], [[-k]])

  def test_matmul_int8_contraction_longer_than_int8_max(self):
    # 200 ones sum to 200 = 38 (mod 81), with log_radius -K = -4 (p = 3, int8).
    got = ops.matmul(
        pml.array(jnp.ones((1, 200), jnp.int8), p=3), jnp.ones(200, jnp.int8)
    )
    self.assertEqual(got.dtype, jnp.int8)
    _assert_fields(got, [38], [0], [-4.0])

  def test_matmul_valuation_overflow_sets_nan(self):
    # 2**64 * 2**64 = 2**128 overflows the int8 valuation, while
    # 2**63 * 2**64 = 2**127 fits.
    b = pml.array(
        unit=jnp.asarray([[1], [1]], dtype=jnp.int8),
        valuation=jnp.asarray([[64], [0]], dtype=jnp.int8),
        p=2,
    )

    def times_b(valuation):
      v = jnp.asarray([[valuation, 0]], jnp.int8)
      a = pml.array(unit=jnp.asarray([[1, 0]], jnp.int8), valuation=v, p=2)
      return ops.matmul(a, b)

    self.assertTrue(jnp.isnan(times_b(64).log_radius[0, 0]))
    _assert_fields(times_b(63), [[1]], [[127]], [[-jnp.inf]])

  def test_matmul_one_sided_tangents(self):
    # x = [3, 1] (|3|_3 = 3**-1, |1|_3 = 1) at p = 3 and A = [[1, 2], [1, 1]]
    # with log_radius [[1.0, -2.0], [0.0, 0.0]]. Column 0 terms have log radii
    # -1 + 1.0 = 0.0 and 0 + 0.0 = 0.0 (a tie); column 1 terms have
    # -1 - 2.0 = -3.0 and 0 + 0.0 = 0.0.
    x = jnp.array([3, 1], dtype=jnp.int32)
    a_center = jnp.array([[1, 2], [1, 1]], dtype=jnp.int32)
    log_r0 = jnp.array([[1.0, -2.0], [0.0, 0.0]], jnp.float32)

    def tangent_of(d_log_r):
      return jax.jvp(
          lambda log_r: (
              x @ pml.array(a_center, log_radius=log_r, p=3)
          ).log_radius,
          (log_r0,),
          (d_log_r,),
      )[1]

    d_pos = jnp.array([[2.0, 5.0], [-1.0, 3.0]], jnp.float32)
    np.testing.assert_array_equal(jax.jit(tangent_of)(d_pos), [2.0, 3.0])
    # Negative control: jnp.max averages the tied tangents 2.0 and -1.0.
    _, builtin_tangent = jax.jvp(
        lambda log_r: jnp.max(jnp.stack([-1.0 + log_r[0], log_r[1]]), axis=0),
        (log_r0,),
        (d_pos,),
    )
    np.testing.assert_array_equal(builtin_tangent[0], 0.5)

  def test_matmul_multi_chunk_log_radius_matches_explicit(self):
    # The contraction spans two log-radius chunks, and the second chunk holds
    # +inf, NaN and -inf log radii.
    chunk = ops._MATMUL_LOG_RADIUS_CHUNK  # pylint: disable=protected-access
    k_len = chunk + 8
    a_np = np.arange(1, 2 * k_len + 1, dtype=np.int32).reshape(2, k_len) % 5 - 2
    b_np = np.arange(1, 3 * k_len + 1, dtype=np.int32).reshape(k_len, 3) % 7 - 3
    # Fix the entries that meet the non-finite log radii in output column 0.
    a_np[0, chunk + 1], b_np[chunk + 1, 0] = 2, -1
    a_np[1, chunk + 2], b_np[chunk + 2, 0] = -2, 2
    a_log_r = np.full((2, k_len), -3.0, np.float32)
    a_log_r[0, chunk + 1] = np.inf
    a_log_r[1, chunk + 2] = np.nan
    a_log_r[:, chunk + 4] = -np.inf
    b_log_r = (
        -1.0 - np.arange(3 * k_len, dtype=np.float32).reshape(k_len, 3) % 4
    )
    a_pa = pml.array(jnp.asarray(a_np), log_radius=a_log_r, p=3)
    b_pa = pml.array(jnp.asarray(b_np), log_radius=b_log_r, p=3)
    ref = self._explicit_matmul(a_pa, b_pa)
    # |b[chunk + 1, 0]|_3 * r = 1 * inf makes entry (0, 0) the whole line, and
    # the NaN radius of a[1, chunk + 2] makes entry (1, 0) NaN.
    self.assertTrue(np.isposinf(ref.log_radius[0, 0]))
    self.assertTrue(np.isnan(ref.log_radius[1, 0]))
    for name, fn in (
        ('eager', ops.matmul),
        ('jit', jax.jit(ops.matmul)),
        ('vmap', jax.vmap(ops.matmul, in_axes=(0, None))),
    ):
      with self.subTest(name):
        _assert_fields(fn(a_pa, b_pa), ref.unit, ref.valuation, ref.log_radius)

  @staticmethod
  def _cross_chunk_tie():
    """Returns `log_r -> ones @ ones` log radius over two chunks, and a tie."""
    chunk = ops._MATMUL_LOG_RADIUS_CHUNK  # pylint: disable=protected-access
    k_len = chunk + 8
    ones_a = jnp.ones((1, k_len), jnp.int32)
    ones_b = jnp.ones((k_len, 1), jnp.int32)

    def matmul_log_radius(log_r):
      a = pml.array(ones_a, log_radius=log_r, p=3)
      return ops.matmul(a, ones_b).log_radius

    log_r = (
        jnp.full((1, k_len), -5.0, jnp.float32)
        .at[0, 0]
        .set(-1.0)
        .at[0, chunk + 3]
        .set(-1.0)
    )
    return matmul_log_radius, log_r

  def test_matmul_cross_chunk_tie_tangent_is_one_sided(self):
    matmul_log_radius, log_r = self._cross_chunk_tie()
    chunk = ops._MATMUL_LOG_RADIUS_CHUNK  # pylint: disable=protected-access
    d_log_r = jnp.zeros_like(log_r).at[0, 0].set(-2.0).at[0, chunk + 3].set(4.0)
    primal, tangent = jax.jvp(matmul_log_radius, (log_r,), (d_log_r,))
    np.testing.assert_array_equal(primal, [[-1.0]])
    np.testing.assert_array_equal(tangent, [[4.0]])

  def test_matmul_capacity_floor_tie_tangent_is_one_sided(self):
    # Tie against the capacity-widening floor (-K = -4 for 80 * 1 + 1 * 1 = 81
    # in int8 at p = 3): shrinking below -4 is blocked (max(-1.0, 0.0) = 0.0),
    # growing passes through (max(1.0, 0.0) = 1.0).
    rhs = jnp.array([[1], [1]], jnp.int8)

    def matmul_wide(log_r):
      lhs = pml.array(jnp.array([[80, 1]], jnp.int8), log_radius=log_r, p=3)
      return ops.matmul(lhs, rhs).log_radius

    at_floor = jnp.array([[-4.0, -jnp.inf]], jnp.float32)
    for d_log_r, expected in ((-1.0, 0.0), (1.0, 1.0)):
      d = jnp.array([[d_log_r, 0.0]], jnp.float32)
      primal, tangent = jax.jvp(matmul_wide, (at_floor,), (d,))
      np.testing.assert_array_equal(primal, [[-4.0]])
      np.testing.assert_array_equal(tangent, [[expected]])

  def test_matmul_center_scan_does_not_read_log_radius(self):
    matmul_log_radius, log_r = self._cross_chunk_tie()
    jaxpr = jax.make_jaxpr(matmul_log_radius)(log_r)
    self.assertIn('scan', _traced_primitives(jaxpr))
    reads_log_r = set(jaxpr.jaxpr.invars)
    for eqn in jaxpr.jaxpr.eqns:
      if any(v in reads_log_r for v in eqn.invars if not hasattr(v, 'val')):
        reads_log_r.update(eqn.outvars)
        self.assertNotIn('scan', _eqn_primitives(eqn))


class ShapeOpsTest(parameterized.TestCase):
  """Tests for `ops.where`, `concatenate`, `stack`, `reshape`, `transpose`."""

  def test_where_selects_all_fields(self):
    cond = jnp.array([[True], [False]])
    # 9 = 1 * 3**2 and 6 = 2 * 3**1. The NaN log radius in b is not selected.
    a = pml.array(
        jnp.array([5, 9, 0], jnp.int32), log_radius=[-1.0, -jnp.inf, -2.0], p=3
    )
    b = pml.array(
        jnp.array([[1, 2, 3], [4, 6, 9]], jnp.int32),
        log_radius=[[jnp.nan, -1.0, -jnp.inf], [-2.0, -4.0, -1.0]],
        p=3,
    )
    got = ops.where(cond, a, b)
    self.assertEqual((got.p, got.dtype), (3, jnp.int32))
    _assert_fields(
        got,
        [[5, 1, 0], [4, 2, 1]],
        [[0, 2, 0], [0, 1, 2]],
        [[-1.0, -jnp.inf, -2.0], [-2.0, -4.0, -1.0]],
    )
    # A nonzero integer condition selects a; else the Python int 12 = 4 * 3**1.
    _assert_fields(
        ops.where(jnp.array([0, -2, 3], jnp.int32), a, 12),
        [4, 1, 0],
        [1, 2, 0],
        [-jnp.inf, -jnp.inf, -2.0],
    )

  def test_concatenate_joins_all_fields(self):
    # 9 = 1 * 3**2, 3 = 1 * 3**1, 45 = 5 * 3**2 and 6 = 2 * 3**1.
    a = pml.array(
        jnp.array([[1, 9], [3, 2]], jnp.int32),
        log_radius=[[-1.0, -jnp.inf], [-2.0, -3.0]],
        p=3,
    )
    got = ops.concatenate([a, jnp.array([[45, 6]], jnp.int32)], axis=0)
    self.assertEqual((got.p, got.dtype), (3, jnp.int32))
    _assert_fields(
        got,
        [[1, 1], [1, 2], [5, 2]],
        [[0, 2], [1, 0], [2, 1]],
        [[-1.0, -jnp.inf], [-2.0, -3.0], [-jnp.inf, -jnp.inf]],
    )
    # axis=None flattens the inputs, including a Python int.
    flat = ops.concatenate([a, 9], axis=None)
    self.assertEqual(flat.shape, (5,))
    _assert_fields(
        flat,
        [1, 1, 1, 2, 1],
        [0, 2, 1, 0, 2],
        [-1.0, -jnp.inf, -2.0, -3.0, -jnp.inf],
    )

  def test_stack_joins_all_fields(self):
    # 9 = 1 * 3**2, 3 = 1 * 3**1 and 6 = 2 * 3**1.
    a = pml.array(jnp.array([1, 9], jnp.int32), log_radius=[-1.0, -2.0], p=3)
    got = ops.stack([a, jnp.array([3, 2], jnp.int32)], axis=1)
    self.assertEqual((got.p, got.dtype), (3, jnp.int32))
    _assert_fields(
        got,
        [[1, 1], [1, 2]],
        [[0, 1], [2, 0]],
        [[-1.0, -jnp.inf], [-2.0, -jnp.inf]],
    )
    # A Python int with a 0-D PArray.
    s0 = pml.array(jnp.asarray(6, jnp.int32), log_radius=-1.0, p=3)
    _assert_fields(ops.stack([9, s0]), [1, 2], [2, 1], [-jnp.inf, -1.0])

  def test_reshape_and_transpose_move_all_fields(self):
    # 3 = 1 * 3**1, 9 = 1 * 3**2 and 6 = 2 * 3**1.
    x = pml.array(
        jnp.array([[1, 3, 9], [2, 6, 0]], dtype=jnp.int32),
        log_radius=[[-1.0, -jnp.inf, -2.0], [-3.0, jnp.nan, -4.0]],
        p=3,
    )
    # Fields in row-major order, regrouped into rows of 2.
    r = ops.reshape(x, (3, 2))
    self.assertEqual((r.p, r.dtype), (3, jnp.int32))
    _assert_fields(
        r,
        [[1, 1], [1, 2], [2, 0]],
        [[0, 1], [2, 0], [1, 0]],
        [[-1.0, -jnp.inf], [-2.0, -3.0], [jnp.nan, -4.0]],
    )
    _assert_fields(
        ops.transpose(x),
        [[1, 2], [1, 2], [1, 0]],
        [[0, 0], [1, 1], [2, 0]],
        [[-1.0, -3.0], [-jnp.inf, jnp.nan], [-2.0, -4.0]],
    )

  @staticmethod
  def _shape_op_chain(x: pml.PArray) -> pml.PArray:
    """Applies where, concatenate, stack, reshape and transpose to (2, 3) x."""
    y = ops.where(jnp.array([True, False, True]), x, 7)
    z = ops.concatenate([y, x[:1]])
    return ops.transpose(ops.reshape(ops.stack([z[0], z[2]], axis=1), (2, 3)))

  def test_log_radius_tangents_pass_through(self):
    def log_radius(log_r):
      x = pml.array(
          jnp.array([[1, 2, 4], [5, 7, 8]], jnp.int32), log_radius=log_r, p=3
      )
      return self._shape_op_chain(x).log_radius

    d_log_r = jnp.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], jnp.float32)
    _, tangent = jax.jvp(
        log_radius, (jnp.zeros((2, 3), jnp.float32),), (d_log_r,)
    )
    # where: [[1, 0, 3], [4, 0, 6]] (the int branch has a zero tangent);
    # concatenate appends row [1, 2, 3]; stacking rows 0 and 2 as columns
    # gives [[1, 1], [0, 2], [3, 3]]; reshaping to (2, 3) gives
    # [[1, 1, 0], [2, 3, 3]], and transposing gives the result.
    np.testing.assert_array_equal(tangent, [[1.0, 2.0], [1.0, 3.0], [0.0, 3.0]])

  def test_static_indexing_and_shape_ops_emit_no_gather(self):
    x = pml.array(jnp.array([[1, 2, 4], [5, 7, 8]], jnp.int32), p=3)
    static = jax.make_jaxpr(
        lambda a: self._shape_op_chain(a)[:, 1:].log_radius
    )(x)
    self.assertNotIn('gather', _traced_primitives(static))
    # Negative control: an array index lowers to a gather.
    gathered = jax.make_jaxpr(lambda a: a[jnp.array([1, 0])].log_radius)(x)
    self.assertIn('gather', _traced_primitives(gathered))

  def test_numpy_integer_axes_and_shapes(self):
    # [[1, 2], [3, 4]] has column sums [4, 6 = 2 * 3**1] and total 10.
    x = pml.array(jnp.array([[1, 2], [3, 4]], jnp.int32), p=3)
    _assert_fields(ops.sum(x, axis=np.int64(0)), [4, 2], [0, 1], -jnp.inf)
    _assert_fields(ops.sum(x, axis=(np.int32(0), np.int64(1))), 10, 0, -jnp.inf)
    self.assertEqual(ops.reshape(x, np.int64(4)).shape, (4,))
    self.assertEqual(ops.reshape(x, (np.int64(1), np.int32(4))).shape, (1, 4))
    np.testing.assert_array_equal(
        ops.transpose(x, (np.int64(1), np.int64(0))).center, [[1, 3], [2, 4]]
    )
    self.assertEqual(ops.concatenate([x, x], axis=np.int64(1)).shape, (2, 4))
    self.assertEqual(ops.stack([x, x], axis=np.int64(2)).shape, (2, 2, 2))

  def test_weak_int_tracer_wider_than_dtype_widens_log_radius(self):
    # In int8 at p = 3 (K = 4, B = 80), a Python int 200 passed to jax.jit is
    # a weakly typed int32 (or int64) tracer: 200 = 38 (mod 81) with
    # log_radius -4. Wrapping it to int8 would give -56 with log_radius -inf.
    pa8 = pml.array(jnp.asarray(5, dtype=jnp.int8), p=3)
    cases = (
        ('where', lambda s: ops.where(jnp.array([True, False]), pa8, s)),
        ('stack', lambda s: ops.stack([pa8, s])),
        ('concatenate', lambda s: ops.concatenate([pa8, s], axis=None)),
    )
    for name, fn in cases:
      with self.subTest(name):
        got = jax.jit(fn)(200)
        self.assertEqual(got.dtype, jnp.int8)
        _assert_fields(got, [5, 38], [0, 0], [-jnp.inf, -4.0])

    # jnp.full keeps the weak type: [1, 0] @ [200, 200] = 200 = 38 (mod 81).
    row = pml.array(jnp.array([1, 0], jnp.int8), p=3)
    got = jax.jit(lambda s: ops.matmul(row, jnp.full((2,), s)))(200)
    self.assertEqual(got.dtype, jnp.int8)
    _assert_fields(got, 38, 0, -4.0)


# Ops that convert their operands with the same rules as `add`.
_COERCING_OPS = (
    ('matmul', ops.matmul),
    ('where', lambda a, b: ops.where(jnp.array([True, False]), a, b)),
    ('concatenate', lambda a, b: ops.concatenate([a, b])),
    ('stack', lambda a, b: ops.stack([a, b])),
)


class OpErrorsTest(parameterized.TestCase):
  """Errors raised by `sum`, `matmul` and the shape operations."""

  @parameterized.named_parameters([
      (f'{op_name}_{kind}', op, kind)
      for (op_name, op), kind in itertools.product(
          _COERCING_OPS, ('no_parray', 'prime_mismatch', 'bool', 'overflow')
      )
  ])
  def test_operand_conversion_errors(self, op, kind):
    pa8 = pml.array(jnp.array([1, 2], jnp.int8), p=3)
    operands, error = {
        'no_parray': ((jnp.array([1, 2]), jnp.array([3, 4])), ValueError),
        'prime_mismatch': (
            (pa8, pml.array(jnp.array([1, 2], jnp.int8), p=5)),
            ValueError,
        ),
        'bool': ((pa8, True), TypeError),
        # 128 does not fit in int8.
        'overflow': ((pa8, 128), OverflowError),
    }[kind]
    with self.assertRaises(error):
      op(*operands)

  @parameterized.named_parameters(
      ('sum_bool', lambda x: ops.sum(x, axis=True)),
      ('sum_float', lambda x: ops.sum(x, axis=1.0)),
      ('sum_str', lambda x: ops.sum(x, axis='')),
      # Empty bytes would otherwise act as an empty axis tuple.
      ('sum_empty_bytes', lambda x: ops.sum(x, axis=b'')),
      ('sum_bytes', lambda x: ops.sum(x, axis=b'\x00')),
      ('concatenate_bool', lambda x: ops.concatenate([x, x], axis=True)),
      ('stack_bool', lambda x: ops.stack([x, x], axis=True)),
      ('reshape_bool', lambda x: ops.reshape(x, (True, 6))),
      ('reshape_str', lambda x: ops.reshape(x, '23')),
      ('transpose_bool', lambda x: ops.transpose(x, (True, False))),
      ('transpose_str', lambda x: ops.transpose(x, '')),
      ('transpose_bytes', lambda x: ops.transpose(x, b'\x01\x00')),
  )
  def test_non_integer_axis_or_shape_raises(self, call):
    with self.assertRaises(TypeError):
      call(pml.array(jnp.ones((2, 3), dtype=jnp.int32), p=3))

  @parameterized.named_parameters(
      ('matmul_0d_parray', lambda x: ops.matmul(pml.array(1, p=3), x)),
      ('matmul_0d_int', lambda x: ops.matmul(jnp.int32(1), x)),
      ('matmul_contraction_mismatch', lambda x: ops.matmul(x, x)),
      (
          'matmul_batch_mismatch',
          lambda _: ops.matmul(
              pml.array(jnp.ones((2, 2, 3), dtype=jnp.int32), p=3),
              jnp.ones((3, 3, 2), dtype=jnp.int32),
          ),
      ),
      ('concatenate_empty', lambda x: ops.concatenate([])),
      ('stack_empty', lambda x: ops.stack([])),
      ('sum_axis_out_of_bounds', lambda x: ops.sum(x, axis=-3)),
      ('sum_duplicate_axis', lambda x: ops.sum(x, axis=(0, -2))),
  )
  def test_op_specific_value_errors(self, call):
    with self.assertRaises(ValueError):
      call(pml.array(jnp.ones((2, 3), dtype=jnp.int32), p=3))


if __name__ == '__main__':
  absltest.main()
