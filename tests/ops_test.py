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

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np
import padic_ml as pml
from padic_ml import _array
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
        self.assertEqual(result.dtype, _array._LOG_RADIUS_DTYPE)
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

    # Two positive radii disks should raise NotImplementedError:
    c = pml.array(3, log_radius=-1.0, p=3)
    with self.assertRaises(NotImplementedError):
      _ = a + c
    with self.assertRaises(NotImplementedError):
      ops.add(a, c)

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


class DecomposeTest(parameterized.TestCase):
  """Tests for `decompose` across integer dtypes and primes."""

  @parameterized.parameters(*INT_DTYPES)
  def test_max_representable_power(self, dtype):
    """Validates `decompose` reaches the largest power of p in `dtype`."""
    max_v = ops._max_valuation(3, jnp.dtype(dtype))
    val = 3**max_v
    u, v = ops.decompose(jnp.array(val, dtype=dtype), p=3)
    np.testing.assert_array_equal(u, jnp.array(1, dtype=dtype))
    np.testing.assert_array_equal(v, jnp.array(max_v, dtype=dtype))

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

  @parameterized.product(dtype=INT_DTYPES, p=(2, 3, 5, 7))
  def test_signed_endpoints_and_neighbours(self, dtype, p):
    """`decompose` is exact at the signed dtype limits and their neighbours.

    The most negative value has no positive counterpart in its dtype: in int8,
    -128 exists but 128 does not, so `abs(-128)` returns -128. Taking `abs`
    once broke `decompose` (issue #1).
    """
    info = np.iinfo(dtype)
    endpoints = (
        info.min,
        info.min + 1,
        info.min + 2,
        info.min // 2,
        info.max - 1,
        info.max,
    )
    # p-adic valuation of each entry of `endpoints`, computed offline.
    valuations = {
        (8, 2): (7, 0, 1, 6, 1, 0),
        (8, 3): (0, 0, 2, 0, 2, 0),
        (8, 5): (0, 0, 0, 0, 0, 0),
        (8, 7): (0, 0, 1, 0, 1, 0),
        (16, 2): (15, 0, 1, 14, 1, 0),
        (16, 3): (0, 0, 1, 0, 1, 0),
        (16, 5): (0, 0, 0, 0, 0, 0),
        (16, 7): (0, 1, 0, 0, 0, 1),
        (32, 2): (31, 0, 1, 30, 1, 0),
        (32, 3): (0, 0, 2, 0, 2, 0),
        (32, 5): (0, 0, 0, 0, 0, 0),
        (32, 7): (0, 0, 1, 0, 1, 0),
        (64, 2): (63, 0, 1, 62, 1, 0),
        (64, 3): (0, 0, 1, 0, 1, 0),
        (64, 5): (0, 0, 0, 0, 0, 0),
        (64, 7): (0, 2, 0, 0, 0, 2),
    }[(info.bits, p)]
    # Python ints are unbounded, so x // p**v is the exact unit.
    expected = [(x // p**v, v) for x, v in zip(endpoints, valuations)]
    unit, valuation = ops.decompose(jnp.asarray(endpoints, dtype=dtype), p)
    self.assertEqual(unit.dtype, dtype)
    self.assertEqual(valuation.dtype, dtype)
    self.assertEqual(
        list(zip(np.asarray(unit).tolist(), np.asarray(valuation).tolist())),
        expected,
    )

  @parameterized.product(dtype=INT_DTYPES, p=(2, 3, 5))
  def test_public_constructor_and_absolute_value(self, dtype, p):
    """`pml.array(info.min)` stores its decomposition and keeps `log_radius`.

    `ops.absolute` returns the disk seminorm `max(p**-v, r)`.
    """
    info = np.iinfo(dtype)
    value = jnp.asarray(info.min, dtype=dtype)
    expected_u, expected_v = (-1, info.bits - 1) if p == 2 else (info.min, 0)
    result = pml.array(value, log_radius=-2.0, p=p)
    self.assertEqual(int(result.unit), expected_u)
    self.assertEqual(int(result.valuation), expected_v)
    self.assertEqual(int(result.center), int(value))
    np.testing.assert_allclose(ops.absolute(result), 0.25 if p == 2 else 1.0)
    self.assertEqual(float(result.log_radius), -2.0)

  @parameterized.product(dtype=INT_DTYPES, p=(2, 3))
  def test_batched_and_empty_inputs(self, dtype, p):
    """`jit(vmap(decompose))` matches `decompose`; empty inputs keep shape."""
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

  @parameterized.product(dtype=(jnp.int8, jnp.int16), p=(2, 3, 5, 7))
  def test_every_value_matches_reference(self, dtype, p):
    """`decompose` is exact on every int8 and int16 value, in Python ints."""
    info = jnp.iinfo(dtype)
    values = np.arange(info.min, info.max + 1, dtype=dtype)
    unit, valuation = ops.decompose(jnp.asarray(values), p)
    self.assertEqual(unit.dtype, values.dtype)
    self.assertEqual(valuation.dtype, values.dtype)
    # Exact Python-int check: in `dtype` arithmetic, e.g. int8, 2**7 wraps to
    # -128, so the wrong decomposition (u, v) = (1, 7) of -128 would pass.
    u, v, x = (np.asarray(a).tolist() for a in (unit, valuation, values))
    self.assertEqual([ui * p**vi for ui, vi in zip(u, v)], x)
    unit, valuation = np.asarray(unit), np.asarray(valuation)
    np.testing.assert_array_equal(valuation >= 0, True)
    np.testing.assert_array_equal(unit[values == 0], 0)
    np.testing.assert_array_equal(valuation[values == 0], 0)
    np.testing.assert_array_equal(unit[values != 0] % p != 0, True)

  def test_no_power_of_p_fits(self):
    """With p above the dtype maximum, every value is its own unit."""
    # 131 > iinfo(int8).max, so the loop in `decompose` runs zero steps.
    self.assertEqual(ops._max_valuation(131, jnp.dtype(jnp.int8)), 0)
    values = jnp.asarray([-128, -1, 0, 1, 127], dtype=jnp.int8)
    with jax.disable_jit():
      eager_result = ops.decompose(values, 131)
    jit_result = jax.jit(lambda x: ops.decompose(x, 131))(values)
    for unit, valuation in (eager_result, jit_result):
      self.assertEqual(unit.dtype, jnp.int8)
      np.testing.assert_array_equal(unit, [-128, -1, 0, 1, 127])
      np.testing.assert_array_equal(valuation, [0, 0, 0, 0, 0])


class IntOperandTest(parameterized.TestCase):
  """A Python int operand takes the dtype of the PArray, as in JAX."""

  @parameterized.parameters(*INT_DTYPES)
  def test_python_int_operand_keeps_dtype(self, dtype):
    x = pml.array(jnp.asarray(5, dtype=dtype), p=3)
    for result in (x * 2, 2 * x, -x, x * 9):
      self.assertEqual(result.unit.dtype, dtype)
      self.assertEqual(result.valuation.dtype, dtype)
      self.assertEqual(result.log_radius.dtype, _array._LOG_RADIUS_DTYPE)

  def test_python_int_operand_beyond_dtype_raises(self):
    # Cast to int8, 1000 would wrap to -24 and 2**20 to 0, an exact zero.
    x = pml.array(jnp.asarray(5, dtype=jnp.int8), p=3)
    for big in (1000, 2**20):
      with self.assertRaises(OverflowError):
        _ = x * big
      with self.assertRaises(OverflowError):
        _ = big * x


# Every public op, with a case for each static branch. `add` and `subtract`
# between two PArrays branch in Python on `ispadic`, which fails for arrays of
# more than one element and under tracing, so they are listed with integer
# operands only.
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
    ('add_int', lambda x: x + 4),
    ('subtract_int', lambda x: x - 2),
    ('multiply', lambda x: x * x),
    ('multiply_int', lambda x: x * -1),
    ('negative', lambda x: -x),
    ('power_2', lambda x: x**2),
    ('power_3', lambda x: x**3),
    ('decompose', lambda x: ops.decompose(x.center, x.p)),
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
    for dtype in INT_DTYPES:
      x = pml.array(
          jnp.array([9, 0, 5], dtype=dtype),
          log_radius=[-2.0, -jnp.inf, -1.0],
          p=3,
      )
      expected = op_fn(x)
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


if __name__ == '__main__':
  absltest.main()
