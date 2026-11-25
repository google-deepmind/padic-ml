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

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import jaxtyping as jt
import numpy as np
import padic_ml as pml
from padic_ml import _array

# Integer dtypes available in this run, as in JAX's own test suite: int64 only
# under JAX_ENABLE_X64=1. The widest is the default; the narrower ones check
# that width is preserved rather than promoted.
INT_DTYPES = tuple(
    d
    for d in (jnp.int8, jnp.int16, jnp.int32, jnp.int64)
    if jax.dtypes.canonicalize_dtype(d) == jnp.dtype(d)
)

# Largest integer K with p**K - 1 <= iinfo(dtype).max, by (p, dtype).
_DIGITS = {
    2: {jnp.int8: 7, jnp.int16: 15, jnp.int32: 31, jnp.int64: 63},
    3: {jnp.int8: 4, jnp.int16: 9, jnp.int32: 19, jnp.int64: 39},
    5: {jnp.int8: 3, jnp.int16: 6, jnp.int32: 13, jnp.int64: 27},
    7: {jnp.int8: 2, jnp.int16: 5, jnp.int32: 11, jnp.int64: 22},
    13: {jnp.int8: 1, jnp.int16: 4, jnp.int32: 8, jnp.int64: 17},
}


class PArrayTest(parameterized.TestCase):
  """PArray methods that are stubs in _array.py are tested in ops_test.py."""

  @parameterized.product(dtype=INT_DTYPES, p=(2, 3, 5, 7, 13))
  def test_pinfo(self, dtype, p):
    k = _DIGITS[p][dtype]
    info = _array.pinfo(p, dtype)
    self.assertIsInstance(info, pml.PInfo)
    self.assertEqual(info, pml.pinfo(p, dtype))
    self.assertEqual(info.p, p)
    self.assertEqual(info.dtype, jnp.dtype(dtype))
    self.assertEqual(info.digits, k)
    self.assertEqual(info.bound, p**k - 1)

  def test_pinfo_rejects_invalid_inputs(self):
    # No base-131 digit fits in int8 (131 - 1 > 127).
    with self.assertRaises(ValueError):
      _array.pinfo(131, jnp.int8)
    for bad_p in (-3, 0, 1, 4, 9):
      with self.assertRaises(ValueError):
        _array.pinfo(bad_p, jnp.int32)
    for bad_dtype in (jnp.bool_, jnp.uint8, jnp.uint32, jnp.float32):
      with self.assertRaises(ValueError):
        _array.pinfo(3, bad_dtype)

  @parameterized.parameters(*INT_DTYPES)
  def test_log_radius_dtype_ignores_unit_dtype(self, dtype):
    x = _array.array(jnp.array([1, 2], dtype=dtype), p=3)
    self.assertEqual(x.dtype, jnp.dtype(dtype))
    self.assertEqual(x.log_radius.dtype, jnp.float32)
    disk = _array.array(jnp.array([1, 2], dtype=dtype), log_radius=-2.0, p=3)
    self.assertEqual(disk.log_radius.dtype, jnp.float32)

  def test_init(self):
    # Default log_radius is -inf
    arr = _array.array(jnp.array([1, 2]), p=3)
    np.testing.assert_array_equal(arr.center, jnp.array([1, 2]))
    np.testing.assert_array_equal(
        arr.log_radius, jnp.array([-jnp.inf, -jnp.inf])
    )
    self.assertEqual(arr.p, 3)

    # Casts inputs to array
    arr = _array.array([1, 2], p=2)
    self.assertIsInstance(arr.center, jax.Array)
    np.testing.assert_array_equal(arr.center, jnp.array([1, 2]))

    # Broadcasts radius inputs (r=4.0 at p=2 -> log_radius=2.0)
    arr = _array.array([1, 2], 4.0, p=2)
    self.assertIsInstance(arr.log_radius, jax.Array)
    np.testing.assert_allclose(arr.log_radius, jnp.array([2.0, 2.0]))

    # Radius 0.0 converts to log_radius -inf
    arr_zero_rad = _array.array([1, 2], 0.0, p=2)
    np.testing.assert_array_equal(
        arr_zero_rad.log_radius, jnp.array([-jnp.inf, -jnp.inf])
    )

    # Keyword log_radius input
    arr_log = _array.array([1, 2], log_radius=1.0, p=2)
    np.testing.assert_array_equal(arr_log.log_radius, jnp.array([1.0, 1.0]))

  def test_construction_and_properties(self):
    x = _array.array(jnp.array([1, 2, 3], dtype=jnp.int32), p=5)
    self.assertEqual(x.shape, (3,))
    self.assertEqual(x.dtype, jnp.dtype(jnp.int32))
    self.assertEqual(x.p, 5)

  def test_unit_valuation_init(self):
    # Eager canonicalization of integer centers
    arr = _array.array(45, p=3)
    np.testing.assert_array_equal(arr.unit, jnp.array(5))
    np.testing.assert_array_equal(arr.valuation, jnp.array(2))
    np.testing.assert_array_equal(arr.center, jnp.array(45))

    # Exact zero center (u=0, v=0)
    zero = _array.array(0, p=3)
    np.testing.assert_array_equal(zero.unit, jnp.array(0))
    np.testing.assert_array_equal(zero.valuation, jnp.array(0))
    np.testing.assert_array_equal(zero.center, jnp.array(0))

    # Negative integer center
    neg_arr = _array.array(-12, p=3)
    np.testing.assert_array_equal(neg_arr.unit, jnp.array(-4))
    np.testing.assert_array_equal(neg_arr.valuation, jnp.array(1))
    np.testing.assert_array_equal(neg_arr.center, jnp.array(-12))

    # Pre-decomposed unit/valuation (Z[1/p] representation)
    frac = _array.array(unit=2, valuation=-3, p=3)
    np.testing.assert_array_equal(frac.unit, jnp.array(2))
    np.testing.assert_array_equal(frac.valuation, jnp.array(-3))

    # Pre-decomposed with log-radius
    disk = _array.array(unit=5, valuation=2, log_radius=-1.0, p=3)
    np.testing.assert_array_equal(disk.center, jnp.array(45))
    np.testing.assert_array_equal(disk.log_radius, jnp.array(-1.0))

  def test_center_clamps_negative_valuation(self):
    """Documents (does not endorse) the .center precondition.

    2 * 3^-3 is not an integer, so there is no correct integer to return. The
    property clamps to p^max(0, v) and thus reports the unit. This is asserted
    so the documented precondition stays honest rather than drifting silently;
    exact work must use (unit, valuation).
    """
    frac = _array.array(unit=2, valuation=-3, p=3)
    np.testing.assert_array_equal(frac.center, jnp.array(2))

  def test_init_error(self):
    # Raising ValueError when neither center nor (unit, valuation) is passed
    with self.assertRaises(ValueError):
      _array.array(p=3)
    # Raising ValueError when only unit is passed
    with self.assertRaises(ValueError):
      _array.array(unit=5, p=3)
    # Raising ValueError when only valuation is passed
    with self.assertRaises(ValueError):
      _array.array(valuation=2, p=3)
    # Raising ValueError when not prime
    with self.assertRaises(ValueError):
      _array.array(5, p=1)
    with self.assertRaises(ValueError):
      _array.array(5, p=4)
    with self.assertRaises(ValueError):
      _array.array(5, p=9)
    # Raising ValueError when center is not integer dtype
    with self.assertRaises(ValueError):
      _array.array(1.5, p=3)
    # Raising ValueError when unit or valuation is not integer dtype
    with self.assertRaises(ValueError):
      _array.array(unit=1.5, valuation=2, p=3)
    with self.assertRaises(ValueError):
      _array.array(unit=1, valuation=2.5, p=3)
    # Raising ValueError when both radius and log_radius are specified
    with self.assertRaises(ValueError):
      _array.array(5, 1.0, log_radius=0.0, p=3)
    # Raising ValueError when radius is negative
    with self.assertRaises(ValueError):
      _array.array(5, -1.0, p=3)
    # Raising ValueError when no base-p digit fits in int8 (131 - 1 > 127)
    with self.assertRaises(ValueError):
      _array.array(jnp.int8(1), p=131)

  def test_asarray(self):
    # Idempotent on PArray inputs
    x = _array.array(45, p=3)
    self.assertIs(_array.asarray(x, p=3), x)
    # Converts integer operands
    converted = _array.asarray(45, p=3)
    np.testing.assert_array_equal(converted.unit, jnp.array(5))
    # Rejects a prime-base mismatch
    with self.assertRaises(ValueError):
      _array.asarray(x, p=5)

  @parameterized.parameters(*INT_DTYPES)
  def test_outside_bound_reduces_unit_mod_p_to_k(self, dtype):
    # With M = 3**K and B = M - 1, center B has unit B and center M = 1 * 3**K
    # has unit 1, so both stay exact. M + 1 and -(M + 1) have |unit| > B and
    # reduce modulo M to 1 and B with radius 3**-K.
    k = _DIGITS[3][dtype]
    m = 3**k
    x = _array.array(jnp.asarray([m - 1, m, m + 1, -(m + 1)], dtype=dtype), p=3)
    np.testing.assert_array_equal(x.unit, [m - 1, 1, 1, m - 1])
    np.testing.assert_array_equal(x.valuation, [0, k, 0, 0])
    np.testing.assert_array_equal(x.log_radius, [-jnp.inf, -jnp.inf, -k, -k])

  @parameterized.parameters(*INT_DTYPES)
  def test_outside_bound_widens_log_radius(self, dtype):
    k = _DIGITS[3][dtype]
    m = 3**k
    # Reducing modulo 3**K sets log_radius to max(log_radius, -(v + K)).
    x = _array.array(
        unit=jnp.asarray([m + 1, m + 1], dtype=dtype),
        valuation=2,
        log_radius=[-(k + 3), -1],
        p=3,
    )
    np.testing.assert_array_equal(x.unit, [1, 1])
    np.testing.assert_array_equal(x.valuation, [2, 2])
    np.testing.assert_array_equal(x.log_radius, [-(k + 2), -1])

  @parameterized.product(dtype=INT_DTYPES, p=(2, 3, 13))
  def test_unit_reduction_at_dtype_limits(self, dtype, p):
    k = _DIGITS[p][dtype]
    modulus = p**k
    bound = modulus - 1
    info = np.iinfo(dtype)

    # Probe around 0, ±bound, and the signed dtype endpoints, filtering to
    # in-range values that satisfy unit's coprimality precondition.
    candidates = (
        *(info.min, info.min + 1, -bound - 2, -bound - 1, -bound, -1, 0, 1),
        *(bound - 1, bound, bound + 1, bound + 2, info.max - 1, info.max),
    )
    values = sorted({
        x
        for x in candidates
        if info.min <= x <= info.max and (x == 0 or x % p != 0)
    })

    result = _array.array(
        unit=jnp.asarray(values, dtype=dtype), valuation=0, p=p
    )

    self.assertEqual(result.dtype, dtype)
    expected_units = [x if abs(x) <= bound else x % modulus for x in values]
    expected_radii = [-np.inf if abs(x) <= bound else -k for x in values]
    np.testing.assert_array_equal(result.unit, expected_units)
    np.testing.assert_array_equal(result.log_radius, expected_radii)

  @parameterized.parameters(*INT_DTYPES)
  def test_python_int_unit_or_valuation_takes_the_other_dtype(self, dtype):
    x = _array.array(unit=jnp.asarray(1, dtype=dtype), valuation=5, p=3)
    self.assertEqual(x.valuation.dtype, dtype)
    y = _array.array(unit=1, valuation=jnp.asarray(5, dtype=dtype), p=3)
    self.assertEqual(y.unit.dtype, dtype)
    z = _array.array(
        unit=jnp.asarray([1, 2], dtype=dtype), valuation=[5, 6], p=3
    )
    self.assertEqual(z.valuation.dtype, dtype)

  def test_unit_and_valuation_arrays_promote(self):
    x = _array.array(
        unit=jnp.asarray(1, dtype=jnp.int8),
        valuation=jnp.asarray(300, dtype=jnp.int16),
        p=3,
    )
    self.assertEqual(x.unit.dtype, jnp.int16)
    self.assertEqual(x.valuation.dtype, jnp.int16)
    self.assertEqual(x.valuation, 300)


class HostIntInputTest(parameterized.TestCase):
  """NumPy integers outside the dtype JAX converts them to raise OverflowError."""

  @parameterized.named_parameters(
      ('numpy_scalar', lambda v: _array.array(np.int64(v), p=3)),
      ('numpy_array', lambda v: _array.array(np.array([v]), p=3)),
      (
          'numpy_unit',
          lambda v: _array.array(unit=np.int64(v), valuation=0, p=3),
      ),
  )
  def test_int64_values_require_x64(self, construct):
    # Unchecked int32 conversion wraps 2**31 + 1 to -2147483647.
    value = 2**31 + 1
    if jax.config.jax_enable_x64:
      x = construct(value)
      self.assertEqual(x.dtype, jnp.int64)
      self.assertEqual(x.center.item(), value)
    else:
      with self.assertRaises(OverflowError):
        construct(value)

  def test_in_range_numpy_int64_succeeds(self):
    # NumPy defaults to int64 on 64-bit hosts; values that fit in int32 should
    # still narrow to int32 when x64 is disabled.
    x = _array.array(np.array([-12, 45], dtype=np.int64), p=3)
    self.assertEqual(
        x.dtype, jnp.int64 if jax.config.jax_enable_x64 else jnp.int32
    )
    np.testing.assert_array_equal(x.center, [-12, 45])

  def test_unsigned_and_bool_rejected(self):
    for bad in (True, [True], np.uint8(5), np.uint64(5), jnp.uint32(5)):
      with self.assertRaises(ValueError):
        _array.array(bad, p=3)

  def test_array_constructor_supports_jit(self):
    build = jax.jit(lambda c, r: _array.array(c, radius=r, p=3))
    x = build(jnp.array([1, 1, 3]), jnp.array([-1.0, 0.0, 9.0]))
    np.testing.assert_allclose(x.log_radius, [np.nan, -np.inf, 2.0])


class TypedTest(absltest.TestCase):
  """Tests for the `_array.typed` decorator."""

  def test_checks_dtype_and_broadcasting(self):

    @_array.typed
    def add(
        x: jt.Int[jax.Array, '*#N'], y: jt.Int[jax.Array, '*#N']
    ) -> jt.Int[jax.Array, '*N']:
      return x + y

    np.testing.assert_array_equal(
        add(jnp.array([1, 2]), jnp.array(1)), jnp.array([2, 3])
    )
    with self.assertRaises(jt.TypeCheckError):  # Wrong dtype.
      add(jnp.array([1, 2]), jnp.array(1.0))
    with self.assertRaises(jt.TypeCheckError):  # Shapes don't broadcast.
      add(jnp.array([1, 2]), jnp.array([1, 2, 3]))


if __name__ == '__main__':
  absltest.main()
