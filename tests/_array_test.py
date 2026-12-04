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


class PArrayOperatorsTest(parameterized.TestCase):
  """Tests for `PArray.__matmul__`, `__rmatmul__`, and `__rsub__`."""

  @parameterized.parameters(*INT_DTYPES)
  def test_matmul_operators(self, dtype):
    # At p = 3, x = [3, 1] has log norms [-1, 0].
    x = jnp.array([3, 1], dtype=dtype)
    a = _array.array(
        jnp.array([[1, 2], [2, 1]], dtype=dtype),
        log_radius=[[1.0, -3.0], [-2.0, -1.0]],
        p=3,
    )
    # x @ a = [3*1 + 1*2, 3*2 + 1*1] = [5, 7]. Each log radius is the max
    # over terms of log|x_i| + a's log radius: column 0 max(-1 + 1, 0 - 2) = 0
    # and column 1 max(-1 - 3, 0 - 1) = -1.
    left = x @ a
    self.assertEqual(left.dtype, dtype)
    np.testing.assert_array_equal(left.unit, [5, 7])
    np.testing.assert_array_equal(left.valuation, [0, 0])
    np.testing.assert_array_equal(left.log_radius, [0.0, -1.0])

    # a @ x = [1*3 + 2*1, 2*3 + 1*1] = [5, 7]; log radii are
    # [max(-1 + 1, 0 - 3), max(-1 - 2, 0 - 1)] = [0, -1].
    right = a @ x
    self.assertEqual(right.dtype, dtype)
    np.testing.assert_array_equal(right.unit, [5, 7])
    np.testing.assert_array_equal(right.valuation, [0, 0])
    np.testing.assert_array_equal(right.log_radius, [0.0, -1.0])

  def test_numpy_host_operands_raise(self):
    # Setting __array_ufunc__ = None lets PArray handle np_array @ x and
    # np_array - x (raising TypeError on host arrays) instead of NumPy
    # building an object array.
    x = _array.array([1, 2], p=3)
    with self.subTest('rmatmul'), self.assertRaises(TypeError):
      _ = np.array([[1, 2]]) @ x
    with self.subTest('rsub'), self.assertRaises(TypeError):
      _ = np.array([1, 2]) - x


class ArrayShapeAndIndexingTest(parameterized.TestCase):
  """Tests for PArray shape methods, indexing, iteration, and truth value."""

  @parameterized.parameters(*INT_DTYPES)
  def test_reshape_method(self, dtype):
    # At p = 3: 3 = 1 * 3, 9 = 1 * 3**2, 6 = 2 * 3.
    x = _array.array(
        jnp.array([[1, 3, 9], [2, 6, 0]], dtype=dtype),
        log_radius=[[-1.0, -jnp.inf, -2.0], [-3.0, jnp.nan, -4.0]],
        p=3,
    )
    for name, reshape in (
        ('tuple', lambda a: a.reshape((3, 2))),
        ('ints', lambda a: a.reshape(3, 2)),
        ('inferred', lambda a: a.reshape(-1, 2)),
        ('numpy_int', lambda a: a.reshape(np.int64(3), 2)),
    ):
      with self.subTest(name):
        r = reshape(x)
        self.assertEqual(r.p, 3)
        self.assertEqual(r.dtype, dtype)
        # Row-major order: centers [[1, 3], [9, 2], [6, 0]].
        np.testing.assert_array_equal(r.unit, [[1, 1], [1, 2], [2, 0]])
        np.testing.assert_array_equal(r.valuation, [[0, 1], [2, 0], [1, 0]])
        np.testing.assert_array_equal(
            r.log_radius, [[-1.0, -jnp.inf], [-2.0, -3.0], [jnp.nan, -4.0]]
        )

    flat = x.reshape(-1)
    np.testing.assert_array_equal(flat.unit, [1, 1, 1, 2, 2, 0])
    np.testing.assert_array_equal(flat.valuation, [0, 1, 2, 0, 1, 0])

    one = _array.array(jnp.asarray([9], dtype=dtype), log_radius=[-2.0], p=3)
    scalar = one.reshape(())
    self.assertEqual(scalar.shape, ())
    np.testing.assert_array_equal(scalar.unit, 1)
    np.testing.assert_array_equal(scalar.valuation, 2)
    np.testing.assert_array_equal(scalar.log_radius, -2.0)

  def test_transpose_method_and_t(self):
    # At p = 3: 3 = 1 * 3, 9 = 1 * 3**2, 6 = 2 * 3.
    x = _array.array(
        [[1, 3, 2], [9, 0, 6]],
        log_radius=[[-1.0, -jnp.inf, -2.0], [-3.0, jnp.nan, -4.0]],
        p=3,
    )
    for name, transpose in (
        ('T', lambda a: a.T),
        ('no_axes', lambda a: a.transpose()),
        ('none', lambda a: a.transpose(None)),
        ('tuple', lambda a: a.transpose((1, 0))),
        ('ints', lambda a: a.transpose(1, 0)),
        ('numpy_ints', lambda a: a.transpose(np.int64(1), np.int64(0))),
    ):
      with self.subTest(name):
        t = transpose(x)
        self.assertEqual(t.p, 3)
        # Transposed centers: [[1, 9], [3, 0], [2, 6]].
        np.testing.assert_array_equal(t.unit, [[1, 1], [1, 0], [2, 2]])
        np.testing.assert_array_equal(t.valuation, [[0, 2], [1, 0], [0, 1]])
        np.testing.assert_array_equal(
            t.log_radius, [[-1.0, -3.0], [-jnp.inf, jnp.nan], [-2.0, -4.0]]
        )

    # Element [i, j, k] = 6i + 2j + k moves to [k, i, j].
    x3 = _array.array(np.arange(12).reshape(2, 3, 2), p=3)
    np.testing.assert_array_equal(
        x3.transpose(2, 0, 1).center,
        [[[0, 2, 4], [6, 8, 10]], [[1, 3, 5], [7, 9, 11]]],
    )

  def test_t_of_1d_and_0d_returns_same_fields(self):
    # 3 = 1 * 3 and 9 = 1 * 3**2.
    for name, x, unit, valuation, log_radius in (
        (
            '1d',
            _array.array([1, 3], log_radius=[-1.0, 1.0], p=3),
            [1, 1],
            [0, 1],
            [-1.0, 1.0],
        ),
        ('0d', _array.array(9, log_radius=-2.0, p=3), 1, 2, -2.0),
    ):
      with self.subTest(name):
        t = x.T
        self.assertEqual(t.shape, x.shape)
        np.testing.assert_array_equal(t.unit, unit)
        np.testing.assert_array_equal(t.valuation, valuation)
        np.testing.assert_array_equal(t.log_radius, log_radius)

  @parameterized.parameters(*INT_DTYPES)
  def test_getitem(self, dtype):
    # At p = 3: 3 = 1 * 3, 9 = 1 * 3**2, 6 = 2 * 3.
    x = _array.array(
        jnp.array([[1, 3, 9, 2], [4, 5, 6, 0]], dtype=dtype),
        log_radius=[[-1.0, -jnp.inf, -2.0, -3.0], [0.0, -1.0, jnp.nan, -4.0]],
        p=3,
    )
    row = x[0]
    self.assertEqual(row.p, 3)
    self.assertEqual(row.dtype, dtype)
    np.testing.assert_array_equal(row.unit, [1, 1, 1, 2])
    np.testing.assert_array_equal(row.valuation, [0, 1, 2, 0])
    np.testing.assert_array_equal(row.log_radius, [-1.0, -jnp.inf, -2.0, -3.0])

    last = x[-1]
    np.testing.assert_array_equal(last.unit, [4, 5, 2, 0])
    np.testing.assert_array_equal(last.valuation, [0, 0, 1, 0])
    np.testing.assert_array_equal(last.log_radius, [0.0, -1.0, jnp.nan, -4.0])

    np.testing.assert_array_equal(x[:, :1].center, [[1], [4]])
    strided = x[0, ::2]
    np.testing.assert_array_equal(strided.unit, [1, 1])
    np.testing.assert_array_equal(strided.valuation, [0, 2])
    self.assertEqual(x[..., None].shape, (2, 4, 1))

    swapped = x[jnp.array([1, 0])]
    np.testing.assert_array_equal(swapped.unit, [[4, 5, 2, 0], [1, 1, 1, 2]])
    np.testing.assert_array_equal(
        swapped.valuation, [[0, 0, 1, 0], [0, 1, 2, 0]]
    )
    np.testing.assert_array_equal(
        swapped.log_radius,
        [[0.0, -1.0, jnp.nan, -4.0], [-1.0, -jnp.inf, -2.0, -3.0]],
    )

  def test_getitem_out_of_range_index_clamps(self):
    # As with jax.Array, an out-of-range integer index clamps to the last
    # element instead of raising IndexError. Row [4, 5, 6] = [4, 5, 2 * 3].
    x = _array.array([[1, 2, 3], [4, 5, 6]], p=3)
    clamped = x[5]
    np.testing.assert_array_equal(clamped.unit, [4, 5, 2])
    np.testing.assert_array_equal(clamped.valuation, [0, 0, 1])

  def test_tangents_pass_through_indexing_and_shape_methods(self):
    def indexed_log_radius(log_r):
      a = _array.array([[1, 2], [4, 5]], log_radius=log_r, p=3)
      return a.T.reshape(4)[1:3].log_radius

    log_r0 = jnp.array([[-1.0, -2.0], [-3.0, -4.0]])
    d_log_r = jnp.array([[1.5, -2.5], [3.5, -4.5]])
    _, tan = jax.jvp(indexed_log_radius, (log_r0,), (d_log_r,))
    # d_log_r.T flattens to [1.5, 3.5, -2.5, -4.5]; [1:3] keeps the middle two.
    np.testing.assert_array_equal(tan, [3.5, -2.5])

  def test_shape_and_indexing_errors(self):
    x = _array.array(jnp.ones((2, 3), dtype=jnp.int32), p=3)
    for name, fn in (
        ('reshape_no_args', x.reshape),
        ('reshape_bool', lambda: x.reshape(True, 6)),
        ('reshape_wrong_size', lambda: x.reshape(5)),
        ('transpose_wrong_length', lambda: x.transpose(0)),
        ('transpose_bool', lambda: x.transpose(True)),
        ('string_index', lambda: x['bad']),
    ):
      with self.subTest(name), self.assertRaises(TypeError):
        fn()

  def test_bool_raises(self):
    for name, x in (
        ('two_elements', _array.array([1, 2], p=3)),
        ('one_element', _array.array([1], p=3)),
        ('0d', _array.array(1, p=3)),
    ):
      with self.subTest(name):
        with self.assertRaises(TypeError):
          bool(x)
        with self.assertRaises(TypeError):
          if x:
            pass

  def test_iter_over_leading_axis(self):
    # 1-D: [9, 6] = [1 * 3**2, 2 * 3] yields 0-D elements.
    x1 = _array.array([9, 6], log_radius=[-1.0, -2.0], p=3)
    items = list(x1)
    self.assertLen(items, 2)
    for i, (item, unit, valuation, log_radius) in enumerate(
        zip(items, (1, 2), (2, 1), (-1.0, -2.0))
    ):
      with self.subTest(i=i):
        self.assertIsInstance(item, _array.PArray)
        self.assertEqual(item.p, 3)
        self.assertEqual(item.shape, ())
        np.testing.assert_array_equal(item.unit, unit)
        np.testing.assert_array_equal(item.valuation, valuation)
        np.testing.assert_array_equal(item.log_radius, log_radius)

    # 2-D: [[1, 9], [3, 2]] yields rows of shape (2,).
    rows = list(_array.array([[1, 9], [3, 2]], p=3))
    self.assertLen(rows, 2)
    np.testing.assert_array_equal(rows[0].unit, [1, 1])
    np.testing.assert_array_equal(rows[0].valuation, [0, 2])
    np.testing.assert_array_equal(rows[1].unit, [1, 2])
    np.testing.assert_array_equal(rows[1].valuation, [1, 0])

    a, b = x1
    np.testing.assert_array_equal(a.unit, 1)
    np.testing.assert_array_equal(b.unit, 2)

    self.assertEqual(
        list(_array.array(jnp.empty((0, 2), dtype=jnp.int32), p=3)), []
    )

    # A 0-D PArray is not iterable, as with jax.Array.
    with self.assertRaises(TypeError):
      iter(_array.array(1, p=3))

  def test_shape_properties(self):
    x = _array.array(jnp.ones((2, 3), jnp.int32), p=3)
    self.assertEqual(x.ndim, 2)
    self.assertEqual(x.size, 6)
    self.assertLen(x, 2)
    with self.assertRaises(TypeError):
      _ = len(_array.array(1, p=3))

  def test_sum_method(self):
    x = _array.array(
        [[1, 2, 3], [4, 5, 9]],
        log_radius=[[-2.0, -jnp.inf, -1.0], [-3.0, -4.0, -jnp.inf]],
        p=3,
    )
    # Sum 24 = 8 * 3; the log radius is the max over elements, -1.
    total = x.sum()
    np.testing.assert_array_equal(total.unit, 8)
    np.testing.assert_array_equal(total.valuation, 1)
    np.testing.assert_array_equal(total.log_radius, -1.0)

    # Row sums [6, 18] = [2 * 3, 2 * 3**2].
    row_sum = x.sum(axis=1, keepdims=True)
    np.testing.assert_array_equal(row_sum.unit, [[2], [2]])
    np.testing.assert_array_equal(row_sum.valuation, [[1], [2]])
    np.testing.assert_array_equal(row_sum.log_radius, [[-1.0], [-3.0]])

    # Column sums [5, 7, 12] = [5, 7, 4 * 3].
    col_sum = x.sum(axis=np.int64(0))
    np.testing.assert_array_equal(col_sum.unit, [5, 7, 4])
    np.testing.assert_array_equal(col_sum.valuation, [0, 0, 1])
    np.testing.assert_array_equal(col_sum.log_radius, [-2.0, -4.0, -1.0])


if __name__ == '__main__':
  absltest.main()
