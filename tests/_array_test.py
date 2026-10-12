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
from padic_ml import _array

# Integer dtypes available in this run, as in JAX's own test suite: int64 only
# under JAX_ENABLE_X64=1. The widest is the default; the narrower ones check
# that width is preserved rather than promoted.
INT_DTYPES = tuple(
    d
    for d in (jnp.int8, jnp.int16, jnp.int32, jnp.int64)
    if jax.dtypes.canonicalize_dtype(d) == jnp.dtype(d)
)


class PArrayTest(parameterized.TestCase):
  """PArray methods that are stubs in _array.py are tested in ops_test.py."""

  @parameterized.parameters(*INT_DTYPES)
  def test_log_radius_dtype_ignores_unit_dtype(self, dtype):
    x = _array.array(jnp.array([1, 2], dtype=dtype), p=3)
    self.assertEqual(x.dtype, jnp.dtype(dtype))
    self.assertEqual(x.log_radius.dtype, _array._LOG_RADIUS_DTYPE)
    disk = _array.array(jnp.array([1, 2], dtype=dtype), log_radius=-2.0, p=3)
    self.assertEqual(disk.log_radius.dtype, _array._LOG_RADIUS_DTYPE)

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
