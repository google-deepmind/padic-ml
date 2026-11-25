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

"""Unit tests for finite-width array numerics in _numerics."""

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np
import padic_ml as pml
from padic_ml import _numerics

INT_DTYPES = tuple(
    d
    for d in (jnp.int8, jnp.int16, jnp.int32, jnp.int64)
    if jax.dtypes.canonicalize_dtype(d) == jnp.dtype(d)
)


class MaxDigitsTest(parameterized.TestCase):
  """Tests for _numerics.max_digits."""

  @parameterized.product(dtype=INT_DTYPES, p=(2, 3, 5, 7, 13))
  def test_matches_pinfo_and_brackets_limit(self, dtype, p):
    resolved = jnp.dtype(dtype)
    digits, bound = _numerics.max_digits(p, resolved)
    info = pml.pinfo(p, resolved)

    self.assertEqual(digits, info.digits)
    self.assertEqual(bound, info.bound)
    limit = np.iinfo(resolved).max
    self.assertLessEqual(p**digits - 1, limit)
    self.assertGreater(p ** (digits + 1) - 1, limit)

  def test_int8_boundary_primes(self):
    # p = 127 = iinfo(int8).max fits K = 1 digit in [-126, 126]; p = 131 fits 0.
    self.assertEqual(_numerics.max_digits(127, jnp.dtype(jnp.int8)), (1, 126))
    self.assertEqual(_numerics.max_digits(131, jnp.dtype(jnp.int8)), (0, 0))


class OneSidedMaxPrimitiveTest(parameterized.TestCase):
  """Direct edge-case matrix for one_sided_max and one_sided_max_reduce."""

  @parameterized.named_parameters(
      ('exact_tie', [-1.0, -1.0], [1.0, 3.0], -1.0, 3.0),
      ('tie_negative_tangents', [-1.0, -1.0], [-2.0, -5.0], -1.0, -2.0),
      # 2.0**-23 and 2.0**-24 are 1 unit in the last place (ULP) below and
      # above -1.0 in float32.
      (
          'one_ulp_below_is_strict',
          [-1.0 - 2.0**-23, -1.0],
          [4.0, 1.0],
          -1.0,
          1.0,
      ),
      (
          'one_ulp_above_is_strict',
          [-1.0, -1.0 + 2.0**-24],
          [4.0, 1.0],
          -1.0 + 2.0**-24,
          1.0,
      ),
      ('both_posinf_ties', [np.inf, np.inf], [1.0, 3.0], np.inf, 3.0),
      ('posinf_first_wins', [np.inf, 0.0], [2.0, 9.0], np.inf, 2.0),
      ('posinf_second_wins', [0.0, np.inf], [9.0, 2.0], np.inf, 2.0),
      ('posinf_over_neginf', [np.inf, -np.inf], [4.0, 9.0], np.inf, 4.0),
      (
          'both_neginf_zero_tangent',
          [-np.inf, -np.inf],
          [7.0, 4.0],
          -np.inf,
          0.0,
      ),
  )
  def test_edge_cases_eager_and_jit(
      self, primals, tangents, expected_primal, expected_tangent
  ):
    x = jnp.asarray(primals, jnp.float32)
    dx = jnp.asarray(tangents, jnp.float32)
    fn = lambda v: _numerics.one_sided_max(v[0], v[1])

    out, tan = jax.jvp(fn, (x,), (dx,))
    jit_out, jit_tan = jax.jit(lambda v, dv: jax.jvp(fn, (v,), (dv,)))(x, dx)

    np.testing.assert_array_equal(out, jnp.float32(expected_primal))
    np.testing.assert_array_equal(tan, jnp.float32(expected_tangent))
    np.testing.assert_array_equal(jit_out, jnp.float32(expected_primal))
    np.testing.assert_array_equal(jit_tan, jnp.float32(expected_tangent))

  def test_nan_propagates_even_against_posinf(self):
    for primals in ([np.nan, 1.0], [1.0, np.nan], [np.nan, np.inf]):
      x = jnp.asarray(primals, jnp.float32)
      dx = jnp.asarray([1.0, 2.0], jnp.float32)

      out, tan = jax.jvp(_numerics.one_sided_max_reduce, (x,), (dx,))

      self.assertTrue(jnp.isnan(out))
      self.assertTrue(jnp.isnan(tan))

  def test_tuple_axis_reduction(self):
    x = jnp.asarray([[0.0, -1.0], [-2.0, 0.0]], jnp.float32)
    dx = jnp.asarray([[1.0, 9.0], [9.0, 4.0]], jnp.float32)

    for fn in (
        lambda v: _numerics.one_sided_max_reduce(v, axis=(0, 1)),
        lambda v: _numerics.one_sided_max_reduce(v, axis=None),
        _numerics.one_sided_max_reduce,
    ):
      out, tan = jax.jvp(fn, (x,), (dx,))
      np.testing.assert_array_equal(out, jnp.float32(0.0))
      np.testing.assert_array_equal(tan, jnp.float32(4.0))

  def test_opposite_directions_and_reverse_mode_rejection(self):
    # At a tie, +v and -v both give +1 rather than opposite signs.
    x = jnp.asarray([0.0, 0.0], jnp.float32)
    v = jnp.asarray([1.0, -1.0], jnp.float32)

    _, tan_pos = jax.jvp(_numerics.one_sided_max_reduce, (x,), (v,))
    _, tan_neg = jax.jvp(_numerics.one_sided_max_reduce, (x,), (-v,))

    self.assertEqual(tan_pos, 1.0)
    self.assertEqual(tan_neg, 1.0)
    with self.assertRaises(NotImplementedError):
      jax.grad(_numerics.one_sided_max_reduce)(x)

  def test_empty_one_sided_max_raises(self):
    with self.assertRaises(ValueError):
      _numerics.one_sided_max()

  def test_no_nan_intermediates_under_debug_nans(self):
    with jax.debug_nans(True):
      for primals, expected_primal, expected_tangent in (
          ([-np.inf, -np.inf], -np.inf, 0.0),
          ([-np.inf, -2.0], -2.0, 3.0),
          ([np.inf, np.inf], np.inf, 3.0),
          ([-np.inf, np.inf], np.inf, 3.0),
      ):
        x = jnp.asarray(primals, jnp.float32)
        dx = jnp.asarray([1.0, 3.0], jnp.float32)
        out, tan = jax.jvp(_numerics.one_sided_max_reduce, (x,), (dx,))
        np.testing.assert_array_equal(out, jnp.float32(expected_primal))
        np.testing.assert_array_equal(tan, jnp.float32(expected_tangent))


class MaskNanTest(absltest.TestCase):
  """Tests for _numerics.mask_nan."""

  def test_masks_without_eager_debug_nan_failure(self):
    x = jnp.asarray([1.0, 2.0, 3.0], jnp.float32)
    mask = jnp.zeros(3, dtype=bool)
    with jax.debug_nans(True):
      unchanged = _numerics.mask_nan(mask, x)
      with jax.disable_jit():
        unchanged_eager = _numerics.mask_nan(mask, x)
    np.testing.assert_array_equal(unchanged, x)
    np.testing.assert_array_equal(unchanged_eager, x)

    mixed = _numerics.mask_nan(jnp.asarray([False, True, False]), x)
    np.testing.assert_array_equal(
        mixed, jnp.asarray([1.0, np.nan, 3.0], jnp.float32)
    )


class DecomposeTest(parameterized.TestCase):
  """Tests for decompose_int across integer dtypes and primes."""

  @parameterized.parameters(*INT_DTYPES)
  def test_max_representable_power(self, dtype):
    """Validates decompose_int reaches the largest power of p in dtype."""
    # Largest v with 3**v <= iinfo(dtype).max < 3**(v + 1).
    max_v = {
        jnp.int8: 4,  # 81 <= 127 < 243
        jnp.int16: 9,  # 19_683 <= 32_767 < 59_049
        jnp.int32: 19,  # 1_162_261_467 <= 2**31 - 1 < 3_486_784_401
        jnp.int64: 39,  # 3**39 <= 2**63 - 1 < 3**40
    }[dtype]
    limit = np.iinfo(dtype).max
    self.assertLessEqual(3**max_v, limit)
    self.assertGreater(3 ** (max_v + 1), limit)

    u, v = _numerics.decompose_int(jnp.array(3**max_v, dtype=dtype), p=3)
    np.testing.assert_array_equal(u, jnp.array(1, dtype=dtype))
    np.testing.assert_array_equal(v, jnp.array(max_v, dtype=dtype))

  def test_coprime_to_p(self):
    """Value coprime to p should have valuation 0."""
    u, v = _numerics.decompose_int(jnp.array(7), p=3)
    np.testing.assert_array_equal(u, jnp.array(7))
    np.testing.assert_array_equal(v, jnp.array(0))

  def test_batch_mixed_valuations(self):
    """Validates vectorized decomposition across varied elements."""
    x = jnp.array([1, 3, 3**5, 0, -(3**3)])
    u, v = _numerics.decompose_int(x, p=3)
    np.testing.assert_array_equal(u, jnp.array([1, 1, 1, 0, -1]))
    np.testing.assert_array_equal(v, jnp.array([0, 1, 5, 0, 3]))

  @parameterized.product(dtype=INT_DTYPES, p=(2, 3, 5, 7))
  def test_signed_endpoints_and_neighbours(self, dtype, p):
    """decompose_int is exact at the signed dtype limits and their neighbours.

    The most negative value has no positive counterpart in its dtype: in int8,
    -128 exists but 128 does not, so abs(-128) returns -128. Taking abs once
    broke decompose_int (issue #1).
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
    # p-adic valuation of each entry of endpoints, computed offline.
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
    unit, valuation = _numerics.decompose_int(
        jnp.asarray(endpoints, dtype=dtype), p
    )
    self.assertEqual(unit.dtype, dtype)
    self.assertEqual(valuation.dtype, dtype)
    self.assertEqual(
        list(zip(np.asarray(unit).tolist(), np.asarray(valuation).tolist())),
        expected,
    )

  @parameterized.product(dtype=INT_DTYPES, p=(2, 3))
  def test_batched_and_empty_inputs(self, dtype, p):
    """jit(vmap(decompose_int)) matches eager; empty inputs keep shape."""
    low = jnp.iinfo(dtype).min
    values = jnp.array([[low, 0, 1], [low + 1, -(p**3), p**3]], dtype=dtype)
    direct = _numerics.decompose_int(values, p)
    batched = jax.jit(jax.vmap(lambda x: _numerics.decompose_int(x, p)))(values)
    for actual, expected in zip(batched, direct):
      np.testing.assert_array_equal(actual, expected)
      self.assertEqual(actual.shape, values.shape)
    for shape in ((0,), (2, 0)):
      result = jax.jit(lambda x: _numerics.decompose_int(x, p))(
          jnp.empty(shape, dtype=dtype)
      )
      for component in result:
        self.assertEqual(component.shape, shape)
        self.assertEqual(component.dtype, values.dtype)

  @parameterized.product(dtype=(jnp.int8, jnp.int16), p=(2, 3, 5, 7))
  def test_every_value_matches_reference(self, dtype, p):
    """decompose_int is exact on every int8 and int16 value, in Python ints."""
    info = jnp.iinfo(dtype)
    values = np.arange(info.min, info.max + 1, dtype=dtype)
    unit, valuation = _numerics.decompose_int(jnp.asarray(values), p)
    self.assertEqual(unit.dtype, values.dtype)
    self.assertEqual(valuation.dtype, values.dtype)
    # Exact Python-int check: in dtype arithmetic, e.g. int8, 2**7 wraps to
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
    # 131 > iinfo(int8).max, so the loop in decompose_int runs zero steps.
    values = jnp.asarray([-128, -1, 0, 1, 127], dtype=jnp.int8)
    with jax.disable_jit():
      eager_result = _numerics.decompose_int(values, 131)
    jit_result = jax.jit(lambda x: _numerics.decompose_int(x, 131))(values)
    for unit, valuation in (eager_result, jit_result):
      self.assertEqual(unit.dtype, jnp.int8)
      np.testing.assert_array_equal(unit, [-128, -1, 0, 1, 127])
      np.testing.assert_array_equal(valuation, [0, 0, 0, 0, 0])


class ModularNumericsTest(parameterized.TestCase):
  """Tests for signed base-p modular helpers in _numerics."""

  @parameterized.parameters(2, 3, 13)
  def test_mod_reduce_all_int8(self, p):
    digits, bound = _numerics.max_digits(p, jnp.dtype(jnp.int8))
    modulus = p**digits
    xs = np.arange(-128, 128, dtype=np.int8)

    actual = _numerics.mod_reduce(jnp.asarray(xs), p, bound)

    self.assertEqual(actual.dtype, jnp.int8)
    expected = [int(x) % modulus for x in xs]
    np.testing.assert_array_equal(actual, expected)


if __name__ == '__main__':
  absltest.main()
