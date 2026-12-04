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

  @parameterized.named_parameters(
      # 10 + 2 * 3 = 16 <= 80.
      dict(
          testcase_name='exact_within_bound',
          p=3,
          u1=10,
          v1=0,
          u2=2,
          v2=1,
          expected_unit=16,
          expected_v_common=0,
          expected_reduced=False,
      ),
      # 80 + (-80) = 0, exact cancellation within [-80, 80].
      dict(
          testcase_name='opposite_signs_cancel_within_bound',
          p=3,
          u1=80,
          v1=0,
          u2=-80,
          v2=0,
          expected_unit=0,
          expected_v_common=0,
          expected_reduced=False,
      ),
      # 80 + 2 = 82 > 80; 82 mod 81 = 1.
      dict(
          testcase_name='sum_above_bound_reduces_mod_p_to_k',
          p=3,
          u1=80,
          v1=0,
          u2=2,
          v2=0,
          expected_unit=1,
          expected_v_common=0,
          expected_reduced=True,
      ),
      # 1 + 40 * 3 = 121 > 80; 121 mod 81 = 40.
      dict(
          testcase_name='scaled_term_above_bound_reduces_mod_p_to_k',
          p=3,
          u1=1,
          v1=0,
          u2=40,
          v2=1,
          expected_unit=40,
          expected_v_common=0,
          expected_reduced=True,
      ),
      # Shift 5 >= K = 4 drops 1 * 3**5 modulo 81, leaving 1.
      dict(
          testcase_name='shift_at_least_k_drops_higher_valuation_term',
          p=3,
          u1=1,
          v1=0,
          u2=1,
          v2=5,
          expected_unit=1,
          expected_v_common=0,
          expected_reduced=True,
      ),
      # Shift 127 - 125 = 2 near int8 max: 1 + 1 * 3**2 = 10 <= 80.
      dict(
          testcase_name='valuations_near_dtype_max_keep_small_shift',
          p=3,
          u1=1,
          v1=125,
          u2=1,
          v2=127,
          expected_unit=10,
          expected_v_common=125,
          expected_reduced=False,
      ),
      # Base 2 (K = 7, bound = 127, mod = 128): -1 + (-127) = -128 == 0 mod 128.
      dict(
          testcase_name='base_2_negative_units_at_zero_shift',
          p=2,
          u1=-1,
          v1=0,
          u2=-127,
          v2=0,
          expected_unit=0,
          expected_v_common=0,
          expected_reduced=True,
      ),
      # Single-digit capacity K = 1 (p = 13, bound = 12, mod = 13):
      # 5 + 7 = 12 <= 12 stays exact.
      dict(
          testcase_name='k1_exact_within_bound',
          p=13,
          u1=5,
          v1=0,
          u2=7,
          v2=0,
          expected_unit=12,
          expected_v_common=0,
          expected_reduced=False,
      ),
      # K = 1: 10 + 5 = 15 > 12 reduces to 15 mod 13 = 2.
      dict(
          testcase_name='k1_sum_above_bound_reduces',
          p=13,
          u1=10,
          v1=0,
          u2=5,
          v2=0,
          expected_unit=2,
          expected_v_common=0,
          expected_reduced=True,
      ),
      # K = 1: shift 1 >= K drops 3 * 13; -4 + 3 * 13 = 35 == 9 (mod 13).
      dict(
          testcase_name='k1_shift_drops_higher_valuation_term',
          p=13,
          u1=-4,
          v1=0,
          u2=3,
          v2=1,
          expected_unit=9,
          expected_v_common=0,
          expected_reduced=True,
      ),
      # Negative valuations: 1 + 2 * 3**2 = 19 <= 80.
      dict(
          testcase_name='negative_valuations_exact',
          p=3,
          u1=1,
          v1=-5,
          u2=2,
          v2=-3,
          expected_unit=19,
          expected_v_common=-5,
          expected_reduced=False,
      ),
      # Negative valuations near int8 min (-128): shift 2 stays exact.
      dict(
          testcase_name='negative_valuations_near_dtype_min_exact',
          p=3,
          u1=1,
          v1=-128,
          u2=2,
          v2=-126,
          expected_unit=19,
          expected_v_common=-128,
          expected_reduced=False,
      ),
      # Gap 100 - (-50) = 150 exceeds int8 max: clamps and drops 1 * 3**150.
      dict(
          testcase_name='negative_to_positive_valuation_large_gap',
          p=3,
          u1=2,
          v1=-50,
          u2=1,
          v2=100,
          expected_unit=2,
          expected_v_common=-50,
          expected_reduced=True,
      ),
      # Negative valuations near int8 min with gap 8 >= K = 4: -2 == 79 mod 81.
      dict(
          testcase_name='negative_valuations_near_dtype_min_drops_term',
          p=3,
          u1=-2,
          v1=-128,
          u2=1,
          v2=-120,
          expected_unit=79,
          expected_v_common=-128,
          expected_reduced=True,
      ),
      # A zero unit does not lower v_common: 0 * 3**0 + 1 * 3**5 is 1 at v = 5.
      dict(
          testcase_name='zero_unit_takes_other_valuation',
          p=3,
          u1=0,
          v1=0,
          u2=1,
          v2=5,
          expected_unit=1,
          expected_v_common=5,
          expected_reduced=False,
      ),
  )
  def test_add_scaled_units(
      self,
      p,
      u1,
      v1,
      u2,
      v2,
      expected_unit,
      expected_v_common,
      expected_reduced,
  ):
    """Checks u1 * p**v1 + u2 * p**v2 == combined * p**v_common in int8.

    In int8, p = 3 has K = 4 (bound = 80, mod = 81), p = 2 has K = 7
    (bound = 127, mod = 128), and p = 13 has K = 1 (bound = 12, mod = 13).
    v_common is min(v1, v2) over nonzero units. Sums outside [-bound, bound]
    reduce modulo p**K and set reduced=True.
    """
    combined, reduced, v_common = _numerics.add_scaled_units(
        jnp.int8(u1), jnp.int8(v1), jnp.int8(u2), jnp.int8(v2), p
    )

    self.assertEqual(combined.dtype, jnp.int8)
    np.testing.assert_array_equal(combined, jnp.int8(expected_unit))
    np.testing.assert_array_equal(reduced, expected_reduced)
    np.testing.assert_array_equal(v_common, jnp.int8(expected_v_common))

  def test_add_scaled_units_raises_when_no_digit_fits(self):
    # p = 131 exceeds iinfo(int8).max = 127, so max_digits(131, int8) == (0, 0).
    zero = jnp.int8(0)
    with self.assertRaises(ValueError):
      _numerics.add_scaled_units(zero, zero, zero, zero, p=131)


if __name__ == '__main__':
  absltest.main()
