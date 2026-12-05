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

"""Tests for first-vertex clipping, movement rules, and `apply_updates`."""

import decimal
import fractions
import functools
import math

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np
import padic_ml as pml
from padic_ml import _movement


def _rules(
    *,
    domain=_movement.Domain.Q_P,
    upward_vertex=_movement.Vertex.STOP,
):
  return _movement.MovementRules(domain=domain, upward_vertex=upward_vertex)


@functools.cache
def _clip_ev_jit(rules):
  return jax.jit(
      lambda p_in, ray_in, s_in, t_in: _movement.clip_with_events(
          p_in, ray_in, s_in, t_in, rules
      )
  )


def _clip_jit(p_in, ray_in, s_in, t_in, rules):
  return _clip_ev_jit(rules)(p_in, ray_in, s_in, jnp.float32(t_in))[0]


@functools.cache
def _apply_jit():
  return jax.jit(_movement.apply_updates)


def _move(params, ray, speed, time, rules):
  """Clips and applies one step with a single ray and speed per coordinate."""
  ray = jnp.asarray(ray, dtype=jnp.int32)
  speed = jnp.asarray(speed, dtype=jnp.float32)
  return _apply_jit()(params, _clip_jit(params, ray, speed, time, rules))


def _skip_if_unavailable(test, dtype):
  if jnp.zeros((), dtype).dtype != jnp.dtype(dtype):
    test.skipTest(f'{jnp.dtype(dtype).name} needs JAX_ENABLE_X64.')


class MovementTest(parameterized.TestCase):

  def test_clip_at_first_vertex(self):
    # Speeds [1/2, 1/4] from radius 1 (p=3), requested time 2:
    # first vertex at delta=2/3 for coord 0 -> h = (2/3)/(1/2) = 4/3,
    # final radii [1 - (1/2)*(4/3), 1 - (1/4)*(4/3)] = [1/3, 2/3].
    params = pml.array([0, 0], log_radius=[0.0, 0.0], p=3)
    upd = _clip_jit(
        params,
        jnp.array([0, 0], dtype=jnp.int32),
        jnp.array([0.5, 0.25], dtype=jnp.float32),
        2.0,
        _rules(),
    )
    self.assertAlmostEqual(float(upd.time), 4 / 3, places=6)
    # Negative control: unclipped requested time 2 != 4/3.
    self.assertNotAlmostEqual(float(upd.time), 2.0, places=3)

    after = _apply_jit()(params, upd)
    # Clipped coordinate lands on the exact integer vertex level -1.0.
    self.assertEqual(float(after.log_radius[0]), -1.0)
    radii = 3.0 ** np.asarray(after.log_radius, dtype=np.float64)
    np.testing.assert_allclose(radii, [1 / 3, 2 / 3], rtol=1e-6)
    # Negative control: unclipped coord 1 radius 1/2 != 2/3.
    self.assertNotAlmostEqual(float(radii[1]), 0.5, places=3)

  def test_two_independent_vmapped_fits(self):
    # Two independent fits with speeds [1/2] and [1/4] from radius 1,
    # requested time 2: fit 0 clips at h=4/3 -> r=1/3; fit 1 runs t=2 -> r=1/2.
    params = pml.array([0, 0], log_radius=[0.0, 0.0], p=3)
    rules = _rules()
    rays = jnp.array([0, 0], dtype=jnp.int32)
    speeds = jnp.array([0.5, 0.25], dtype=jnp.float32)

    def fit_step(p_leaf, ray_leaf, s_leaf):
      upd = _movement.clip(p_leaf, ray_leaf, s_leaf, 2.0, rules)
      return _movement.apply_updates(p_leaf, upd), upd.time

    after, times = jax.vmap(fit_step)(params, rays, speeds)
    np.testing.assert_allclose(times, [4 / 3, 2.0], rtol=1e-6)
    self.assertEqual(float(after.log_radius[0]), -1.0)
    radii = 3.0 ** np.asarray(after.log_radius, dtype=np.float64)
    np.testing.assert_allclose(radii, [1 / 3, 1 / 2], rtol=1e-6)
    # Negative control: coupled radius 2/3 differs from independent radius 1/2.
    self.assertNotAlmostEqual(float(radii[1]), 2 / 3, places=3)

  @parameterized.named_parameters(
      # From r=1 at speed 3/2 for time 2, the vertex r=3 is reached at t=4/3.
      ('vertex_stop', 1.0, 1.5, _movement.Vertex.STOP, 3.0),
      ('vertex_cross', 1.0, 1.5, _movement.Vertex.CROSS, 1.0 + 3.0),
      # From the open edge r=2 at speed 1 for time 2.
      ('edge_stop', 2.0, 1.0, _movement.Vertex.STOP, 3.0),
      ('edge_cross', 2.0, 1.0, _movement.Vertex.CROSS, 2.0 + 2.0),
  )
  def test_upward_vertex_rule(self, radius, speed, upward_vertex, expected):
    params = pml.array([0], radius=[radius], p=3)
    after = _move(
        params, [3], [speed], 2.0, _rules(upward_vertex=upward_vertex)
    )
    self.assertAlmostEqual(
        3.0 ** float(after.log_radius[0]), expected, places=5
    )

  def test_zp_forbids_parent_at_gauss_point(self):
    params = pml.array([1], log_radius=[0.0], p=3)
    zp_rules = _rules(
        domain=_movement.Domain.Z_P, upward_vertex=_movement.Vertex.CROSS
    )
    after_zp = _move(params, [3], [1.0], 2.0, zp_rules)
    self.assertEqual(float(after_zp.log_radius[0]), 0.0)
    self.assertEqual(int(after_zp.unit[0]), 1)
    # Negative control: Q_P allows the parent move above the Gauss point.
    qp_rules = _rules(
        domain=_movement.Domain.Q_P, upward_vertex=_movement.Vertex.CROSS
    )
    after_qp = _move(params, [3], [1.0], 2.0, qp_rules)
    self.assertGreater(float(after_qp.log_radius[0]), 0.0)

  def test_zp_cross_stops_at_gauss_point_from_below(self):
    below = pml.array([1], log_radius=[-1.0], p=3)
    zp_rules = _rules(
        domain=_movement.Domain.Z_P, upward_vertex=_movement.Vertex.CROSS
    )
    after = _move(below, [3], [3.0], 2.0, zp_rules)
    self.assertEqual(float(after.log_radius[0]), 0.0)

  def test_child_is_independent_of_center_representative(self):
    # At r = 1/3 (n = 1), p = 3, D(2, 1/3) == D(-1, 1/3) == D(5, 1/3).
    # Descending via digit rho = 1 gives c = 2 + 1*3 = 5 for all three.
    reps = pml.array([2, -1, 5], log_radius=[-1.0, -1.0, -1.0], p=3)
    after = _move(reps, [1, 1, 1], [1.0, 1.0, 1.0], 10.0, _rules())
    np.testing.assert_array_equal(after.unit, [5, 5, 5])
    np.testing.assert_array_equal(after.valuation, [0, 0, 0])
    np.testing.assert_array_equal(after.log_radius, [-2.0, -2.0, -2.0])
    # Negative control: digit rho=2 gives 2 + 2*3 = 8, not 5.
    after_rho2 = _move(reps, [2, 2, 2], [1.0, 1.0, 1.0], 10.0, _rules())
    np.testing.assert_array_equal(after_rho2.unit, [8, 8, 8])

  def test_child_of_negative_valuation_center(self):
    # D(1/9, 3) == D(31/9, 3) (31/9 - 1/9 = 10/3, norm 3 <= 3), n = -1.
    # Descending via digit rho = 1 yields 1/9 + 1*3^{-1} = 4/9.
    neg_v = pml.array(
        unit=[1, 31], valuation=[-2, -2], log_radius=[1.0, 1.0], p=3
    )
    after = _move(neg_v, [1, 1], [1.0, 1.0], 10.0, _rules())
    np.testing.assert_array_equal(after.unit, [4, 4])
    np.testing.assert_array_equal(after.valuation, [-2, -2])
    np.testing.assert_array_equal(after.log_radius, [0.0, 0.0])

  def test_child_of_center_divisible_by_radius(self):
    # D(0, 1) == D(1, 1) == D(-2, 1): descending via rho = 2 gives c = 2.
    gauss_reps = pml.array([0, 1, -2], log_radius=[0.0, 0.0, 0.0], p=3)
    after = _move(gauss_reps, [2, 2, 2], [1.0, 1.0, 1.0], 10.0, _rules())
    np.testing.assert_array_equal(after.unit, [2, 2, 2])
    np.testing.assert_array_equal(after.valuation, [0, 0, 0])

  @parameterized.parameters(
      # (unit dtype, digits K of p = 3 in that dtype)
      (jnp.int8, 4),
      (jnp.int16, 9),
      (jnp.int32, 19),
      (jnp.int64, 39),
  )
  def test_descent_to_last_digit_keeps_unit_dtype(self, dtype, k):
    _skip_if_unavailable(self, dtype)
    params = pml.array(jnp.array([1], dtype=dtype), log_radius=[-(k - 1)], p=3)
    down = _move(params, [2], [1.0], 1.0, _rules())
    self.assertEqual(down.unit.dtype, jnp.dtype(dtype))
    self.assertEqual(down.valuation.dtype, jnp.dtype(dtype))
    self.assertEqual(down.log_radius.dtype, params.log_radius.dtype)
    self.assertEqual(float(down.log_radius[0]), float(-k))
    self.assertEqual(int(down.unit[0]), 1 + 2 * 3 ** (k - 1))

  @parameterized.parameters(
      # (unit dtype, digits K of p = 3 in that dtype)
      (jnp.int8, 4),
      (jnp.int16, 9),
      (jnp.int32, 19),
      (jnp.int64, 39),
  )
  def test_descent_past_last_digit_is_blocked(self, dtype, k):
    _skip_if_unavailable(self, dtype)
    full = pml.array(
        jnp.array([1 + 2 * 3 ** (k - 1)], dtype=dtype), log_radius=[-k], p=3
    )
    blocked = _move(full, [1], [1.0], 1.0, _rules())
    self.assertEqual(float(blocked.log_radius[0]), float(-k))
    self.assertEqual(int(blocked.unit[0]), 1 + 2 * 3 ** (k - 1))
    # Negative control: the upward move from depth k succeeds.
    up = _move(full, [3], [1.0], 1.0, _rules())
    self.assertEqual(float(up.log_radius[0]), float(-(k - 1)))

  def test_descent_past_laurent_capacity_is_blocked(self):
    # p=2, int32 (K=31), u=1, v=-32, log_radius=1.0 (n=-1): the child via 1
    # needs 32 digits.
    laurent = pml.array(
        unit=jnp.array([1], dtype=jnp.int32),
        valuation=jnp.array([-32], dtype=jnp.int32),
        log_radius=[1.0],
        p=2,
    )
    after = _move(laurent, [1], [1.0], 10.0, _rules())
    self.assertEqual(float(after.log_radius[0]), 1.0)
    self.assertEqual(int(after.unit[0]), 1)

  def test_descent_blocked_at_float32_integer_limit(self):
    # From level 2**24, the child level 2**24 + 1 is not a float32, so its log
    # radius would round back to -2**24.
    self.assertEqual(float(jnp.float32(-(2.0**24) - 1.0)), -(2.0**24))
    deepest = pml.array(
        jnp.array([0], dtype=jnp.int32), log_radius=[-(2.0**24)], p=3
    )
    np.testing.assert_array_equal(_movement.at_capacity(deepest), [True])
    _, moved, _, _ = _clip_ev_jit(_rules())(
        deepest,
        jnp.array([1], dtype=jnp.int32),
        jnp.array([1.0], dtype=jnp.float32),
        jnp.float32(1.0),
    )
    np.testing.assert_array_equal(moved, [False])
    # Negative control: one level up, the child level 2**24 is exact.
    above = pml.array(
        jnp.array([0], dtype=jnp.int32), log_radius=[-(2.0**24) + 1.0], p=3
    )
    np.testing.assert_array_equal(_movement.at_capacity(above), [False])

  def test_upward_move_with_overflowing_radius_and_step(self):
    # At p = 3, r = 3**100 ~ 5.2e47 and step 1e38 * 10 = 1e39 both overflow
    # float32. The new radius 3**100 + 1e39 has log_3 within 2e-9 of 100.
    self.assertEqual(float(jnp.float32(3.0) ** 100.0), np.inf)
    params = pml.array([0], log_radius=[100.0], p=3)
    rules = _rules(upward_vertex=_movement.Vertex.CROSS)
    # Under jit, `jax.debug_nans` checks only the outputs, and later `where`s
    # mask an intermediate NaN, so the move runs eagerly.
    with jax.debug_nans(True), jax.disable_jit():
      after = _move(params, [3], [1e38], 10.0, rules)
    np.testing.assert_array_equal(after.log_radius, [100.0])

  def test_downward_move_with_overflowing_radius_and_step(self):
    # At p = 3, r = 3**100 ~ 5.2e47 and step 1e38 * 10 = 1e39 both overflow
    # float32. The new radius 3**100 - 1e39 has log_3 within 2e-9 of 100.
    params = pml.array([0], log_radius=[100.0], p=3)
    with jax.debug_nans(True), jax.disable_jit():
      after = _move(params, [0], [1e38], 10.0, _rules())
    np.testing.assert_array_equal(after.log_radius, [100.0])

  def test_tiny_step_moves(self):
    # Tiny step 2**-70 from r=1 at p=2 does not cancel to 0.0.
    params = pml.array([0], log_radius=[0.0], p=2)
    after = _move(params, [0], [2.0**-70], 1.0, _rules())
    self.assertLess(float(after.log_radius[0]), 0.0)
    # Negative control: zero speed leaves log_radius at 0.0.
    stay = _move(params, [0], [0.0], 1.0, _rules())
    self.assertEqual(float(stay.log_radius[0]), 0.0)

  def test_upward_move_from_subnormal_radius(self):
    # Initial radius 2**-147 (a subnormal float32) moving up at speed 1 for
    # time 2 reaches r = 2**-147 + 2, whose log radius rounds to 1.
    params = pml.array([0], log_radius=[-147.0], p=2)
    after = _move(
        params, [2], [1.0], 2.0, _rules(upward_vertex=_movement.Vertex.CROSS)
    )
    self.assertEqual(float(after.log_radius[0]), 1.0)

  def test_nan_log_radius_stays_nan(self):
    params = pml.array([1], log_radius=[jnp.nan], p=3)
    after = _move(params, [0], [1.0], 1.0, _rules())
    self.assertTrue(np.isnan(float(after.log_radius[0])))

  def test_non_parray_leaves_pass_through_under_jit(self):
    params = {
        'A': pml.array([[1, 2, 1]], log_radius=[[0.0, -1.0, 0.0]], p=3),
        'meta': 42,
    }
    ray = {'A': jnp.array([[0, 2, -1]], dtype=jnp.int32), 'meta': None}
    speed = {'A': jnp.array([[0.25, 3.0, 0.0]], jnp.float32), 'meta': None}
    after = _apply_jit()(params, _clip_jit(params, ray, speed, 0.5, _rules()))
    self.assertEqual(after['meta'], 42)
    # A[0,1] (c=2, n=1) reaches its vertex 1/9 at time (1/3 - 1/9)/3 = 2/27
    # and takes child 2 + 2*3 = 8; A[0,0] (c=1, n=0) takes child 0 of its vertex
    # and stops short of the next one; A[0,2] stays.
    np.testing.assert_array_equal(after['A'].unit, [[0, 8, 1]])
    log_r = np.asarray(after['A'].log_radius)
    self.assertEqual(log_r[0, 1], -2.0)
    self.assertAlmostEqual(
        float(log_r[0, 0]), math.log(1 - 0.25 * 2 / 27) / math.log(3), places=5
    )
    self.assertEqual(log_r[0, 2], 0.0)

  def test_large_prime_downward_move_stops_short_of_vertex(self):
    # p = 100000007: from radius 1, speed 0.99999994 (float32) for time 1
    # reaches r = 1 - 0.99999994 = 5.96e-8, above the next vertex 1/p ~ 1e-8.
    p = 100000007
    params = pml.array([0], log_radius=[0.0], p=p)
    speed = np.float32(0.99999994)
    upd = _clip_jit(
        params,
        jnp.array([0], jnp.int32),
        jnp.array([speed], jnp.float32),
        1.0,
        _rules(),
    )
    self.assertEqual(float(upd.time), 1.0)  # not clipped
    after = _apply_jit()(params, upd)
    expected = math.log(1.0 - float(speed)) / math.log(p)
    self.assertAlmostEqual(float(after.log_radius[0]), expected, places=4)
    # Negative control: the result is above the vertex at log radius -1.
    self.assertGreater(float(after.log_radius[0]), -0.99)

  def test_large_prime_open_edge_arrival_time(self):
    # At p = 100000007 and log radius 0.98, the distance down to vertex 0 is
    # p**0.98 - 1 ~ 6.69e7, which takes time ~6.69 at speed 1e7.
    p = 100000007
    log_r = np.float32(0.98)
    with decimal.localcontext() as ctx:
      ctx.prec = 90
      log_r_q = fractions.Fraction(float(log_r))
      log_r_d = decimal.Decimal(log_r_q.numerator) / decimal.Decimal(
          log_r_q.denominator
      )
      gap_d = (log_r_d * decimal.Decimal(p).ln()).exp() - decimal.Decimal(1)
      scaled_gap = gap_d / decimal.Decimal(10_000_000)
      self.assertGreater(scaled_gap, decimal.Decimal(6))
      self.assertLess(scaled_gap, decimal.Decimal(7))
    params = pml.array([0], log_radius=[log_r], p=p)
    clip_ev = _clip_ev_jit(_rules())
    ray = jnp.array([0], dtype=jnp.int32)
    speed = jnp.array([1e7], dtype=jnp.float32)
    _, _, arrived_6, clipped_6 = clip_ev(params, ray, speed, jnp.float32(6.0))
    self.assertEqual((arrived_6.tolist(), bool(clipped_6)), ([False], False))
    # Negative control: requested_time = 7.0 > t_hit ~ 6.69 clips onto vertex 0.
    _, _, arrived_7, clipped_7 = clip_ev(params, ray, speed, jnp.float32(7.0))
    self.assertEqual((arrived_7.tolist(), bool(clipped_7)), ([True], True))

  def test_underflowing_vertex_distance_still_lands(self):
    # At p = 3 and log radius -95, the radius 3**-95 ~ 4.7e-46 and the distance
    # to the next vertex both underflow to 0 in float32.
    self.assertEqual(float(jnp.float32(3.0) ** -95.0), 0.0)
    params = pml.array([0], log_radius=[-95.0], p=3)
    upd, moved, arrived, clipped = _clip_ev_jit(_rules())(
        params,
        jnp.array([0], dtype=jnp.int32),
        jnp.array([1.0], dtype=jnp.float32),
        jnp.float32(1.0),
    )
    self.assertGreater(float(upd.time), 0.0)
    self.assertEqual(
        (moved.tolist(), arrived.tolist(), bool(clipped)),
        ([True], [True], True),
    )
    self.assertEqual(float(_apply_jit()(params, upd).log_radius[0]), -96.0)

  def test_underflowing_vertex_distance_at_large_prime(self):
    # At p = 100000007 and log radius -6, the radius p**-6 ~ 1e-48 underflows.
    p = 100000007
    params = pml.array([0], log_radius=[-6.0], p=p)
    after = _move(params, [0], [1.0], 1.0, _rules())
    self.assertEqual(float(after.log_radius[0]), -7.0)
    # Reference at normal radius (~1e-32): also lands one level lower.
    params_4 = pml.array([0], log_radius=[-4.0], p=p)
    self.assertEqual(
        float(_move(params_4, [0], [1.0], 1.0, _rules()).log_radius[0]), -5.0
    )

  @parameterized.named_parameters(
      # (ray, domain, upward vertex, moved, log radius after time 2 at speed 1)
      ('down', 0, _movement.Domain.Q_P, _movement.Vertex.CROSS, False, -np.inf),
      (
          'up_stop',
          3,
          _movement.Domain.Q_P,
          _movement.Vertex.STOP,
          False,
          -np.inf,
      ),
      # Z_P clips at the Gauss point after distance 1.
      (
          'up_cross_zp',
          3,
          _movement.Domain.Z_P,
          _movement.Vertex.CROSS,
          True,
          0.0,
      ),
      # Q_P moves the full distance 2: log_3(2).
      (
          'up_cross_qp',
          3,
          _movement.Domain.Q_P,
          _movement.Vertex.CROSS,
          True,
          math.log(2) / math.log(3),
      ),
  )
  def test_exact_point(self, ray, domain, upward_vertex, moved, expected):
    params = pml.array([1], log_radius=[-np.inf], p=3)
    rules = _rules(domain=domain, upward_vertex=upward_vertex)
    upd, moved_mask, _, _ = _clip_ev_jit(rules)(
        params,
        jnp.array([ray], dtype=jnp.int32),
        jnp.array([1.0], dtype=jnp.float32),
        jnp.float32(2.0),
    )
    self.assertEqual(moved_mask.tolist(), [moved])
    after = _apply_jit()(params, upd)
    self.assertAlmostEqual(float(after.log_radius[0]), expected, places=6)
    self.assertEqual(int(after.unit[0]), 1)

  @parameterized.parameters(jnp.float32, jnp.float64)
  def test_is_pos_finite_treats_subnormals_as_zero(self, dtype):
    _skip_if_unavailable(self, dtype)
    info = np.finfo(dtype)
    sample = np.array(
        [
            info.smallest_subnormal,
            -info.smallest_subnormal,
            info.tiny / 2,
            info.tiny,
            1.0,
            0.0,
            -0.0,
            -1.0,
            np.inf,
            np.nan,
        ],
        dtype=dtype,
    )
    self.assertEqual(
        _movement.is_pos_finite(jnp.asarray(sample)).tolist(),
        [False, False, False, True, True, False, False, False, False, False],
    )

  @parameterized.parameters(jnp.float32, jnp.float64)
  def test_floor_and_ceil_of_subnormals(self, dtype):
    _skip_if_unavailable(self, dtype)
    s = np.finfo(dtype).smallest_subnormal
    sample = jnp.asarray(np.array([s, -s, 0.0, -1.5], dtype=dtype))
    np.testing.assert_array_equal(
        _movement.floor(sample), [0.0, -1.0, 0.0, -2.0]
    )
    np.testing.assert_array_equal(_movement.ceil(sample), [1.0, 0.0, 0.0, -1.0])

  @parameterized.parameters(jnp.float32, jnp.float64)
  def test_is_nonneg_keeps_sign_of_subnormals(self, dtype):
    _skip_if_unavailable(self, dtype)
    s = np.finfo(dtype).smallest_subnormal
    sample = jnp.asarray(np.array([0.0, -0.0, s, -s, 1.0, -1.0], dtype=dtype))
    self.assertEqual(
        _movement.is_nonneg(sample).tolist(),
        [True, True, True, False, True, False],
    )

  @parameterized.parameters(jnp.float32, jnp.float64)
  def test_is_nonneg_excludes_nan(self, dtype):
    _skip_if_unavailable(self, dtype)
    sample = jnp.asarray(np.array([np.nan, -np.nan, np.inf], dtype=dtype))
    np.testing.assert_array_equal(
        _movement.is_nonneg(sample), [False, False, True]
    )

  def test_zp_moves_up_from_negative_subnormal_log_radius(self):
    # Log radius -2**-149 is below the Gauss point, so Z_P allows moving up.
    params = pml.array([0], log_radius=[-(2.0**-149)], p=3)
    zp_rules = _rules(
        domain=_movement.Domain.Z_P, upward_vertex=_movement.Vertex.CROSS
    )
    clip_ev = _clip_ev_jit(zp_rules)
    ray = jnp.array([3], dtype=jnp.int32)
    speed = jnp.array([1.0], dtype=jnp.float32)
    upd, moved, arrived, _ = clip_ev(params, ray, speed, jnp.float32(1.0))
    self.assertEqual((moved.tolist(), arrived.tolist()), ([True], [True]))
    self.assertEqual(float(_apply_jit()(params, upd).log_radius[0]), 0.0)
    # Negative control: log radius +2**-149 is above the Gauss point.
    above = pml.array([0], log_radius=[2.0**-149], p=3)
    _, moved_above, _, _ = clip_ev(above, ray, speed, jnp.float32(1.0))
    self.assertEqual(moved_above.tolist(), [False])

  def test_canonical_children_match_literals(self):
    # D(7, 1/9) at p = 3: 7 mod 9 = 7, children 7 + rho 9 = 7, 16, 25.
    x = pml.array([7, 0, 5], log_radius=[-2.0, -1.0, -1.5], p=3)
    unit, valuation, fits = _movement.children(x)
    self.assertEqual(unit[0].tolist(), [7, 16, 25])
    self.assertEqual(valuation[0].tolist(), [0, 0, 0])
    # D(0, 1/3): children rho * 3 as (unit, valuation) = (0, 0), (1, 1), (2, 1).
    self.assertEqual(unit[1].tolist(), [0, 1, 2])
    self.assertEqual(valuation[1].tolist(), [0, 1, 1])
    self.assertTrue(bool(fits[0]) and bool(fits[1]))
    np.testing.assert_array_equal(
        _movement.is_vertex(x.log_radius), [True, True, False]
    )
    # A representative 7 + 9 = 16 of the same disk gives the same children.
    other, _, _ = _movement.children(pml.array([16], log_radius=[-2.0], p=3))
    self.assertEqual(other[0].tolist(), [7, 16, 25])

  @parameterized.parameters(
      # (unit dtype, unit, log radius, at capacity)
      (jnp.int32, 1, -19.0, True),  # K = 19 digits: the 20th does not fit
      (jnp.int32, 1, -18.0, False),
      (jnp.int32, 0, -25.0, False),  # zero center: children rho p**n
      (jnp.int8, 0, 200.0, True),  # level -200 is below int8's range
      (jnp.int8, 0, 100.0, False),  # level -100 is inside it
      # float32 holds every integer in [-2**24, 2**24]; the child of level n is
      # level n + 1.
      (jnp.int32, 0, 2.0**24, False),  # level -2**24 and its child are exact
      (jnp.int32, 0, 2.0**24 + 2.0, True),  # level -2**24 - 2 is not
  )
  def test_capacity(self, dtype, unit, log_radius, expected):
    x = pml.array(jnp.asarray([unit], dtype), log_radius=[log_radius], p=3)
    self.assertEqual(bool(_movement.at_capacity(x)[0]), expected)
    if not expected and unit == 0:
      # Children rho p**n keep the exact level n = -log_radius.
      _, valuation, _ = _movement.children(x)
      self.assertEqual(int(valuation[0, 1]), -int(log_radius))

  def test_capacity_and_child_substitution_at_large_prime(self):
    """`at_capacity` and `child_substitution` take memory independent of p."""

    def max_intermediate_size(fn, *args):
      sizes = [0]
      for eqn in jax.make_jaxpr(fn)(*args).jaxpr.eqns:
        sizes.extend(math.prod(v.aval.shape) for v in eqn.outvars)
      return max(sizes)

    # p = 100000007 has one digit in int32 (p**2 > 2**31), so the vertex at
    # level 1 of unit 1 is at capacity and the zero center is not.
    p = 100000007
    x = pml.array(
        jnp.array([1, 0], dtype=jnp.int32), log_radius=[-1.0, -1.0], p=p
    )
    self.assertEqual(_movement.at_capacity(x).tolist(), [True, False])
    unit, valuation = _movement.child_substitution(
        x, jnp.array([5, 5], dtype=jnp.int32), jnp.array([False, True])
    )
    # The child via 5 of D(0, 1/p) is 5 p.
    self.assertEqual((unit.tolist(), valuation.tolist()), ([1, 5], [0, 1]))
    self.assertLess(max_intermediate_size(_movement.at_capacity, x), 100)
    self.assertLess(
        max_intermediate_size(
            _movement.child_substitution,
            x,
            jnp.array([5, 5], dtype=jnp.int32),
            jnp.array([False, True]),
        ),
        100,
    )
    # Negative control: children builds p children per element.
    small = pml.array([1], log_radius=[-1.0], p=101)
    self.assertGreaterEqual(
        max_intermediate_size(_movement.children, small), 101
    )

  def test_simultaneous_arrivals_land_exactly_with_float32_event_flags(self):
    """Exact ties in arrival time, compared in float32.

    Each case has arrivals that tie exactly in rational arithmetic. The float32
    arrival times may differ by one unit in the last place (ULP), which can
    change the `arrived` and `clipped` flags but leaves every coordinate at its
    exact landing radius.
    """
    rules = _rules()
    clip_ev = _clip_ev_jit(rules)
    apply_jit = _apply_jit()

    with self.subTest('downward_open_edges'):
      # 1. Downward on three open edges at p = 3, speeds scaled by 3**k: each
      # reaches its vertex at the same exact time.
      params_open = pml.array(
          [0, 0, 0], log_radius=[-1.375, -0.375, 0.625], p=3
      )
      upd, _, arrived, clipped = clip_ev(
          params_open,
          jnp.zeros(3, dtype=jnp.int32),
          jnp.array([0.75, 0.75 * 3.0, 0.75 * 9.0], dtype=jnp.float32),
          jnp.float32(10.0),
      )
      np.testing.assert_array_equal(
          np.asarray(apply_jit(params_open, upd).log_radius), [-2.0, -1.0, 0.0]
      )
      self.assertTrue(bool(clipped))
      # Coordinate 0's float32 arrival time is 1 ULP later than the others', so
      # it is not flagged as arrived, although it lands on its vertex.
      self.assertEqual(arrived.tolist(), [False, True, True])
      # Negative control: speed 0.75 * 10 instead of 0.75 * 9 breaks the tie, so
      # only coordinate 2 arrives and the others stop short of their vertices.
      upd_nc, _, arrived_nc, _ = clip_ev(
          params_open,
          jnp.zeros(3, dtype=jnp.int32),
          jnp.array([0.75, 0.75 * 3.0, 0.75 * 10.0], dtype=jnp.float32),
          jnp.float32(10.0),
      )
      self.assertEqual(arrived_nc.tolist(), [False, False, True])
      after_nc = np.asarray(apply_jit(params_open, upd_nc).log_radius)
      self.assertGreater(after_nc[0], -2.0)
      self.assertGreater(after_nc[1], -1.0)

    with self.subTest('upward_open_edges'):
      # 2. The same edges upward.
      upd_up, _, arrived_up, clipped_up = clip_ev(
          params_open,
          jnp.full(3, 3, dtype=jnp.int32),
          jnp.array([0.5, 1.5, 4.5], dtype=jnp.float32),
          jnp.float32(10.0),
      )
      self.assertEqual(arrived_up.tolist(), [True, True, True])
      self.assertTrue(bool(clipped_up))
      np.testing.assert_array_equal(
          np.asarray(apply_jit(params_open, upd_up).log_radius),
          [-1.0, 0.0, 1.0],
      )

    with self.subTest('upward_from_vertices'):
      # 3. Upward from vertices at two levels: log_r = [-2, -1] with speeds
      # [1, 3] both take time (1/3 - 1/9) / 1 = (1 - 1/3) / 3 = 2/9.
      params_vert = pml.array([0, 0], log_radius=[-2.0, -1.0], p=3)
      upd_v, _, arrived_v, clipped_v = clip_ev(
          params_vert,
          jnp.array([3, 3], dtype=jnp.int32),
          jnp.array([1.0, 3.0], dtype=jnp.float32),
          jnp.float32(1.0),
      )
      self.assertEqual(arrived_v.tolist(), [True, True])
      self.assertTrue(bool(clipped_v))
      np.testing.assert_array_equal(
          np.asarray(apply_jit(params_vert, upd_v).log_radius), [-1.0, 0.0]
      )

    with self.subTest('arrival_at_requested_time'):
      # 4. Arrival exactly at the requested time: from log_r = 1 down to 0 at
      # p = 3 is distance 3 - 1 = 2, which takes 2 / 4 = 0.5 at speed 4.
      params_req = pml.array([0], log_radius=[1.0], p=3)
      upd_req, _, arrived_req, clipped_req = clip_ev(
          params_req,
          jnp.array([0], dtype=jnp.int32),
          jnp.array([4.0], dtype=jnp.float32),
          jnp.float32(0.5),
      )
      self.assertEqual(arrived_req.tolist(), [True])
      self.assertEqual(float(apply_jit(params_req, upd_req).log_radius[0]), 0.0)
      # The float32 arrival time is 1 ULP below 0.5, so the step is flagged as
      # clipped.
      self.assertTrue(bool(clipped_req))

  def test_is_vertex_bitcast_avoids_fpu_round(self):
    # Bitcast integer test avoids float round, which flushes subnormals such
    # as 2**-149 to 0.0 on denormals-are-zero/flush-to-zero (DAZ/FTZ) backends.
    sample = jnp.asarray(
        [
            0.0,
            -0.0,
            -1.0,
            1.5,
            3.0,
            3.5,
            2.0**-149,
            -(2.0**-149),
            1.0 - 2.0**-24,
            2.0**22 + 0.5,
            2.0**22 + 1.0,
            2.0**23 + 1.0,
            jnp.inf,
            -jnp.inf,
            jnp.nan,
        ],
        dtype=jnp.float32,
    )
    jaxpr = jax.make_jaxpr(_movement.is_vertex)(sample)
    prim_names = {eqn.primitive.name for eqn in jaxpr.jaxpr.eqns}
    self.assertIn('bitcast_convert_type', prim_names)
    self.assertNotIn('round', prim_names)
    self.assertEqual(
        _movement.is_vertex(sample).tolist(),
        [
            True,
            True,
            True,
            False,
            True,
            False,
            False,
            False,
            False,
            False,
            True,
            True,
            False,
            False,
            False,
        ],
    )

  def test_upward_move_with_overflowing_step_from_finite_radius(self):
    # At p = 3, r = 1 and step = 1e38 * 10 = 1e39 overflows float32, yet
    # log_3(1 + 1e39) ~ 81.74 is finite.
    np.testing.assert_array_equal(jnp.float32(1e38) * jnp.float32(10.0), np.inf)
    params = pml.array([0], log_radius=[0.0], p=3)
    rules = _rules(upward_vertex=_movement.Vertex.CROSS)
    with jax.debug_nans(True), jax.disable_jit():
      after = _move(params, [3], [1e38], 10.0, rules)
    np.testing.assert_allclose(
        after.log_radius, [39 * math.log(10) / math.log(3)], rtol=1e-5
    )

  def test_upward_vertex_stop_clips_when_delta_overflows(self):
    # At p = 5 and log_radius = 55, delta_up = 4 * 5**55 ~ 1.11e39 overflows
    # float32, but at speed 1e38 the arrival time 4 * 5**55 / 1e38 ~ 11.102 is
    # finite.
    np.testing.assert_array_equal(
        jnp.float32(5.0) ** 55.0 * jnp.float32(4.0), np.inf
    )
    params = pml.array([0], log_radius=[55.0], p=5)
    ray = jnp.array([5], dtype=jnp.int32)
    speed = jnp.array([1e38], dtype=jnp.float32)
    rules = _rules(upward_vertex=_movement.Vertex.STOP)
    t_hit = 4 * 5**55 / 1e38

    with self.subTest('clips_above_arrival_time'):
      with jax.debug_nans(True), jax.disable_jit():
        upd, moved, arrived, clipped = _movement.clip_with_events(
            params, ray, speed, jnp.float32(20.0), rules
        )
        after = _movement.apply_updates(params, upd)
      np.testing.assert_allclose(upd.time, t_hit, rtol=1e-5)
      np.testing.assert_array_equal(moved, [True])
      np.testing.assert_array_equal(arrived, [True])
      np.testing.assert_array_equal(clipped, True)
      np.testing.assert_array_equal(after.log_radius, [56.0])

    with self.subTest('stops_short_below_arrival_time'):
      with jax.debug_nans(True), jax.disable_jit():
        upd, moved, arrived, clipped = _movement.clip_with_events(
            params, ray, speed, jnp.float32(5.0), rules
        )
        after = _movement.apply_updates(params, upd)
      np.testing.assert_array_equal(upd.time, jnp.float32(5.0))
      np.testing.assert_array_equal(moved, [True])
      np.testing.assert_array_equal(arrived, [False])
      np.testing.assert_array_equal(clipped, False)
      np.testing.assert_allclose(
          after.log_radius, [math.log(5**55 + 5e38) / math.log(5)], rtol=1e-5
      )

  def test_exact_point_upward_move_with_underflowing_step(self):
    # Coord 1 at log_radius = -95 clips the step time to finfo(float32).tiny;
    # coord 0 is an exact point moving up at speed 1e-8, so speed * h underflows
    # float32 to 0 while log_3(1e-8 * tiny) ~ -96.26 stays finite.
    tiny = np.finfo(np.float32).tiny
    np.testing.assert_array_equal(jnp.float32(1e-8) * jnp.float32(tiny), 0.0)
    params = pml.array([1, 0], log_radius=[-np.inf, -95.0], p=3)
    rules = _rules(upward_vertex=_movement.Vertex.CROSS)
    with jax.debug_nans(True), jax.disable_jit():
      upd, moved, arrived, clipped = _movement.clip_with_events(
          params,
          jnp.array([3, 0], dtype=jnp.int32),
          jnp.array([1e-8, 1.0], dtype=jnp.float32),
          jnp.float32(1.0),
          rules,
      )
      after = _movement.apply_updates(params, upd)
    np.testing.assert_array_equal(upd.time, jnp.float32(tiny))
    np.testing.assert_array_equal(moved, [True, True])
    np.testing.assert_array_equal(arrived, [False, True])
    np.testing.assert_array_equal(clipped, True)
    expected_log_r0 = (math.log(1e-8) + math.log(float(tiny))) / math.log(3)
    np.testing.assert_allclose(
        after.log_radius, [expected_log_r0, -96.0], rtol=1e-5
    )

  def test_int64_prime_above_int32_max(self):
    _skip_if_unavailable(self, jnp.int64)
    p = 2147483659  # Next prime above 2**31 - 1; wraps negative in int32.
    params = pml.array(jnp.array([0], dtype=jnp.int64), log_radius=[0.0], p=p)
    rules = _rules()

    with self.subTest('upward'):
      ray = jnp.array([p], dtype=jnp.int64)
      speed = jnp.array([float(p)], dtype=jnp.float32)
      upd, moved, arrived, _ = _movement.clip_with_events(
          params, ray, speed, jnp.float32(2.0), rules
      )
      after = _movement.apply_updates(params, upd)
      self.assertEqual(upd.ray.dtype, jnp.int64)
      np.testing.assert_array_equal(upd.ray, [p])
      np.testing.assert_array_equal(moved, [True])
      np.testing.assert_array_equal(arrived, [True])
      np.testing.assert_array_equal(after.log_radius, [1.0])

    with self.subTest('downward'):
      digit = 2**31
      ray = jnp.array([digit], dtype=jnp.int64)
      speed = jnp.array([1.0], dtype=jnp.float32)
      upd, moved, arrived, _ = _movement.clip_with_events(
          params, ray, speed, jnp.float32(2.0), rules
      )
      after = _movement.apply_updates(params, upd)
      self.assertEqual(upd.ray.dtype, jnp.int64)
      np.testing.assert_array_equal(upd.ray, [digit])
      np.testing.assert_array_equal(moved, [True])
      np.testing.assert_array_equal(arrived, [True])
      np.testing.assert_array_equal(after.unit, [digit])
      np.testing.assert_array_equal(after.valuation, [0])
      np.testing.assert_array_equal(after.log_radius, [-1.0])

  def test_apply_updates_with_landed_none(self):
    params = pml.array([0, 0], log_radius=[0.0, 0.0], p=3)
    upd = _movement.Update(
        ray=jnp.array([0, 0], dtype=jnp.int32),
        speed=jnp.array([0.5, 0.25], dtype=jnp.float32),
        time=jnp.float32(4 / 3),
        rules=_rules(),
        landed=None,
    )
    after = _movement.apply_updates(params, upd)
    np.testing.assert_array_equal(after.log_radius[0], -1.0)
    np.testing.assert_allclose(
        3.0 ** np.asarray(after.log_radius, dtype=np.float64),
        [1 / 3, 2 / 3],
        rtol=1e-6,
    )

  def test_whole_line_disk_stays_fixed(self):
    params = pml.array([1, 1], log_radius=[jnp.inf, jnp.inf], p=3)
    ray = jnp.array([0, 3], dtype=jnp.int32)
    speed = jnp.array([1.0, 1.0], dtype=jnp.float32)
    for domain in (_movement.Domain.Q_P, _movement.Domain.Z_P):
      for upward_vertex in (_movement.Vertex.STOP, _movement.Vertex.CROSS):
        rules = _rules(domain=domain, upward_vertex=upward_vertex)
        with self.subTest(domain=domain, upward_vertex=upward_vertex):
          with jax.debug_nans(True), jax.disable_jit():
            upd, moved, arrived, clipped = _movement.clip_with_events(
                params, ray, speed, jnp.float32(1.0), rules
            )
            after = _movement.apply_updates(params, upd)
          np.testing.assert_array_equal(moved, [False, False])
          np.testing.assert_array_equal(arrived, [False, False])
          np.testing.assert_array_equal(clipped, False)
          np.testing.assert_array_equal(after.log_radius, [np.inf, np.inf])
          np.testing.assert_array_equal(after.unit, [1, 1])

  def test_non_positive_requested_time_does_not_move(self):
    params = pml.array([1], log_radius=[0.0], p=3)
    ray = jnp.array([0], dtype=jnp.int32)
    speed = jnp.array([1.0], dtype=jnp.float32)
    for req_time in (0.0, -1.0, float(np.finfo(np.float32).smallest_subnormal)):
      with self.subTest(requested_time=req_time):
        with jax.debug_nans(True), jax.disable_jit():
          upd, moved, arrived, clipped = _movement.clip_with_events(
              params, ray, speed, jnp.float32(req_time), _rules()
          )
          after = _movement.apply_updates(params, upd)
        np.testing.assert_array_equal(moved, [False])
        np.testing.assert_array_equal(arrived, [False])
        np.testing.assert_array_equal(clipped, False)
        np.testing.assert_array_equal(after.log_radius, [0.0])
        np.testing.assert_array_equal(after.unit, [1])

  @parameterized.named_parameters(
      # (p, dtype, log_r, ray, speed, rules, target_level, is_down)
      ('downward_p3', 3, jnp.int32, -5.0, 0, 7.0, _rules(), -6.0, True),
      (
          'upward_stop_p2',
          2,
          jnp.int32,
          -5.0,
          2,
          7.0,
          _rules(upward_vertex=_movement.Vertex.STOP),
          -4.0,
          False,
      ),
      (
          'downward_large_prime_int32',
          100000007,
          jnp.int32,
          0.0,
          0,
          3.0,
          _rules(),
          -1.0,
          True,
      ),
      (
          'downward_large_prime_int64',
          2147483659,
          jnp.int64,
          0.0,
          0,
          3.0,
          _rules(),
          -1.0,
          True,
      ),
  )
  def test_near_arrival_does_not_overshoot_or_stall(
      self, p, dtype, log_r, ray_val, speed_val, rules, target, is_down
  ):
    _skip_if_unavailable(self, dtype)
    params = pml.array(jnp.array([0], dtype=dtype), log_radius=[log_r], p=p)
    ray = jnp.array([ray_val], dtype=dtype)
    speed = jnp.array([speed_val], dtype=jnp.float32)
    with jax.debug_nans(True), jax.disable_jit():
      upd_hit, _, arrived_hit, clipped_hit = _movement.clip_with_events(
          params, ray, speed, jnp.float32(1.0), rules
      )
      np.testing.assert_array_equal(arrived_hit, [True])
      np.testing.assert_array_equal(clipped_hit, True)

      h_below = np.nextafter(np.float32(upd_hit.time), np.float32(0.0))
      upd, moved, arrived, clipped = _movement.clip_with_events(
          params, ray, speed, jnp.float32(h_below), rules
      )
      after = _movement.apply_updates(params, upd)

    np.testing.assert_array_equal(moved, [True])
    np.testing.assert_array_equal(arrived, [False])
    np.testing.assert_array_equal(clipped, False)
    if is_down:
      # Must not overshoot below target_level or stall at log_r.
      np.testing.assert_array_equal(after.log_radius >= target, [True])
      np.testing.assert_array_equal(after.log_radius < log_r, [True])
    else:
      # Must not overshoot above target_level or stall at log_r.
      np.testing.assert_array_equal(after.log_radius <= target, [True])
      np.testing.assert_array_equal(after.log_radius > log_r, [True])
    np.testing.assert_allclose(after.log_radius, [target], atol=1e-4)

  def test_downward_delta_underflow_with_tiny_speed(self):
    # At p = 3 and log_radius = -95, delta_down = 2 * 3**-96 ~ 3.14e-46
    # underflows float32 to 0, yet at speed 1e-30 the true arrival time is
    # 2 * 3**-96 / 1e-30 ~ 3.1433e-16 (well above finfo.tiny).
    np.testing.assert_array_equal(jnp.float32(3.0) ** -95.0, 0.0)
    params = pml.array([0], log_radius=[-95.0], p=3)
    ray = jnp.array([0], dtype=jnp.int32)
    speed = jnp.array([1e-30], dtype=jnp.float32)
    rules = _rules()
    expected_t_hit = float(fractions.Fraction(2, 3**96) * 10**30)

    with self.subTest('moves_smoothly_before_arrival'):
      req_t = jnp.float32(1e-20)
      with jax.debug_nans(True), jax.disable_jit():
        upd, moved, arrived, clipped = _movement.clip_with_events(
            params, ray, speed, req_t, rules
        )
        after = _movement.apply_updates(params, upd)
      np.testing.assert_array_equal(upd.time, req_t)
      np.testing.assert_array_equal(moved, [True])
      np.testing.assert_array_equal(arrived, [False])
      np.testing.assert_array_equal(clipped, False)
      expected_log_r = -95.0 + math.log1p(
          -float(fractions.Fraction(3**95, 10**50))
      ) / math.log(3)
      np.testing.assert_allclose(after.log_radius, [expected_log_r], rtol=1e-6)
      np.testing.assert_array_equal(
          (after.log_radius > -96.0) & (after.log_radius < -95.0), [True]
      )

    with self.subTest('clips_at_accurate_arrival_time'):
      with jax.debug_nans(True), jax.disable_jit():
        upd, moved, arrived, clipped = _movement.clip_with_events(
            params, ray, speed, jnp.float32(1e-15), rules
        )
        after = _movement.apply_updates(params, upd)
      np.testing.assert_allclose(upd.time, expected_t_hit, rtol=1e-5)
      np.testing.assert_array_equal(moved, [True])
      np.testing.assert_array_equal(arrived, [True])
      np.testing.assert_array_equal(clipped, True)
      np.testing.assert_array_equal(after.log_radius, [-96.0])

  def test_open_edge_log_space_arrival_time(self):
    with self.subTest('downward_open_edge_underflow'):
      # At p = 3 and log_radius = -94.5, linear delta_down = 3**-95 * (3**0.5
      # - 1) underflows float32 to 0, while at speed 1e-30 the true arrival
      # time ~ 3.45e-16 is normal.
      np.testing.assert_array_equal(
          (jnp.float32(3.0) ** -95.0)
          * jnp.expm1(jnp.float32(0.5) * jnp.log(jnp.float32(3.0))),
          0.0,
      )
      params = pml.array([0], log_radius=[-94.5], p=3)
      ray = jnp.array([0], dtype=jnp.int32)
      speed = jnp.array([1e-30], dtype=jnp.float32)
      rules = _rules()
      expected_t_hit = math.exp(
          -95.0 * math.log(3.0)
          + math.log(math.sqrt(3.0) - 1.0)
          - math.log(1e-30)
      )

      req_t = jnp.float32(1e-17)
      with jax.debug_nans(True), jax.disable_jit():
        upd, moved, arrived, clipped = _movement.clip_with_events(
            params, ray, speed, req_t, rules
        )
        after = _movement.apply_updates(params, upd)
      np.testing.assert_array_equal(upd.time, req_t)
      np.testing.assert_array_equal(moved, [True])
      np.testing.assert_array_equal(arrived, [False])
      np.testing.assert_array_equal(clipped, False)
      ratio = math.exp(math.log(1e-30) + math.log(1e-17) + 94.5 * math.log(3.0))
      expected_log_r = -94.5 + math.log1p(-ratio) / math.log(3.0)
      np.testing.assert_allclose(after.log_radius, [expected_log_r], rtol=1e-6)
      np.testing.assert_array_equal(
          (after.log_radius > -95.0) & (after.log_radius < -94.5), [True]
      )

      with jax.debug_nans(True), jax.disable_jit():
        upd, moved, arrived, clipped = _movement.clip_with_events(
            params, ray, speed, jnp.float32(1e-15), rules
        )
        after = _movement.apply_updates(params, upd)
      np.testing.assert_allclose(upd.time, expected_t_hit, rtol=1e-5)
      np.testing.assert_array_equal(moved, [True])
      np.testing.assert_array_equal(arrived, [True])
      np.testing.assert_array_equal(clipped, True)
      np.testing.assert_array_equal(after.log_radius, [-95.0])

    with self.subTest('upward_open_edge_overflow'):
      # At p = 5 and log_radius = 55.5, linear delta_up = 5**56 * (1 - 5**-0.5)
      # ~ 7.67e38 overflows float32 to inf, while at speed 1e38 the true
      # arrival time ~ 7.67 is normal.
      np.testing.assert_array_equal(
          (jnp.float32(5.0) ** 56.0)
          * (-jnp.expm1(jnp.float32(-0.5) * jnp.log(jnp.float32(5.0)))),
          np.inf,
      )
      params = pml.array([0], log_radius=[55.5], p=5)
      ray = jnp.array([5], dtype=jnp.int32)
      speed = jnp.array([1e38], dtype=jnp.float32)
      rules = _rules(
          domain=_movement.Domain.Q_P, upward_vertex=_movement.Vertex.STOP
      )
      expected_t_hit = math.exp(
          56.0 * math.log(5.0) + math.log(1.0 - 5.0**-0.5) - math.log(1e38)
      )

      req_t = jnp.float32(1.0)
      with jax.debug_nans(True), jax.disable_jit():
        upd, moved, arrived, clipped = _movement.clip_with_events(
            params, ray, speed, req_t, rules
        )
        after = _movement.apply_updates(params, upd)
      np.testing.assert_array_equal(upd.time, req_t)
      np.testing.assert_array_equal(moved, [True])
      np.testing.assert_array_equal(arrived, [False])
      np.testing.assert_array_equal(clipped, False)
      expected_log_r = 55.5 + math.log1p(
          math.exp(math.log(1e38) - 55.5 * math.log(5.0))
      ) / math.log(5.0)
      np.testing.assert_allclose(after.log_radius, [expected_log_r], rtol=1e-5)
      np.testing.assert_array_equal(
          (after.log_radius > 55.5) & (after.log_radius < 56.0), [True]
      )

      with jax.debug_nans(True), jax.disable_jit():
        upd, moved, arrived, clipped = _movement.clip_with_events(
            params, ray, speed, jnp.float32(20.0), rules
        )
        after = _movement.apply_updates(params, upd)
      np.testing.assert_allclose(upd.time, expected_t_hit, rtol=1e-5)
      np.testing.assert_array_equal(moved, [True])
      np.testing.assert_array_equal(arrived, [True])
      np.testing.assert_array_equal(clipped, True)
      np.testing.assert_array_equal(after.log_radius, [56.0])

  def test_upward_stop_blocked_when_next_vertex_unrepresentable(self):
    # Beyond [-2**24, 2**24 - 1], adding 1.0 in float32 either rounds back to
    # the same value (e.g. 2**24, -2**24 - 4) or skips by 2 (e.g. -2**24 - 2,
    # 2**24 + 2). Under Vertex.STOP those coordinates stay stationary without
    # clipping sibling coordinates.
    rules = _rules(
        domain=_movement.Domain.Q_P, upward_vertex=_movement.Vertex.STOP
    )
    expected_sibling = math.log(2.0) / math.log(3.0)
    for extreme in (
        -float(1 << 24) - 4.0,
        -float(1 << 24) - 2.0,
        float(1 << 24),
        float(1 << 24) + 2.0,
    ):
      with self.subTest(extreme=extreme):
        params = pml.array([0, 0], log_radius=[extreme, 0.0], p=3)
        ray = jnp.array([3, 3], dtype=jnp.int32)
        speed = jnp.array([1.0, 1.0], dtype=jnp.float32)
        with jax.debug_nans(True), jax.disable_jit():
          upd, moved, arrived, clipped = _movement.clip_with_events(
              params, ray, speed, jnp.float32(1.0), rules
          )
          after = _movement.apply_updates(params, upd)
        np.testing.assert_array_equal(upd.time, jnp.float32(1.0))
        np.testing.assert_array_equal(moved, [False, True])
        np.testing.assert_array_equal(arrived, [False, False])
        np.testing.assert_array_equal(clipped, False)
        np.testing.assert_array_equal(after.log_radius[0], jnp.float32(extreme))
        np.testing.assert_allclose(
            after.log_radius[1], expected_sibling, rtol=1e-6
        )

    with self.subTest('boundary_representable'):
      # At -2**24, the next vertex -2**24 + 1 = -16777215 is exact in float32.
      params = pml.array([0], log_radius=[-float(1 << 24)], p=3)
      ray = jnp.array([3], dtype=jnp.int32)
      speed = jnp.array([1.0], dtype=jnp.float32)
      with jax.debug_nans(True), jax.disable_jit():
        upd, moved, arrived, clipped = _movement.clip_with_events(
            params, ray, speed, jnp.float32(1.0), rules
        )
        after = _movement.apply_updates(params, upd)
      np.testing.assert_array_equal(moved, [True])
      np.testing.assert_array_equal(arrived, [True])
      np.testing.assert_array_equal(clipped, True)
      np.testing.assert_array_equal(after.log_radius, [-float((1 << 24) - 1)])

  def test_extreme_inputs_produce_no_nans(self):
    fmax = float(np.finfo(np.float32).max)
    sub = float(np.finfo(np.float32).smallest_subnormal)
    log_r = np.array(
        [-np.inf, -fmax, -sub, 0.0, sub, fmax, np.inf] * 2, dtype=np.float32
    )
    params = pml.array(
        np.zeros(log_r.shape, dtype=np.int32), log_radius=log_r, p=3
    )
    rays = jnp.array([0] * 7 + [3] * 7, dtype=jnp.int32)
    for domain in (_movement.Domain.Q_P, _movement.Domain.Z_P):
      for upward_vertex in (_movement.Vertex.STOP, _movement.Vertex.CROSS):
        rules = _rules(domain=domain, upward_vertex=upward_vertex)
        for speed_val, req_t in (
            (0.0, 1.0),
            (1.0, np.inf),
            (fmax, 1.0),
            (sub, 1.0),
        ):
          with self.subTest(
              domain=domain,
              upward_vertex=upward_vertex,
              speed=speed_val,
              req_t=req_t,
          ):
            speed = jnp.full(log_r.shape, speed_val, dtype=jnp.float32)
            with jax.debug_nans(True), jax.disable_jit():
              upd, _, _, _ = _movement.clip_with_events(
                  params, rays, speed, jnp.float32(req_t), rules
              )
              after = _movement.apply_updates(params, upd)
            np.testing.assert_array_equal(np.isnan(after.log_radius), False)

  def test_errors(self):
    with self.assertRaises(TypeError):
      _movement.MovementRules(domain='Q_p', upward_vertex=_movement.Vertex.STOP)
    with self.assertRaises(TypeError):
      _movement.MovementRules(domain=_movement.Domain.Q_P, upward_vertex='stop')
    with self.assertRaises(TypeError):
      _movement.check_rules('not_rules')
    with self.assertRaises(ValueError):
      _movement.clip_with_events(
          {'a': pml.array([1], p=3), 'b': pml.array([1], p=5)},
          {'a': jnp.array([0]), 'b': jnp.array([0])},
          {'a': jnp.array([1.0]), 'b': jnp.array([1.0])},
          jnp.float32(1.0),
          _rules(),
      )
    with self.assertRaises(TypeError):
      _movement.apply_updates(pml.array([1], p=3), 'not_update')


if __name__ == '__main__':
  absltest.main()
