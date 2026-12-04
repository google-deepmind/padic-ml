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

"""Tests for p-adic losses."""

import math

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np
import padic_ml as pml
from padic_ml import losses


class DirectLossTest(parameterized.TestCase):

  @parameterized.named_parameters(
      # At p = 3, loss = max(|c - y|_3, r) - r / 2 with r = 3**log_radius.
      ('exact_point_hit', 5, -math.inf, 5, 0.0),
      ('exact_point_miss', 1, -math.inf, 4, 1 / 3),
      # |1 - 4|_3 = 1/3 against r = 1/9 and 1/3, and |1 - 10|_3 = 1/9 against
      # r = 1/3.
      ('r_below_residual', 1, -2.0, 4, 1 / 3 - 1 / 18),
      ('r_equals_residual', 1, -1.0, 4, 1 / 3 - 1 / 6),
      ('r_above_residual', 1, -1.0, 10, 1 / 3 - 1 / 6),
      ('r_above_zero_residual', 5, -2.0, 5, 1 / 9 - 1 / 18),
      # 3**81 overflows float32, as does the whole line 3**inf.
      ('whole_line', 1, math.inf, 4, math.inf),
      ('overflowing_log_r', 1, 81.0, 4, math.inf),
  )
  def test_values(self, center, log_radius, target, expected):
    # Runs eagerly under debug_nans so inf - inf from whole_line or
    # overflowing_log_r would fail even if later masked out.
    with jax.debug_nans(True), jax.disable_jit():
      loss = losses.direct_loss(
          pml.array(center, log_radius=log_radius, p=3), target
      )
    self.assertEqual(loss.dtype, jnp.float32)
    np.testing.assert_allclose(loss, expected, rtol=1e-6)

  def test_unit_overflow_widens_residual_radius(self):
    # In int8 at p = 3 (K = 4, bound = 80), 50 - (-50) = 100 reduces modulo 81
    # to unit 19 and widens residual.log_radius to -4.0 (r = 1/81). With
    # |19|_3 = 1 > 1/81, the direct loss is 1 - 1 / 162.
    outputs = pml.array(jnp.int8(50), p=3)
    targets = pml.array(jnp.int8(-50), p=3)
    np.testing.assert_allclose(
        losses.direct_loss(outputs, targets), 1 - 1 / 162, rtol=1e-6
    )

  def test_target_disk_widens_residual_radius(self):
    outputs = pml.array([1, 1], log_radius=-2.0, p=3)
    targets = pml.array([4, 4], log_radius=[-1.0, 0.0], p=3)
    # Residual D(-3, max(1/9, r_y)) with |-3|_3 = 1/3: r = 1/3, then r = 1.
    np.testing.assert_allclose(
        losses.direct_loss(outputs, targets), [1 / 6, 1 / 2], rtol=1e-6
    )

  def test_broadcasts(self):
    outputs = pml.array([[1], [5]], log_radius=-1.0, p=3)
    # r = 1/3 gives 1/3 - 1/6 = 1/6 where |c - y|_3 <= 1/3 and 5/6 where 1.
    np.testing.assert_allclose(
        losses.direct_loss(outputs, jnp.asarray([4, 5, 10])),
        [[1 / 6, 5 / 6, 1 / 6], [5 / 6, 1 / 6, 5 / 6]],
        rtol=1e-6,
    )

  def test_negative_valuation_at_p2(self):
    # At p = 2, 1/4 - 1/2 = -1/4 has |-1/4|_2 = 4 against r = 2, 4, 8, giving
    # max(4, r) - r / 2 = 3, 2, 4.
    outputs = pml.array(
        unit=[1, 1, 1], valuation=[-2, -2, -2], log_radius=[1.0, 2.0, 3.0], p=2
    )
    targets = pml.array(unit=1, valuation=-1, p=2)
    np.testing.assert_allclose(
        losses.direct_loss(outputs, targets), [3.0, 2.0, 4.0], rtol=1e-6
    )

  def test_valuation_overflow_is_nan(self):
    # 3**127 - (-2 * 3**127) = 3**128 leaves int8, so the residual radius is
    # NaN.
    outputs = pml.array(unit=jnp.int8(1), valuation=jnp.int8(127), p=3)
    targets = pml.array(unit=jnp.int8(-2), valuation=jnp.int8(127), p=3)
    np.testing.assert_array_equal(losses.direct_loss(outputs, targets), np.nan)

  def test_jvp_is_one_sided_at_tie(self):
    # At |1 - 4|_3 = r = 1/3, both directions ascend at (r / 2) ln 3: upward
    # through max(1/3, r), downward through -r / 2.
    def loss(log_r):
      return losses.direct_loss(pml.array(1, log_radius=log_r, p=3), 4)

    for d_log_r in (1.0, -1.0):
      with self.subTest(d_log_r=d_log_r):
        with jax.debug_nans(True), jax.disable_jit():
          _, tangent = jax.jvp(
              loss, (jnp.float32(-1.0),), (jnp.float32(d_log_r),)
          )
        np.testing.assert_allclose(tangent, math.log(3) / 6, rtol=1e-6)

  @parameterized.named_parameters(
      # |1 - 4|_3 = 1/3: below the tie (r = 1/9), d/d(log_r) = -(r / 2) ln 3;
      # above the tie (r = 1), d/d(log_r) = +(r / 2) ln 3; at r = 0, tangent 0.
      ('below_tie_up', -2.0, 1.0, -math.log(3) / 18),
      ('below_tie_down', -2.0, -1.0, math.log(3) / 18),
      ('above_tie_up', 0.0, 1.0, math.log(3) / 2),
      ('above_tie_down', 0.0, -1.0, -math.log(3) / 2),
      ('exact_point_up', -math.inf, 1.0, 0.0),
      ('exact_point_down', -math.inf, -1.0, 0.0),
  )
  def test_jvp_off_tie(self, log_r, d_log_r, expected_tangent):
    def loss(lr):
      return losses.direct_loss(pml.array(1, log_radius=lr, p=3), 4)

    with jax.debug_nans(True), jax.disable_jit():
      _, tangent = jax.jvp(loss, (jnp.float32(log_r),), (jnp.float32(d_log_r),))
    np.testing.assert_allclose(tangent, expected_tangent, rtol=1e-6)

  @parameterized.named_parameters(
      # 3**81 and 3**inf overflow float32; masking safe_radius keeps both the
      # primal and non-zero directional tangents free of inf - inf = NaN.
      ('overflowing_up', 81.0, 1.0, math.inf),
      ('overflowing_down', 81.0, -1.0, -math.inf),
      ('whole_line_up', math.inf, 1.0, math.inf),
      ('whole_line_down', math.inf, -1.0, -math.inf),
  )
  def test_jvp_overflow_and_whole_line(self, log_r, d_log_r, expected_tangent):
    def loss(lr):
      return losses.direct_loss(pml.array(1, log_radius=lr, p=3), 4)

    with jax.debug_nans(True), jax.disable_jit():
      primal, tangent = jax.jvp(
          loss, (jnp.float32(log_r),), (jnp.float32(d_log_r),)
      )
    np.testing.assert_array_equal(primal, jnp.float32(math.inf))
    np.testing.assert_array_equal(tangent, jnp.float32(expected_tangent))

  def test_grad_raises_not_implemented(self):
    def loss(log_r):
      return losses.direct_loss(pml.array(1, log_radius=log_r, p=3), 4)

    with self.assertRaises(NotImplementedError):
      jax.grad(loss)(jnp.float32(-1.0))

  @parameterized.named_parameters(
      ('int8', jnp.int8), ('int32', jnp.int32), ('int64', jnp.int64)
  )
  def test_jit_and_vmap(self, dtype):
    if jnp.dtype(dtype).itemsize == 8 and not jax.config.jax_enable_x64:
      self.skipTest('int64 requires JAX_ENABLE_X64.')
    outputs = pml.array(
        jnp.asarray([1, 5], dtype), log_radius=[-1.0, -2.0], p=3
    )
    targets = jnp.asarray([4, 5], dtype)
    for transform in (jax.jit, jax.vmap):
      with self.subTest(transform=transform.__name__):
        np.testing.assert_allclose(
            transform(losses.direct_loss)(outputs, targets),
            [1 / 6, 1 / 18],
            rtol=1e-6,
        )

  def test_errors(self):
    with self.assertRaises(ValueError):
      losses.direct_loss(pml.array(1, p=3), pml.array(1, p=5))
    with self.assertRaises(OverflowError):
      losses.direct_loss(pml.array(jnp.int8(1), p=3), 1000)


if __name__ == '__main__':
  absltest.main()
