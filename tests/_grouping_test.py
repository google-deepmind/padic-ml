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

"""Tests for analytic coupled parameter grouping (`_grouping`)."""

import dataclasses
import fractions
import inspect
import threading
import typing

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np
import padic_ml as pml
from padic_ml import _array
from padic_ml import _grouping
from padic_ml import ops


def _extract_and_group(
    loss_fn, params
) -> tuple[_grouping.ExtractedGroupInputs | None, jax.Array | None]:
  """Runs the linearize -> extract -> check -> group pipeline."""
  leaves, treedef = jax.tree.flatten(
      params, is_leaf=lambda node: isinstance(node, pml.PArray)
  )
  param_leaves = [x for x in leaves if isinstance(x, pml.PArray)]
  sizes = [leaf.size for leaf in param_leaves]
  offsets = [sum(sizes[:i]) for i in range(len(sizes))]
  total_params = sum(sizes)
  log_radii = [leaf.log_radius for leaf in param_leaves]

  def at_log_radii(lrs):
    lr_iter = iter(lrs)
    rebuilt_leaves = []
    for x in leaves:
      if isinstance(x, pml.PArray):
        rebuilt_leaves.append(
            pml.PArray(
                unit=x.unit,
                valuation=x.valuation,
                log_radius=next(lr_iter),
                p=x.p,
            )
        )
      else:
        rebuilt_leaves.append(x)
    rebuilt_params = treedef.unflatten(rebuilt_leaves)
    rebuilt_parrays = [x for x in rebuilt_leaves if isinstance(x, pml.PArray)]
    with _grouping.trace_parray_graph(
        rebuilt_parrays, offsets, total_params
    ) as graph:
      with _array.record_losses() as records:
        loss = loss_fn(rebuilt_params)
    extracted = _grouping.extract_group_inputs(graph, records[0])
    return loss, extracted

  (_, extracted), _ = jax.linearize(at_log_radii, log_radii)
  if extracted is None:
    return None, None
  ok = _grouping.extracted_consts_exact_ok(extracted, log_radii)
  if ok is not None and not bool(ok):
    return extracted, None
  return extracted, _grouping.coupled_groups_from_extracted(
      extracted, log_radii
  )


def _coupled_groups(loss_fn, params) -> jax.Array | None:
  """Returns coupled group labels from the grouping pipeline."""
  _, groups = _extract_and_group(loss_fn, params)
  return groups


def _square_groups(params, x, y) -> jax.Array | None:
  """Coupled groups of the single-unit square loss `v_0 * (x @ a)**2`."""

  def loss_fn(prm):
    return pml.losses.direct_loss(((x @ prm['a']) ** 2) * prm['v'][0], y).mean()

  return _coupled_groups(loss_fn, params)


class GroupingTest(parameterized.TestCase):
  """Tests for affine coupled parameter grouping."""

  def test_groups_from_touch(self):
    touch = np.asarray(
        [
            [True, False, False],
            [True, True, False],
            [False, True, False],
            [False, False, True],
        ],
        dtype=bool,
    )
    labels = _grouping.groups_from_touch(jnp.asarray(touch))
    np.testing.assert_array_equal(labels, [0, 0, 0, 3])
    self.assertEqual(labels.dtype, jnp.int32)

  def test_groups_from_touch_empty_axes(self):
    empty_d = _grouping.groups_from_touch(jnp.zeros((0, 4), dtype=jnp.bool_))
    self.assertEqual(empty_d.shape, (0,))
    self.assertEqual(empty_d.dtype, jnp.int32)

    empty_b = _grouping.groups_from_touch(jnp.zeros((5, 0), dtype=jnp.bool_))
    np.testing.assert_array_equal(empty_b, np.arange(5, dtype=np.int32))

  def test_groups_from_touch_bipartite_chain(self):
    # Multi-hop bipartite chain 0-1-2-...-7 plus isolated coordinate 8.
    chain_touch = np.zeros((9, 7), dtype=bool)
    for step_idx in range(7):
      chain_touch[step_idx, step_idx] = True
      chain_touch[step_idx + 1, step_idx] = True
    got_chain = jax.jit(_grouping.groups_from_touch)(jnp.asarray(chain_touch))
    np.testing.assert_array_equal(got_chain, [0] * 8 + [8])

  def test_groups_from_touch_matches_bfs_oracle(self):
    def python_bfs_groups(touch_bool: np.ndarray) -> np.ndarray:
      d_len, b_len = touch_bool.shape
      out = list(range(d_len))
      visited = [False] * d_len
      for start in range(d_len):
        if visited[start]:
          continue
        comp = []
        queue = [start]
        visited[start] = True
        while queue:
          coord = queue.pop()
          comp.append(coord)
          for ex in range(b_len):
            if not touch_bool[coord, ex]:
              continue
            for other in range(d_len):
              if touch_bool[other, ex] and not visited[other]:
                visited[other] = True
                queue.append(other)
        rep = min(comp)
        for member in comp:
          out[member] = rep
      return np.asarray(out, dtype=np.int32)

    rng = np.random.default_rng(17)
    for seed_round in range(4):
      with self.subTest(seed_round=seed_round):
        touch_np = rng.random((24, 9 + seed_round)) < 0.14
        got = jax.jit(_grouping.groups_from_touch)(jnp.asarray(touch_np))
        np.testing.assert_array_equal(got, python_bfs_groups(touch_np))

  def test_direct_loss_open_edge_radial_cancellation(self):
    # Row 0 lies inside D(0, 3**-0.5) (weight +1/2); row 1 lies outside
    # (|0 - 1|_3 = 1 > 3**-0.5, weight -1/2). Same active form cancels to 0.
    x = jnp.asarray([[1, 1], [1, 1]], dtype=jnp.int32)
    y_cancel = jnp.asarray([0, 1], dtype=jnp.int32)
    y_same = jnp.asarray([0, 0], dtype=jnp.int32)
    w = pml.array(
        jnp.asarray([0, 0], dtype=jnp.int32),
        log_radius=jnp.asarray([-0.5, -0.5], dtype=jnp.float32),
        p=3,
    )
    loss_fn = lambda theta, y: pml.losses.direct_loss(x @ theta, y).mean()

    np.testing.assert_array_equal(
        _coupled_groups(lambda theta: loss_fn(theta, y_cancel), w), [0, 1]
    )
    # Negative control: both rows inside give +1/2 + 1/2 = +1 != 0.
    np.testing.assert_array_equal(
        _coupled_groups(lambda theta: loss_fn(theta, y_same), w), [0, 0]
    )

  def test_softmax_cross_entropy_vertex_and_multiscale_cancellation(self):
    # Binary logits [c0, x_i @ w] at p = 3, vertex log_radius = 0:
    # Example 0 (x = [1, 1], c0 = 1, y = 1) has weight +1/2 on d_0 + d_1 == 0;
    # Example 1 (x = [3, 3], c0 = 3, y = 0) has weight -1/2 on that equation.
    x_same_eq = jnp.asarray([[1, 1], [3, 3]], dtype=jnp.int32)
    x_diff_eq = jnp.asarray([[1, 1], [3, 6]], dtype=jnp.int32)
    c0 = jnp.asarray([1, 3], dtype=jnp.int32)
    labels = jnp.asarray([1, 0], dtype=jnp.int32)
    w = pml.array(
        jnp.asarray([0, 0], dtype=jnp.int32),
        log_radius=jnp.asarray([0.0, 0.0], dtype=jnp.float32),
        p=3,
    )

    def make_ce(temp):
      def loss_fn(theta, xb):
        return pml.losses.softmax_cross_entropy(
            pml.stack([c0, xb @ theta], axis=-1),
            labels,
            temperature=temp,
        ).mean()

      return loss_fn

    np.testing.assert_array_equal(
        _coupled_groups(lambda theta: make_ce(1.0)(theta, x_same_eq), w),
        [0, 1],
    )
    # Negative control 1: [3, 6] normalizes to d_0 + 2*d_1 == 0 (mod 3).
    np.testing.assert_array_equal(
        _coupled_groups(lambda theta: make_ce(1.0)(theta, x_diff_eq), w),
        [0, 0],
    )
    # Negative control 2: temperature != 1 is unqualified and stays coupled.
    np.testing.assert_array_equal(
        _coupled_groups(lambda theta: make_ce(2.0)(theta, x_same_eq), w),
        [0, 0],
    )

  def test_softmax_cross_entropy_bad_row_stays_coupled(self):
    # Row 0 has a finite center |1|_3 = 1 > radius while its coefficient
    # valuation exceeds 2**24 (`row_bad`), so coordinates must stay coupled
    # rather than being dropped as outside the disk.
    x_bad = pml.array(
        unit=jnp.ones((1, 2), dtype=jnp.int32),
        valuation=jnp.full((1, 2), (1 << 24) + 1, dtype=jnp.int32),
        p=3,
    )
    bias = pml.array(jnp.asarray([1], dtype=jnp.int32), p=3)
    c0 = jnp.asarray([1], dtype=jnp.int32)
    labels = jnp.asarray([0], dtype=jnp.int32)
    w = pml.array(
        jnp.asarray([0, 0], dtype=jnp.int32),
        log_radius=jnp.asarray([-0.5, -0.5], dtype=jnp.float32),
        p=3,
    )

    def loss_fn(theta, xb):
      return pml.losses.softmax_cross_entropy(
          pml.stack([c0, xb @ theta + bias], axis=-1), labels
      ).mean()

    np.testing.assert_array_equal(
        _coupled_groups(lambda theta: loss_fn(theta, x_bad), w), [0, 0]
    )
    # Negative control: with an in-range valuation, |center|_3 = 1 > 3**-0.5
    # leaves both coordinates inactive on this row.
    x_ok = pml.array(
        unit=jnp.ones((1, 2), dtype=jnp.int32),
        valuation=jnp.zeros((1, 2), dtype=jnp.int32),
        p=3,
    )
    np.testing.assert_array_equal(
        _coupled_groups(lambda theta: loss_fn(theta, x_ok), w), [0, 1]
    )

  @parameterized.named_parameters(
      ('p_46349', 46_349, [[46_341, 46_342], [46_341, 46_342]]),
      ('p_1073741827', 1_073_741_827, [[1, 1], [1, 1]]),
      ('p_mersenne31', 2_147_483_647, [[1, 1], [1, 1]]),
  )
  def test_large_primes_above_46340_vertex_cancellation(self, prime, x_rows):
    # Primes above 46340 (46349 below 2**30, and 1073741827 / 2**31 - 1 above
    # 2**30) exercise overflow-free modular multiplication/inversion and
    # unshifted `uint32` center-residue sort keys.
    c0 = jnp.asarray([1, 1], dtype=jnp.int32)
    labels = jnp.asarray([1, 0], dtype=jnp.int32)
    x = jnp.asarray(x_rows, dtype=jnp.int32)
    res_hi = prime - 2
    bias = jnp.asarray([res_hi, res_hi], dtype=jnp.int32)
    w = pml.array(
        jnp.asarray([0, 0], dtype=jnp.int32),
        log_radius=jnp.asarray([0.0, 0.0], dtype=jnp.float32),
        p=prime,
    )
    loss_cancel = lambda theta: pml.losses.softmax_cross_entropy(
        pml.stack([c0, x @ theta + bias], axis=-1), labels
    ).mean()
    np.testing.assert_array_equal(_coupled_groups(loss_cancel, w), [0, 1])

    # Negative control: different center residues on the two rows cannot
    # cancel and keep coordinates coupled.
    bias_diff = jnp.asarray([res_hi, res_hi - 1], dtype=jnp.int32)
    loss_diff = lambda theta: pml.losses.softmax_cross_entropy(
        pml.stack([c0, x @ theta + bias_diff], axis=-1), labels
    ).mean()
    np.testing.assert_array_equal(_coupled_groups(loss_diff, w), [0, 0])

  def test_int64_unit_above_int32_stays_coupled(self):
    # Explicitly enable x64 so 64-bit native-dtype checks run even in the
    # default 32-bit test target: `unit == 2**32` truncates to 0 in int32.
    with jax.enable_x64(True):
      big_u = np.int64(1 << 32)
      x_u64 = pml.array(
          unit=jnp.asarray([[big_u, big_u], [big_u, big_u]], dtype=jnp.int64),
          valuation=jnp.zeros((2, 2), dtype=jnp.int64),
          p=3,
      )
      w64 = pml.array(
          jnp.asarray([0, 0], dtype=jnp.int64),
          log_radius=jnp.asarray([-0.5, -0.5], dtype=jnp.float32),
          p=3,
      )
      y0 = jnp.asarray([0, 0], dtype=jnp.int64)
      np.testing.assert_array_equal(
          _coupled_groups(
              lambda theta: pml.losses.direct_loss(x_u64 @ theta, y0).mean(),
              w64,
          ),
          [0, 0],
      )

  def test_int64_coeff_valuation_above_limit_stays_coupled(self):
    # `coeff_val == 2**32` truncates to 0 in int32, but exceeds 2**24 in
    # native int64 so the cancelling pair stays conservatively coupled.
    with jax.enable_x64(True):
      big_v = np.int64(1 << 32)
      x_v64 = pml.array(
          unit=jnp.ones((2, 2), dtype=jnp.int64),
          valuation=jnp.full((2, 2), big_v, dtype=jnp.int64),
          p=3,
      )
      w64 = pml.array(
          jnp.asarray([0, 0], dtype=jnp.int64),
          log_radius=jnp.asarray([-0.5, -0.5], dtype=jnp.float32),
          p=3,
      )
      y_cancel = jnp.asarray([0, 1], dtype=jnp.int64)
      np.testing.assert_array_equal(
          _coupled_groups(
              lambda theta: pml.losses.direct_loss(
                  x_v64 @ theta, y_cancel
              ).mean(),
              w64,
          ),
          [0, 0],
      )

  def test_int64_center_valuation_above_int32_stays_coupled(self):
    # center_val == 2**32 outside int32 marks row 0 bad so the pair stays
    # conservatively coupled instead of cancelling row 1.
    with jax.enable_x64(True):
      big_v = np.int64(1 << 32)
      x_unit = jnp.ones((2, 2), dtype=jnp.int64)
      w64 = pml.array(
          jnp.asarray([0, 0], dtype=jnp.int64),
          log_radius=jnp.asarray([-0.5, -0.5], dtype=jnp.float32),
          p=3,
      )
      y_big_center_v = pml.array(
          unit=jnp.asarray([1, 0], dtype=jnp.int64),
          valuation=jnp.asarray([big_v, 0], dtype=jnp.int64),
          p=3,
      )
      np.testing.assert_array_equal(
          _coupled_groups(
              lambda theta: pml.losses.direct_loss(
                  x_unit @ theta, y_big_center_v
              ).mean(),
              w64,
          ),
          [0, 0],
      )

  def test_prime_above_int32_max_returns_none(self):
    # Primes above 2**31 - 1 return `None` so callers fall back to probes.
    with jax.enable_x64(True):
      x_unit = jnp.ones((2, 2), dtype=jnp.int64)
      y_cancel = jnp.asarray([0, 1], dtype=jnp.int64)
      w_big_p = pml.array(
          jnp.asarray([0, 0], dtype=jnp.int64),
          log_radius=jnp.asarray([-0.5, -0.5], dtype=jnp.float32),
          p=2_147_483_659,
      )
      self.assertIsNone(
          _coupled_groups(
              lambda theta: pml.losses.direct_loss(
                  x_unit @ theta, y_cancel
              ).mean(),
              w_big_p,
          )
      )

  def test_transpose_is_recognized(self):
    x = jnp.asarray([[1, 1]], dtype=jnp.int32)
    y = jnp.asarray([0], dtype=jnp.int32)
    w = pml.array(
        jnp.asarray([[0, 0]], dtype=jnp.int32),
        log_radius=jnp.asarray([[-0.5, -0.5]], dtype=jnp.float32),
        p=3,
    )
    np.testing.assert_array_equal(
        _coupled_groups(
            lambda theta: pml.losses.direct_loss(x @ theta.T, y).mean(), w
        ),
        [0, 0],
    )

  def test_untracked_tree_transforms_return_none(self):
    x = jnp.asarray([[1, 1]], dtype=jnp.int32)
    y = jnp.asarray([0], dtype=jnp.int32)
    w = pml.array(
        jnp.asarray([[0, 0]], dtype=jnp.int32),
        log_radius=jnp.asarray([[-0.5, -0.5]], dtype=jnp.float32),
        p=3,
    )
    self.assertIsNone(
        _coupled_groups(
            lambda theta: pml.losses.direct_loss(
                x @ jax.tree.map(jnp.transpose, theta), y
            ).mean(),
            w,
        )
    )
    self.assertIsNone(
        _coupled_groups(
            lambda theta: pml.losses.direct_loss(
                x @ jax.tree.map(jnp.flip, theta).T, y
            ).mean(),
            w,
        )
    )

  def test_nonlinear_power_returns_none(self):
    y = jnp.asarray([0], dtype=jnp.int32)
    w = pml.array(
        jnp.asarray([1, 1], dtype=jnp.int32),
        log_radius=jnp.asarray([0.0, 0.0], dtype=jnp.float32),
        p=3,
    )
    self.assertIsNone(
        _coupled_groups(
            lambda t: pml.losses.direct_loss(
                pml.stack([t[0] ** 2 + t[1]]), y
            ).mean(),
            w,
        )
    )

  def test_untraced_eager_unregistered_parray_returns_none(self):
    # Untraced eager call with an unregistered PArray derived via an untracked
    # op must return `None` rather than silently treating it as a constant.
    x = jnp.asarray([[1, 1]], dtype=jnp.int32)
    y = jnp.asarray([0], dtype=jnp.int32)
    w = pml.array(
        jnp.asarray([[0, 0]], dtype=jnp.int32),
        log_radius=jnp.asarray([[-0.5, -0.5]], dtype=jnp.float32),
        p=3,
    )
    with _grouping.trace_parray_graph([w], [0], 2) as graph:
      with _array.record_losses() as records:
        _ = pml.losses.direct_loss(x @ jax.tree.map(jnp.flip, w).T, y).mean()
    self.assertIsNone(_grouping.extract_group_inputs(graph, records[0]))

  def test_repeated_parameter_cancellation_returns_none(self):
    y = jnp.asarray([0], dtype=jnp.int32)
    w = pml.array(
        jnp.asarray([0, 0], dtype=jnp.int32),
        log_radius=jnp.asarray([0.0, -0.5], dtype=jnp.float32),
        p=3,
    )
    # `w[0] - w[0]` cancels the center coefficient to 0 while keeping radius
    # dependence in Berkovich arithmetic, so grouping must return `None`.
    self.assertIsNone(
        _coupled_groups(
            lambda t: pml.losses.direct_loss(
                pml.stack([t[0] - t[0] + t[1]]), y
            ).mean(),
            w,
        )
    )
    # `1 * w[0] + 2 * w[0]` at p = 3 raises the valuation of the combined
    # coefficient (v_3(3) = 1 > 0), changing the radius unless rejected.
    self.assertIsNone(
        _coupled_groups(
            lambda t: pml.losses.direct_loss(
                pml.stack([(1 * t[0] + 2 * t[0]) + t[1]]), y
            ).mean(),
            w,
        )
    )
    # `ops.sum` over a cancelling duplicate coordinate also returns `None`.
    self.assertIsNone(
        _coupled_groups(
            lambda t: pml.losses.direct_loss(
                pml.sum(pml.stack([t[0], -t[0], t[1]]), axis=0),
                jnp.asarray(0, dtype=jnp.int32),
            ),
            w,
        )
    )
    # Negative control: `1 * w[0] + 1 * w[0]` at p = 3 has v_3(2) == 0 (no
    # cancellation) and matches `2 * w[0]`.
    np.testing.assert_array_equal(
        _coupled_groups(
            lambda t: pml.losses.direct_loss(
                pml.stack([(1 * t[0] + 1 * t[0]) + t[1]]), y
            ).mean(),
            w,
        ),
        [0, 1],
    )

  def test_coeff_capacity_widening_returns_none(self):
    # Coefficient capacity widening in int8 at p = 3 (bound = 80):
    # `10 * (10 * w)` reduces 100 mod 81 and widens log_radius, so it falls
    # back to `None`; `50 * w + 50 * w` does the same.
    w_i8 = pml.array(
        jnp.asarray([0, 0], dtype=jnp.int8),
        log_radius=jnp.asarray([-0.5, -0.5], dtype=jnp.float32),
        p=3,
    )
    y_i8 = jnp.asarray([0], dtype=jnp.int8)
    self.assertIsNone(
        _coupled_groups(
            lambda t: pml.losses.direct_loss(
                pml.stack([10 * (10 * t[0]) + t[1]]), y_i8
            ).mean(),
            w_i8,
        )
    )
    self.assertIsNone(
        _coupled_groups(
            lambda t: pml.losses.direct_loss(
                pml.stack([50 * t[0] + 50 * t[0] + t[1]]), y_i8
            ).mean(),
            w_i8,
        )
    )

  def test_runtime_capacity_widening_stays_coupled(self):
    # In int8 at p = 3 (bound = 80, K = 4), row 0 computes 1 + 1 + 79 = 81,
    # which reduces mod 81 and widens residual.log_radius from -6.5 to -4.0 at
    # runtime (zero Jacobian). Row 0 must not cancel row 1's -1/2 weight.
    x = jnp.asarray([[1, 1], [1, 1]], dtype=jnp.int8)
    w = pml.array(
        jnp.asarray([1, 1], dtype=jnp.int8),
        log_radius=jnp.asarray([-6.5, -6.5], dtype=jnp.float32),
        p=3,
    )
    b_widen = jnp.asarray([79, 0], dtype=jnp.int8)
    y_widen = jnp.asarray([0, 1], dtype=jnp.int8)
    np.testing.assert_array_equal(
        _coupled_groups(
            lambda theta: pml.losses.direct_loss(
                x @ theta + b_widen, y_widen
            ).mean(),
            w,
        ),
        [0, 0],
    )
    # Negative control: b = [78, 0] produces row 0 center 80 <= 80 without
    # capacity reduction, so row 0 (inside) cancels row 1 (outside).
    b_exact = jnp.asarray([78, 0], dtype=jnp.int8)
    y_exact = jnp.asarray([80, 1], dtype=jnp.int8)
    np.testing.assert_array_equal(
        _coupled_groups(
            lambda theta: pml.losses.direct_loss(
                x @ theta + b_exact, y_exact
            ).mean(),
            w,
        ),
        [0, 1],
    )

  def test_square_hidden_capacity_widening_stays_coupled(self):
    # In int8 at p = 3 (bound = 80, K = 4), hidden unit h1 = 1 + 1 + 79 = 81
    # reduces mod 81 and widens h1.log_radius from -6.5 to -4.0. The row must
    # stay coupled rather than splitting v1 (coord 2) from a2 (coord 3).
    x1 = jnp.asarray([[1, 1]], dtype=jnp.int8)
    x2 = jnp.asarray([[1]], dtype=jnp.int8)
    y = jnp.asarray([0], dtype=jnp.int8)

    def loss_of(theta, bias):
      h1 = x1 @ theta[0:2] + bias
      h2 = x2 @ theta[3:4]
      out = (h1**2) * theta[2] + (h2**2) * theta[4]
      return pml.losses.direct_loss(out, y).mean()

    theta_widen = pml.array(
        jnp.asarray([1, 1, 0, 0, 1], dtype=jnp.int8),
        log_radius=jnp.asarray([-6.5, -6.5, -0.5, -4.25, -12.5], jnp.float32),
        p=3,
    )
    b_widen = jnp.asarray([79], dtype=jnp.int8)
    b_exact = jnp.asarray([-2], dtype=jnp.int8)

    @jax.jit
    def groups_jit(theta, bias):
      def at_lr(lr):
        pa = pml.PArray(
            unit=theta.unit, valuation=theta.valuation, log_radius=lr, p=theta.p
        )
        with _grouping.trace_parray_graph([pa], [0], pa.size) as graph:
          with _array.record_losses() as records:
            loss = loss_of(pa, bias)
        return loss, _grouping.extract_group_inputs(graph, records[0])

      (_, extracted), _ = jax.linearize(at_lr, theta.log_radius)
      return _grouping.coupled_groups_from_extracted(
          extracted, [theta.log_radius]
      )

    for label, fn in (
        ('eager', lambda t, b: _coupled_groups(lambda w: loss_of(w, b), t)),
        ('jit', groups_jit),
    ):
      with self.subTest(mode=label):
        np.testing.assert_array_equal(fn(theta_widen, b_widen), [0, 0, 0, 0, 0])
        # Negative control: b = -2 gives exact h1 = 0 with no reduction, so
        # unit 2 alone attains the output radius and all coordinates decouple.
        np.testing.assert_array_equal(fn(theta_widen, b_exact), [0, 1, 2, 3, 4])

  def test_affine_softmax_equal_radius_capacity_reduction_stays_coupled(self):
    # In int8 at p = 3 (bound = 80, K = 4), row 0 computes 3 + 3 + 37 + 38 = 81
    # and reduces mod 81 with reduction log_radius -4.0, tying the symbolic
    # log_radius -3.0 - 1 = -4.0. Row 0 must stay coupled rather than
    # cancelling row 1 in CRT.
    x = jnp.asarray([[3, 3], [3, 3]], dtype=jnp.int8)
    c0 = jnp.asarray([81, 81], dtype=jnp.int8)
    labels = jnp.asarray([1, 0], dtype=jnp.int32)
    theta = pml.array(
        jnp.asarray([1, 1], dtype=jnp.int8),
        log_radius=jnp.asarray([-3.0, -3.0], dtype=jnp.float32),
        p=3,
    )

    def loss_of(w, b1, b2):
      logits = pml.stack([c0, x @ w + b1 + b2], axis=-1)
      return pml.losses.softmax_cross_entropy(logits, labels).mean()

    b1_widen = jnp.asarray([37, -3], dtype=jnp.int8)
    b2_widen = jnp.asarray([38, -3], dtype=jnp.int8)
    b_exact = jnp.asarray([-3, -3], dtype=jnp.int8)

    @jax.jit
    def groups_jit(w, b1, b2):
      def at_lr(lr):
        pa = pml.PArray(
            unit=w.unit, valuation=w.valuation, log_radius=lr, p=w.p
        )
        with _grouping.trace_parray_graph([pa], [0], pa.size) as graph:
          with _array.record_losses() as records:
            loss = loss_of(pa, b1, b2)
        return loss, _grouping.extract_group_inputs(graph, records[0])

      (_, extracted), _ = jax.linearize(at_lr, w.log_radius)
      return _grouping.coupled_groups_from_extracted(extracted, [w.log_radius])

    for label, fn in (
        (
            'eager',
            lambda w, b1, b2: _coupled_groups(
                lambda prm: loss_of(prm, b1, b2), w
            ),
        ),
        ('jit', groups_jit),
    ):
      with self.subTest(mode=label):
        np.testing.assert_array_equal(fn(theta, b1_widen, b2_widen), [0, 0])
        np.testing.assert_array_equal(fn(theta, b_exact, b_exact), [0, 1])

  def test_capacity_reduction_propagates_across_affine_ops(self):
    # Exercises each recorded affine op's reduction mask and propagation
    # handler against the int8 p = 3 equal-radius softmax tie.
    x = jnp.asarray([[3, 3], [3, 3]], dtype=jnp.int8)
    c0 = jnp.asarray([81, 81], dtype=jnp.int8)
    labels = jnp.asarray([1, 0], dtype=jnp.int32)
    w2 = pml.array(
        jnp.asarray([1, 1], dtype=jnp.int8),
        log_radius=jnp.asarray([-3.0, -3.0], dtype=jnp.float32),
        p=3,
    )
    b1 = jnp.asarray([37, -3], dtype=jnp.int8)
    b2 = jnp.asarray([38, -3], dtype=jnp.int8)
    nb2 = jnp.asarray([-38, 3], dtype=jnp.int8)
    b3 = jnp.asarray([-6, -6], dtype=jnp.int8)

    affine_variants = (
        ('subtract', lambda w: x @ w + b1 - nb2),
        ('negative', lambda w: -(-(x @ w) - b1 - b2)),
        (
            'where',
            lambda w: pml.where(
                jnp.asarray([True, False]), x @ w + b1 + b2, x @ w + b3
            ),
        ),
        (
            'concatenate',
            lambda w: pml.concatenate(
                [x[0:1] @ w + b1[0:1] + b2[0:1], x[1:2] @ w + b3[1:2]],
                axis=0,
            ),
        ),
        (
            'reshape_transpose',
            lambda w: (x @ w + b1 + b2).reshape((2, 1)).T.reshape((2,)),
        ),
        (
            'stack_getitem',
            lambda w: pml.stack([
                pml.stack([x @ w + b1 + b2, x @ w + b3])[0, 0],
                pml.stack([x @ w + b1 + b2, x @ w + b3])[1, 1],
            ]),
        ),
    )
    for name, logit_fn in affine_variants:
      with self.subTest(op=name):

        def softmax_loss(w, fn=logit_fn):
          logits = pml.stack([c0, fn(w)], axis=-1)
          return pml.losses.softmax_cross_entropy(logits, labels).mean()

        np.testing.assert_array_equal(_coupled_groups(softmax_loss, w2), [0, 0])

  def test_capacity_reduction_propagates_across_matmul_and_sum(self):
    # Reduction inside matmul and sum directly: 3 + 3 + 37 + 38 = 81.
    c0 = jnp.asarray([81, 81], dtype=jnp.int8)
    labels = jnp.asarray([1, 0], dtype=jnp.int32)
    x4 = jnp.asarray([[3, 3, 1, 1], [3, 3, 0, 0]], dtype=jnp.int8)
    b4 = jnp.asarray([0, -6], dtype=jnp.int8)
    w4 = pml.array(
        jnp.asarray([1, 1, 37, 38], dtype=jnp.int8),
        log_radius=jnp.asarray([-3.0, -3.0, -6.5, -6.5], dtype=jnp.float32),
        p=3,
    )
    for name, logit_fn in (
        ('matmul', lambda w: x4 @ w + b4),
        ('sum', lambda w: pml.sum(x4 * w[None, :], axis=1) + b4),
    ):
      with self.subTest(op=name):

        def softmax_loss4(w, fn=logit_fn):
          logits = pml.stack([c0, fn(w)], axis=-1)
          return pml.losses.softmax_cross_entropy(logits, labels).mean()

        np.testing.assert_array_equal(
            _coupled_groups(softmax_loss4, w4), [0, 0, 0, 0]
        )

  def test_capacity_reduction_propagates_across_square_ops(self):
    # Reduction inside multiply (25 * 4 = 100 > 80) and power (10**2 = 100).
    x1 = jnp.asarray([[1, 1]], dtype=jnp.int8)
    x2 = jnp.asarray([[1]], dtype=jnp.int8)
    y0 = jnp.asarray([0], dtype=jnp.int8)
    for name, centers in (
        ('multiply', [2, 3, 4, 0, 1]),
        ('power', [5, 5, 1, 0, 1]),
    ):
      with self.subTest(op=name):
        theta = pml.array(
            jnp.asarray(centers, dtype=jnp.int8),
            log_radius=jnp.asarray(
                [-6.5, -6.5, -0.5, -4.25, -12.5], dtype=jnp.float32
            ),
            p=3,
        )

        def sq_loss(w):
          h1 = x1 @ w[0:2]
          h2 = x2 @ w[3:4]
          out = (h1**2) * w[2] + (h2**2) * w[4]
          return pml.losses.direct_loss(out, y0).mean()

        extracted, groups = _extract_and_group(sq_loss, theta)
        self.assertIsNotNone(extracted)
        assert extracted is not None and extracted.arrays is not None
        np.testing.assert_array_equal(extracted.arrays.row_reduced, [True])
        np.testing.assert_array_equal(groups, [0, 0, 0, 0, 0])

  def test_finite_radius_constant_returns_none(self):
    w = pml.array(
        jnp.asarray([1, 1], dtype=jnp.int32),
        log_radius=jnp.asarray([-0.5, -0.5], dtype=jnp.float32),
        p=3,
    )
    x_unc = pml.array(
        jnp.asarray([[1, 1], [1, 1]], dtype=jnp.int32),
        log_radius=jnp.asarray([[-0.5, -0.5], [-np.inf, -np.inf]], jnp.float32),
        p=3,
    )
    y = jnp.asarray([2, 1], dtype=jnp.int32)
    self.assertIsNone(
        _coupled_groups(
            lambda theta: pml.losses.direct_loss(x_unc @ theta, y).mean(), w
        )
    )

  def test_outer_jit_dynamic_const_exactness(self):
    # Under outer `jax.jit`, dynamic `consts_ok` catches finite-radius PArray
    # constants at runtime while accepting `-inf`-radius PArray constants.
    w = pml.array(
        jnp.asarray([1, 1], dtype=jnp.int32),
        log_radius=jnp.asarray([-0.5, -0.5], dtype=jnp.float32),
        p=3,
    )
    x_unc = pml.array(
        jnp.asarray([[1, 1], [1, 1]], dtype=jnp.int32),
        log_radius=jnp.asarray([[-0.5, -0.5], [-np.inf, -np.inf]], jnp.float32),
        p=3,
    )
    x_exact = pml.array(jnp.asarray([[1, 1], [1, 1]], dtype=jnp.int32), p=3)
    y = jnp.asarray([2, 1], dtype=jnp.int32)

    @jax.jit
    def check_dynamic_const(theta, x_in):
      def at_lr(lr):
        pa = pml.PArray(
            unit=theta.unit, valuation=theta.valuation, log_radius=lr, p=theta.p
        )
        with _grouping.trace_parray_graph([pa], [0], 2) as graph:
          with _array.record_losses() as records:
            loss = pml.losses.direct_loss(x_in @ pa, y).mean()
        return loss, _grouping.extract_group_inputs(graph, records[0])

      (_, extracted), _ = jax.linearize(at_lr, theta.log_radius)
      return _grouping.extracted_consts_exact_ok(extracted, [theta.log_radius])

    self.assertFalse(bool(check_dynamic_const(w, x_unc)))
    self.assertTrue(bool(check_dynamic_const(w, x_exact)))

  def test_inner_jit_returns_none(self):
    x = jnp.asarray([[1, 1], [1, 1]], dtype=jnp.int32)
    y = jnp.asarray([0, 1], dtype=jnp.int32)
    w = pml.array(
        jnp.asarray([0, 0], dtype=jnp.int32),
        log_radius=jnp.asarray([-0.5, -0.5], dtype=jnp.float32),
        p=3,
    )
    inner_model = jax.jit(lambda theta: x @ theta)
    self.assertIsNone(
        _coupled_groups(
            lambda theta: pml.losses.direct_loss(inner_model(theta), y).mean(),
            w,
        )
    )
    inner_loss = jax.jit(
        lambda theta: pml.losses.direct_loss(x @ theta, y).mean()
    )
    self.assertIsNone(_coupled_groups(inner_loss, w))

    # Also verify a fresh inner `jax.jit` returns `None` inside an outer `jit`.
    inner_loss_nested = jax.jit(
        lambda theta: pml.losses.direct_loss(x @ theta, y).mean()
    )

    @jax.jit
    def outer_with_inner_jit(theta):
      def at_lr(lr):
        pa = pml.PArray(
            unit=theta.unit, valuation=theta.valuation, log_radius=lr, p=theta.p
        )
        with _grouping.trace_parray_graph([pa], [0], 2) as graph:
          with _array.record_losses() as records:
            loss = inner_loss_nested(pa)
        self.assertLen(records, 1)
        return loss, _grouping.extract_group_inputs(graph, records[0])

      (_, extracted), _ = jax.linearize(at_lr, theta.log_radius)
      return extracted is None

    self.assertTrue(bool(outer_with_inner_jit(w)))

  def test_inner_scan_returns_none(self):
    x = jnp.asarray([[1, 1], [1, 1]], dtype=jnp.int32)
    y = jnp.asarray([0, 1], dtype=jnp.int32)
    w = pml.array(
        jnp.asarray([0, 0], dtype=jnp.int32),
        log_radius=jnp.asarray([-0.5, -0.5], dtype=jnp.float32),
        p=3,
    )

    def scan_model(theta):
      def step(carry, xi):
        return carry + xi @ theta, None

      total, _ = jax.lax.scan(step, pml.array(0, p=3), x)
      return pml.losses.direct_loss(total, jnp.asarray(0, dtype=jnp.int32))

    self.assertIsNone(_coupled_groups(scan_model, w))

    def scan_loss(theta):
      def step(carry, xy):
        xi, yi = xy
        return carry + pml.losses.direct_loss(xi @ theta, yi), None

      total, _ = jax.lax.scan(step, jnp.float32(0.0), (x, y))
      return total

    self.assertIsNone(_coupled_groups(scan_loss, w))

  def test_inner_vmap_returns_none(self):
    x = jnp.asarray([[1, 1], [1, 1]], dtype=jnp.int32)
    y = jnp.asarray([0, 1], dtype=jnp.int32)
    w = pml.array(
        jnp.asarray([0, 0], dtype=jnp.int32),
        log_radius=jnp.asarray([-0.5, -0.5], dtype=jnp.float32),
        p=3,
    )

    def vmap_loss(theta):
      per_ex = jax.vmap(lambda xi, yi: pml.losses.direct_loss(xi @ theta, yi))
      return per_ex(x, y).mean()

    self.assertIsNone(_coupled_groups(vmap_loss, w))

  def test_inner_trace_softmax_labels_returns_none(self):
    # Outer-trace outputs paired with inner-trace labels must return None
    # instead of leaking the inner tracer out of extract_group_inputs.
    w = pml.array(
        jnp.asarray([0, 0], dtype=jnp.int32),
        log_radius=jnp.asarray([0.0, 0.0], dtype=jnp.float32),
        p=3,
    )
    labels = jnp.asarray([1, 0], dtype=jnp.int32)

    def vmap_labels(theta):
      return jax.vmap(lambda yi: pml.losses.softmax_cross_entropy(theta, yi))(
          labels
      ).mean()

    self.assertIsNone(_coupled_groups(vmap_labels, w))

    def scan_labels(theta):
      total, _ = jax.lax.scan(
          lambda carry, yi: (
              carry + pml.losses.softmax_cross_entropy(theta, yi),
              None,
          ),
          jnp.float32(0.0),
          labels,
      )
      return total

    self.assertIsNone(_coupled_groups(scan_labels, w))

    def jit_labels(theta):
      inner = jax.jit(lambda yi: pml.losses.softmax_cross_entropy(theta, yi))
      return inner(labels[0])

    self.assertIsNone(_coupled_groups(jit_labels, w))

    # Negative control: labels from an enclosing outer jax.jit trace are
    # allowed and preserve dynamic analytic grouping.
    x = jnp.asarray([[1, 1], [1, 1]], dtype=jnp.int32)
    c0 = jnp.asarray([1, 1], dtype=jnp.int32)

    @jax.jit
    def outer_jit_groups(theta, dyn_labels):
      def at_lr(lr):
        pa = pml.PArray(
            unit=theta.unit, valuation=theta.valuation, log_radius=lr, p=theta.p
        )
        with _grouping.trace_parray_graph([pa], [0], 2) as graph:
          with _array.record_losses() as records:
            loss = pml.losses.softmax_cross_entropy(
                pml.stack([c0, x @ pa], axis=-1), dyn_labels
            ).mean()
        return loss, _grouping.extract_group_inputs(graph, records[0])

      (_, extracted), _ = jax.linearize(at_lr, theta.log_radius)
      self.assertIsNotNone(extracted)
      return _grouping.coupled_groups_from_extracted(
          extracted, [theta.log_radius]
      )

    np.testing.assert_array_equal(
        outer_jit_groups(w, jnp.asarray([1, 0], dtype=jnp.int32)), [0, 1]
    )
    np.testing.assert_array_equal(
        outer_jit_groups(w, jnp.asarray([0, 0], dtype=jnp.int32)), [0, 0]
    )

  def test_keyword_args_reshape_and_negative(self):
    # Keyword arguments matching ops.reshape(x, shape=...) and
    # ops.negative(a=...) must record without raising TypeError.
    x = jnp.asarray([[1, 1], [1, 1]], dtype=jnp.int32)
    y_cancel = jnp.asarray([0, 1], dtype=jnp.int32)
    y_same = jnp.asarray([0, 0], dtype=jnp.int32)
    w = pml.array(
        jnp.asarray([0, 0], dtype=jnp.int32),
        log_radius=jnp.asarray([-0.5, -0.5], dtype=jnp.float32),
        p=3,
    )

    def make_loss(y):
      def loss_fn(theta):
        col = pml.reshape(x=pml.negative(a=theta), shape=(2, 1))
        pred = pml.reshape(x @ col, shape=(2,))
        return pml.losses.direct_loss(pred, y).mean()

      return loss_fn

    np.testing.assert_array_equal(
        _coupled_groups(make_loss(y_cancel), w), [0, 1]
    )
    np.testing.assert_array_equal(_coupled_groups(make_loss(y_same), w), [0, 0])

  def test_where_concatenate_and_power_handlers(self):
    x = jnp.asarray([[1, 1], [1, 1]], dtype=jnp.int32)
    y_cancel = jnp.asarray([0, 1], dtype=jnp.int32)
    y_same = jnp.asarray([0, 0], dtype=jnp.int32)
    w = pml.array(
        jnp.asarray([0, 0], dtype=jnp.int32),
        log_radius=jnp.asarray([-0.5, -0.5], dtype=jnp.float32),
        p=3,
    )

    # Static ops.where is recognized (combining row 0 of x_a with row 1 of x_b
    # yields identical rows that cancel on y_cancel); traced cond returns None.
    mask = jnp.asarray([True, False])
    x_a = jnp.asarray([[1, 1], [1, 0]], dtype=jnp.int32)
    x_b = jnp.asarray([[1, 0], [1, 1]], dtype=jnp.int32)
    np.testing.assert_array_equal(
        _coupled_groups(
            lambda t: pml.losses.direct_loss(
                pml.where(mask, x_a @ t, x_b @ t), y_cancel
            ).mean(),
            w,
        ),
        [0, 1],
    )
    np.testing.assert_array_equal(
        _coupled_groups(
            lambda t: pml.losses.direct_loss(
                pml.where(mask, x_a @ t, x_b @ t), y_same
            ).mean(),
            w,
        ),
        [0, 0],
    )

    @jax.jit
    def traced_where(theta, cond):
      def at_lr(lr):
        pa = pml.PArray(
            unit=theta.unit, valuation=theta.valuation, log_radius=lr, p=theta.p
        )
        with _grouping.trace_parray_graph([pa], [0], 2) as graph:
          with _array.record_losses() as records:
            loss = pml.losses.direct_loss(
                pml.where(cond, x @ pa, x @ pa), y_cancel
            ).mean()
        return loss, _grouping.extract_group_inputs(graph, records[0])

      (_, extracted), _ = jax.linearize(at_lr, theta.log_radius)
      return extracted is None

    self.assertTrue(bool(traced_where(w, jnp.asarray([True, False]))))

    # ops.concatenate along axis=0 and axis=None preserves affine cancellation.
    np.testing.assert_array_equal(
        _coupled_groups(
            lambda t: pml.losses.direct_loss(
                pml.concatenate([(x[:1] @ t), (x[1:] @ t)], axis=0),
                y_cancel,
            ).mean(),
            w,
        ),
        [0, 1],
    )
    np.testing.assert_array_equal(
        _coupled_groups(
            lambda t: pml.losses.direct_loss(
                pml.concatenate(
                    [(x[:1] @ t).reshape(1, 1), (x[1:] @ t).reshape(1, 1)],
                    axis=None,
                ),
                y_cancel,
            ).mean(),
            w,
        ),
        [0, 1],
    )

    # ops.power at exponent 1 preserves the expression; exponent 0 is constant.
    np.testing.assert_array_equal(
        _coupled_groups(
            lambda t: pml.losses.direct_loss(
                pml.power(x @ t, 1), y_cancel
            ).mean(),
            w,
        ),
        [0, 1],
    )
    np.testing.assert_array_equal(
        _coupled_groups(
            lambda t: pml.losses.direct_loss(
                pml.power(x @ t, 0), y_same
            ).mean(),
            w,
        ),
        [0, 1],
    )

  def test_dense_getitem_and_sum_handlers(self):
    x = jnp.asarray([[1, 1], [1, 1], [1, 1]], dtype=jnp.int32)
    y_cancel = jnp.asarray([0, 1], dtype=jnp.int32)
    w = pml.array(
        jnp.asarray([0, 0], dtype=jnp.int32),
        log_radius=jnp.asarray([-0.5, -0.5], dtype=jnp.float32),
        p=3,
    )

    # Static slice on dense affine expression is recognized; Ellipsis and
    # jax.Array indices return None.
    np.testing.assert_array_equal(
        _coupled_groups(
            lambda t: pml.losses.direct_loss((x @ t)[:2], y_cancel).mean(), w
        ),
        [0, 1],
    )
    self.assertIsNone(
        _coupled_groups(
            lambda t: pml.losses.direct_loss((x[:2] @ t)[...], y_cancel).mean(),
            w,
        )
    )
    idx = jnp.asarray([0, 1], dtype=jnp.int32)
    self.assertIsNone(
        _coupled_groups(
            lambda t: pml.losses.direct_loss((x @ t)[idx], y_cancel).mean(), w
        )
    )

    # Dense ops.sum over non-cancelling rows couples; empty-axis sum is zero.
    np.testing.assert_array_equal(
        _coupled_groups(
            lambda t: pml.losses.direct_loss(
                pml.sum(x[:2] @ t, axis=0), jnp.asarray(0, dtype=jnp.int32)
            ),
            w,
        ),
        [0, 0],
    )
    np.testing.assert_array_equal(
        _coupled_groups(
            lambda t: pml.losses.direct_loss(
                pml.sum(t[:0]), jnp.asarray(0, dtype=jnp.int32)
            ),
            w,
        ),
        [0, 1],
    )

  def test_direct_loss_vertex_and_trivial_group_spec(self):
    # Vertex direct_loss exercises vert_slot (center_le_radius at a vertex).
    w_vert = pml.array(
        jnp.asarray([0, 0], dtype=jnp.int32),
        log_radius=jnp.asarray([0.0, 0.0], dtype=jnp.float32),
        p=3,
    )
    y_zeros = jnp.asarray([0, 0], dtype=jnp.int32)
    x_coupled = jnp.asarray([[1, 1], [1, 1]], dtype=jnp.int32)
    x_diag = jnp.asarray([[1, 0], [0, 1]], dtype=jnp.int32)
    np.testing.assert_array_equal(
        _coupled_groups(
            lambda t: pml.losses.direct_loss(x_coupled @ t, y_zeros).mean(),
            w_vert,
        ),
        [0, 0],
    )
    np.testing.assert_array_equal(
        _coupled_groups(
            lambda t: pml.losses.direct_loss(x_diag @ t, y_zeros).mean(), w_vert
        ),
        [0, 1],
    )

    # Empty rows and empty parameters both produce TrivialGroupSpec.
    x_empty_rows = jnp.zeros((0, 2), dtype=jnp.int32)
    y_empty = jnp.zeros((0,), dtype=jnp.int32)
    ext_empty_rows, grp_empty_rows = _extract_and_group(
        lambda t: pml.losses.direct_loss(x_empty_rows @ t, y_empty).sum(),
        w_vert,
    )
    self.assertIsNotNone(ext_empty_rows)
    assert ext_empty_rows is not None
    self.assertEqual(ext_empty_rows.spec, _grouping.TrivialGroupSpec(2))
    np.testing.assert_array_equal(grp_empty_rows, [0, 1])

    w_empty = pml.array(
        jnp.zeros((0,), dtype=jnp.int32),
        log_radius=jnp.zeros((0,), dtype=jnp.float32),
        p=3,
    )
    x_empty_cols = jnp.zeros((2, 0), dtype=jnp.int32)
    ext_empty_params, grp_empty_params = _extract_and_group(
        lambda t: pml.losses.direct_loss(x_empty_cols @ t, y_zeros).mean(),
        w_empty,
    )
    self.assertIsNotNone(ext_empty_params)
    assert ext_empty_params is not None
    self.assertEqual(ext_empty_params.spec, _grouping.TrivialGroupSpec(0))
    np.testing.assert_array_equal(
        grp_empty_params, np.zeros((0,), dtype=np.int32)
    )

  def test_softmax_denominator_divisible_by_crt_prime_stays_coupled(self):
    # Six p = 2 softmax examples whose active weights cancel exactly:
    # (denom - 1)/denom - sum_{k=1..5} (2**e_k)/denom = 0.
    # For (0, 8, 10, 12, 13, 15), denom = 46337 equals a CRT prime so the
    # segment cannot keep the full 8-prime modulus and must stay coupled.
    # For (0, 7, 10, 12, 13, 15), denom = 46209 < 46261 is coprime to all
    # eight CRT primes, so cancellation decouples both coordinates.
    w = pml.array(
        jnp.asarray([0, 0], dtype=jnp.int32),
        log_radius=jnp.asarray([0.0, 0.0], dtype=jnp.float32),
        p=2,
    )
    labels = jnp.zeros((6,), dtype=jnp.int32)

    def build_loss(exps):
      x = np.zeros((6, 6, 2), dtype=np.int32)
      for i, e in enumerate(exps):
        x[i, i, :] = 1 << e
      consts = np.broadcast_to(
          np.asarray([1 << e for e in exps], dtype=np.int32)[None, :], (6, 6)
      ).copy()
      np.fill_diagonal(consts, 0)
      x_j = jnp.asarray(x)
      c_j = jnp.asarray(consts)
      return lambda theta: pml.losses.softmax_cross_entropy(
          x_j @ theta + c_j, labels
      ).mean()

    np.testing.assert_array_equal(
        _coupled_groups(build_loss((0, 8, 10, 12, 13, 15)), w), [0, 0]
    )
    np.testing.assert_array_equal(
        _coupled_groups(build_loss((0, 7, 10, 12, 13, 15)), w), [0, 1]
    )

  def test_twosum_pair_sub_int32_exact(self):
    Fraction = fractions.Fraction
    log_r_vals = np.asarray(
        [-0.3, -2.5358477e-7, 0.123456789, -0.5, 1.25], dtype=np.float32
    )
    coeff_vals = np.asarray([-1, -1, 1000, -(1 << 24), 1 << 24], dtype=np.int32)

    @jax.jit
    def eval_sub(lr_arr, c_arr):
      scaled, fin = _grouping.scale_daz_safe(lr_arr)
      return _grouping.pair_sub_int32(scaled, c_arr, fin)

    hi, lo = eval_sub(jnp.asarray(log_r_vals), jnp.asarray(coeff_vals))
    scale_frac = Fraction(1, 1 << 32)
    for lr_f, c_i, h_f, l_f in zip(
        log_r_vals.tolist(),
        coeff_vals.tolist(),
        np.asarray(hi).tolist(),
        np.asarray(lo).tolist(),
    ):
      got = (Fraction(h_f) + Fraction(l_f)) * scale_frac
      want = Fraction(np.float32(lr_f).item()) - Fraction(int(c_i))
      self.assertEqual(got, want)

  def test_twosum_negative_valuation_tie_break(self):
    # Negative valuation c_0 = -1: log_r_0 - (-1) = 1 - 2.5358477e-7 < 1.0 =
    # log_r_1 - 0, so only coordinate 1 attains on both rows.
    x_neg_v = pml.array(
        unit=jnp.ones((2, 2), dtype=jnp.int32),
        valuation=jnp.asarray([[-1, 0], [-1, 0]], dtype=jnp.int32),
        p=3,
    )
    w_neg_v = pml.array(
        jnp.asarray([0, 0], dtype=jnp.int32),
        log_radius=jnp.asarray([-2.5358477e-7, 1.0], dtype=jnp.float32),
        p=3,
    )
    y_pair = jnp.asarray([0, 0], dtype=jnp.int32)
    np.testing.assert_array_equal(
        _coupled_groups(
            lambda theta: pml.losses.direct_loss(
                x_neg_v @ theta, y_pair
            ).mean(),
            w_neg_v,
        ),
        [0, 1],
    )

  def test_twosum_fast_math_canary(self):
    # Default TwoSum passes; a broken TwoSum that drops the rounding residual
    # fails `extracted_consts_exact_ok`.
    x_unit = jnp.ones((2, 2), dtype=jnp.int32)
    y_cancel = jnp.asarray([0, 1], dtype=jnp.int32)
    w_open = pml.array(
        jnp.asarray([0, 0], dtype=jnp.int32),
        log_radius=jnp.asarray([-0.5, -0.5], dtype=jnp.float32),
        p=3,
    )
    extracted, _ = _extract_and_group(
        lambda theta: pml.losses.direct_loss(x_unit @ theta, y_cancel).mean(),
        w_open,
    )
    self.assertIsNotNone(extracted)
    self.assertTrue(
        bool(
            _grouping.extracted_consts_exact_ok(extracted, [w_open.log_radius])
        )
    )
    broken_two_sum = lambda a, b: (a + b, jnp.zeros_like(a))
    self.assertFalse(
        bool(
            _grouping.extracted_consts_exact_ok(
                extracted, [w_open.log_radius], two_sum=broken_two_sum
            )
        )
    )

  def test_out_of_range_coeff_valuation_stays_coupled(self):
    x_big_v = pml.array(
        unit=jnp.ones((2, 2), dtype=jnp.int32),
        valuation=jnp.full((2, 2), (1 << 24) + 1, dtype=jnp.int32),
        p=3,
    )
    y_cancel = jnp.asarray([0, 1], dtype=jnp.int32)
    w_open = pml.array(
        jnp.asarray([0, 0], dtype=jnp.int32),
        log_radius=jnp.asarray([-0.5, -0.5], dtype=jnp.float32),
        p=3,
    )
    np.testing.assert_array_equal(
        _coupled_groups(
            lambda theta: pml.losses.direct_loss(
                x_big_v @ theta, y_cancel
            ).mean(),
            w_open,
        ),
        [0, 0],
    )

  def test_bad_log_radii_stay_coupled(self):
    x_unit = jnp.ones((2, 2), dtype=jnp.int32)
    y_cancel = jnp.asarray([0, 1], dtype=jnp.int32)
    aff_cancel = lambda theta: pml.losses.direct_loss(
        x_unit @ theta, y_cancel
    ).mean()
    for bad_lr in (np.float32(2.0**95), np.float32(np.inf), np.float32(np.nan)):
      with self.subTest(bad_lr=bad_lr):
        w_bad = pml.array(
            jnp.asarray([0, 0], dtype=jnp.int32),
            log_radius=jnp.asarray([bad_lr, -0.5], dtype=jnp.float32),
            p=3,
        )
        np.testing.assert_array_equal(
            _coupled_groups(aff_cancel, w_bad), [0, 0]
        )

  def test_exact_point_param_decouples(self):
    x_unit = jnp.ones((2, 2), dtype=jnp.int32)
    y_same = jnp.asarray([0, 0], dtype=jnp.int32)
    w_point = pml.array(
        jnp.asarray([0, 0], dtype=jnp.int32),
        log_radius=jnp.asarray([-np.inf, -0.5], dtype=jnp.float32),
        p=3,
    )
    w_open = pml.array(
        jnp.asarray([0, 0], dtype=jnp.int32),
        log_radius=jnp.asarray([-0.5, -0.5], dtype=jnp.float32),
        p=3,
    )
    loss_fn = lambda theta: pml.losses.direct_loss(
        x_unit @ theta, y_same
    ).mean()
    np.testing.assert_array_equal(_coupled_groups(loss_fn, w_point), [0, 1])
    np.testing.assert_array_equal(_coupled_groups(loss_fn, w_open), [0, 0])

  def test_crt_large_row_count_no_int32_overflow(self):
    # `N = 92,692` rows (`92692 / 2 * 46337 > 2**31 - 1`): alternating
    # inside/outside rows cancel to 0 without int32 overflow.
    n_big = 92_692
    x_big = jnp.ones((n_big, 2), dtype=jnp.int32)
    y_alt = jnp.arange(n_big, dtype=jnp.int32) % jnp.int32(2)
    w_open = pml.array(
        jnp.asarray([0, 0], dtype=jnp.int32),
        log_radius=jnp.asarray([-0.5, -0.5], dtype=jnp.float32),
        p=3,
    )
    np.testing.assert_array_equal(
        _coupled_groups(
            lambda theta: pml.losses.direct_loss(x_big @ theta, y_alt).mean(),
            w_open,
        ),
        [0, 1],
    )

  def test_sum_mod_axis1_no_int32_overflow(self):
    # `sum_mod_axis1` at `num_classes = 46,350` (`46350 * 46336 > 2**31 - 1`).
    crt_primes = _grouping.select_crt_primes(3)
    pm_vec = jnp.asarray(crt_primes, dtype=jnp.int32)
    num_cls = 46_350
    row_vals = jnp.broadcast_to(
        (pm_vec - jnp.int32(1))[None, None, :], (1, num_cls, len(crt_primes))
    )
    got_mod = jax.jit(_grouping.sum_mod_axis1)(row_vals, pm_vec)[0, 0]
    want_mod = np.asarray(
        [(num_cls * (q - 1)) % q for q in crt_primes], dtype=np.int32
    )
    np.testing.assert_array_equal(got_mod, want_mod)

  def test_crt_spread_guard_keeps_coupled(self):
    # 62-row p = 2 CRT spread guard: `sum 2**(K - k_i) == prod(primes) > 0` is
    # 0 mod every CRT prime, with valuation spread >= 123 bits.
    primes_p2 = _grouping.select_crt_primes(2)
    modulus = 1
    for q in primes_p2:
      modulus *= q
    bits = [b for b in range(modulus.bit_length()) if (modulus >> b) & 1]
    k_max = max(bits)
    ks = np.asarray([k_max - b for b in bits], dtype=np.int32)
    x_spread = pml.array(
        unit=jnp.ones((len(ks), 2), dtype=jnp.int32),
        valuation=jnp.asarray(np.stack([ks, ks], axis=1)),
        p=2,
    )
    y_spread = jnp.zeros((len(ks),), dtype=jnp.int32)
    w_p2 = pml.array(
        jnp.asarray([0, 0], dtype=jnp.int32),
        log_radius=jnp.asarray([-0.5, -0.5], dtype=jnp.float32),
        p=2,
    )
    np.testing.assert_array_equal(
        _coupled_groups(
            lambda theta: pml.losses.direct_loss(
                x_spread @ theta, y_spread
            ).mean(),
            w_p2,
        ),
        [0, 0],
    )

  def test_chunked_kernel_matches_full(self):
    # Chunked kernel path (max_entries < num_rows * num_params) matches full on
    # both cancelling and coupled cases.
    x_wide = jnp.ones((2, 130), dtype=jnp.int32)
    w_wide = pml.array(
        jnp.zeros((130,), dtype=jnp.int32),
        log_radius=jnp.full((130,), -0.5, dtype=jnp.float32),
        p=3,
    )
    cases = (
        ('cancel', [0, 1], np.arange(130, dtype=np.int32)),
        ('coupled', [0, 0], np.zeros((130,), dtype=np.int32)),
    )
    for label, y_vals, want in cases:
      with self.subTest(case=label):
        y = jnp.asarray(y_vals, dtype=jnp.int32)
        extracted, g_full = _extract_and_group(
            lambda theta, y=y: pml.losses.direct_loss(x_wide @ theta, y).mean(),
            w_wide,
        )
        self.assertIsNotNone(extracted)
        assert extracted is not None
        self.assertIsInstance(extracted.spec, _grouping.AffineGroupSpec)
        assert isinstance(extracted.spec, _grouping.AffineGroupSpec)
        chunked = dataclasses.replace(
            extracted, spec=dataclasses.replace(extracted.spec, max_entries=64)
        )
        g_chunked = _grouping.coupled_groups_from_extracted(
            chunked, [w_wide.log_radius]
        )
        np.testing.assert_array_equal(g_full, want)
        np.testing.assert_array_equal(g_chunked, want)

  def test_concurrent_threads_run_in_parallel_under_contextvars(self):
    # Two threads hold `trace_parray_graph` and `record_losses` open at the
    # same time (synchronized via Barrier), verifying per-context isolation.
    barrier = threading.Barrier(2, timeout=30.0)
    results: dict[str, jax.Array | None] = {}
    errors: list[BaseException] = []

    x = jnp.asarray([[1, 1], [1, 1]], dtype=jnp.int32)
    w = pml.array(
        jnp.asarray([0, 0], dtype=jnp.int32),
        log_radius=jnp.asarray([-0.5, -0.5], dtype=jnp.float32),
        p=3,
    )

    def worker(name: str, y_vals: tuple[int, int]):
      try:
        y = jnp.asarray(y_vals, dtype=jnp.int32)

        def loss_fn(theta):
          # Both threads are simultaneously inside `trace_parray_graph` and
          # `record_losses` when they meet at `barrier`.
          barrier.wait()
          return pml.losses.direct_loss(x @ theta, y).mean()

        results[name] = _coupled_groups(loss_fn, w)
      except BaseException as exc:  # pylint: disable=broad-exception-caught
        errors.append(exc)

    thread_cancel = threading.Thread(target=worker, args=('cancel', (0, 1)))
    thread_couple = threading.Thread(target=worker, args=('couple', (0, 0)))
    thread_cancel.start()
    thread_couple.start()
    thread_cancel.join(120.0)
    thread_couple.join(120.0)

    self.assertFalse(thread_cancel.is_alive())
    self.assertFalse(thread_couple.is_alive())
    self.assertEmpty(errors)
    np.testing.assert_array_equal(results['cancel'], [0, 1])
    np.testing.assert_array_equal(results['couple'], [0, 0])

  def test_practical_four_row_binary_head_decouples(self):
    # Four-row p = 2 binary head stack([1, x @ w]) at tied start
    # log_radius = [0, 0]: rows [1, 1] (y=1) and [1, 3] (y=0) share
    # d_0 + d_1 == 0 (mod 2) with opposite weights +1/2 and -1/2 and cancel,
    # leaving singleton groups [0, 1].
    x = jnp.asarray([[1, 0], [0, 1], [1, 1], [1, 3]], dtype=jnp.int32)
    targets = jnp.asarray([1, 0, 1, 0], dtype=jnp.int32)
    ones = jnp.ones((4,), dtype=jnp.int32)
    w = pml.array(
        jnp.asarray([0, 0], dtype=jnp.int32),
        log_radius=jnp.asarray([0.0, 0.0], dtype=jnp.float32),
        p=2,
    )

    def loss_fn(theta):
      return pml.losses.softmax_cross_entropy(
          pml.stack([ones, x @ theta], axis=-1), targets
      ).mean()

    np.testing.assert_array_equal(_coupled_groups(loss_fn, w), [0, 1])

  def test_wide_int8_rows_cancel(self):
    # 70-wide int8 rows at p = 3: each unit is reduced mod p in int8 and
    # compared in int32, so row 0 (+1/2) and row 1 (-1/2) match and cancel.
    width = 70
    x_row = np.full((1, width), 2, dtype=np.int8)
    x = jnp.asarray(np.concatenate([x_row, x_row], axis=0), dtype=jnp.int8)
    y_cancel = jnp.asarray([0, 1], dtype=jnp.int8)
    y_same = jnp.asarray([0, 0], dtype=jnp.int8)
    w = pml.array(
        jnp.zeros((width,), dtype=jnp.int8),
        log_radius=jnp.full((width,), -0.5, dtype=jnp.float32),
        p=3,
    )
    np.testing.assert_array_equal(
        _coupled_groups(
            lambda t: pml.losses.direct_loss(x @ t, y_cancel).mean(), w
        ),
        np.arange(width, dtype=np.int32),
    )
    np.testing.assert_array_equal(
        _coupled_groups(
            lambda t: pml.losses.direct_loss(x @ t, y_same).mean(), w
        ),
        np.zeros((width,), dtype=np.int32),
    )

  def test_square_network_dominant_product_cusp_and_skip(self):
    # Single-unit square model v_0 * (x @ a)**2 vs target y:
    # At a = [0.0, 0.0], v = [-0.5], y = 1 (|0 - 1|_3 = 1 > 3**-0.5),
    # dominant-product rule splits hidden {0, 1} from output {2}.
    x = jnp.asarray([[1, 1]], dtype=jnp.int32)
    params_split = {
        'a': pml.array(
            jnp.asarray([0, 0], dtype=jnp.int32),
            log_radius=jnp.asarray([0.0, 0.0], dtype=jnp.float32),
            p=3,
        ),
        'v': pml.array(
            jnp.asarray([0], dtype=jnp.int32),
            log_radius=jnp.asarray([-0.5], dtype=jnp.float32),
            p=3,
        ),
    }
    np.testing.assert_array_equal(
        _square_groups(params_split, x, jnp.asarray([1], dtype=jnp.int32)),
        [0, 0, 2],
    )

    # Integral v at vertex -1.0 has both factor norms integral, so direct_loss
    # declines the dominant-product split and couples all three coordinates.
    params_integral = {
        'a': params_split['a'],
        'v': pml.array(
            jnp.asarray([0], dtype=jnp.int32),
            log_radius=jnp.asarray([-1.0], dtype=jnp.float32),
            p=3,
        ),
    }
    np.testing.assert_array_equal(
        _square_groups(params_integral, x, jnp.asarray([1], dtype=jnp.int32)),
        [0, 0, 0],
    )

    # Direct-loss cusp |0 - 3|_3 = 3**-1 == R couples {0, 1, 2}; y = 0 splits.
    params_cusp = {
        'a': pml.array(
            jnp.asarray([0, 0], dtype=jnp.int32),
            log_radius=jnp.asarray([-0.25, -0.25], dtype=jnp.float32),
            p=3,
        ),
        'v': params_split['v'],
    }
    np.testing.assert_array_equal(
        _square_groups(params_cusp, x, jnp.asarray([3], dtype=jnp.int32)),
        [0, 0, 0],
    )
    np.testing.assert_array_equal(
        _square_groups(params_cusp, x, jnp.asarray([0], dtype=jnp.int32)),
        [0, 0, 2],
    )

    # Product tied with a linear skip term at -1.0 stays coupled {a_0, s_0, v}.
    x1 = jnp.asarray([[1, 0]], dtype=jnp.int32)
    prm_tie = {
        'a': pml.array(
            jnp.asarray([0, 0], dtype=jnp.int32),
            log_radius=jnp.asarray([-0.25, -0.25], dtype=jnp.float32),
            p=3,
        ),
        'v': pml.array(
            jnp.asarray([0], dtype=jnp.int32),
            log_radius=jnp.asarray([-0.5], dtype=jnp.float32),
            p=3,
        ),
        's': pml.array(
            jnp.asarray([0, 0], dtype=jnp.int32),
            log_radius=jnp.asarray([-1.0, -2.0], dtype=jnp.float32),
            p=3,
        ),
    }
    tie_loss = lambda prm: pml.losses.direct_loss(
        ((x1 @ prm['a']) ** 2) * prm['v'][0] + (x1 @ prm['s']),
        jnp.asarray([0], dtype=jnp.int32),
    ).mean()
    np.testing.assert_array_equal(
        _coupled_groups(tie_loss, prm_tie), [0, 1, 0, 3, 0]
    )
    prm_skip_low = dict(prm_tie)
    prm_skip_low['s'] = pml.array(
        jnp.asarray([0, 0], dtype=jnp.int32),
        log_radius=jnp.asarray([-2.0, -2.0], dtype=jnp.float32),
        p=3,
    )
    np.testing.assert_array_equal(
        _coupled_groups(tie_loss, prm_skip_low), [0, 1, 2, 3, 4]
    )

  def test_square_softmax_linear_bias_prevents_false_split(self):
    # At vertices a = D(1, 1), v = D(1, 1) (p = 3), v * a**2 - 1 has center 0
    # while |bias|_3 = 1 == max_prod = 1, coupling v and a on child rays.
    # Without the bias, v * a**2 has dominant product with no competitor and
    # splits a and v into separate groups.
    x1 = jnp.asarray([[1]], dtype=jnp.int32)
    c0 = jnp.asarray([1], dtype=jnp.int32)
    labels = jnp.asarray([1], dtype=jnp.int32)
    prm = {
        'a': pml.array(
            jnp.asarray([1], dtype=jnp.int32),
            log_radius=jnp.asarray([0.0], dtype=jnp.float32),
            p=3,
        ),
        'v': pml.array(
            jnp.asarray([1], dtype=jnp.int32),
            log_radius=jnp.asarray([0.0], dtype=jnp.float32),
            p=3,
        ),
    }

    def loss_with_bias(p):
      out = ((x1 @ p['a']) ** 2) * p['v'][0] - 1
      return pml.losses.softmax_cross_entropy(
          pml.stack([c0, out], axis=-1), labels
      ).mean()

    def loss_no_bias(p):
      out = ((x1 @ p['a']) ** 2) * p['v'][0]
      return pml.losses.softmax_cross_entropy(
          pml.stack([c0, out], axis=-1), labels
      ).mean()

    np.testing.assert_array_equal(_coupled_groups(loss_with_bias, prm), [0, 0])
    np.testing.assert_array_equal(_coupled_groups(loss_no_bias, prm), [0, 1])

  def test_square_twosum_halfway_and_subnormal_and_triple_flag(self):
    # TwoSum prevents halfway-rounding false tie at u0 = -2.5358477e-7.
    u0 = np.float32(-2.5358477e-7)
    x = jnp.asarray([[9, 9]], dtype=jnp.int32)
    y = jnp.asarray([243], dtype=jnp.int32)
    prm_sub_tie = {
        'a': pml.array(
            jnp.asarray([1, 0], dtype=jnp.int32),
            log_radius=jnp.asarray([u0, -10.0], dtype=jnp.float32),
            p=3,
        ),
        'v': pml.array(
            jnp.asarray([3], dtype=jnp.int32),
            log_radius=jnp.asarray([-1.0], dtype=jnp.float32),
            p=3,
        ),
    }
    np.testing.assert_array_equal(_square_groups(prm_sub_tie, x, y), [0, 1, 2])
    prm_true_tie = dict(prm_sub_tie)
    prm_true_tie['a'] = pml.array(
        jnp.asarray([1, 0], dtype=jnp.int32),
        log_radius=jnp.asarray([0.0, -10.0], dtype=jnp.float32),
        p=3,
    )
    np.testing.assert_array_equal(_square_groups(prm_true_tie, x, y), [0, 1, 0])

    # Subnormal log_radius (-2**-149) stays strictly below 0.0 (DAZ/FTZ safe).
    sub_u = np.float32(-(2.0**-149))
    x_sub = jnp.asarray([[1, 2]], dtype=jnp.int32)
    y_sub = jnp.asarray([1], dtype=jnp.int32)
    prm_sub = {
        'a': pml.array(
            jnp.asarray([1, 2], dtype=jnp.int32),
            log_radius=jnp.asarray([sub_u, -0.5], dtype=jnp.float32),
            p=3,
        ),
        'v': pml.array(
            jnp.asarray([3], dtype=jnp.int32),
            log_radius=jnp.asarray([sub_u], dtype=jnp.float32),
            p=3,
        ),
    }
    np.testing.assert_array_equal(
        _square_groups(prm_sub, x_sub, y_sub), [0, 1, 2]
    )

    # 3-term TwoSum flags inputs that need a fourth term while keeping
    # kernel-domain two-radius sums exact.
    _, in_dom_bad = jax.jit(_grouping.two_sum_add_triple)(
        (jnp.asarray([256.0], jnp.float32), jnp.asarray([0.0], jnp.float32)),
        (
            jnp.asarray([-(2.0**-10)], jnp.float32),
            jnp.asarray([0.0], jnp.float32),
        ),
    )
    self.assertFalse(bool(in_dom_bad[0]))
    _, four_term_bad = jax.jit(_grouping.two_sum_add_triple)(
        (jnp.asarray([2.0**24], jnp.float32), jnp.asarray([1.0], jnp.float32)),
        (
            jnp.asarray([2.0**-24], jnp.float32),
            jnp.asarray([2.0**-49], jnp.float32),
        ),
    )
    self.assertTrue(bool(four_term_bad[0]))

    # Two-unit square network exercising 3-term TwoSum on subnormal v_0.
    x_two = jnp.asarray([[3, 0], [0, 3]], dtype=jnp.int32)
    prm_two_rad = {
        'a': pml.array(
            unit=jnp.asarray([[1, 1]], jnp.int32),
            valuation=jnp.asarray([[9, 9]], jnp.int32),
            log_radius=jnp.asarray([[-0.3, -0.3]], jnp.float32),
            p=3,
        ),
        'v': pml.array(
            jnp.asarray([1, 1], jnp.int32),
            log_radius=jnp.asarray([sub_u, -np.inf], jnp.float32),
            p=3,
        ),
    }

    def two_unit_loss(prm):
      h = pml.concatenate(
          [
              x_two[0:1, 0:1] * prm['a'][:, 0:1],
              x_two[1:2, 1:2] * prm['a'][:, 1:2],
          ],
          axis=1,
      )
      out = pml.sum((h**2) * prm['v'][None, :], axis=1)
      return pml.losses.direct_loss(
          out, jnp.asarray([0], dtype=jnp.int32)
      ).mean()

    extracted, g_exact = _extract_and_group(two_unit_loss, prm_two_rad)
    self.assertIsNotNone(extracted)
    assert extracted is not None
    self.assertIsInstance(extracted.spec, _grouping.SquareGroupSpec)
    np.testing.assert_array_equal(g_exact, [0, 0, 2, 3])
    prm_tied_v = {
        'a': prm_two_rad['a'],
        'v': pml.array(
            jnp.asarray([1, 1], jnp.int32),
            log_radius=jnp.asarray([0.0, -np.inf], jnp.float32),
            p=3,
        ),
    }
    np.testing.assert_array_equal(
        _coupled_groups(two_unit_loss, prm_tied_v), [0, 0, 0, 3]
    )

  def test_square_int64_native_dtype_and_finite_const_fallback(self):
    # Finite-radius constant inside square hidden bias or target returns None.
    x1 = jnp.asarray([[1]], dtype=jnp.int32)
    b_unc = pml.array(
        jnp.asarray([0], jnp.int32),
        log_radius=jnp.asarray([-1.0], jnp.float32),
        p=3,
    )
    prm2 = {
        'a': pml.array(
            jnp.asarray([0], jnp.int32),
            log_radius=jnp.asarray([-0.25], jnp.float32),
            p=3,
        ),
        'v': pml.array(
            jnp.asarray([0], jnp.int32),
            log_radius=jnp.asarray([-0.5], jnp.float32),
            p=3,
        ),
    }
    self.assertIsNone(
        _coupled_groups(
            lambda p: pml.losses.direct_loss(
                ((x1 @ p['a'] + b_unc) ** 2) * p['v'][0],
                jnp.asarray([1], jnp.int32),
            ).mean(),
            prm2,
        )
    )
    self.assertIsNone(
        _coupled_groups(
            lambda p: pml.losses.direct_loss(
                ((x1 @ p['a']) ** 2) * p['v'][0], b_unc
            ).mean(),
            prm2,
        )
    )

    # Native int64 valuation above _COEFF_SQ_LIMIT stays conservatively coupled.
    with jax.enable_x64(True):
      big_v = np.int64(1 << 32)
      x64 = pml.array(
          unit=jnp.ones((1, 2), dtype=jnp.int64),
          valuation=jnp.full((1, 2), big_v, dtype=jnp.int64),
          p=3,
      )
      prm64 = {
          'a': pml.array(
              jnp.asarray([0, 0], dtype=jnp.int64),
              log_radius=jnp.asarray([0.0, 0.0], dtype=jnp.float32),
              p=3,
          ),
          'v': pml.array(
              jnp.asarray([0], dtype=jnp.int64),
              log_radius=jnp.asarray([-0.5], dtype=jnp.float32),
              p=3,
          ),
      }
      np.testing.assert_array_equal(
          _square_groups(prm64, x64, jnp.asarray([1], dtype=jnp.int64)),
          [0, 0, 0],
      )

  def test_square_self_multiply_odd_vs_two_adic(self):
    # At p = 2, ops.power(h, 2) scales the linear radius term by |2|_2 = 1/2
    # while ops.multiply(h, h) does not. For v * (w * w) with w = D(1, 2^-1)
    # and v = D(1, 2^-1), both parameters tie at output radius 2^-1 and are
    # coupled, so analytic grouping must return None (probe fallback) instead of
    # reusing the ops.power kernel that marks w inactive ([0, 1]).
    prm2 = {
        'w': pml.array(
            jnp.asarray([1], dtype=jnp.int32),
            log_radius=jnp.asarray([-1.0], dtype=jnp.float32),
            p=2,
        ),
        'v': pml.array(
            jnp.asarray([1], dtype=jnp.int32),
            log_radius=jnp.asarray([-1.0], dtype=jnp.float32),
            p=2,
        ),
    }
    self.assertIsNone(
        _coupled_groups(
            lambda prm: pml.losses.direct_loss(
                prm['v'] * (prm['w'] * prm['w']),
                jnp.asarray([0], dtype=jnp.int32),
            ).mean(),
            prm2,
        )
    )
    np.testing.assert_array_equal(
        _coupled_groups(
            lambda prm: pml.losses.direct_loss(
                prm['v'] * (prm['w'] ** 2),
                jnp.asarray([0], dtype=jnp.int32),
            ).mean(),
            prm2,
        ),
        [0, 1],
    )

    # For odd primes (|2|_p = 1), ops.multiply(h, h) matches ops.power(h, 2)
    # and uses analytic square-network grouping.
    x = jnp.asarray([[1, 1]], dtype=jnp.int32)
    prm3 = {
        'a': pml.array(
            jnp.asarray([0, 0], dtype=jnp.int32),
            log_radius=jnp.asarray([0.0, 0.0], dtype=jnp.float32),
            p=3,
        ),
        'v': pml.array(
            jnp.asarray([0], dtype=jnp.int32),
            log_radius=jnp.asarray([-0.5], dtype=jnp.float32),
            p=3,
        ),
    }

    def odd_self_mul_loss(prm):
      h = x @ prm['a']
      return pml.losses.direct_loss(
          (h * h) * prm['v'][0], jnp.asarray([1], dtype=jnp.int32)
      ).mean()

    np.testing.assert_array_equal(
        _coupled_groups(odd_self_mul_loss, prm3), [0, 0, 2]
    )

  @parameterized.named_parameters(('eager', False), ('jit', True))
  def test_unrecorded_primitive_op_falls_back_to_probe_grouping(
      self, use_jit: bool
  ):
    # A primitive op constructing PArray directly without @_array.record_op and
    # feeding into recorded ops must trigger probe fallback rather than treating
    # the result as a constant or raising.
    x = jnp.asarray([[1, 1], [1, 1]], dtype=jnp.int32)
    y = jnp.asarray([6, 3], dtype=jnp.int32)
    w = pml.array(
        jnp.asarray([1, 1], dtype=jnp.int32),
        log_radius=jnp.asarray([-0.5, -0.5], dtype=jnp.float32),
        p=3,
    )

    def unrecorded_scale_p(a: pml.PArray) -> pml.PArray:
      return pml.PArray(
          unit=a.unit,
          valuation=a.valuation + 1,
          log_radius=a.log_radius - 1.0,
          p=a.p,
      )

    def unrecorded_loss(prm: pml.PArray) -> jax.Array:
      return pml.losses.direct_loss(x @ unrecorded_scale_p(prm), y).mean()

    def recorded_loss(prm: pml.PArray) -> jax.Array:
      return pml.losses.direct_loss(x @ (prm * 3), y).mean()

    # Negative control: the equivalent recorded op extracts analytic inputs
    # whose directional cancellation splits the two coordinates ([0, 1]).
    if use_jit:

      def jitted_extract_is_none(loss_fn):
        @jax.jit
        def check(prm):
          def at_lr(lr):
            pa = pml.PArray(
                unit=prm.unit, valuation=prm.valuation, log_radius=lr, p=prm.p
            )
            with _grouping.trace_parray_graph([pa], [0], 2) as graph:
              with _array.record_losses() as records:
                loss = loss_fn(pa)
            return loss, _grouping.extract_group_inputs(graph, records[0])

          (_, extracted), _ = jax.linearize(at_lr, prm.log_radius)
          return extracted is None

        return bool(check(w))

      self.assertTrue(jitted_extract_is_none(unrecorded_loss))
      self.assertFalse(jitted_extract_is_none(recorded_loss))
    else:
      self.assertEqual(_extract_and_group(unrecorded_loss, w), (None, None))
      rec_extracted, rec_groups = _extract_and_group(recorded_loss, w)
      self.assertIsNotNone(rec_extracted)
      np.testing.assert_array_equal(rec_groups, [0, 1])

    # value_and_grad gives [0, 1] on the recorded path and [0, 0] via probe
    # fallback on the unrecorded path, with finite slopes.
    wrap = jax.jit if use_jit else (lambda f: f)
    with jax.debug_nans(True):
      _, rec_slopes = wrap(pml.value_and_grad(recorded_loss))(w)
      np.testing.assert_array_equal(rec_slopes.groups, [0, 1])

      loss, slopes = wrap(pml.value_and_grad(unrecorded_loss))(w)
      np.testing.assert_array_equal(slopes.groups, [0, 0])
      self.assertTrue(bool(jnp.isfinite(loss)))
      self.assertTrue(bool(jnp.all(jnp.isfinite(slopes.values))))
      self.assertTrue(bool(jnp.all(jnp.isfinite(slopes.margins))))
      self.assertTrue(bool(jnp.all(jnp.isfinite(slopes.vertex_down))))

  def test_jitted_nested_array_index_falls_back_to_probe_grouping(self):
    # Traced dynamic indices nested inside a list inside a tuple (e.g.
    # theta[:, [idx]] and theta[([idx],)]) must return None in _expr_getitem
    # and fall back to probe grouping rather than indexing NumPy fields.
    w = pml.array(
        jnp.asarray([[0, 0], [0, 0]], dtype=jnp.int32),
        log_radius=jnp.asarray([[-0.5, -0.5], [-0.5, -0.5]], dtype=jnp.float32),
        p=3,
    )
    x = jnp.asarray([[1, 1], [1, 1]], dtype=jnp.int32)
    y = jnp.asarray([[0], [0]], dtype=jnp.int32)

    def loss_fn(theta: pml.PArray, idx: jax.Array) -> jax.Array:
      pred = theta[:, [idx]] + theta[([idx],)].T
      return pml.losses.direct_loss(pred, y).mean()

    vg = pml.value_and_grad(loss_fn)
    jitted_vg = jax.jit(vg)
    want_loss = 0.5 * (3.0 ** (-0.5))
    cases = (
        (
            0,
            np.asarray(
                [
                    [[-0.25, 0.0, 0.0, 0.25], [0.0, 0.0, 0.0, 0.25]],
                    [[0.0, 0.0, 0.0, 0.25], [0.0, 0.0, 0.0, 0.0]],
                ],
                dtype=np.float32,
            ),
        ),
        (
            1,
            np.asarray(
                [
                    [[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.25]],
                    [[0.0, 0.0, 0.0, 0.25], [-0.25, 0.0, 0.0, 0.25]],
                ],
                dtype=np.float32,
            ),
        ),
    )
    for idx_val, want_values in cases:
      idx = jnp.asarray(idx_val, dtype=jnp.int32)
      with self.subTest(idx=idx_val):
        self.assertEqual(
            _extract_and_group(lambda theta, i=idx: loss_fn(theta, i), w),
            (None, None),
        )
        self.assertEqual(
            _extract_and_group(
                lambda theta, i=idx: pml.losses.direct_loss(
                    (x @ theta)[:, [i]], y
                ).mean(),
                w,
            ),
            (None, None),
        )
        eager_loss, eager_slopes = vg(w, idx)
        jit_loss, jit_slopes = jitted_vg(w, idx)
        np.testing.assert_allclose(jit_loss, eager_loss, rtol=1e-6)
        np.testing.assert_allclose(jit_loss, want_loss, rtol=1e-6)
        np.testing.assert_allclose(
            jit_slopes.values, eager_slopes.values, rtol=1e-6
        )
        np.testing.assert_allclose(jit_slopes.values, want_values, rtol=1e-6)
        np.testing.assert_array_equal(jit_slopes.groups, eager_slopes.groups)
        np.testing.assert_array_equal(jit_slopes.groups, [0, 1, 1, 3])

  def test_float32_helpers_reject_other_dtypes(self):
    for fn in (_grouping.scale_daz_safe, _grouping.int32_from_float):
      with self.subTest(fn=fn.__name__, dtype='float16'):
        with self.assertRaisesRegex(TypeError, 'requires float32'):
          fn(jnp.asarray([1.0], dtype=jnp.float16))
      with self.subTest(fn=fn.__name__, dtype='float64'):
        with jax.enable_x64(True):
          with self.assertRaisesRegex(TypeError, 'requires float32'):
            fn(jnp.asarray([1.0], dtype=jnp.float64))
      # Negative control: float32 is accepted.
      with self.subTest(fn=fn.__name__, dtype='float32'):
        fn(jnp.asarray([1.0], dtype=jnp.float32))

  def test_all_parray_ops_are_recorded_and_handled(self):
    def targets_parray(ann: typing.Any) -> bool:
      if ann is inspect.Signature.empty or ann is _array.PArray:
        return True
      array_type = getattr(ann, 'array_type', None)
      if array_type is not None and targets_parray(array_type):
        return True
      return any(targets_parray(arg) for arg in typing.get_args(ann))

    handled = _grouping.handled_op_names()
    candidates = [
        (name, fn)
        for name, fn in inspect.getmembers(ops, inspect.isfunction)
        if not name.startswith('_') and fn.__module__ == ops.__name__
    ]
    candidates.append(('PArray.__getitem__', _array.PArray.__getitem__))
    checked = set()
    for name, fn in candidates:
      ret = typing.get_type_hints(fn, include_extras=True).get(
          'return', inspect.Signature.empty
      )
      if not targets_parray(ret):
        continue
      checked.add(name)
      with self.subTest(op=name):
        self.assertIn(fn, _array.RECORDED_OPS)
        self.assertIn(_array.RECORDED_OPS[fn], handled)
    # Negative controls: PArray ops are checked, non-PArray ops are skipped.
    self.assertIn('add', checked)
    self.assertIn('PArray.__getitem__', checked)
    self.assertNotIn('absolute', checked)
    self.assertNotIn('ispadic', checked)
    self.assertNotIn('to_expansion', checked)


if __name__ == '__main__':
  absltest.main()
