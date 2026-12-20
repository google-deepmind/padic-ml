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

"""Tests for deterministic tie breaking and queueing (`_selection`)."""

import math

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np
from padic_ml import _selection


class SelectionTest(parameterized.TestCase):

  @parameterized.parameters(
      # Reference tie-breaking values (int32 uniform draw), including 64-bit
      # step counters (2**40, 2**32 - 1, 2**32, 2**47 + 9).
      (7, 1, 1 << 40, (0,), 3),
      (7, 1, 1 << 40, (0, 3), 6),
      (7, 1, 1 << 40, (2, 5, 8), 0),
      (1, 0, 0, (0,), 0),
      (4, 0, 0, (0,), 3),
      (4, 0, 1, (0,), 3),
      (4, 7, 0, (2,), 0),
      (4, 7, (1 << 32) - 1, (2,), 3),
      (4, 7, 1 << 32, (2,), 2),
      (5, 42, (1 << 47) + 9, (11,), 0),
      (6, 9, (1 << 35) + 3, (1, 4), 2),
      (3, 5, 0, (0, 1, 2), 2),
  )
  def test_tied_index_matches_reference_literals_eager_and_jit(
      self, count, seed, step_count, coordinates, expected
  ):
    eager_arr = _selection.tied_index(count, seed, step_count, coordinates)
    self.assertEqual(eager_arr.dtype, jnp.int32)
    self.assertEqual(int(eager_arr), expected)

    step_u32 = jnp.array(
        [step_count & 0xFFFFFFFF, (step_count >> 32) & 0xFFFFFFFF],
        dtype=jnp.uint32,
    )
    coords_i32 = tuple(jnp.int32(c) for c in coordinates)
    jitted = jax.jit(_selection.tied_index)(
        jnp.int32(count), jnp.int32(seed), step_u32, coords_i32
    )
    self.assertEqual(jitted.dtype, jnp.int32)
    self.assertEqual(int(jitted), expected)

    # Typed jax.random.key(seed) yields the same pick; legacy PRNGKey is
    # rejected.
    self.assertEqual(
        int(
            _selection.tied_index(
                count, jax.random.key(seed), step_u32, coordinates
            )
        ),
        expected,
    )
    with self.assertRaisesRegex(TypeError, r'jax\.random\.key'):
      _selection.tied_index(
          count, jax.random.PRNGKey(seed), step_u32, coordinates
      )

  def test_large_step_counter_carry_and_distinct_32bit_halves(self):
    # Negative control: truncating 2**40 to its low 32 bits (0) changes
    # the pick for (7, 1, 2**40, (0, 3)) from 6 to tied_index(7, 1, 0, ...).
    high_pick = int(_selection.tied_index(7, 1, 1 << 40, (0, 3)))
    truncated_pick = int(_selection.tied_index(7, 1, 0, (0, 3)))
    self.assertEqual(high_pick, 6)
    self.assertNotEqual(high_pick, truncated_pick)

    # Carry across 2**32 - 1 -> 2**32 in increment_step.
    before_wrap = jnp.array([0xFFFFFFFF, 0], dtype=jnp.uint32)
    after_wrap = jax.jit(_selection.increment_step)(before_wrap)
    np.testing.assert_array_equal(
        np.asarray(after_wrap), np.array([0, 1], dtype=jnp.uint32)
    )
    # Negative control: (4, 7, 2**32 - 1, (2,)) is 3 while 2**32 is 2.
    self.assertEqual(int(_selection.tied_index(4, 7, before_wrap, (2,))), 3)
    self.assertEqual(int(_selection.tied_index(4, 7, after_wrap, (2,))), 2)

  def test_select_tied_ray_uses_canonical_upward_before_children_order(self):
    # At p = 3, canonical candidate order is [3, 0, 1, 2] (upward 3 first,
    # then downward children 0, 1, 2). For (count=4, seed=7, step=0, (2,)),
    # tied_index returns 0 -> canonical index 0 is upward ray 3.
    all_tied = jnp.ones((4,), dtype=jnp.bool_)
    ray = jax.jit(_selection.select_tied_ray)(
        all_tied, jnp.int32(7), _selection.init_step(), jnp.int32(2)
    )
    self.assertEqual(int(ray), 3)
    # Negative control: storage order [0, 1, 2, 3] would map index 0 to 0.
    self.assertNotEqual(int(ray), 0)

    # Parent (3) and child 0 tied at seed 0, coord 0 across steps 0..7.
    parent_and_zero = jnp.array([True, False, False, True])
    step = _selection.init_step()
    picks = []
    jitted = jax.jit(_selection.select_tied_ray)
    for _ in range(8):
      picks.append(int(jitted(parent_and_zero, 0, step, 0)))
      step = _selection.increment_step(step)
    self.assertEqual(picks, [0, 0, 3, 3, 0, 0, 0, 0])

    # Vmap across batched seeds and step counters.
    seeds = jnp.array([0, 7], dtype=jnp.int32)
    steps = jnp.array([[0, 0], [0, 1]], dtype=jnp.uint32)
    coords = jnp.array([0, 2], dtype=jnp.int32)
    vmapped = jax.vmap(_selection.select_tied_ray, in_axes=(None, 0, 0, 0))(
        all_tied, seeds, steps, coords
    )
    np.testing.assert_array_equal(np.asarray(vmapped), [2, 1])

  def test_select_key_handles_typed_prng_keys(self):
    k0 = jax.random.key(0)
    k1 = jax.random.key(1)
    chosen_t = jax.jit(_selection.select_key)(jnp.asarray(True), k0, k1)
    chosen_f = jax.jit(_selection.select_key)(jnp.asarray(False), k0, k1)
    np.testing.assert_array_equal(
        jax.random.key_data(chosen_t), jax.random.key_data(k0)
    )
    np.testing.assert_array_equal(
        jax.random.key_data(chosen_f), jax.random.key_data(k1)
    )
    self.assertFalse(
        np.array_equal(
            jax.random.key_data(chosen_t), jax.random.key_data(chosen_f)
        )
    )

  def test_select_tied_ray_jaxpr_uses_only_32bit_dtypes(self):
    def walk_wide(jaxpr_like):
      python_scalar = {jnp.asarray(0).dtype, jnp.asarray(0.0).dtype}
      inner = jaxpr_like.jaxpr if hasattr(jaxpr_like, 'jaxpr') else jaxpr_like
      wide = []
      for c in getattr(jaxpr_like, 'consts', ()):
        if getattr(c, 'dtype', None) in (jnp.int64, jnp.uint64, jnp.float64):
          wide.append(c.dtype)
      for eqn in inner.eqns:
        for v in eqn.outvars:
          dt = getattr(getattr(v, 'aval', None), 'dtype', None)
          if dt in (jnp.int64, jnp.uint64, jnp.float64):
            wide.append(dt)
        for v in eqn.invars:
          aval = getattr(v, 'aval', None)
          if aval is None:
            continue
          if (
              getattr(aval, 'weak_type', False)
              and not aval.shape
              and aval.dtype in python_scalar
          ):
            continue
          if aval.dtype in (jnp.int64, jnp.uint64, jnp.float64):
            wide.append(aval.dtype)
        for val in eqn.params.values():
          subs = val if isinstance(val, (tuple, list)) else (val,)
          for sub in subs:
            if hasattr(sub, 'eqns') or hasattr(sub, 'jaxpr'):
              wide.extend(walk_wide(sub))
      return wide

    with jax.enable_x64(True):
      widened = jax.make_jaxpr(lambda s: s.astype(jnp.uint64) << 32)(
          jnp.array([0, 1 << 8], dtype=jnp.uint32)
      )
      self.assertNotEmpty(walk_wide(widened))

      traced = jax.make_jaxpr(jax.jit(_selection.select_tied_ray))(
          jnp.ones((4,), dtype=jnp.bool_),
          jnp.int32(1),
          jnp.array([0, 1 << 8], dtype=jnp.uint32),
          jnp.int32(0),
      )
      self.assertEmpty(walk_wide(traced))

  def test_invalid_inputs_raise(self):
    for bad_count in (
        0,
        -1,
        True,
        jnp.asarray(True),
        jnp.int32(0),
        jnp.int32(-2),
    ):
      with self.assertRaises(ValueError):
        _selection.tied_index(bad_count, 0, 0, (0,))
    for bad_step in (-1, jnp.int32(-1)):
      with self.assertRaises(ValueError):
        _selection.tied_index(2, 0, bad_step, (0,))
    for bad_coord in (-1, jnp.int32(-1)):
      with self.assertRaises(ValueError):
        _selection.tied_index(2, 0, 0, (bad_coord,))
    with self.assertRaises(ValueError):
      _selection.tied_index(2, 0, 0, ())
    with self.assertRaises(TypeError):
      _selection.tied_index(2, True, 0, (0,))
    for bad_key in (jax.random.PRNGKey(0), _selection.init_step()):
      with self.assertRaisesRegex(TypeError, r'jax\.random\.key'):
        _selection.normalize_key(bad_key)
      with self.assertRaisesRegex(TypeError, r'jax\.random\.key'):
        _selection.tied_index(2, bad_key, 0, (0,))
    # Negative control: valid single-element call returns 0.
    self.assertEqual(int(_selection.tied_index(1, 0, 0, (0,))), 0)

  def test_normalize_key_accepts_numpy_scalar_integers(self):
    for seed, py_seed in (
        (np.int32(0), 0),
        (np.int64(7), 7),
        (np.int32(-1), -1),
        (np.int64(-1), -1),
        (np.uint32(5), 5),
    ):
      with self.subTest(seed=seed, seed_type=type(seed).__name__):
        got = _selection.normalize_key(seed)
        expected = jax.random.key(py_seed)
        self.assertTrue(jax.dtypes.issubdtype(got.dtype, jax.dtypes.prng_key))
        self.assertEqual(got.shape, ())
        np.testing.assert_array_equal(
            np.asarray(jax.random.key_data(got)),
            np.asarray(jax.random.key_data(expected)),
        )
        self.assertEqual(
            int(_selection.tied_index(5, seed, 3, (1,))),
            int(_selection.tied_index(5, py_seed, 3, (1,))),
        )

    for bad_seed in (
        np.bool_(True),
        np.array(0, dtype=np.int32),
        np.array([0], dtype=np.int32),
        jnp.array([0], dtype=jnp.int32),
    ):
      with self.subTest(bad_seed=bad_seed, seed_type=type(bad_seed).__name__):
        with self.assertRaises(TypeError):
          _selection.normalize_key(bad_seed)

  def test_normalize_key_rejects_batched_typed_key(self):
    batched = jax.random.split(jax.random.key(0), 2)
    with self.assertRaisesRegex(ValueError, 'scalar'):
      _selection.normalize_key(batched)
    with self.assertRaisesRegex(ValueError, 'scalar'):
      _selection.tied_index(2, batched, 0, (0,))

    # Negative control: a scalar element of the split key is accepted.
    single = _selection.normalize_key(batched[0])
    self.assertEqual(single.shape, ())
    np.testing.assert_array_equal(
        np.asarray(jax.random.key_data(single)),
        np.asarray(jax.random.key_data(batched[0])),
    )

  @parameterized.parameters(0, 1, 2, 5, 64, 3074)
  def test_select_from_order_oracle_across_sizes_and_dtypes(self, d):
    if d == 0:
      sel, nxt = jax.jit(_selection.select_from_order)(
          jnp.zeros((0,), dtype=jnp.bool_),
          jnp.zeros((0,), dtype=jnp.int32),
          jnp.zeros((0,), dtype=jnp.int32),
      )
      self.assertEqual(sel.shape, (0,))
      self.assertEqual(nxt.shape, (0,))
      self.assertEqual(sel.dtype, jnp.bool_)
      return

    rng = np.random.default_rng(d)
    order_dtypes = (
        (jnp.int32, jnp.int64)
        if jax.config.read('jax_enable_x64')
        else (jnp.int32,)
    )
    for _ in range(4):
      groups = rng.integers(-3, 4, size=d).astype(np.int32)
      awaiting = rng.integers(0, 2, size=d).astype(bool)
      order = rng.permutation(d)
      position = {int(coord): rank for rank, coord in enumerate(order.tolist())}
      want_sel = np.zeros(d, dtype=bool)
      want_next = np.zeros(d, dtype=bool)
      for gid in set(groups.tolist()):
        members = [i for i in range(d) if groups[i] == gid]
        active = [i for i in members if awaiting[i]] or members
        winner = min(active, key=position.__getitem__)
        want_sel[winner] = True
        for i in active:
          want_next[i] = i != winner
      for order_dtype in order_dtypes:
        got_sel, got_next = jax.jit(_selection.select_from_order)(
            jnp.asarray(awaiting),
            jnp.asarray(groups),
            jnp.asarray(order, dtype=order_dtype),
        )
        np.testing.assert_array_equal(np.asarray(got_sel), want_sel)
        np.testing.assert_array_equal(np.asarray(got_next), want_next)
        self.assertEqual(got_sel.dtype, jnp.bool_)

  def test_select_from_order_linear_memory_and_oracle(self):
    """Verifies O(d) memory bound at d=4096 and exact Python-dict agreement."""

    def walk_jaxpr_tensors(jaxpr_like, min_dim):
      inner = jaxpr_like.jaxpr if hasattr(jaxpr_like, 'jaxpr') else jaxpr_like
      max_bytes = 0
      multi_axis_shapes = []
      atoms = list(inner.invars) + list(inner.constvars) + list(inner.outvars)
      for eqn in inner.eqns:
        atoms.extend(eqn.outvars)
        for param in eqn.params.values():
          sub_items = param if isinstance(param, (tuple, list)) else (param,)
          for sub in sub_items:
            if hasattr(sub, 'eqns') or hasattr(sub, 'jaxpr'):
              sub_max, sub_multi = walk_jaxpr_tensors(sub, min_dim)
              max_bytes = max(max_bytes, sub_max)
              multi_axis_shapes.extend(sub_multi)
      for atom in atoms:
        aval = getattr(atom, 'aval', None)
        shape = getattr(aval, 'shape', None)
        dtype = getattr(aval, 'dtype', None)
        if shape is not None and dtype is not None:
          if jax.dtypes.issubdtype(dtype, jax.dtypes.prng_key):
            itemsize = 8
          else:
            itemsize = np.dtype(dtype).itemsize
          nbytes = math.prod(shape) * itemsize
          max_bytes = max(max_bytes, nbytes)
          if sum(1 for axis_len in shape if axis_len >= min_dim) >= 2:
            multi_axis_shapes.append(shape)
      return max_bytes, multi_axis_shapes

    def python_select_oracle(awaiting_seq, groups_seq, order_seq):
      n = len(awaiting_seq)
      ranks = [0] * n
      for rank, coord in enumerate(order_seq):
        ranks[coord] = rank
      by_group = {}
      for idx, gid in enumerate(groups_seq):
        by_group.setdefault(gid, []).append(idx)
      selected_out = [False] * n
      next_out = [False] * n
      for members in by_group.values():
        waiting_members = [idx for idx in members if awaiting_seq[idx]]
        active = waiting_members if waiting_members else list(members)
        winner = min(active, key=ranks.__getitem__)
        selected_out[winner] = True
        for idx in active:
          next_out[idx] = idx != winner
      return np.asarray(selected_out, dtype=bool), np.asarray(
          next_out, dtype=bool
      )

    d_dim = 4096
    rng = np.random.default_rng(2026)
    label_pool = np.asarray(
        [-50_000 + 791 * k for k in range(128)], dtype=np.int32
    )
    groups_np = rng.choice(label_pool, size=d_dim, replace=True)
    awaiting_np = rng.integers(0, 2, size=d_dim, dtype=bool)
    for exhausted_gid in label_pool[:12]:
      awaiting_np[groups_np == exhausted_gid] = False
    order_np = rng.permutation(d_dim).astype(np.int32)

    awaiting = jnp.asarray(awaiting_np)
    groups = jnp.asarray(groups_np)
    order = jnp.asarray(order_np)

    # Negative control: helper catches a (d, d) pairwise group comparison.
    quad_jaxpr = jax.make_jaxpr(lambda g: g[:, None] == g[None, :])(groups)
    quad_bytes, quad_shapes = walk_jaxpr_tensors(quad_jaxpr, d_dim)
    self.assertNotEmpty(quad_shapes)
    self.assertGreaterEqual(quad_bytes, d_dim * d_dim)

    traced = jax.make_jaxpr(_selection.select_from_order)(
        awaiting, groups, order
    )
    max_bytes, multi_shapes = walk_jaxpr_tensors(traced, d_dim)
    self.assertEmpty(multi_shapes)
    self.assertLess(max_bytes, 200_000)

    expected_sel, expected_next = python_select_oracle(
        awaiting_np.tolist(), groups_np.tolist(), order_np.tolist()
    )
    got_sel, got_next = jax.jit(_selection.select_from_order)(
        awaiting, groups, order
    )
    np.testing.assert_array_equal(np.asarray(got_sel), expected_sel)
    np.testing.assert_array_equal(np.asarray(got_next), expected_next)

    # Negative control: skipping renewal leaves exhausted groups unselected.
    exhausted_mask = np.isin(groups_np, label_pool[:12])
    self.assertTrue(np.any(expected_sel & exhausted_mask))

    # Batched vmap check with negative and non-contiguous labels.
    b_await = jnp.asarray(
        [[False, False, True, False], [True, False, True, True]]
    )
    b_groups = jnp.asarray([[-9, -9, 42, 42], [100, -3, 100, -3]], jnp.int32)
    b_order = jnp.asarray([[2, 1, 3, 0], [3, 2, 0, 1]], jnp.int32)
    v_sel, v_next = jax.jit(jax.vmap(_selection.select_from_order))(
        b_await, b_groups, b_order
    )
    for row in range(2):
      ref_s, ref_n = python_select_oracle(
          b_await[row].tolist(), b_groups[row].tolist(), b_order[row].tolist()
      )
      np.testing.assert_array_equal(np.asarray(v_sel[row]), ref_s)
      np.testing.assert_array_equal(np.asarray(v_next[row]), ref_n)


if __name__ == '__main__':
  absltest.main()
