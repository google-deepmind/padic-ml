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

"""Tests for `pml.optimizers.sgd`, coordinate queueing, and validation."""

import contextlib
import dataclasses
import fractions
import functools

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np
import padic_ml as pml
from padic_ml import _array
from padic_ml import _descent
from padic_ml import _momentum
from padic_ml import _movement
from padic_ml import _selection
from padic_ml import _tangent


def _rules(
    *,
    domain=_movement.Domain.Q_P,
    upward_vertex=_movement.Vertex.STOP,
):
  return _movement.MovementRules(
      domain=domain,
      upward_vertex=upward_vertex,
  )


@functools.cache
def _sgd_opt(rules, learning_rate=1.0):
  return pml.optimizers.sgd(
      learning_rate=learning_rate,
      key=0,
      rules=rules,
  )


@functools.cache
def _jitted_update(rules, learning_rate=1.0):
  return jax.jit(_sgd_opt(rules, learning_rate).update)


def _make_slopes(
    values,
    available,
    groups,
    *,
    margins=None,
):
  if margins is None:
    margins = jax.tree_util.tree_map(jnp.zeros_like, values)
  return _tangent.Slopes(
      values=values,
      available=available,
      margins=margins,
      groups=jnp.asarray(groups, dtype=jnp.int32),
  )


class DescentTest(parameterized.TestCase):

  def test_select_from_order_two_groups(self):
    # Groups {0, 1}, {2, 3}, permutation order [3, 0, 2, 1]:
    # ranks are [1, 3, 2, 0] -> selects 0 in {0, 1} and 3 in {2, 3},
    # next awaiting [False, True, True, False].
    awaiting = jnp.array([True, True, True, True], dtype=jnp.bool_)
    groups = jnp.array([0, 0, 1, 1], dtype=jnp.int32)
    order = jnp.array([3, 0, 2, 1], dtype=jnp.int32)
    selected, next_awaiting = _selection.select_from_order(
        awaiting, groups, order
    )
    np.testing.assert_array_equal(
        np.asarray(selected), [True, False, False, True]
    )
    np.testing.assert_array_equal(
        np.asarray(next_awaiting), [False, True, True, False]
    )
    # Negative control: reversed order [1, 2, 0, 3] selects [1, 2], not [0, 3].
    rev_selected, _ = _selection.select_from_order(
        awaiting, groups, jnp.array([1, 2, 0, 3], dtype=jnp.int32)
    )
    np.testing.assert_array_equal(
        np.asarray(rev_selected), [False, True, True, False]
    )

  def test_queueing_split_merge_and_arbitrary_group_labels(self):
    # Split: exhausted group {0, 1} renews locally; {2, 3} keeps awaiting flags.
    awaiting = jnp.array([False, False, True, True], dtype=jnp.bool_)
    groups = jnp.array([10, 10, 99, 99], dtype=jnp.int32)
    order = jnp.array([3, 0, 1, 2], dtype=jnp.int32)
    selected, next_awaiting = _selection.select_from_order(
        awaiting, groups, order
    )
    np.testing.assert_array_equal(
        np.asarray(selected), [True, False, False, True]
    )
    np.testing.assert_array_equal(
        np.asarray(next_awaiting), [False, True, True, False]
    )

    # Merge into one group {0, 1, 2, 3}: finishes outstanding turns (1, then 3)
    # before renewing all 4.
    state = jnp.array([False, True, False, True], dtype=jnp.bool_)
    merged = jnp.array([7, 7, 7, 7], dtype=jnp.int32)
    identity_order = jnp.array([0, 1, 2, 3], dtype=jnp.int32)
    sel1, state = _selection.select_from_order(state, merged, identity_order)
    np.testing.assert_array_equal(np.asarray(sel1), [False, True, False, False])
    sel2, state = _selection.select_from_order(state, merged, identity_order)
    np.testing.assert_array_equal(np.asarray(sel2), [False, False, False, True])
    np.testing.assert_array_equal(
        np.asarray(state), [False, False, False, False]
    )
    sel3, state = _selection.select_from_order(state, merged, identity_order)
    np.testing.assert_array_equal(np.asarray(sel3), [True, False, False, False])
    np.testing.assert_array_equal(np.asarray(state), [False, True, True, True])
    # Negative control: renewing early would pick 0 on step 1 instead of 1.
    self.assertFalse(bool(sel1[0]))

  def test_sgd_argument_validation_and_dispatch(self):
    rules = _rules()
    params = pml.array([0, 0], log_radius=[0.0, 0.0], p=3)

    # momentum=None returns DescentState with only (rules, last_events,
    # schedule).
    opt_plain = pml.optimizers.sgd(learning_rate=1.0, key=0, rules=rules)
    s_plain = opt_plain.init(params)
    self.assertIsInstance(s_plain, _descent.DescentState)
    self.assertEqual(
        {f.name for f in dataclasses.fields(s_plain)},
        {'rules', 'last_events', 'schedule'},
    )
    mapped_plain = jax.tree_util.tree_map(lambda x: x, s_plain)
    self.assertEqual(mapped_plain.rules, s_plain.rules)
    with self.assertRaises(ValueError):
      opt_plain.update(None, s_plain, params)

    # momentum=None rejects vertex_capacity != 1 and invalid capacities.
    for bad_cap in (0, -1, True, 2, 64):
      with self.assertRaises(ValueError):
        pml.optimizers.sgd(
            learning_rate=1.0,
            key=0,
            rules=rules,
            vertex_capacity=bad_cap,
        )

    # momentum set returns flat MomentumState with vertex_capacity and
    # eviction_count.
    opt_mom = pml.optimizers.sgd(
        learning_rate=1.0,
        key=0,
        rules=rules,
        momentum=0.9,
        vertex_capacity=4,
    )
    s_mom = opt_mom.init(params)
    self.assertIsInstance(s_mom, _momentum.MomentumState)
    self.assertEqual(s_mom.vertex_capacity, 4)
    self.assertEqual(int(s_mom.eviction_count), 0)

    # Plain sgd rejects a momentum/Adam state; momentum rejects a plain state.
    slopes = _make_slopes(
        values=jnp.zeros((2, 4), jnp.float32),
        available=jnp.ones((2, 4), bool),
        groups=[0, 1],
    )
    slopes_with_vd = dataclasses.replace(
        slopes, vertex_down=jnp.zeros((2,), jnp.float32)
    )
    with self.assertRaises(TypeError):
      opt_plain.update(slopes, s_mom, params)
    with self.assertRaises(TypeError):
      opt_mom.update(slopes_with_vd, s_plain, params)

  def test_update_accepts_slopes_keyword_and_rejects_bad_input(self):
    rules = _rules()
    params = pml.array([0], log_radius=[0.0], p=3)
    slopes = _make_slopes(
        values=jnp.zeros((1, 4), jnp.float32),
        available=jnp.ones((1, 4), bool),
        groups=[0],
    )
    device = _sgd_opt(rules, 1.0)
    with self.assertRaises(TypeError):
      device.update(object(), device.init(params), params)
    # Keyword argument name is unified as slopes.
    upd, _ = device.update(
        slopes=slopes, state=device.init(params), params=params
    )
    self.assertEqual(int(upd.ray[0]), -1)

  @parameterized.parameters(
      dict(learning_rate=0, error=ValueError),
      dict(learning_rate=-0.5, error=ValueError),
      dict(learning_rate=float('nan'), error=ValueError),
      dict(learning_rate=1e-50, error=ValueError),  # float32 underflow
      dict(learning_rate=1e40, error=ValueError),  # float32 overflow
      dict(learning_rate=10**40, error=ValueError),
      dict(learning_rate=10**400, error=ValueError),  # float overflow
      dict(learning_rate=-(10**400), error=ValueError),
      dict(learning_rate=np.int32(0), error=ValueError),
      dict(learning_rate=np.int64(-1), error=ValueError),
      dict(learning_rate=np.uint64(0), error=ValueError),
      dict(learning_rate=np.float16(0.0), error=ValueError),
      dict(learning_rate=np.float64(1e-50), error=ValueError),
      dict(learning_rate=np.float64(1e40), error=ValueError),
      dict(learning_rate=np.float64(float('nan')), error=ValueError),
      dict(learning_rate=True, error=TypeError),
      dict(learning_rate=np.bool_(True), error=TypeError),
      dict(learning_rate=np.array(0.5), error=TypeError),
      dict(learning_rate=fractions.Fraction(1, 2), error=TypeError),
  )
  def test_configuration_is_validated_at_construction(
      self, learning_rate, error
  ):
    with self.assertRaises(error):
      pml.optimizers.sgd(
          learning_rate=learning_rate,
          key=0,
          rules=_rules(),
      )

  def test_subnormal_learning_rate_rejected(self):
    dtype = _array.LOG_RADIUS_DTYPE
    min_normal = float(jnp.finfo(dtype).tiny)
    scalar = dtype.type
    largest_subnormal = np.nextafter(scalar(min_normal), scalar(0.0))
    subnormal_rates = [
        1e-40,
        np.float32(1e-40),
        np.float64(1e-40),
        largest_subnormal,
        jnp.asarray(1e-40, dtype=dtype),
        jnp.asarray(largest_subnormal, dtype=dtype),
    ]
    if jax.config.read('jax_enable_x64'):
      subnormal_rates.append(jnp.asarray(1e-40, dtype=jnp.float64))

    rules = _rules()
    for rate in subnormal_rates:
      with self.subTest(rate=rate, rate_type=type(rate).__name__):
        with self.assertRaises(ValueError):
          pml.optimizers.sgd(learning_rate=rate, key=0, rules=rules)
        with self.assertRaises(ValueError):
          pml.optimizers.adam(learning_rate=rate, key=0, rules=rules)

    # Negative control: the normal minimum of LOG_RADIUS_DTYPE is accepted and
    # produces a nonzero move.
    params = pml.array([0], log_radius=[0.0], p=3)
    slopes = _make_slopes(
        values=jnp.array([[-0.5, 0.1, 0.1, 0.1]], jnp.float32),
        available=jnp.ones((1, 4), bool),
        groups=[0],
    )
    for rate in (min_normal, jnp.asarray(min_normal, dtype=dtype)):
      with self.subTest(control_rate=rate, rate_type=type(rate).__name__):
        opt = pml.optimizers.sgd(learning_rate=rate, key=0, rules=rules)
        upd, state = opt.update(slopes, opt.init(params), params)
        self.assertEqual(upd.time.dtype, dtype)
        self.assertEqual(float(upd.time), min_normal)
        self.assertTrue(bool(state.last_events.moved[0]))

  def test_int_learning_rate_on_the_device_path(self):
    # Two coordinates in separate groups at radius 1 with speeds 1/2 and 1/4,
    # learning_rate 2: the first coordinate reaches its vertex at radius 1/3
    # after time (1 - 1/3) / (1/2) = 4/3.
    params = pml.array([0, 0], log_radius=[0.0, 0.0], p=3)
    rules = _rules()
    opt = _sgd_opt(rules, 2)
    slopes = _make_slopes(
        values=jnp.array(
            [[-0.5, 0.1, 0.1, 0.1], [-0.25, 0.1, 0.1, 0.1]], jnp.float32
        ),
        available=jnp.ones((2, 4), bool),
        groups=[0, 1],
    )
    upd, _ = _jitted_update(rules, 2)(slopes, opt.init(params), params)
    self.assertAlmostEqual(float(upd.time), 4 / 3, places=6)

  def test_device_time_normalizes_host_scalars(self):
    for rate, expected in (
        (2, 2.0),
        (0.5, 0.5),
        (10**40, np.inf),
        (10**400, np.inf),
        (-(10**400), -np.inf),
        (np.int32(2), 2.0),
        (np.int64(2), 2.0),
        (np.uint64(2), 2.0),
        (np.float16(0.5), 0.5),
        (np.float32(0.5), 0.5),
        (np.float64(0.5), 0.5),
    ):
      with self.subTest(rate=rate, rate_type=type(rate).__name__):
        out = _descent.device_time(rate)
        self.assertIsInstance(out, np.float32)
        self.assertEqual(out, np.float32(expected))

    for flag in (True, np.bool_(True)):
      with self.subTest(flag=flag, flag_type=type(flag).__name__):
        out = _descent.device_time(flag)
        self.assertIsInstance(out, type(flag))
        self.assertEqual(out, flag)

    arr32 = jnp.asarray(0.5, dtype=jnp.float32)
    self.assertIs(_descent.device_time(arr32), arr32)
    with jax.enable_x64(True):
      arr64 = jnp.asarray(0.5, dtype=jnp.float64)
      out64 = _descent.device_time(arr64)
      self.assertIs(out64, arr64)
      self.assertEqual(out64.dtype, jnp.float64)

  # At radius 1 with speed 1/2, vertex arrival at radius 1/3 takes
  # (1 - 1/3) / (1/2) = 4/3.
  @parameterized.parameters(
      dict(learning_rate=np.int32(2), expected_time=4 / 3),
      dict(learning_rate=np.int64(2), expected_time=4 / 3),
      dict(learning_rate=np.uint64(2), expected_time=4 / 3),
      dict(learning_rate=np.float16(0.5), expected_time=0.5),
      dict(learning_rate=np.float32(0.5), expected_time=0.5),
      dict(learning_rate=np.float64(0.5), expected_time=0.5),
  )
  def test_numpy_scalar_learning_rates_update_parray(
      self, learning_rate, expected_time
  ):
    params = pml.array([0], log_radius=[0.0], p=3)
    slopes = _make_slopes(
        values=jnp.array([[-0.5, 0.1, 0.1, 0.1]], jnp.float32),
        available=jnp.ones((1, 4), bool),
        groups=[0],
    )
    opt = pml.optimizers.sgd(learning_rate=learning_rate, key=0, rules=_rules())
    state = opt.init(params)
    upd, _ = opt.update(slopes, state, params)
    self.assertEqual(upd.time.dtype, _array.LOG_RADIUS_DTYPE)
    np.testing.assert_allclose(
        upd.time, np.float32(expected_time), rtol=1e-6, atol=0.0
    )

  @parameterized.named_parameters(
      dict(
          testcase_name='sgd',
          make_opt=lambda rate: pml.optimizers.sgd(
              learning_rate=rate, key=0, rules=_rules()
          ),
          with_vertex_down=False,
      ),
      dict(
          testcase_name='momentum',
          make_opt=lambda rate: pml.optimizers.sgd(
              learning_rate=rate, key=0, rules=_rules(), momentum=0.9
          ),
          with_vertex_down=True,
      ),
      dict(
          testcase_name='adam',
          make_opt=lambda rate: pml.optimizers.adam(
              learning_rate=rate, key=0, rules=_rules()
          ),
          with_vertex_down=True,
      ),
  )
  def test_empty_and_non_parray_params_update_uses_log_radius_dtype(
      self, make_opt, with_vertex_down
  ):
    param_cases = (
        ('empty_dict', {}, {}),
        ('non_parray', {'aux': jnp.array(1.0)}, {'aux': None}),
    )
    host_rates = (
        ('np_int32', np.int32(2), 2.0),
        ('np_float32', np.float32(0.5), 0.5),
        ('np_float64', np.float64(0.5), 0.5),
        ('py_float', 0.5, 0.5),
    )

    def traced_step(sl, st, p, rate):
      upd, _ = make_opt(rate).update(sl, st, p)
      return upd.time

    jitted_step = jax.jit(traced_step)

    for params_name, params, leaf_slopes in param_cases:
      slopes = _tangent.Slopes(
          values=leaf_slopes,
          available=leaf_slopes,
          margins=leaf_slopes,
          groups=jnp.zeros((0,), dtype=jnp.int32),
          vertex_down=leaf_slopes if with_vertex_down else None,
      )
      for rate_name, rate, expected in host_rates:
        opt = make_opt(rate)
        state = opt.init(params)
        with self.subTest(params=params_name, rate=rate_name, mode='eager'):
          upd, _ = opt.update(slopes, state, params)
          self.assertEqual(upd.time.dtype, _array.LOG_RADIUS_DTYPE)
          np.testing.assert_array_equal(upd.time, np.float32(expected))

      base_state = make_opt(1.0).init(params)
      for dtype_name, dtype in (
          ('float16', jnp.float16),
          ('float64', jnp.float64),
      ):
        ctx = (
            jax.enable_x64(True)
            if dtype == jnp.float64
            else contextlib.nullcontext()
        )
        with ctx:
          rate_arr = jnp.asarray(0.5, dtype=dtype)
          concrete_opt = make_opt(rate_arr)
          concrete_state = concrete_opt.init(params)
          for mode, time in (
              (
                  'eager',
                  concrete_opt.update(slopes, concrete_state, params)[0].time,
              ),
              ('jit', jitted_step(slopes, base_state, params, rate_arr)),
          ):
            with self.subTest(
                params=params_name, rate=f'jax_{dtype_name}', mode=mode
            ):
              self.assertEqual(time.dtype, _array.LOG_RADIUS_DTYPE)
              np.testing.assert_array_equal(time, np.float32(0.5))

  def test_learning_rate_array_compiles_once(self):
    params = pml.array([0, 0], log_radius=[0.0, 0.0], p=3)
    slopes = _make_slopes(
        values=jnp.array(
            [[-0.5, 0.1, 0.1, 0.1], [-0.25, 0.1, 0.1, 0.1]], jnp.float32
        ),
        available=jnp.ones((2, 4), bool),
        groups=[0, 1],
    )

    def make(rate):
      return pml.optimizers.sgd(
          learning_rate=rate,
          key=0,
          rules=_rules(),
      )

    traces = []

    def step(slopes, state, params, rate):
      traces.append(rate)
      updates, _ = make(rate).update(slopes, state, params)
      return updates.time

    state = make(1.0).init(params)
    jitted = jax.jit(step)
    for rate in (0.5, 1.0):
      time = jitted(slopes, state, params, jnp.asarray(rate, jnp.float32))
      self.assertEqual(float(time), rate)
    self.assertLen(traces, 1)
    # Negative control: a Python float as a static argument compiles once per
    # value.
    traces.clear()
    static = jax.jit(step, static_argnums=3)
    for rate in (0.5, 1.0):
      static(slopes, state, params, rate)
    self.assertLen(traces, 2)

  def test_traced_integer_seed(self):
    params = pml.array([0], log_radius=[0.0], p=3)

    def init_with(seed):
      opt = pml.optimizers.sgd(
          learning_rate=1.0,
          key=seed,
          rules=_rules(),
      )
      return jax.random.key_data(opt.init(params).schedule.key)

    keys = jax.vmap(init_with)(jnp.arange(2))
    np.testing.assert_array_equal(
        np.asarray(keys[1]), np.asarray(jax.random.key_data(jax.random.key(1)))
    )
    # Negative control: a float seed is rejected.
    with self.assertRaises(TypeError):
      _descent.normalize_key(jnp.asarray(1.0))

  def test_legacy_prng_key_and_step_counter_rejected(self):
    legacy = jax.random.PRNGKey(0)
    step = _selection.init_step()
    rules = _rules()
    for bad_key in (legacy, step):
      with self.assertRaisesRegex(TypeError, r'jax\.random\.key'):
        _descent.normalize_key(bad_key)
      with self.assertRaisesRegex(TypeError, r'jax\.random\.key'):
        pml.optimizers.sgd(learning_rate=1.0, key=bad_key, rules=rules)
      with self.assertRaisesRegex(TypeError, r'jax\.random\.key'):
        pml.optimizers.sgd(
            learning_rate=1.0, key=bad_key, rules=rules, momentum=0.9
        )
      with self.assertRaisesRegex(TypeError, r'jax\.random\.key'):
        pml.optimizers.adam(learning_rate=1.0, key=bad_key, rules=rules)

  def test_batched_prng_key_rejected_and_numpy_seed_accepted(self):
    batched = jax.random.split(jax.random.key(0), 2)
    rules = _rules()
    with self.assertRaisesRegex(ValueError, 'scalar'):
      pml.optimizers.sgd(learning_rate=1.0, key=batched, rules=rules)
    with self.assertRaisesRegex(ValueError, 'scalar'):
      pml.optimizers.sgd(
          learning_rate=1.0, key=batched, rules=rules, momentum=0.9
      )
    with self.assertRaisesRegex(ValueError, 'scalar'):
      pml.optimizers.adam(learning_rate=1.0, key=batched, rules=rules)

    # Negative control: scalar NumPy integer seed matches Python int seed.
    params = pml.array([0], log_radius=[0.0], p=3)
    state_np = pml.optimizers.sgd(
        learning_rate=1.0, key=np.int32(7), rules=rules
    ).init(params)
    state_py = pml.optimizers.sgd(learning_rate=1.0, key=7, rules=rules).init(
        params
    )
    np.testing.assert_array_equal(
        np.asarray(jax.random.key_data(state_np.schedule.key)),
        np.asarray(jax.random.key_data(state_py.schedule.key)),
    )

  def test_update_rejects_mismatched_params_state_groups_and_shapes(self):
    rules = _rules()
    opt = _sgd_opt(rules, 1.0)
    one = pml.array([0], log_radius=[-1.0], p=3)
    two = pml.array([0, 0], log_radius=[-1.0, -1.0], p=3)
    slopes_one = _make_slopes(
        values=-jnp.ones((1, 4), jnp.float32),
        available=jnp.ones((1, 4), bool),
        groups=[0],
    )
    slopes_two = _make_slopes(
        values=-jnp.ones((2, 4), jnp.float32),
        available=jnp.ones((2, 4), bool),
        groups=[0, 1],
    )

    for update_fn in (opt.update, jax.jit(opt.update)):
      # Positive control: valid matching call succeeds.
      upd, _ = update_fn(slopes_one, opt.init(one), one)
      self.assertEqual(upd.ray.shape, (1,))

      # Empty params with matching 0-coord state succeeds; with 1-coord fails.
      empty_slopes = _make_slopes(
          values={}, available={}, groups=jnp.zeros((0,), jnp.int32)
      )
      _, _ = update_fn(empty_slopes, opt.init({}), {})
      with self.assertRaisesRegex(ValueError, 'coordinates'):
        update_fn(empty_slopes, opt.init(one), {})

      # Coordinate count mismatches between params and state.
      with self.assertRaisesRegex(ValueError, 'coordinates'):
        update_fn(slopes_two, opt.init(one), two)
      with self.assertRaisesRegex(ValueError, 'coordinates'):
        update_fn(slopes_one, opt.init(two), one)

      # Mixed primes across PArray leaves.
      mixed_params = {
          'a': pml.array([0], log_radius=[-1.0], p=3),
          'b': pml.array([0], log_radius=[-1.0], p=5),
      }
      mixed_slopes = _make_slopes(
          values={
              'a': -jnp.ones((1, 4), jnp.float32),
              'b': -jnp.ones((1, 6), jnp.float32),
          },
          available={
              'a': jnp.ones((1, 4), bool),
              'b': jnp.ones((1, 6), bool),
          },
          groups=[0, 1],
      )
      with self.assertRaisesRegex(ValueError, 'prime'):
        update_fn(mixed_slopes, opt.init(two), mixed_params)

      # Mismatched groups shapes.
      for bad_groups in (
          jnp.zeros((2,), jnp.int32),
          jnp.zeros((), jnp.int32),
          jnp.zeros((1, 1), jnp.int32),
      ):
        with self.assertRaisesRegex(ValueError, 'groups'):
          update_fn(
              dataclasses.replace(slopes_one, groups=bad_groups),
              opt.init(one),
              one,
          )

      # Mismatched slopes leaf shape / direction-axis width (including (2, 6),
      # which has 12 elements and would silently reshape into (3, 4)).
      for bad_shape in ((2, 4), (1, 6), (2, 6)):
        bad_slopes = _make_slopes(
            values=-jnp.ones(bad_shape, jnp.float32),
            available=jnp.ones(bad_shape, bool),
            groups=[0],
        )
        with self.assertRaisesRegex(ValueError, 'shape'):
          update_fn(bad_slopes, opt.init(one), one)

      # Invalid rules on state.
      bad_state = dataclasses.replace(opt.init(one), rules=None)
      with self.assertRaises(TypeError):
        update_fn(slopes_one, bad_state, one)

  def test_jitted_step_on_hand_built_slopes(self):
    # Two coupled groups: {0, 1} and {2}, p=3.
    # For {0, 1}, both have negative slopes on ray 1 (0.5) and ray 2 (0.25).
    # Stationary coord keeps ray=-1; selected moves on ray 1 with speed 0.5.
    params = {
        'A': pml.array([0, 0], log_radius=[0.0, 0.0], p=3),
        'v': pml.array([0], log_radius=[0.0], p=3),
    }
    rules = _rules()
    opt = pml.optimizers.sgd(
        learning_rate=2.0,
        key=7,
        rules=rules,
    )
    opt_state = opt.init(params)
    slopes = _make_slopes(
        values={
            'A': jnp.array(
                [[0.1, -0.5, -0.25, 0.2], [0.1, -0.5, -0.25, 0.2]],
                dtype=jnp.float32,
            ),
            'v': jnp.array([[0.3, 0.1, -0.25, 0.4]], dtype=jnp.float32),
        },
        available={
            'A': jnp.ones((2, 4), dtype=jnp.bool_),
            'v': jnp.ones((1, 4), dtype=jnp.bool_),
        },
        groups=[0, 0, 2],
    )

    @jax.jit
    def step(p, s, sl):
      upd, ns = opt.update(sl, s, p)
      return _movement.apply_updates(p, upd), upd, ns

    new_params, upd, next_state = step(params, opt_state, slopes)
    self.assertAlmostEqual(
        float(upd.time), float(fractions.Fraction(4, 3)), places=6
    )
    a_rays = np.asarray(upd.ray['A'])
    self.assertEqual(int(np.sum(a_rays >= 0)), 1)
    selected_a = int(np.flatnonzero(a_rays >= 0)[0])
    self.assertEqual(int(a_rays[selected_a]), 1)
    self.assertEqual(int(upd.ray['v'][0]), 2)
    self.assertEqual(float(new_params['A'].log_radius[selected_a]), -1.0)
    self.assertEqual(int(new_params['A'].unit[selected_a]), 1)
    self.assertEqual(float(new_params['A'].log_radius[1 - selected_a]), 0.0)
    self.assertAlmostEqual(
        3.0 ** float(new_params['v'].log_radius[0]),
        float(fractions.Fraction(2, 3)),
        places=6,
    )
    self.assertEqual(int(new_params['v'].unit[0]), 2)
    expected_awaiting = [selected_a != 0, selected_a != 1, False]
    np.testing.assert_array_equal(
        np.asarray(next_state.schedule.awaiting), expected_awaiting
    )
    self.assertFalse(bool(next_state.last_events.arrived[1 - selected_a]))
    self.assertTrue(bool(next_state.last_events.arrived[selected_a]))

    # Second step picks the remaining A coordinate, renews v.
    new_params2, upd2, next_state2 = step(new_params, next_state, slopes)
    self.assertEqual(int(upd2.ray['A'][1 - selected_a]), 1)
    self.assertEqual(int(upd2.ray['A'][selected_a]), -1)
    moved_radii = np.asarray([
        new_params2['A'].log_radius[1 - selected_a],
        new_params2['v'].log_radius[0],
    ])
    moved_arrived = np.asarray([
        next_state2.last_events.arrived[1 - selected_a],
        next_state2.last_events.arrived[2],
    ])
    np.testing.assert_allclose(moved_radii, [-1.0, -1.0], rtol=0, atol=1e-6)
    self.assertTrue(np.any(moved_arrived))
    np.testing.assert_array_equal(moved_radii[moved_arrived], -1.0)
    # Near-tie arrivals may clamp to -1.0 without overshooting below it.
    self.assertTrue(np.all(moved_radii[~moved_arrived] >= -1.0))
    np.testing.assert_array_equal(
        np.asarray(next_state2.schedule.awaiting), [False, False, False]
    )

  def test_margin_stay_and_tie_breaking(self):
    params = pml.array([0], log_radius=[0.0], p=3)
    rules = _rules()

    opt = _sgd_opt(rules, 1.0)
    jitted_update = _jitted_update(rules, 1.0)
    state = opt.init(params)
    near_zero_slopes = _make_slopes(
        values=jnp.array([[-1e-7, 0.5, 0.5, 0.5]], dtype=jnp.float32),
        available=jnp.ones((1, 4), dtype=jnp.bool_),
        margins=jnp.array([[1e-6, 1e-6, 1e-6, 1e-6]], dtype=jnp.float32),
        groups=[0],
    )
    upd_stay, state_stay = jitted_update(near_zero_slopes, state, params)
    self.assertEqual(int(upd_stay.ray[0]), -1)
    self.assertEqual(float(upd_stay.speed[0]), 0.0)
    self.assertFalse(bool(state_stay.schedule.awaiting[0]))

    clear_slopes = _make_slopes(
        values=jnp.array([[-1e-5, 0.5, 0.5, 0.5]], dtype=jnp.float32),
        available=jnp.ones((1, 4), dtype=jnp.bool_),
        margins=jnp.array([[1e-6, 1e-6, 1e-6, 1e-6]], dtype=jnp.float32),
        groups=[0],
    )
    upd_move, _ = jitted_update(clear_slopes, state, params)
    self.assertEqual(int(upd_move.ray[0]), 0)
    self.assertAlmostEqual(float(upd_move.speed[0]), 1e-5, places=10)

    tied_zero_slopes = _make_slopes(
        values=jnp.array([[-1e-7, -1e-7, 0.5, 0.5]], dtype=jnp.float32),
        available=jnp.ones((1, 4), dtype=jnp.bool_),
        margins=jnp.array([[1e-6, 1e-6, 1e-6, 1e-6]], dtype=jnp.float32),
        groups=[0],
    )
    upd_tz, _ = jitted_update(tied_zero_slopes, state, params)
    self.assertEqual(int(upd_tz.ray[0]), -1)

    unequal_within_margin = _make_slopes(
        values=jnp.array([[-0.5, 0.2, -0.5 + 1.5e-6, 0.2]], dtype=jnp.float32),
        available=jnp.ones((1, 4), dtype=jnp.bool_),
        margins=jnp.array([[1e-6, 1e-6, 1e-6, 1e-6]], dtype=jnp.float32),
        groups=[0],
    )
    for seed in range(8):
      o = pml.optimizers.sgd(learning_rate=1.0, key=seed, rules=rules)
      u, _ = jitted_update(unequal_within_margin, o.init(params), params)
      self.assertEqual(int(u.ray[0]), 0)

    exact_tied_slopes = _make_slopes(
        values=jnp.array([[-0.5, 0.2, -0.5, 0.2]], dtype=jnp.float32),
        available=jnp.ones((1, 4), dtype=jnp.bool_),
        margins=jnp.array([[1e-6, 1e-6, 1e-6, 1e-6]], dtype=jnp.float32),
        groups=[0],
    )
    seed_picks = []
    for seed in range(8):
      o = pml.optimizers.sgd(learning_rate=1.0, key=seed, rules=rules)
      u, _ = jitted_update(exact_tied_slopes, o.init(params), params)
      seed_picks.append(int(u.ray[0]))
    self.assertEqual(seed_picks, [2, 2, 2, 0, 0, 0, 0, 2])

    parent_child_tied = _make_slopes(
        values=jnp.array([[-0.5, 0.2, 0.2, -0.5]], dtype=jnp.float32),
        available=jnp.ones((1, 4), dtype=jnp.bool_),
        groups=[0],
    )
    step_picks = []
    run_state = opt.init(params)
    for _ in range(8):
      u, run_state = jitted_update(parent_child_tied, run_state, params)
      step_picks.append(int(u.ray[0]))
    self.assertEqual(step_picks, [0, 0, 3, 3, 0, 0, 0, 0])
    np.testing.assert_array_equal(
        np.asarray(run_state.schedule.step_count),
        np.array([8, 0], dtype=np.uint32),
    )

  def test_margin_gate_uses_the_chosen_tied_ray(self):
    params = pml.array([0], log_radius=[0.0], p=3)
    rules = _rules()
    jitted_update = _jitted_update(rules, 1.0)
    values = jnp.array([[-1e-5, -1e-5, 0.5, 0.5]], dtype=jnp.float32)
    available = jnp.ones((1, 4), dtype=jnp.bool_)
    equal_margins = _make_slopes(
        values=values,
        available=available,
        margins=jnp.array([[1e-6, 1e-6, 1e-6, 1e-6]], dtype=jnp.float32),
        groups=[0],
    )
    unequal_margins = _make_slopes(
        values=values,
        available=available,
        margins=jnp.array([[1e-6, 1e-4, 1e-6, 1e-6]], dtype=jnp.float32),
        groups=[0],
    )
    picks = []
    for seed in range(8):
      state = pml.optimizers.sgd(learning_rate=1.0, key=seed, rules=rules).init(
          params
      )
      picked = int(jitted_update(equal_margins, state, params)[0].ray[0])
      picks.append(picked)
      upd, _ = jitted_update(unequal_margins, state, params)
      self.assertEqual(int(upd.ray[0]), picked if picked == 0 else -1)
    self.assertEqual(set(picks), {0, 1})

  def test_nonfinite_slope_keeps_coordinate_stationary(self):
    params = pml.array([0], log_radius=[0.0], p=3)
    rules = _rules()
    opt = _sgd_opt(rules, 1.0)
    nan_slopes = _make_slopes(
        values=jnp.array([[-1.0, float('nan'), 0.2, 0.3]], dtype=jnp.float32),
        available=jnp.ones((1, 4), dtype=jnp.bool_),
        groups=[0],
    )
    upd, _ = _jitted_update(rules, 1.0)(nan_slopes, opt.init(params), params)
    self.assertEqual(int(upd.ray[0]), -1)
    self.assertEqual(float(upd.speed[0]), 0.0)

  def test_zp_subnormal_and_capacity_masks_in_sgd(self):
    # At Gauss point (log_radius=0) under Z_P, parent ray (3) has best slope
    # -1.0, but Z_P forbids parent -> must choose child ray 1 (-0.4) instead.
    params = pml.array([0], log_radius=[0.0], p=3)
    slopes = _make_slopes(
        values=jnp.array([[0.2, -0.4, 0.1, -1.0]], dtype=jnp.float32),
        available=jnp.ones((1, 4), dtype=jnp.bool_),
        groups=[0],
    )
    rules_zp = _rules(domain=_movement.Domain.Z_P)
    opt_zp = _sgd_opt(rules_zp, 1.0)
    upd_zp, _ = _jitted_update(rules_zp, 1.0)(
        slopes, opt_zp.init(params), params
    )
    self.assertEqual(int(upd_zp.ray[0]), 1)
    # Negative control: under Q_P, parent ray 3 wins.
    rules_qp = _rules(domain=_movement.Domain.Q_P)
    opt_qp = _sgd_opt(rules_qp, 1.0)
    upd_qp, _ = _jitted_update(rules_qp, 1.0)(
        slopes, opt_qp.init(params), params
    )
    self.assertEqual(int(upd_qp.ray[0]), 3)

    # A negative subnormal log_radius is strictly below 0, so Z_P allows up.
    sub_neg = np.nextafter(np.float32(0.0), np.float32(-1.0))
    sub_params = pml.PArray(
        unit=jnp.asarray([0], jnp.int32),
        valuation=jnp.asarray([0], jnp.int32),
        log_radius=jnp.asarray([sub_neg], jnp.float32),
        p=3,
    )
    self.assertTrue(bool(_descent.ray_availability(sub_params, rules_zp)[0, 3]))

    # At capacity (p=3, int32 K=19, u=1, v=0, log_radius=-19), downward rays
    # are blocked even if slopes.available=True; upward ray 3 (-0.2) is chosen.
    cap_params = pml.array(
        jnp.array([1], dtype=jnp.int32), log_radius=[-19.0], p=3
    )
    cap_slopes = _make_slopes(
        values=jnp.array([[-1.0, -0.8, -0.5, -0.2]], dtype=jnp.float32),
        available=jnp.ones((1, 4), dtype=jnp.bool_),
        groups=[0],
    )
    upd_cap, _ = _jitted_update(rules_qp, 1.0)(
        cap_slopes, opt_qp.init(cap_params), cap_params
    )
    self.assertEqual(int(upd_cap.ray[0]), 3)

  def test_vmapped_two_fits(self):
    params = pml.array(
        [[0, 0], [0, 0]], log_radius=[[0.0, 0.0], [0.0, 0.0]], p=3
    )
    rules = _rules()
    opt = pml.optimizers.sgd(learning_rate=2.0, key=0, rules=rules)
    slopes = _make_slopes(
        values=jnp.array(
            [
                [[-0.5, 0.1, 0.1, 0.1], [-0.5, 0.1, 0.1, 0.1]],
                [[-0.25, 0.1, 0.1, 0.1], [-0.25, 0.1, 0.1, 0.1]],
            ],
            dtype=jnp.float32,
        ),
        available=jnp.ones((2, 2, 4), dtype=jnp.bool_),
        groups=[[0, 1], [0, 1]],
    )

    def fit_step(p, sl):
      st = opt.init(p)
      upd, ns = opt.update(sl, st, p)
      return _movement.apply_updates(p, upd), upd.time, ns

    after, times, _ = jax.jit(jax.vmap(fit_step))(params, slopes)
    self.assertAlmostEqual(
        float(times[0]), float(fractions.Fraction(4, 3)), places=6
    )
    self.assertAlmostEqual(float(times[1]), 2.0, places=6)
    np.testing.assert_allclose(
        3.0 ** np.asarray(after.log_radius, dtype=np.float64),
        [[1 / 3, 1 / 3], [0.5, 0.5]],
        rtol=1e-6,
    )
    # Negative control: fit 1 did not clip at 4/3.
    self.assertNotAlmostEqual(
        float(times[1]), float(fractions.Fraction(4, 3)), places=3
    )


if __name__ == '__main__':
  absltest.main()
