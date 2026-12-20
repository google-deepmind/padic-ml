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

"""Tests for `pml.value_and_grad`, `pml.grad`, and `Slopes`."""

import fractions
import functools
import math
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np
import padic_ml as pml
from padic_ml import _grouping
from padic_ml import _movement
from padic_ml import _tangent

F = fractions.Fraction

# Slopes are products like p**u * ln p * du with du = 1 / (r ln p), each
# rounded in float32; 2**-20 relative covers these few roundings.
_RTOL = 2.0**-20


def _x64() -> bool:
  return bool(jax.config.read('jax_enable_x64'))


def _dtypes():
  return (jnp.int32, jnp.int64) if _x64() else (jnp.int32,)


def _take(x, index):
  """Element `index` of a 1-D PArray, as a shape-(1,) PArray."""
  return jax.tree_util.tree_map(lambda leaf: leaf[index : index + 1], x)


def _local_direct(outputs, targets):
  """Mean direct loss max(|y_hat - y|_p, r_hat) - r_hat / 2 over examples."""
  return pml.losses.direct_loss(outputs, targets).mean()


def _berkovich_loss(params):
  """Direct loss of F = 1 + t1 - t2**2 / 2 (p = 2) against the target 1."""
  half = pml.array(unit=-1, valuation=-1, p=2)
  half = jax.tree_util.tree_map(
      lambda leaf: leaf.astype(params['t1'].unit.dtype)
      if jnp.issubdtype(leaf.dtype, jnp.integer)
      else leaf,
      half,
  )
  out = (params['t1'] + 1) + half * (params['t2'] ** 2)
  return _local_direct(out, jnp.asarray([1], params['t1'].dtype))


def _berkovich_params(r1, r2, dtype=jnp.int32):
  return {
      't1': pml.array(jnp.asarray([0], dtype), radius=r1, p=2),
      't2': pml.array(jnp.asarray([0], dtype), radius=r2, p=2),
  }


# Hand-derived for p = 2: the expansion of
# F = 1 + t1 - t2**2 / 2 at (0, 0) gives r_hat = max(r1, 2 r2**2), and the
# direct loss against the exact target 1 is r_hat / 2 at centers (0, 0).
# Columns: down via digit 0, down via digit 1, up.
#   r1 = 1 > 2 r2**2 = 1/2: A = {t1}. t1 via 0: r_hat = r1 falls, -1/2. t1 via
#     1: center 2, residual 1, |delta| = 1 = r_hat; the max keeps |delta|, so
#     only -r_hat/2 moves, +1/2. Up: +1/2. t2 is inactive (2 r2**2 < r1; at
#     child 2, F has center -1 and r_hat = max(r1, r2/2, 2 r2**2) = r1): 0.
#   r1 = 2 r2**2 = 1/2: A = {t1, t2**2}, a tie. Downward moves of either
#     coordinate leave the other term attaining, rate max(-1, 0) = 0, at
#     either child (the t1 child 1 has |delta| = 1/2 = r_hat, the t2 child 1
#     has residual -2 and the same tie). Up: t1 rate max(1, 0) = 1, slope 1/2;
#     2 r2**2 grows at rate 4 r2 = 2, so t2 rate max(0, 2) = 2, slope 1.
#   r1 = 1/4 < 2 r2**2 = 2: A = {t2**2}. t1: 0. t2 via 0: rate -4, slope
#     -2. t2 via 1: center 1, F center 1/2, residual -1/2, |delta| = 2 tied
#     with r_hat = 2; the max keeps |delta| as r_hat falls, slope +2. Up: +2.
_BERKOVICH_CASES = (
    dict(
        testcase_name='t1_attains',
        r1=1.0,
        r2=0.5,
        loss=F(1, 2),
        t1=(F(-1, 2), F(1, 2), F(1, 2)),
        t2=(F(0), F(0), F(0)),
        groups=(0, 1),
    ),
    dict(
        testcase_name='tie',
        r1=0.5,
        r2=0.5,
        loss=F(1, 4),
        t1=(F(0), F(0), F(1, 2)),
        t2=(F(0), F(0), F(1)),
        groups=(0, 0),
    ),
    dict(
        testcase_name='t2_attains',
        r1=0.25,
        r2=1.0,
        loss=F(1),
        t1=(F(0), F(0), F(0)),
        t2=(F(-2), F(2), F(2)),
        groups=(0, 1),
    ),
)


class TangentTest(parameterized.TestCase):

  def assert_slopes(self, actual, expected, rtol=_RTOL):
    actual = np.asarray(actual, dtype=np.float64).reshape(-1)
    expected = np.asarray([float(e) for e in expected], dtype=np.float64)
    self.assertEqual(actual.shape, expected.shape)
    bound = rtol * np.maximum(1.0, np.abs(expected))
    if not np.all(np.abs(actual - expected) <= bound):
      raise AssertionError(f'slopes {actual} differ from {expected}')

  def assert_margins(self, actual, expected):
    # Relative to the margin itself: margins are ~2**-24 of the slopes.
    actual = np.asarray(actual, dtype=np.float64).reshape(-1)
    expected = np.asarray([float(e) for e in expected], dtype=np.float64)
    if not np.all(np.abs(actual - expected) <= 2.0**-12 * np.abs(expected)):
      raise AssertionError(f'margins {actual} differ from {expected}')

  @parameterized.named_parameters(*_BERKOVICH_CASES)
  def test_berkovich_example(self, r1, r2, loss, t1, t2, groups):
    for dtype in _dtypes():
      params = _berkovich_params(r1, r2, dtype)
      value, slopes = _tangent.value_and_grad(_berkovich_loss)(params)
      self.assertAlmostEqual(float(value), float(loss), delta=_RTOL)
      self.assert_slopes(slopes.values['t1'], t1)
      self.assert_slopes(slopes.values['t2'], t2)
      np.testing.assert_array_equal(slopes.available['t1'], [[True] * 3])
      np.testing.assert_array_equal(slopes.groups, groups)
      self.assertEqual(slopes.values['t1'].shape, (1, 3))
      # Rounding bound with one example: (1 + 40) 2**-24 |slope|.
      for name, table in (('t1', t1), ('t2', t2)):
        margin = tuple(F(41, 2**24) * abs(e) for e in table)
        self.assert_margins(slopes.margins[name], margin)
      # Negative control: n 2**-24 |slope| (without the + 40) fails.
      name, table = ('t1', t1) if any(t1) else ('t2', t2)
      with self.assertRaises(AssertionError):
        self.assert_margins(
            slopes.margins[name], tuple(F(1, 2**24) * abs(e) for e in table)
        )
      self.assertEqual(slopes.groups.dtype, jnp.int32)
    # Negative control: an up-slope off by 1/4 fails.
    with self.assertRaises(AssertionError):
      self.assert_slopes(slopes.values['t1'], t1[:2] + (t1[2] + F(1, 4),))

  def test_tie_is_not_averaged(self):
    # Negative control for the tie case: JAX's built-in maximum averages
    # tangents at a tie, which would give t1 = (-1/4, -1/4, 1/4) and
    # t2 = (-1/2, -1/2, 1/2).
    _, slopes = _tangent.value_and_grad(_berkovich_loss)(
        _berkovich_params(0.5, 0.5)
    )
    with self.assertRaises(AssertionError):
      self.assert_slopes(slopes.values['t1'], (F(-1, 4), F(-1, 4), F(1, 4)))
    with self.assertRaises(AssertionError):
      self.assert_slopes(slopes.values['t2'], (F(-1, 2), F(-1, 2), F(1, 2)))

  def test_jit_matches_eager(self):
    params = _berkovich_params(0.5, 0.5)
    eager = _tangent.value_and_grad(_berkovich_loss)(params)
    jitted = jax.jit(_tangent.value_and_grad(_berkovich_loss))(params)
    for a, b in zip(jax.tree.leaves(eager), jax.tree.leaves(jitted)):
      np.testing.assert_array_equal(a, b)

  def test_traces_three_times(self):
    # One trace for the downward digit directions (batched centers), one for
    # the center-keeping directions (up and the grouping probes).
    traces = []

    def loss(params):
      traces.append(1)
      return _berkovich_loss(params)

    _tangent.value_and_grad(loss)(_berkovich_params(0.5, 0.5))
    # Plus one jax.make_jaxpr trace that checks the reduction.
    self.assertLen(traces, 3)  # Negative control: 2 or 4 would fail.

  def test_vertex_down_is_mean_of_per_example_minima(self):
    # t = D(0, 1) for p = 2, outputs t and targets (0, 1). Example 0 (target
    # 0): via 0 the residual stays 0 and r falls, tangent -1/2; via 1 the
    # residual is 1 = r, the max keeps |delta| = 1, tangent +1/2. Example 1
    # (target 1) is the mirror: +1/2 via 0, -1/2 via 1. Mean slopes are 0 on
    # both digits; the mean of per-example minima is -1/2.
    params = {'t': pml.array(jnp.asarray([0]), radius=1.0, p=2)}

    def loss(params):
      return _local_direct(params['t'], jnp.asarray([0, 1]))

    _, slopes = _tangent.value_and_grad(loss)(params)
    self.assert_slopes(slopes.values['t'], (F(0), F(0), F(1, 2)))
    self.assert_slopes(slopes.vertex_down['t'], (F(-1, 2),))
    self.assertEqual(slopes.vertex_down['t'].shape, (1,))
    # Negative control: the minimum of the mean slopes (0) fails.
    with self.assertRaises(AssertionError):
      self.assert_slopes(slopes.vertex_down['t'], (F(0),))

  def test_vmap_over_two_fits(self):
    a = _berkovich_params(1.0, 0.5)
    b = _berkovich_params(0.5, 0.5)
    stacked = jax.tree_util.tree_map(lambda u, v: jnp.stack([u, v]), a, b)
    value, slopes = jax.jit(jax.vmap(_tangent.value_and_grad(_berkovich_loss)))(
        stacked
    )
    np.testing.assert_allclose(value, [0.5, 0.25], rtol=_RTOL)
    self.assert_slopes(slopes.values['t1'][0], _BERKOVICH_CASES[0]['t1'])
    self.assert_slopes(slopes.values['t1'][1], _BERKOVICH_CASES[1]['t1'])
    self.assert_slopes(slopes.values['t2'][1], _BERKOVICH_CASES[1]['t2'])
    np.testing.assert_array_equal(slopes.groups, [[0, 1], [0, 0]])
    # Negative control: the fits are not interchangeable.
    with self.assertRaises(AssertionError):
      self.assert_slopes(slopes.values['t1'][0], _BERKOVICH_CASES[1]['t1'])

  def test_open_edge(self):
    # t1 on the open edge r1 = 2**-1/2: F = 1 + t1 hits the target 1, so the
    # loss is r1 / 2 and the slopes are -1/2 down (index 0) and +1/2 up.
    params = {'t1': pml.array(jnp.asarray([0]), log_radius=-0.5, p=2)}

    def loss(params):
      return _local_direct(params['t1'] + 1, jnp.asarray([1]))

    value, slopes = _tangent.value_and_grad(loss)(params)
    self.assertAlmostEqual(float(value), 2.0**-0.5 / 2, delta=1e-6)
    np.testing.assert_array_equal(slopes.available['t1'], [[True, False, True]])
    self.assert_slopes(slopes.values['t1'], (F(-1, 2), F(0), F(1, 2)))
    # On an open edge there are no children: vertex_down is 0 although the
    # downward slope is -1/2 (negative control).
    self.assert_slopes(slopes.vertex_down['t1'], (F(0),))
    with self.assertRaises(AssertionError):
      self.assert_slopes(slopes.vertex_down['t1'], (F(-1, 2),))
    # Negative control: a vertex would make index 1 available.
    self.assertFalse(bool(slopes.available['t1'][0, 1]))

  def test_point_leaves_give_zero_without_nan(self):
    params = {
        't1': pml.array(jnp.asarray([0]), p=2),  # A point: log radius -inf.
        't2': pml.array(jnp.asarray([0]), radius=1.0, p=2),
        'scale': jnp.ones((), jnp.int32),  # Not a parameter.
    }

    def loss(params):
      out = (params['t1'] + 1) + params['t2'] * params['t1'] * params['scale']
      return _local_direct(out, jnp.asarray([1]))

    value, slopes = _tangent.value_and_grad(loss)(params)
    self.assertTrue(np.isfinite(value))
    np.testing.assert_array_equal(slopes.values['t1'], [[0.0, 0.0, 0.0]])
    np.testing.assert_array_equal(slopes.available['t1'], [[False] * 3])
    self.assertTrue(np.all(np.isfinite(slopes.values['t2'])))
    self.assertTrue(np.all(np.isfinite(slopes.margins['t2'])))
    self.assertIsNone(slopes.values['scale'])
    self.assertIsNone(slopes.available['scale'])
    # The point gets du = 0 in the probe too, so it stays in its own group.
    np.testing.assert_array_equal(slopes.groups, [0, 1])
    self.assertFalse(np.array_equal(slopes.groups, [0, 0]))
    # Negative control: t2 is a disk, so its directions exist.
    self.assertTrue(bool(np.all(slopes.available['t2'])))

  @parameterized.named_parameters(
      ('overflow_speed', -200.0, 0),
      ('underflow_speed', 127.0, 127),
  )
  def test_out_of_range_log_radius_masks_slopes_to_nan_and_couples(
      self, bad_log_r, scale_val
  ):
    # At log_radius = -200 (p = 2), 1 / (r ln 2) overflows float32; at +127,
    # 1 / (r ln 2) underflows to subnormal while 2**127 stays finite. Scaling
    # w[0] by 2**scale_val keeps the loss itself finite so coordinate 1's
    # slopes stay finite while coordinate 0 returns NaN and couples via probe.
    params = pml.array(
        jnp.asarray([0, 0], jnp.int32),
        log_radius=jnp.asarray([bad_log_r, 0.0], jnp.float32),
        p=2,
    )
    scale = pml.array(
        unit=jnp.asarray(1, jnp.int32),
        valuation=jnp.asarray(scale_val, jnp.int32),
        p=2,
    )

    def loss(w):
      # Unrecognized cubic expression forces probe grouping so out_of_range
      # couples coordinate 0 with coordinate 1 on the shared loss entry.
      out = pml.stack([scale * w[0] + w[1] ** 3])
      return pml.losses.direct_loss(out, jnp.asarray([0], jnp.int32)).mean()

    _, slopes = jax.jit(_tangent.value_and_grad(loss))(params)
    avail0 = np.asarray(slopes.available[0])
    self.assertTrue(np.any(avail0))
    self.assertTrue(np.all(np.isnan(np.asarray(slopes.values[0])[avail0])))
    self.assertTrue(np.all(np.isnan(np.asarray(slopes.margins[0])[avail0])))
    # Coordinate 1 stays finite (not poisoned by coordinate 0).
    self.assertTrue(np.all(np.isfinite(np.asarray(slopes.values[1]))))
    # Probe grouping couples the out-of-range coordinate with coordinate 1.
    np.testing.assert_array_equal(slopes.groups, [0, 0])

  def test_has_aux_and_grad(self):
    def loss(params):
      losses = _berkovich_loss(params)
      return losses, {'twice': 2 * losses}

    (value, aux), slopes = _tangent.value_and_grad(loss, has_aux=True)(
        _berkovich_params(0.5, 0.5)
    )
    self.assertAlmostEqual(float(value), 0.25, delta=_RTOL)
    np.testing.assert_allclose(aux['twice'], 0.5, rtol=_RTOL)
    only = _tangent.grad(_berkovich_loss)(_berkovich_params(0.5, 0.5))
    np.testing.assert_array_equal(only.values['t2'], slopes.values['t2'])
    slopes_aux, aux_only = _tangent.grad(loss, has_aux=True)(
        _berkovich_params(0.5, 0.5)
    )
    np.testing.assert_array_equal(slopes_aux.values['t1'], slopes.values['t1'])
    np.testing.assert_allclose(aux_only['twice'], 0.5, rtol=_RTOL)
    # Negative control: aux is taken at the unmoved state, not a moved one;
    # the loss itself (0.25) is not the aux value.
    self.assertNotAlmostEqual(float(aux['twice']), 0.25)

  def test_argnums(self):
    def loss(x, params):
      del x
      return _berkovich_loss(params)

    value, slopes = _tangent.value_and_grad(loss, argnums=1)(
        0, _berkovich_params(0.5, 0.5)
    )
    self.assertAlmostEqual(float(value), 0.25, delta=_RTOL)
    self.assert_slopes(slopes.values['t2'], _BERKOVICH_CASES[1]['t2'])
    # Negative control: with argnums=0 the integer 0 holds no PArray, so
    # there are no parameters.
    _, none = _tangent.value_and_grad(loss, argnums=0)(
        0, _berkovich_params(0.5, 0.5)
    )
    self.assertEqual(none.groups.shape, (0,))

  def test_keyword_arguments_match_positional(self):
    # At a = D(0, 1/2), b = D(0, 1), x = 1, y = [1] for p = 2, the output
    # a * x + b = D(0, 1) has residual radius 1 attained by b alone, so a has
    # zero slopes and b has slopes (1/2, -1/2, 1/2).
    dtype = jnp.int64 if _x64() else jnp.int32
    a = pml.array(jnp.asarray([0], dtype), radius=0.5, p=2)
    b = pml.array(jnp.asarray([0], dtype), radius=1.0, p=2)
    x = jnp.asarray(1, dtype)
    y = jnp.asarray([1], dtype)

    def loss(a_param, b_param, x_in, y_in):
      return pml.losses.direct_loss(a_param * x_in + b_param, y_in).mean()

    def assert_trees_equal(got, want):
      got_leaves = jax.tree_util.tree_leaves(got)
      want_leaves = jax.tree_util.tree_leaves(want)
      self.assertLen(got_leaves, len(want_leaves))
      for g, w in zip(got_leaves, want_leaves, strict=True):
        np.testing.assert_array_equal(g, w)

    vg = _tangent.value_and_grad(loss, argnums=(0, 1))
    want = vg(a, b, x, y)
    np.testing.assert_allclose(want[1].values[0], [[0.0, 0.0, 0.0]])
    np.testing.assert_allclose(want[1].values[1], [[0.5, -0.5, 0.5]])

    assert_trees_equal(vg(a, b, x_in=x, y_in=y), want)
    assert_trees_equal(vg(a, b, x, y_in=y), want)
    assert_trees_equal(jax.jit(vg)(a, b, x_in=x, y_in=y), want)
    assert_trees_equal(
        _tangent.grad(loss, argnums=(0, 1))(a, b, x_in=x, y_in=y), want[1]
    )

    # has_aux with keyword arguments in value_and_grad and grad.
    def loss_with_aux(a_param, b_param, x_in, y_in):
      return loss(a_param, b_param, x_in, y_in), {'x': x_in}

    (val_aux, aux), slopes_aux = _tangent.value_and_grad(
        loss_with_aux, has_aux=True
    )(a, b, x_in=x, y_in=y)
    self.assertEqual(float(val_aux), 0.5)
    self.assertEqual(int(aux['x']), 1)
    self.assertEqual(slopes_aux.groups.shape, (1,))
    grad_aux, aux_only = _tangent.grad(loss_with_aux, has_aux=True)(
        a, b, x_in=x, y_in=y
    )
    self.assertEqual(int(aux_only['x']), 1)
    assert_trees_equal(grad_aux, slopes_aux)

    # Negative control: unknown keyword reaches the loss function.
    with self.assertRaisesRegex(TypeError, "unexpected keyword argument 'z'"):
      vg(a, b, x_in=x, z=y)

  def test_keyword_arguments_under_jit_and_vmap(self):
    dtype = jnp.int64 if _x64() else jnp.int32
    a = pml.array(jnp.asarray([0], dtype), radius=0.5, p=2)
    b = pml.array(jnp.asarray([0], dtype), radius=1.0, p=2)
    x = jnp.asarray(1, dtype)
    y = jnp.asarray([1], dtype)

    def loss(a_param, b_param, x_in, y_in):
      return pml.losses.direct_loss(a_param * x_in + b_param, y_in).mean()

    vg = _tangent.value_and_grad(loss, argnums=(0, 1))
    want = vg(a, b, x, y)
    stack2 = lambda t: jax.tree_util.tree_map(lambda u: jnp.stack([u, u]), t)
    batched = jax.jit(
        jax.vmap(lambda ap, bp, xi, yi: vg(ap, bp, x_in=xi, y_in=yi))
    )(stack2(a), stack2(b), stack2(x), stack2(y))
    for g, w in zip(
        jax.tree_util.tree_leaves(
            jax.tree_util.tree_map(lambda u: u[1], batched)
        ),
        jax.tree_util.tree_leaves(want),
        strict=True,
    ):
      np.testing.assert_array_equal(g, w)

  def test_argnums_negative_numpy_and_sequences(self):
    dtype = jnp.int64 if _x64() else jnp.int32
    a = pml.array(jnp.asarray([0], dtype), radius=0.5, p=2)
    b = pml.array(jnp.asarray([0], dtype), radius=1.0, p=2)
    x = jnp.asarray(1, dtype)
    y = jnp.asarray([1], dtype)

    def loss(a_param, b_param, x_in, y_in):
      return pml.losses.direct_loss(a_param * x_in + b_param, y_in).mean()

    by_position = {0: [[0.0, 0.0, 0.0]], 1: [[0.5, -0.5, 0.5]]}
    for argnums, want in (
        (1, (1,)),
        (-3, (1,)),
        (np.int64(1), (1,)),
        ([0, 1], (0, 1)),
        ((1, 0), (1, 0)),
        ((-4, -3), (0, 1)),
    ):
      with self.subTest(argnums=argnums):
        _, slopes = _tangent.value_and_grad(loss, argnums=argnums)(a, b, x, y)
        values = (
            slopes.values
            if isinstance(slopes.values, tuple)
            else (slopes.values,)
        )
        self.assertLen(values, len(want))
        for got, pos in zip(values, want, strict=True):
          np.testing.assert_allclose(got, by_position[pos])

  def test_argnums_iterator_works_across_repeated_calls(self):
    dtype = jnp.int64 if _x64() else jnp.int32
    a = pml.array(jnp.asarray([0], dtype), radius=0.5, p=2)
    b = pml.array(jnp.asarray([0], dtype), radius=1.0, p=2)
    x = jnp.asarray(1, dtype)
    y = jnp.asarray([1], dtype)

    def loss(a_param, b_param, x_in, y_in):
      return pml.losses.direct_loss(a_param * x_in + b_param, y_in).mean()

    vg = _tangent.value_and_grad(loss, argnums=iter((0, 1)))
    first = vg(a, b, x, y)
    second = vg(a, b, x, y)
    np.testing.assert_allclose(first[1].values[1], [[0.5, -0.5, 0.5]])
    for g, w in zip(
        jax.tree_util.tree_leaves(second),
        jax.tree_util.tree_leaves(first),
        strict=True,
    ):
      np.testing.assert_array_equal(g, w)

  def test_invalid_argnums_and_positional_errors_raise(self):
    dtype = jnp.int64 if _x64() else jnp.int32
    a = pml.array(jnp.asarray([0], dtype), radius=0.5, p=2)
    b = pml.array(jnp.asarray([0], dtype), radius=1.0, p=2)
    x = jnp.asarray(1, dtype)
    y = jnp.asarray([1], dtype)

    def loss(a_param, b_param, x_in, y_in):
      return pml.losses.direct_loss(a_param * x_in + b_param, y_in).mean()

    for bad_val in ((0, 0), (), iter(())):
      with self.assertRaises(ValueError):
        _tangent.value_and_grad(loss, argnums=bad_val)
    for bad_val in ((0, 0), ()):
      with self.assertRaises(ValueError):
        _tangent.grad(loss, argnums=bad_val)
    for bad_type in (
        True,
        (0, True),
        '0',
        b'0',
        1.0,
        None,
        (0, 1.5),
        {0: 'a'},
        {0},
        frozenset({0}),
    ):
      with self.assertRaises(TypeError):
        _tangent.value_and_grad(
            loss,
            argnums=bad_type,  # pyrefly: ignore[bad-argument-type]
        )
      with self.assertRaises(TypeError):
        _tangent.grad(
            loss,
            argnums=bad_type,  # pyrefly: ignore[bad-argument-type]
        )

    # Duplicate after resolving negative index against len(args).
    with self.assertRaisesRegex(ValueError, 'twice'):
      _tangent.value_and_grad(loss, argnums=(0, -4))(a, b, x, y)

    # Out-of-range index or parameter passed by keyword.
    with self.assertRaisesRegex(TypeError, 'positional'):
      _tangent.value_and_grad(loss)(a_param=a, b_param=b, x_in=x, y_in=y)
    with self.assertRaisesRegex(TypeError, 'positional'):
      _tangent.value_and_grad(loss, argnums=4)(a, b, x, y)
    with self.assertRaisesRegex(TypeError, 'positional'):
      _tangent.value_and_grad(loss, argnums=-5)(a, b, x, y)

  def test_rejects_per_example_and_other_reductions(self):
    params = _berkovich_params(0.5, 0.5)

    def losses(params):
      out = (params['t1'] + 1) + params['t2']
      return pml.losses.direct_loss(out, jnp.asarray([1, 3]))

    with self.assertRaisesRegex(ValueError, 'scalar'):
      _tangent.value_and_grad(losses)(params)
    for bad in (
        lambda l: (l * jnp.asarray([1.0, 2.0])).mean(),
        lambda l: l.mean() + 1.0,
        lambda l: l.max(),
        lambda l: l.sum() / 3.0,
    ):
      with self.assertRaisesRegex(ValueError, r'\.mean\(\)'):
        _tangent.value_and_grad(lambda p, bad=bad: bad(losses(p)))(params)
    with self.assertRaisesRegex(ValueError, 'exactly one loss'):
      _tangent.value_and_grad(lambda p: losses(p).mean() + losses(p).mean())(
          params
      )
    # Empty .mean() raises ValueError instead of ZeroDivisionError.
    empty_targets = jnp.zeros((0,), jnp.int32)
    with self.assertRaisesRegex(ValueError, 'zero loss entries'):
      _tangent.value_and_grad(
          lambda p: pml.losses.direct_loss(
              pml.array(jnp.zeros((0,), jnp.int32), radius=1.0, p=2),
              empty_targets,
          ).mean()
      )(params)
    # Mean count above 2**24 is rejected by reduction_scale.
    big_count = (1 << 24) + 1
    big_jaxpr = jax.make_jaxpr(lambda x: x.mean())(
        jax.ShapeDtypeStruct((big_count,), jnp.float32)
    )
    with self.assertRaisesRegex(ValueError, 'exact float32 count'):
      _tangent.reduction_scale(
          big_jaxpr.jaxpr,
          big_jaxpr.jaxpr.invars[0],
          big_jaxpr.jaxpr.outvars[0],
          big_count,
      )
    # Negative control: mean and sum are accepted; the sum's slopes are twice
    # the mean's (two examples).
    _, by_mean = _tangent.value_and_grad(lambda p: losses(p).mean())(params)
    _, by_sum = _tangent.value_and_grad(lambda p: losses(p).sum())(params)
    np.testing.assert_allclose(
        by_sum.values['t1'], 2 * by_mean.values['t1'], rtol=_RTOL
    )
    np.testing.assert_allclose(
        by_sum.margins['t1'], 2 * by_mean.margins['t1'], rtol=_RTOL
    )
    self.assertFalse(np.allclose(by_sum.values['t1'], by_mean.values['t1']))
    # A loss wrapped in a nested jax.jit raises a clear ValueError rather than
    # leaking an UnexpectedTracerError.
    with self.assertRaisesRegex(ValueError, 'nested jax.jit'):
      _tangent.value_and_grad(jax.jit(lambda p: losses(p).mean()))(params)

  def test_zero_sized_parameter_leaves(self):
    params = {
        'empty': pml.array(jnp.zeros((2, 0), jnp.int32), radius=1.0, p=3),
        'scale': jnp.ones((), jnp.int32),
    }

    def loss(params):
      del params
      out = pml.array(jnp.asarray([1, 4], jnp.int32), log_radius=-1.0, p=3)
      return _local_direct(out, jnp.asarray([1, 1], jnp.int32))

    value, slopes = jax.jit(_tangent.value_and_grad(loss))(params)
    self.assertAlmostEqual(float(value), float(F(1, 6)), places=6)
    self.assertEqual(slopes.values['empty'].shape, (2, 0, 4))
    self.assertEqual(slopes.available['empty'].shape, (2, 0, 4))
    self.assertEqual(slopes.margins['empty'].shape, (2, 0, 4))
    self.assertEqual(slopes.vertex_down['empty'].shape, (2, 0))
    self.assertIsNone(slopes.values['scale'])
    self.assertEqual(slopes.groups.shape, (0,))
    # Negative control: non-empty parameters have non-empty groups.
    _, non_empty = _tangent.value_and_grad(_berkovich_loss)(
        _berkovich_params(0.5, 0.5)
    )
    self.assertNotEqual(non_empty.groups.shape, (0,))

  def test_multi_dimensional_direct_losses(self):
    params = {'w': pml.array(jnp.asarray([0, 0]), radius=1.0, p=3)}
    targets = jnp.asarray([[0, 1], [1, 0]])

    def loss_2d_mean(params):
      out = params['w'][None, :] + jnp.zeros((2, 2), jnp.int32)
      return pml.losses.direct_loss(out, targets).mean()

    def loss_2d_sum(params):
      out = params['w'][None, :] + jnp.zeros((2, 2), jnp.int32)
      return pml.losses.direct_loss(out, targets).sum()

    v_mean, s_mean = _tangent.value_and_grad(loss_2d_mean)(params)
    v_sum, s_sum = _tangent.value_and_grad(loss_2d_sum)(params)
    self.assertAlmostEqual(float(v_sum), 4.0 * float(v_mean), places=6)
    np.testing.assert_allclose(
        s_sum.values['w'], 4.0 * s_mean.values['w'], rtol=_RTOL
    )
    # Negative control: mean and sum differ by the 2x2 element count (4).
    self.assertFalse(np.allclose(s_sum.values['w'], s_mean.values['w']))

  @parameterized.named_parameters(('sum', 'sum'), ('mean', 'mean'))
  def test_multi_output_losses_count_each_entry(self, reduction):
    # One coordinate w = D(0, 3**-2) at a vertex, p = 3, and three outputs of
    # one example, all equal to w, with targets 0, 9, 1. The direct loss of
    # each output is max(|w - y|, r) - r / 2, so along a unit-speed path its
    # tangent is +-1/2: +1/2 where the radius dominates and grows (or where
    # |w - y| dominates and the radius shrinks), -1/2 otherwise.
    # Per-output tangents (targets 0, 9, 1):
    #   down rho = 0 (child D(0, 3**-3)):  -1/2, +1/2, +1/2
    #   down rho = 1 (child D(9, 3**-3)):  +1/2, -1/2, +1/2
    #   down rho = 2 (child D(18, 3**-3)): +1/2, +1/2, +1/2
    #   up (D(0, 3**-1)):                  +1/2, +1/2, -1/2
    # Slopes (sum): 1/2, 1/2, 3/2, 1/2. Each direction has sum_i |x_i| = 3/2
    # over n = 3 entries, so the margin is (3 + 40) 2**-24 3/2. vertex_down
    # is the sum over entries of each entry's smallest downward tangent:
    # -1/2 - 1/2 + 1/2 = -1/2. A mean divides all three by 3. Chunks of 2
    # rays split the 3 digit and 3 center-keeping rays unevenly.
    params = {'w': pml.array(jnp.asarray([0]), log_radius=-2.0, p=3)}
    targets = jnp.asarray([[0, 9, 1]])

    def loss(params):
      losses = pml.losses.direct_loss(params['w'][None, :], targets)
      return losses.sum() if reduction == 'sum' else losses.mean()

    for chunk in (_tangent._RAY_CHUNK, 2):
      with mock.patch.object(_tangent, '_RAY_CHUNK', chunk):
        _, slopes = _tangent.value_and_grad(loss)(params)
      self._check_multi_output_slopes(slopes, reduction)

  def _check_multi_output_slopes(self, slopes, reduction):
    divisor = 1.0 if reduction == 'sum' else 3.0
    np.testing.assert_allclose(
        slopes.values['w'][0],
        np.asarray([0.5, 0.5, 1.5, 0.5]) / divisor,
        rtol=_RTOL,
    )
    np.testing.assert_allclose(
        slopes.margins['w'][0],
        np.full(4, 43 * 2.0**-24 * 1.5 / divisor),
        rtol=_RTOL,
    )
    np.testing.assert_allclose(
        slopes.vertex_down['w'][0], -0.5 / divisor, rtol=_RTOL
    )
    # Negative controls: summing each example's outputs before taking
    # absolute values and minima gives margins 41 2**-24 |sum_i x_i| =
    # 41 2**-24 (1/2, 1/2, 3/2, 1/2) and vertex_down min(1/2, 1/2, 3/2) = 1/2.
    old_margins = 41 * 2.0**-24 * np.asarray([0.5, 0.5, 1.5, 0.5]) / divisor
    self.assertFalse(
        np.allclose(slopes.margins['w'][0], old_margins, rtol=_RTOL)
    )
    self.assertFalse(
        np.isclose(slopes.vertex_down['w'][0], 0.5 / divisor, rtol=_RTOL)
    )

  def test_multi_output_losses_group_per_entry(self):
    # Two outputs of one example: output k reads only w_k. Each output is its
    # own loss entry, so w_0 and w_1 touch no common entry and form two
    # groups.
    params = {'w': pml.array(jnp.asarray([0, 0]), log_radius=-2.0, p=3)}
    targets = jnp.asarray([[0, 1]])

    def loss(params):
      return pml.losses.direct_loss(params['w'][None, :], targets).mean()

    for chunk in (_tangent._RAY_CHUNK, 4):
      # 4 splits the 6 digit and 6 center-keeping rays unevenly.
      with mock.patch.object(_tangent, '_RAY_CHUNK', chunk):
        _, slopes = _tangent.value_and_grad(loss)(params)
      np.testing.assert_array_equal(slopes.groups, [0, 1])

    # Negative control: when one output reads both coordinates they share an
    # entry and are coupled.
    def coupled(params):
      out = params['w'][None, :1] + params['w'][None, 1:]
      return pml.losses.direct_loss(out, targets[:, :1]).mean()

    _, coupled_slopes = _tangent.value_and_grad(coupled)(params)
    np.testing.assert_array_equal(coupled_slopes.groups, [0, 0])

  # Children: literals in base 3.

  @parameterized.named_parameters(
      # 7 = 21_3 at r = 1/3: c mod 3 = 1, children 1, 4, 7.
      ('seven', 7, -1.0, ((1, 0), (4, 0), (7, 0)), True),
      # -2 = ...2221_3 is the same disk as 7 at r = 1/3: same children.
      ('minus_two', -2, -1.0, ((1, 0), (4, 0), (7, 0)), True),
      # 9 = 100_3 at r = 1/3: c mod 3 = 0, children 0, 3, 6.
      ('nine', 9, -1.0, ((0, 0), (1, 1), (2, 1)), True),
      # 0 at r = 3: children 0, 1/3, 2/3.
      ('zero_above_gauss', 0, 1.0, ((0, 0), (1, -1), (2, -1)), True),
      # 5 = 12_3 at r = 1/9: children 5, 5 + 9, 5 + 18.
      ('five_depth_two', 5, -2.0, ((5, 0), (14, 0), (23, 0)), True),
      # -1 = ...222_3 at r = 1/9: c mod 9 = 8 = 22_3, children 8, 17, 26.
      ('minus_one_depth_two', -1, -2.0, ((8, 0), (17, 0), (26, 0)), True),
      # 0 at r = 3**-30: children rho 3**30 still fit as (rho, 30).
      ('zero_deep', 0, -30.0, ((0, 0), (1, 30), (2, 30)), True),
  )
  def test_children(self, center, log_radius, expected, fits):
    unit = jnp.zeros((1, 3), jnp.int32)
    for dtype in _dtypes():
      x = pml.array(jnp.asarray([center], dtype), log_radius=log_radius, p=3)
      unit, valuation, ok = _movement.children(x)
      np.testing.assert_array_equal(unit[0], [e[0] for e in expected])
      np.testing.assert_array_equal(valuation[0], [e[1] for e in expected])
      self.assertEqual(bool(ok[0]), fits)
      self.assertEqual(unit.dtype, dtype)
      for digit, (u, v) in enumerate(expected):
        moved = _tangent.child(x, digit)
        self.assertEqual((int(moved.unit[0]), int(moved.valuation[0])), (u, v))
        self.assertEqual(float(moved.log_radius[0]), log_radius)
    # Negative control: without canonicalization modulo p**n, the children
    # c + rho p**n differ wherever c is not already in [0, p**n).
    n = int(-log_radius)
    if n >= 1 and not 0 <= center < 3**n:
      self.assertNotEqual(
          tuple(int(u) for u in unit[0]),
          (center, center + 3**n, center + 2 * 3**n),
      )

  def test_children_capacity(self):
    # int32 holds K = 19 base-3 digits. The child of 1 at depth 30 needs 31.
    x = pml.array(
        jnp.asarray([1, 1], jnp.int32),
        log_radius=jnp.asarray([-30.0, -18.0]),
        p=3,
    )
    _, _, fits = _movement.children(x)
    np.testing.assert_array_equal(fits, [False, True])
    avail = _tangent.available(x)
    np.testing.assert_array_equal(
        avail, [[False, False, False, True], [True, True, True, True]]
    )
    # Negative control: at depth 19 the child needs 20 digits.
    x19 = pml.array(jnp.asarray([1], jnp.int32), log_radius=-19.0, p=3)
    self.assertFalse(bool(_movement.children(x19)[2][0]))

  def test_children_level_range(self):
    # int8 (valuation range [-128, 127]): r = 3**100 is level -100, in range,
    # so the child via 1 of D(0, 3**100) is (1, -100); r = 3**200 is level
    # -200, outside int8, so the disk has no children.
    x = pml.array(
        unit=jnp.asarray([0, 0], jnp.int8),
        valuation=jnp.asarray([0, 0], jnp.int8),
        log_radius=[100.0, 200.0],
        p=3,
    )
    unit, valuation, fits = _movement.children(x)
    np.testing.assert_array_equal(fits, [True, False])
    self.assertEqual((int(unit[0, 1]), int(valuation[0, 1])), (1, -100))
    # Negative control: the previous clip to level -64 gave (1, -64).
    self.assertNotEqual(int(valuation[0, 1]), -64)

  # Coupled coordinate groups.

  def test_groups_of_supports_through_probe(self):
    theta = pml.array(jnp.asarray([0, 0, 0, 0]), radius=1.0, p=3)
    supports = ((0, 1), (1, 2), (3,))

    def loss(theta):
      rows = []
      for support in supports:
        out = _take(theta, support[0])
        for j in support[1:]:
          out = out * _take(theta, j)
        rows.append(out)
      outputs = jax.tree_util.tree_map(lambda *xs: jnp.concatenate(xs), *rows)
      return _local_direct(outputs, jnp.asarray([1, 1, 1]))

    _, slopes = _tangent.value_and_grad(loss)(theta)
    np.testing.assert_array_equal(slopes.groups, [0, 0, 0, 3])
    self.assertFalse(np.array_equal(slopes.groups, [0, 1, 2, 3]))

  def _square_residual(self):
    # Residual V A**2 - 1 at the Gauss points, p = 3.
    params = {
        'A': pml.array(jnp.asarray([0]), radius=1.0, p=3),
        'V': pml.array(jnp.asarray([0]), radius=1.0, p=3),
    }

    def loss(params):
      return _local_direct(params['V'] * params['A'] ** 2, jnp.asarray([1]))

    return params, loss

  def test_square_residual_slopes(self):
    params, loss = self._square_residual()
    value, slopes = _tangent.value_and_grad(loss)(params)
    # Hand-derived: residual -1, |delta| = 1 = r_hat = r_V r_A**2 (a tie).
    # V up: rate +1, the max follows r_hat, slope 1 - 1/2. V via 0: r_hat
    # falls, the max keeps |delta|, slope +1/2. V via 1: centers (1, 0) give
    # r_hat = max(|1| r_A**2, r_V r_A**2) = 1 fixed, slope 0. V via 2: r_hat =
    # max(|2| * 1, r_V) = 1, slope 0. A up: rate +2, slope 1. A via 0: +1.
    # A via 1: r_hat = max(|1| r_V, r_V r_A) = 1, slope 0. A via 2: A**2 has
    # center 4 and radius r_A, r_hat = max(|4| r_V, r_A) = 1, slope 0.
    self.assertAlmostEqual(float(value), 0.5, delta=_RTOL)
    self.assert_slopes(slopes.values['V'], (F(1, 2), F(0), F(0), F(1, 2)))
    self.assert_slopes(slopes.values['A'], (F(1), F(0), F(0), F(1)))
    np.testing.assert_array_equal(slopes.groups, [0, 0])
    # The coupling is found although both single-coordinate child-1
    # slopes are 0; the upward probe detects it.
    self.assertEqual(float(slopes.values['V'][0, 1]), 0.0)
    self.assertEqual(float(slopes.values['A'][0, 1]), 0.0)
    # The probe does not consult the domain: under Domain.Z_P the optimizer
    # masks the upward move at the Gauss point, but the grouping and the
    # slopes here are the same, and the upward directions are reported as
    # available.
    np.testing.assert_array_equal(slopes.available['V'][..., 3], [True])
    # Negative control: a split into [0, 1] would be wrong.
    self.assertFalse(np.array_equal(slopes.groups, [0, 1]))

  @parameterized.named_parameters(
      ('q_p', pml.Domain.Q_P), ('z_p', pml.Domain.Z_P)
  )
  def test_square_residual_under_domain(self, domain):
    # The slopes and groups do not depend on the domain: the probe uses
    # both signs of du even where Z_P forbids moving up from the Gauss point.
    # The optimizer applies the domain; with every available slope >= 0 here
    # (see test_square_residual_slopes), it stays under either domain.
    params, loss = self._square_residual()
    _, slopes = _tangent.value_and_grad(loss)(params)
    np.testing.assert_array_equal(slopes.groups, [0, 0])
    self.assert_slopes(slopes.values['V'], (F(1, 2), F(0), F(0), F(1, 2)))
    rules = pml.optimizers.MovementRules(
        domain=domain,
        upward_vertex=pml.optimizers.Vertex.STOP,
    )
    opt = pml.optimizers.sgd(
        learning_rate=1.0,
        key=0,
        rules=rules,
    )
    state = opt.init(params)
    updates, _ = opt.update(slopes, state, params)
    moved = pml.optimizers.apply_updates(params, updates)
    for name in ('A', 'V'):
      np.testing.assert_array_equal(
          moved[name].log_radius, params[name].log_radius
      )
    # Negative control: the groups are not split per coordinate.
    self.assertFalse(np.array_equal(slopes.groups, [0, 1]))

  def test_square_residual_joint_child_one(self):
    # Both coordinates down via digit 1 together: centers (1, 1), the output
    # center 1 hits the target and r_hat = max(r_A, r_V) = r, so the loss is
    # r / 2 at r = 1 - h, derivative -1/2. Either alone gives 0, as the slopes
    # above show: the joint derivative is not the sum of the single ones.
    params, loss = self._square_residual()
    speed = -1.0 / math.log(3)  # du = -1 / (r ln p) at r = 1.

    def derivative(moving):
      state = {
          k: _tangent.child(v, 1) if k in moving else v
          for k, v in params.items()
      }

      def at(log_radii):
        return loss({
            k: pml.PArray(
                unit=state[k].unit,
                valuation=state[k].valuation,
                log_radius=log_radii[k],
                p=3,
            )
            for k in state
        })

      primals = {k: v.log_radius for k, v in state.items()}
      tangents = {
          k: jnp.full((1,), speed if k in moving else 0.0, jnp.float32)
          for k in state
      }
      return float(jax.jvp(at, (primals,), (tangents,))[1])

    self.assertAlmostEqual(derivative(('A', 'V')), -0.5, delta=_RTOL)
    self.assertAlmostEqual(derivative(('A',)), 0.0, delta=_RTOL)
    self.assertAlmostEqual(derivative(('V',)), 0.0, delta=_RTOL)
    # Negative control: the joint value is not the sum of the single ones.
    self.assertNotAlmostEqual(
        derivative(('A', 'V')), derivative(('A',)) + derivative(('V',))
    )

  def _chunked_fixture(self):
    # Batch 3, features 3, classes 2 (d = 6, d * p = 18, 3 * d = 18).
    # Example 0 has x[0] = [1, 1, 0], pairing W[0, 0] = D(1, 3^-1) and
    # W[1, 0] = D(2, 3^-1) so 1 + 2 = 3 cancels modulo 3 and ties r = 3^-1.
    prime = 3
    inputs = jnp.asarray([[1, 1, 0], [1, -1, 2], [0, 3, 1]], dtype=jnp.int32)
    w_centers = jnp.asarray([[1, 0], [2, 1], [-1, 2]], dtype=jnp.int32)
    w_log_r = jnp.asarray(
        [[-1.0, 0.0], [-1.0, -0.5], [-2.0, -jnp.inf]], dtype=jnp.float32
    )
    w_param = pml.array(w_centers, log_radius=w_log_r, p=prime)
    targets_ce = jnp.asarray([0, 1, 0], dtype=jnp.int32)
    targets_dir = jnp.asarray([[0, 1], [1, 0], [3, -1]], dtype=jnp.int32)
    return prime, inputs, w_centers, w_log_r, w_param, targets_ce, targets_dir

  def _scalar_oracle(self, per_example_fn, w_pa, prime):
    flat_u = w_pa.unit.reshape(-1)
    flat_v = w_pa.valuation.reshape(-1)
    flat_lr = w_pa.log_radius.reshape(-1)
    d_len = flat_u.size
    entries = int(per_example_fn(w_pa).size)
    avail = np.asarray(_tangent.available(w_pa)).reshape(d_len, prime + 1)
    is_vert = np.asarray(_movement.is_vertex(flat_lr))
    log_p = math.log(prime)

    digit_tan = np.zeros((d_len, prime, entries), dtype=np.float32)
    up_tan = np.zeros((d_len, entries), dtype=np.float32)
    probe_up = np.zeros((d_len, entries), dtype=np.float32)
    probe_dn = np.zeros((d_len, entries), dtype=np.float32)

    @jax.jit
    def single_jvp(u_vec, v_vec, lr_mat, tan_mat):
      def fn_lr(lr_arg):
        cand = pml.PArray(
            unit=u_vec.reshape(w_pa.shape),
            valuation=v_vec.reshape(w_pa.shape),
            log_radius=lr_arg,
            p=prime,
        )
        return per_example_fn(cand).reshape(-1)

      _, dloss = jax.jvp(fn_lr, (lr_mat,), (tan_mat,))
      return dloss

    child_u, child_v, _ = _movement.children(
        pml.PArray(unit=flat_u, valuation=flat_v, log_radius=flat_lr, p=prime)
    )
    for j in range(d_len):
      lr_val = float(flat_lr[j])
      fin = math.isfinite(lr_val)
      spd = np.float32((prime ** (-lr_val)) / log_p) if fin else np.float32(0)
      basis = jnp.zeros_like(flat_lr).at[j].set(1.0).reshape(w_pa.shape)

      for rho in range(prime):
        if is_vert[j]:
          u_sub = flat_u.at[j].set(child_u[j, rho])
          v_sub = flat_v.at[j].set(child_v[j, rho])
        else:
          u_sub, v_sub = flat_u, flat_v
        dloss = single_jvp(u_sub, v_sub, w_pa.log_radius, -spd * basis)
        digit_tan[j, rho] = np.asarray(dloss)

      dup = single_jvp(flat_u, flat_v, w_pa.log_radius, spd * basis)
      up_tan[j] = np.asarray(dup)
      probe_step = np.float32(1.0 if fin else 0.0) * basis
      dp_pos = single_jvp(flat_u, flat_v, w_pa.log_radius, probe_step)
      dp_neg = single_jvp(flat_u, flat_v, w_pa.log_radius, -probe_step)
      probe_up[j] = np.asarray(dp_pos)
      probe_dn[j] = np.asarray(dp_neg)

    all_rays = np.concatenate([digit_tan, up_tan[:, None, :]], axis=1)
    slopes_vals = np.mean(all_rays, axis=-1)
    slopes_vals = np.where(avail, slopes_vals, 0.0)
    abs_mean = np.mean(np.abs(all_rays), axis=-1)
    margins = (entries + 40) * 2.0**-24 * abs_mean
    margins = np.where(avail, margins, 0.0)
    vdown = np.mean(np.min(digit_tan, axis=1), axis=-1)
    vdown = np.where(is_vert & avail[:, 0], vdown, 0.0)
    touch = (probe_up != 0) | (probe_dn != 0)
    return (
        slopes_vals.reshape(*w_pa.shape, prime + 1),
        avail.reshape(*w_pa.shape, prime + 1),
        margins.reshape(*w_pa.shape, prime + 1),
        vdown.reshape(w_pa.shape),
        np.asarray(_grouping.groups_from_touch(jnp.asarray(touch))),
    )

  def _check_loss_chunk(
      self, per_ex, w_param, prime, chunk, expected_analytic_grp=None
  ):
    loss_fn = lambda w: per_ex(w).mean()
    ref_vals, ref_avail, ref_marg, ref_vd, ref_grp = self._scalar_oracle(
        per_ex, w_param, prime
    )
    with mock.patch.object(_tangent, '_RAY_CHUNK', 1024):
      val_full, sl_full = _tangent.value_and_grad(loss_fn)(w_param)
    traces = []

    def traced_loss(w):
      traces.append(1)
      return per_ex(w).mean()

    with mock.patch.object(_tangent, '_RAY_CHUNK', chunk):
      val_c, sl_c = _tangent.value_and_grad(traced_loss)(w_param)
    self.assertLen(traces, 3)
    np.testing.assert_allclose(val_c, val_full, rtol=1e-6, atol=2e-8)
    np.testing.assert_array_equal(sl_c.available, sl_full.available)
    np.testing.assert_array_equal(sl_c.groups, sl_full.groups)
    np.testing.assert_allclose(
        sl_c.values, sl_full.values, rtol=1e-6, atol=2e-8
    )
    np.testing.assert_allclose(
        sl_c.margins, sl_full.margins, rtol=1e-6, atol=1e-12
    )
    np.testing.assert_allclose(
        sl_c.vertex_down, sl_full.vertex_down, rtol=1e-6, atol=2e-8
    )

    np.testing.assert_allclose(sl_full.values, ref_vals, rtol=1e-6, atol=1e-7)
    np.testing.assert_array_equal(sl_full.available, ref_avail)
    np.testing.assert_allclose(sl_full.margins, ref_marg, rtol=1e-5, atol=1e-12)
    np.testing.assert_allclose(
        sl_full.vertex_down, ref_vd, rtol=1e-6, atol=1e-7
    )
    want_grp = (
        ref_grp
        if expected_analytic_grp is None
        else np.asarray(expected_analytic_grp, dtype=np.int32)
    )
    np.testing.assert_array_equal(sl_full.groups, want_grp)
    if expected_analytic_grp is not None:
      # Negative control: bypassing analytic grouping recovers
      # scalar_oracle's conservative per-entry touch union ref_grp.
      with mock.patch.object(
          _grouping, 'coupled_groups_from_extracted', return_value=None
      ):
        _, sl_cons = _tangent.value_and_grad(loss_fn)(w_param)
      np.testing.assert_array_equal(sl_cons.groups, ref_grp)

  def test_chunked_cross_entropy_equivalence(self):
    """Checks chunked Slopes and tied-digit cancellation on cross-entropy."""
    prime, inputs, _, _, w_param, targets_ce, _ = self._chunked_fixture()
    ce_examples = lambda w: pml.losses.softmax_cross_entropy(
        pml.sum(inputs[:, :, None] * w[None, :, :], axis=1), targets_ce
    )
    # Confirm affinoid contraction matches inputs @ w_param identically,
    # including D(1, 3^-1) + D(2, 3^-1) = D(3, 3^-1) (unit=1, valuation=1).
    mm_out = inputs @ w_param
    sum_out = pml.sum(inputs[:, :, None] * w_param[None, :, :], axis=1)
    np.testing.assert_array_equal(sum_out.unit, mm_out.unit)
    np.testing.assert_array_equal(sum_out.valuation, mm_out.valuation)
    np.testing.assert_array_equal(sum_out.log_radius, mm_out.log_radius)
    self.assertEqual(
        (int(sum_out.unit[0, 0]), int(sum_out.valuation[0, 0])), (1, 1)
    )
    # Chunk 5 leaves remainder 18 % 5 = 3.
    self._check_loss_chunk(ce_examples, w_param, prime, 5, [0, 1, 0, 3, 4, 5])

  def test_chunked_direct_loss_equivalence(self):
    """Checks chunked Slopes vs scalar oracle on multi-output direct loss."""
    prime, inputs, _, _, w_param, _, targets_dir = self._chunked_fixture()
    dir_examples = lambda w: pml.losses.direct_loss(
        pml.sum(inputs[:, :, None] * w[None, :, :], axis=1), targets_dir
    )
    # Chunk 3 divides 18 evenly.
    self._check_loss_chunk(dir_examples, w_param, prime, 3)

  def test_chunked_vmap_and_empty_leaf(self):
    """Checks jit + vmap + empty parameter leaf under small _RAY_CHUNK = 3."""
    prime, inputs, w_centers, w_log_r, w_param, targets_ce, _ = (
        self._chunked_fixture()
    )
    ce_examples = lambda w: pml.losses.softmax_cross_entropy(
        pml.sum(inputs[:, :, None] * w[None, :, :], axis=1), targets_ce
    )
    w_alt = pml.array(w_centers.at[0, 0].set(0), log_radius=w_log_r, p=prime)
    paired_params = {
        'empty': pml.array(
            jnp.zeros((2, 1, 0), dtype=jnp.int32), radius=1.0, p=prime
        ),
        'w': jax.tree.map(lambda a, b: jnp.stack([a, b]), w_param, w_alt),
    }
    dict_loss = lambda p: ce_examples(p['w']).mean()
    with mock.patch.object(_tangent, '_RAY_CHUNK', 3):
      v_vals, v_sl = jax.jit(jax.vmap(_tangent.value_and_grad(dict_loss)))(
          paired_params
      )
    self.assertEqual(v_vals.shape, (2,))
    self.assertEqual(v_sl.values['empty'].shape, (2, 1, 0, 4))
    with mock.patch.object(_tangent, '_RAY_CHUNK', 1024):
      _, sl_w0 = _tangent.value_and_grad(lambda w: ce_examples(w).mean())(
          w_param
      )
    np.testing.assert_allclose(
        v_sl.values['w'][0], sl_w0.values, rtol=1e-6, atol=1e-7
    )
    # Negative control: changing W[0, 0] center from 1 to 0 breaks the
    # D(1, 3^-1) + D(2, 3^-1) cancellation and alters the slopes.
    self.assertFalse(np.allclose(v_sl.values['w'][0], v_sl.values['w'][1]))

  def test_linear_memory_bound_large_feature_space(self):
    """Enforces O(d) intermediate buffers at P=1537, C=2, B=64 (d=3,074)."""

    def walk_jaxpr_memory(jaxpr_obj, min_dim, *, depth=0):
      inner = jaxpr_obj.jaxpr if hasattr(jaxpr_obj, 'jaxpr') else jaxpr_obj
      max_bytes = 0
      max_shape = ()
      quadratic_shapes = []
      all_shapes = set()
      nested_eqn_shapes = set()

      def inspect_sub(value):
        nonlocal max_bytes, max_shape
        if hasattr(value, 'eqns') or hasattr(value, 'jaxpr'):
          sub_max, sub_shape, sub_quad, sub_shapes, sub_nested = (
              walk_jaxpr_memory(value, min_dim, depth=depth + 1)
          )
          if sub_max > max_bytes:
            max_bytes, max_shape = sub_max, sub_shape
          quadratic_shapes.extend(sub_quad)
          all_shapes.update(sub_shapes)
          nested_eqn_shapes.update(sub_nested)
        elif isinstance(value, dict):
          for item in value.values():
            inspect_sub(item)
        elif isinstance(value, (tuple, list)):
          for item in value:
            inspect_sub(item)

      atoms = list(inner.invars) + list(inner.constvars) + list(inner.outvars)
      eqn_outvars = []
      for eqn in inner.eqns:
        eqn_outvars.extend(eqn.outvars)
        inspect_sub(eqn.params)
      atoms.extend(eqn_outvars)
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
          if nbytes > max_bytes:
            max_bytes, max_shape = nbytes, shape
          all_shapes.add(shape)
          if sum(1 for axis_len in shape if axis_len >= min_dim) >= 2 or any(
              axis_len >= min_dim * min_dim for axis_len in shape
          ):
            quadratic_shapes.append(shape)
      if depth > 0:
        for atom in eqn_outvars:
          shape = getattr(getattr(atom, 'aval', None), 'shape', None)
          if shape is not None:
            nested_eqn_shapes.add(shape)
      return (
          max_bytes,
          max_shape,
          quadratic_shapes,
          all_shapes,
          nested_eqn_shapes,
      )

    b_dim, c_dim, p_dim, prime = 64, 2, 1537, 3
    int_dtype = _dtypes()[-1]
    inputs = jnp.zeros((b_dim, p_dim), dtype=int_dtype)
    labels = jnp.zeros((b_dim,), dtype=int_dtype)
    w_init = pml.array(
        jnp.zeros((p_dim, c_dim), dtype=int_dtype),
        log_radius=jnp.full((p_dim, c_dim), -1.0, dtype=jnp.float32),
        p=prime,
    )

    # Negative control: recursive walker catches both a nested (p_dim, p_dim)
    # matrix and a flattened 1-D (p_dim * p_dim,) buffer inside jax.jit and
    # lax.while_loop.
    @jax.jit
    def bad_quadratic(vec):
      def body(carry):
        mat = carry[:, None] == carry[None, :]
        flat = mat.reshape(-1)
        return jnp.any(flat.reshape(p_dim, p_dim), axis=1).astype(jnp.int32)

      return jax.lax.while_loop(lambda c: c[0] < 0, body, vec)

    bad_jaxpr = jax.make_jaxpr(bad_quadratic)(jnp.zeros((p_dim,), jnp.int32))
    bad_bytes, _, bad_shapes, _, _ = walk_jaxpr_memory(bad_jaxpr, p_dim)
    self.assertIn((p_dim, p_dim), bad_shapes)
    self.assertIn((p_dim * p_dim,), bad_shapes)
    self.assertGreaterEqual(bad_bytes, p_dim * p_dim)

    rules = pml.optimizers.MovementRules(
        domain=pml.Domain.Z_P,
        upward_vertex=pml.optimizers.Vertex.STOP,
    )
    opt = pml.optimizers.sgd(
        learning_rate=1.0,
        key=0,
        rules=rules,
    )
    opt_state = opt.init(w_init)

    def loss_fn(w, x, y):
      return pml.losses.softmax_cross_entropy(x @ w, y).mean()

    def make_jitted_step():
      @jax.jit
      def step_fn(w, state, x, y):
        loss, slopes = _tangent.value_and_grad(loss_fn)(w, x, y)
        updates, next_state = opt.update(slopes, state, w)
        next_w = pml.optimizers.apply_updates(w, updates)
        return loss, next_w, next_state

      return step_fn

    # Build a fresh jitted step per trace so the second trace does not hit JAX's
    # cached jit lowering keyed on the underlying function object.
    step_jaxpr = jax.make_jaxpr(make_jitted_step())(
        w_init, opt_state, inputs, labels
    )
    max_bytes, max_shape, quad_shapes, step_shapes, _ = walk_jaxpr_memory(
        step_jaxpr, p_dim
    )
    self.assertEmpty(
        quad_shapes,
        f'Found quadratic tensors (>=2 axes >= {p_dim} or axis >='
        f' {p_dim * p_dim}): {quad_shapes}',
    )
    self.assertLessEqual(
        max_bytes,
        20_000_000,
        f'Max intermediate buffer {max_bytes} ({max_shape}) exceeded 20 MB.',
    )
    num_rows = b_dim * c_dim
    self.assertIn((num_rows, 2048), step_shapes)

    # Verify _grouping d-chunking (_MAX_FULL_ENTRIES = 1024) stays linear in d,
    # stays below the 20 MB bound at d = 3074, and actually shrinks _grouping
    # chunks from 2048 to 64:
    with mock.patch.object(_grouping, '_MAX_FULL_ENTRIES', 1024):
      chunked_jaxpr = jax.make_jaxpr(make_jitted_step())(
          w_init, opt_state, inputs, labels
      )
      c_bytes, c_shape, c_quad, chunked_shapes, _ = walk_jaxpr_memory(
          chunked_jaxpr, p_dim
      )
      self.assertEmpty(c_quad)
      self.assertLessEqual(
          c_bytes,
          20_000_000,
          f'Chunked max buffer {c_bytes} ({c_shape}) exceeded 20 MB.',
      )
      self.assertLess(
          c_bytes,
          max_bytes,
          f'Expected chunked max buffer ({c_bytes}) < default ({max_bytes}).',
      )
      self.assertNotIn((num_rows, 2048), chunked_shapes)
      self.assertIn((num_rows, 64), chunked_shapes)

    # Momentum-state updates keep per-coordinate buffers: trace Adam with its
    # defaults and with the paper setting (64 vertices, paired second moments)
    # on zero slopes of matching (P, C) shapes.
    num_params = p_dim * c_dim
    zero_values = jnp.zeros((p_dim, c_dim, prime + 1), dtype=jnp.float32)
    zero_slopes = pml.Slopes(
        values=zero_values,
        available=jnp.ones((p_dim, c_dim, prime + 1), dtype=jnp.bool_),
        margins=zero_values,
        groups=jnp.arange(num_params, dtype=jnp.int32),
        vertex_down=jnp.zeros((p_dim, c_dim), dtype=jnp.float32),
    )
    for vertex_capacity, second_moment in ((1, 'scalar'), (64, 'paired')):
      with self.subTest(
          vertex_capacity=vertex_capacity, second_moment=second_moment
      ):
        adam = pml.optimizers.adam(
            learning_rate=1.0,
            key=0,
            rules=rules,
            vertex_capacity=vertex_capacity,
            second_moment=second_moment,
        )
        adam_jaxpr = jax.make_jaxpr(jax.jit(adam.update))(
            zero_slopes, adam.init(w_init), w_init
        )
        a_bytes, a_shape, a_quad, _, a_inner_shapes = walk_jaxpr_memory(
            adam_jaxpr, p_dim
        )
        self.assertEmpty(a_quad)
        self.assertLessEqual(
            a_bytes,
            20_000_000,
            f'Adam max buffer {a_bytes} ({a_shape}) exceeded 20 MB.',
        )
        # Confirm the trace entered jax.jit(adam.update) and operated on the
        # per-coordinate vertex table (the one-hot slot mask shape is absent
        # from top-level adam.init inputs/outputs).
        self.assertIn((num_params, vertex_capacity, 1), a_inner_shapes)
        self.assertIn((num_params, vertex_capacity, prime), a_inner_shapes)


def _partition(groups: jax.Array) -> tuple[tuple[int, ...], ...]:
  by_min: dict[int, list[int]] = {}
  for j, g in enumerate(np.asarray(groups, dtype=int).tolist()):
    by_min.setdefault(int(g), []).append(j)
  return tuple(tuple(by_min[k]) for k in sorted(by_min))


@functools.cache
def _jitted_square_vg():
  """Shares one compiled single-unit square `value_and_grad` across tests."""
  loss_fn = lambda prm, xb, yb: pml.losses.direct_loss(
      ((xb @ prm['a']) ** 2) * prm['v'][0], yb
  ).mean()
  return jax.jit(pml.value_and_grad(loss_fn))


class AnalyticGroupingTest(absltest.TestCase):
  """Analytic groups through `value_and_grad` and its probe fallbacks."""

  def test_affine_direct_open_edge_radial_cancellation(self):
    # Example 0 lies inside D(0, 3**-0.5) (target 0 -> weight +1/2) and
    # Example 1 lies outside (target 1, |0 - 1|_3 = 1 > 3**-0.5 -> weight -1/2).
    # Both share active form max(rho_0, rho_1), so +1/2 + (-1/2) == 0 splits
    # coordinates 0 and 1 into ((0,), (1,)).
    x = jnp.asarray([[1, 1], [1, 1]], dtype=jnp.int32)
    y_cancel = jnp.asarray([0, 1], dtype=jnp.int32)
    y_no_cancel = jnp.asarray([0, 0], dtype=jnp.int32)
    w = pml.array(
        jnp.asarray([0, 0], dtype=jnp.int32),
        log_radius=jnp.asarray([-0.5, -0.5], dtype=jnp.float32),
        p=3,
    )
    loss_fn = lambda theta, yb: pml.losses.direct_loss(x @ theta, yb).mean()
    vg = jax.jit(pml.value_and_grad(loss_fn))

    _, sl_cancel = vg(w, y_cancel)
    self.assertEqual(_partition(sl_cancel.groups), ((0,), (1,)))

    # Negative control 1: both examples inside gives +1/2 + 1/2 = +1 != 0.
    _, sl_coupled = vg(w, y_no_cancel)
    self.assertEqual(_partition(sl_coupled.groups), ((0, 1),))

    # Negative control 2: conservative probe grouping keeps ((0, 1),) on
    # y_cancel because each per-example tangent is nonzero individually.
    with mock.patch.object(
        _grouping, 'coupled_groups_from_extracted', return_value=None
    ):
      _, sl_probe = jax.jit(pml.value_and_grad(loss_fn))(w, y_cancel)
    self.assertEqual(_partition(sl_probe.groups), ((0, 1),))

  def test_unrecognized_degree_three_falls_back_and_preserves_three_traces(
      self,
  ):
    theta = pml.array(
        jnp.asarray([1, 1], dtype=jnp.int32),
        log_radius=jnp.asarray([0.0, 0.0], dtype=jnp.float32),
        p=3,
    )
    traces = []

    def cubic_loss(t):
      traces.append(1)
      return pml.losses.direct_loss(
          pml.stack([t[0] ** 3 + t[1]]), jnp.asarray([0], dtype=jnp.int32)
      ).mean()

    _, sl = jax.jit(pml.value_and_grad(cubic_loss))(theta)
    self.assertLen(traces, 3)
    self.assertEqual(_partition(sl.groups), ((0, 1),))

  def test_jaxpr_has_no_callbacks_or_64bit_types_and_supports_vmap(self):
    x = jnp.asarray([[1, 2], [2, 1]], dtype=jnp.int32)
    y = jnp.asarray([0, 1], dtype=jnp.int32)
    batch_w = pml.array(
        jnp.asarray([[0, 0], [1, 2]], dtype=jnp.int32),
        log_radius=jnp.asarray([[0.0, 0.0], [-0.5, -0.5]], dtype=jnp.float32),
        p=3,
    )
    loss_fn = lambda w: pml.losses.direct_loss(x @ w, y).mean()
    vg_vmap = jax.jit(jax.vmap(pml.value_and_grad(loss_fn)))
    jaxpr = jax.make_jaxpr(vg_vmap)(batch_w)

    def walk(j):
      inner = j.jaxpr if hasattr(j, 'jaxpr') else j
      bad = []
      for eqn in inner.eqns:
        if 'callback' in eqn.primitive.name:
          bad.append(eqn.primitive.name)
        for v in list(eqn.invars) + list(eqn.outvars):
          dt = getattr(getattr(v, 'aval', None), 'dtype', None)
          if dt in (jnp.float64, jnp.int64, jnp.uint64):
            bad.append(str(dt))
        for val in eqn.params.values():
          for item in val if isinstance(val, (tuple, list)) else (val,):
            if hasattr(item, 'eqns') or hasattr(item, 'jaxpr'):
              bad.extend(walk(item))
      return bad

    if not jax.config.jax_enable_x64:
      self.assertEmpty(walk(jaxpr))
    losses, slopes = vg_vmap(batch_w)
    self.assertEqual(losses.shape, (2,))
    self.assertEqual(slopes.groups.shape, (2, 2))
    np.testing.assert_array_equal(slopes.groups[0], [0, 0])
    np.testing.assert_array_equal(slopes.groups[1], [0, 1])

  # The constant-radius cases are split across three methods so that test
  # sharding spreads their compiles.
  def test_hidden_bias_with_finite_radius_falls_back_to_probe(self):
    x1 = jnp.asarray([[1]], dtype=jnp.int32)
    y_far = jnp.asarray([1], dtype=jnp.int32)

    # Hidden bias D(0, 1) dominates a (3**-1), coupling s and v.
    b_unc = pml.array(
        jnp.asarray([0], jnp.int32),
        log_radius=jnp.asarray([0.0], jnp.float32),
        p=3,
    )
    b_ex = pml.array(jnp.asarray([0], jnp.int32), p=3)
    prm1 = {
        'a': pml.array(
            jnp.asarray([0], jnp.int32),
            log_radius=jnp.asarray([-1.0], jnp.float32),
            p=3,
        ),
        's': pml.array(
            jnp.asarray([0], jnp.int32),
            log_radius=jnp.asarray([-0.5], jnp.float32),
            p=3,
        ),
        'v': pml.array(
            jnp.asarray([0], jnp.int32),
            log_radius=jnp.asarray([-0.5], jnp.float32),
            p=3,
        ),
    }
    c1_arg = lambda prm, b: pml.losses.direct_loss(
        (((x1 @ prm['a']) + b) ** 2) * prm['v'][0] + (x1 @ prm['s']),
        y_far,
    ).mean()
    vg_c1_arg = jax.jit(pml.value_and_grad(c1_arg))
    self.assertEqual(
        _partition(vg_c1_arg(prm1, b_unc)[1].groups), ((0,), (1, 2))
    )
    self.assertEqual(
        _partition(vg_c1_arg(prm1, b_ex)[1].groups), ((0,), (1,), (2,))
    )

  def test_constant_and_target_with_finite_radius_fall_back_to_probe(self):
    x1 = jnp.asarray([[1]], dtype=jnp.int32)
    y_far = jnp.asarray([1], dtype=jnp.int32)

    # Additive constant D(0, 3**-1) and target D(0, 3**-1):
    c_tie = pml.array(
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
    c2_loss = lambda prm: pml.losses.direct_loss(
        ((x1 @ prm['a']) ** 2) * prm['v'][0] + c_tie, y_far
    ).mean()
    c3_loss = lambda prm: pml.losses.direct_loss(
        ((x1 @ prm['a']) ** 2) * prm['v'][0], c_tie
    ).mean()
    self.assertEqual(
        _partition(jax.jit(pml.value_and_grad(c2_loss))(prm2)[1].groups),
        ((0, 1),),
    )
    self.assertEqual(
        _partition(jax.jit(pml.value_and_grad(c3_loss))(prm2)[1].groups),
        ((0, 1),),
    )
    # Negative control: without finite-radius constants, a and v decouple.
    self.assertEqual(
        _partition(_jitted_square_vg()(prm2, x1, y_far)[1].groups),
        ((0,), (1,)),
    )

  def test_affine_input_with_finite_radius_falls_back_to_probe(self):
    # Affine x_unc @ w with row-0 log radius -0.5 and w centers 1.
    x_unc = pml.array(
        jnp.asarray([[1, 1], [1, 1]], jnp.int32),
        log_radius=jnp.asarray([[-0.5, -0.5], [-np.inf, -np.inf]], jnp.float32),
        p=3,
    )
    x_ex_int = jnp.asarray([[1, 1], [1, 1]], jnp.int32)
    w4 = pml.array(
        jnp.asarray([1, 1], jnp.int32),
        log_radius=jnp.asarray([-0.5, -0.5], jnp.float32),
        p=3,
    )
    y4b = jnp.asarray([2, 1], jnp.int32)
    c4b_arg = lambda w, xb: pml.losses.direct_loss(
        pml.matmul(xb, w), y4b
    ).mean()
    vg_c4b_arg = jax.jit(pml.value_and_grad(c4b_arg))
    self.assertEqual(_partition(vg_c4b_arg(w4, x_unc)[1].groups), ((0, 1),))
    self.assertEqual(
        _partition(vg_c4b_arg(w4, x_ex_int)[1].groups), ((0,), (1,))
    )

  def test_fast_math_canary_falls_back_to_probe(self):
    x = jnp.asarray([[1, 1]], dtype=jnp.int32)
    y = jnp.asarray([1], dtype=jnp.int32)
    prm_split = {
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
    }
    vg_sq = _jitted_square_vg()
    self.assertEqual(
        _partition(vg_sq(prm_split, x, y)[1].groups), ((0, 1), (2,))
    )

    # Dropping two_sum_finite's low word simulates fast-math reassociation:
    # value_and_grad detects the broken canary and falls back safely to
    # conservative probe groups ((0, 1, 2),).
    loss_fn = lambda prm_in, xb, yb: pml.losses.direct_loss(
        ((xb @ prm_in['a']) ** 2) * prm_in['v'][0], yb
    ).mean()
    with mock.patch.object(
        _grouping,
        'two_sum_finite',
        side_effect=lambda a, b: (a + b, jnp.zeros_like(a)),
    ):
      vg_reassoc = jax.jit(pml.value_and_grad(loss_fn))
      _, sl_reassoc = vg_reassoc(prm_split, x, y)
    self.assertEqual(_partition(sl_reassoc.groups), ((0, 1, 2),))


if __name__ == '__main__':
  absltest.main()
