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

"""Tests for momentum (`sgd(momentum=...)`) and `adam`.

Expected values are pinned regression literals, hand derivations stated in
comments, or recurrences written out independently in the test. State is
float32, so tolerances are float32's.
"""

import dataclasses
import fractions
import functools
import math

from absl.testing import absltest
from absl.testing import parameterized
import jax
import jax.numpy as jnp
import numpy as np
import padic_ml as pml
from padic_ml import _momentum

P = 3
PARENT = P  # ray index of the upward direction
INWARD = 0  # ray index of the downward direction on an edge
STAY = -1


def _rules(domain=pml.Domain.Q_P):
  return pml.optimizers.MovementRules(
      domain=domain,
      upward_vertex=pml.optimizers.Vertex.STOP,
  )


_OPT_ARGS = {}


@functools.cache
def _momentum_opt(
    beta, learning_rate=1.0, domain=pml.Domain.Q_P, vertex_capacity=64
):
  opt = pml.optimizers.sgd(
      learning_rate=learning_rate,
      key=0,
      rules=_rules(domain),
      momentum=beta,
      vertex_capacity=vertex_capacity,
  )
  _OPT_ARGS[id(opt)] = (
      'momentum',
      beta,
      None,
      domain,
      1e-8,
      vertex_capacity,
      None,
      learning_rate,
  )
  return opt


@functools.cache
def _adam_opt(
    b1,
    b2,
    learning_rate=1.0,
    domain=pml.Domain.Q_P,
    eps=1e-8,
    vertex_capacity=64,
    second_moment='paired',
):
  opt = pml.optimizers.adam(
      learning_rate=learning_rate,
      key=0,
      rules=_rules(domain),
      b1=b1,
      b2=b2,
      eps=eps,
      vertex_capacity=vertex_capacity,
      second_moment=second_moment,
  )
  _OPT_ARGS[id(opt)] = (
      'adam',
      b1,
      b2,
      domain,
      eps,
      vertex_capacity,
      second_moment,
      learning_rate,
  )
  return opt


@functools.cache
def _jitted_lr(kind, b1, b2, domain, eps, vertex_capacity, second_moment):
  # Share one compiled update across scalar float learning rates.
  def fn(slopes, state, params, lr):
    if kind == 'momentum':
      opt = pml.optimizers.sgd(
          learning_rate=lr,
          key=0,
          rules=_rules(domain),
          momentum=b1,
          vertex_capacity=vertex_capacity,
      )
    else:
      opt = pml.optimizers.adam(
          learning_rate=lr,
          key=0,
          rules=_rules(domain),
          b1=b1,
          b2=b2,
          eps=eps,
          vertex_capacity=vertex_capacity,
          second_moment=second_moment,
      )
    return opt.update(slopes, state, params)

  return jax.jit(fn)


@functools.cache
def _jitted(opt):
  spec = _OPT_ARGS.get(id(opt))
  if spec is not None:
    kind, b1, b2, domain, eps, cap, sm, lr = spec
    fn = _jitted_lr(kind, b1, b2, domain, eps, cap, sm)
    lr_arr = jnp.asarray(lr, jnp.float32)
    return lambda slopes, state, params: fn(slopes, state, params, lr_arr)
  return jax.jit(opt.update)


@functools.cache
def _jitted_repeat_paired_adam(b1, b2, learning_rate, vertex_capacity):
  opt = _adam_opt(
      b1,
      b2,
      learning_rate=learning_rate,
      vertex_capacity=vertex_capacity,
      second_moment='paired',
  )

  def run(slopes, state, params, n_steps):
    def body(_, cur_state):
      return opt.update(slopes, cur_state, params)[1]

    return jax.lax.fori_loop(0, n_steps, body, state)

  return jax.jit(run)


@functools.cache
def _apply_jit():
  return jax.jit(pml.optimizers.apply_updates)


@functools.cache
def _direct_value_and_grad():
  def loss_fn(params, x, y):
    return pml.losses.direct_loss(x @ params, y).mean()

  return jax.jit(pml.value_and_grad(loss_fn))


def _params(log_radii, centers=None, p=P):
  log_radii = list(log_radii)
  if centers is None:
    centers = [0] * len(log_radii)
  return pml.array(centers, p=p, log_radius=log_radii)


def _vertex_row(parent, children, vertex_down=None, p=P):
  """Vertex slopes; one example unless `vertex_down` says otherwise."""
  if vertex_down is None:
    vertex_down = min(children)
  return [*children, parent], [True] * (p + 1), vertex_down


def _edge_row(parent, inward, p=P):
  return (
      [inward, *([0.0] * (p - 1)), parent],
      [
          True,
          *([False] * (p - 1)),
          True,
      ],
      0.0,
  )


def _slopes(rows, groups=None, margins=None):
  values = jnp.asarray([r[0] for r in rows], jnp.float32)
  if margins is None:
    margins = jnp.zeros_like(values)
  if groups is None:
    groups = list(range(len(rows)))
  return pml.Slopes(
      values=values,
      available=jnp.asarray([r[1] for r in rows], bool),
      margins=jnp.asarray(margins, jnp.float32),
      groups=jnp.asarray(groups, jnp.int32),
      vertex_down=jnp.asarray([r[2] for r in rows], jnp.float32),
  )


class _Run:
  """An optimizer with its update jitted once per test."""

  def __init__(self, opt, params):
    self.opt = opt
    self.update = _jitted(opt)
    self.state = opt.init(params)

  def visit(self, params, *rows, state=None, groups=None, margins=None):
    """Updates from `state` (default: the current one) and keeps the result."""
    state = self.state if state is None else state
    updates, self.state = self.update(
        _slopes(rows, groups=groups, margins=margins), state, params
    )
    return updates, self.state


def _ray(updates, i=0):
  return int(updates.ray[i])


def _speed(updates, i=0):
  return float(updates.speed[i])


def _with_history(state, i=0, **fields):
  h = state.history
  new = {k: getattr(h, k).at[i].set(v) for k, v in fields.items()}
  return dataclasses.replace(state, history=dataclasses.replace(h, **new))


def _converged(state, up=0.0, down=0.0, tick=1000, i=0):
  """Carried averages fed on every update for a long time (weight 1)."""
  return _with_history(
      state, i=i, tick=tick, up=up, up_weight=1.0, down=down, down_weight=1.0
  )


def _slot(state, level, unit=0, valuation=0, i=0):
  h = state.history
  match = np.asarray(
      h.occupied[i]
      & (h.level[i] == level)
      & (h.unit[i] == unit)
      & (h.valuation[i] == valuation)
  )
  assert match.sum() == 1, match.sum()
  return int(np.argmax(match))


def _excess_means(state, slot, i=0):
  h = state.history
  return [
      round(float(v) / float(h.weight[i, slot]), 5) for v in h.excess[i, slot]
  ]


def _down_mean(state, i=0):
  h = state.history
  return float(h.down[i]) / float(h.down_weight[i])


def _estimate(state, q, i=0):
  return float(state.last_selection.estimates[i, q])


def _candidates(state, i=0):
  return set(np.flatnonzero(np.asarray(state.last_selection.candidates[i])))


def _assert_trees_equal(test, a, b):
  def data(x):
    if jax.dtypes.issubdtype(x.dtype, jax.dtypes.prng_key):
      return np.asarray(jax.random.key_data(x))
    return np.asarray(x)

  la, ta = jax.tree_util.tree_flatten(a)
  lb, tb = jax.tree_util.tree_flatten(b)
  test.assertEqual(ta, tb)
  for x, y in zip(la, lb):
    np.testing.assert_array_equal(data(x), data(y))


def _slot_fields(state, slot, i=0):
  h = state.history
  return [
      np.asarray(getattr(h, name)[i, slot])
      for name in (
          'occupied',
          'level',
          'unit',
          'valuation',
          'visited',
          'weight',
          'local_down',
          'local_down_margin',
          'excess',
          'excess_margin',
      )
  ]


class MomentumRuleTest(parameterized.TestCase):
  """Momentum rule cases (beta = 1/2 unless noted)."""

  def test_theory_table_two_visits_at_one_vertex(self):
    # Slopes (2; 2, 2, 2) then (2; -1, 2, 2) at mu = 1/2: both stays.
    params = _params([-1.0])
    run = _Run(_momentum_opt(0.5), params)
    updates, state = run.visit(params, _vertex_row(2, (2, 2, 2)))
    self.assertEqual(_ray(updates), STAY)
    self.assertAlmostEqual(_estimate(state, PARENT), 1.0)  # (1 - mu) * 2
    self.assertEqual(
        (
            float(state.history.up[0]),
            float(state.history.down[0]),
        ),
        (1.0, 1.0),
    )
    slot = _slot(state, 1)
    self.assertEqual(_excess_means(state, slot), [0.0, 0.0, 0.0])
    updates, state = run.visit(params, _vertex_row(2, (-1, 2, 2)))
    self.assertAlmostEqual(_estimate(state, PARENT), 1.5)  # (1 - mu^2) * 2
    self.assertNotIn(0, _candidates(state))
    self.assertAlmostEqual(_estimate(state, 1), 1.5)  # (1 - mu^2) * (0 + 2)
    self.assertEqual(_ray(updates), STAY)

  def test_child_needs_its_own_negative_observed_slope(self):
    params = _params([-1.0])
    run = _Run(_momentum_opt(0.5), params)
    updates, state = run.visit(params, _vertex_row(3, (-2, 1, 1)))
    self.assertEqual(_ray(updates), 0)
    self.assertAlmostEqual(_speed(updates), 1.0)  # (1 - mu) * 2
    self.assertEqual(_candidates(state), {PARENT, 0})
    self.assertNotEqual(_candidates(state), {PARENT, 0, 1, 2})

  # (label, parent slope, child slopes, down-slope, excess means, selected)
  @parameterized.parameters(
      ('attains alone', 0.5, (-0.5, 0.5, 0.5), -0.5, [0.0, 1.0, 1.0], 0),
      ('contribution tie', 0.5, (0.0, 0.0, 0.0), 0.0, [0.0, 0.0, 0.0], STAY),
      (
          'descent is upward',
          -0.5,
          (0.5, 0.0, 0.0),
          0.0,
          [0.5, 0.0, 0.0],
          PARENT,
      ),
  )
  def test_vertex_reads_the_down_slope_as_the_common_part(
      self, label, parent, children, down, excess, selected
  ):
    params = _params([-1.0])
    run = _Run(_momentum_opt(0.5), params)
    updates, state = run.visit(params, _vertex_row(parent, children))
    self.assertAlmostEqual(_down_mean(state), down, msg=label)
    self.assertEqual(_excess_means(state, _slot(state, 1)), excess, label)
    self.assertEqual(_ray(updates), selected, label)
    self.assertEqual(
        _candidates(state) - {PARENT}, {0} if selected == 0 else set(), label
    )

  def test_vertex_down_slope_is_the_mean_of_per_example_minima(self):
    params = _params([-1.0])
    run = _Run(_momentum_opt(0.5), params)
    _, state = run.visit(params, _vertex_row(1, (0, 0, 1), vertex_down=-1.0))
    self.assertAlmostEqual(_down_mean(state), -1.0)
    self.assertNotAlmostEqual(_down_mean(state), 0.0)
    self.assertEqual(_excess_means(state, _slot(state, 1)), [1.0, 1.0, 2.0])

  def test_root_without_a_parent_ray_reads_the_common_part(self):
    params = _params([0.0])
    run = _Run(_momentum_opt(0.5, domain=pml.Domain.Z_P), params)
    updates, state = run.visit(params, _vertex_row(7, (-1, 0, 0)))
    self.assertNotIn(PARENT, _candidates(state))
    self.assertEqual(float(state.history.up_weight[0]), 0.0)
    self.assertAlmostEqual(_down_mean(state), -1.0)
    self.assertEqual(_excess_means(state, _slot(state, 0)), [0.0, 1.0, 1.0])
    self.assertEqual(_ray(updates), 0)
    self.assertAlmostEqual(_speed(updates), 0.5)

  def test_downward_history_with_flat_children_stays_and_decays(self):
    params = _params([-1.0])
    run = _Run(_momentum_opt(0.5), params)
    state = _converged(run.state, down=-0.8)
    updates, state = run.visit(params, _vertex_row(0, (0, 0, 0)), state=state)
    self.assertEqual(_ray(updates), STAY)
    self.assertAlmostEqual(_estimate(state, 0), -0.4, places=6)
    self.assertNotIn(0, _candidates(state))
    self.assertAlmostEqual(_down_mean(state), -0.4, places=6)

  def test_downward_history_amplifies_an_evidenced_child_only(self):
    params = _params([-1.0])
    run = _Run(_momentum_opt(0.5), params)
    state = _converged(run.state, down=-0.8)
    updates, state = run.visit(params, _vertex_row(0, (-1, 0, 0)), state=state)
    self.assertEqual(_ray(updates), 0)
    self.assertAlmostEqual(_speed(updates), 0.9, places=6)
    self.assertEqual(_candidates(state), {PARENT, 0})

  def test_upward_history_continues_to_the_parent_never_a_sibling(self):
    params = _params([-1.0])
    run = _Run(_momentum_opt(0.5), params)
    state = _converged(run.state, up=-0.8)
    updates, state = run.visit(params, _vertex_row(0, (0, 0, 0)), state=state)
    self.assertEqual(_ray(updates), PARENT)
    self.assertAlmostEqual(_speed(updates), 0.4, places=6)
    self.assertAlmostEqual(_estimate(state, 1), 0.0)
    self.assertNotIn(1, _candidates(state))

  def test_reversal_needs_strong_fresh_evidence(self):
    params = _params([-1.0])
    run = _Run(_momentum_opt(0.5), params)
    history = _converged(run.state, up=-0.8)
    weak, state = run.visit(params, _vertex_row(0, (-0.5, 0, 0)), state=history)
    self.assertAlmostEqual(float(state.last_selection.speeds[0, 0]), 0.25)
    self.assertEqual(_ray(weak), PARENT)
    strong, _ = run.visit(params, _vertex_row(0, (-3, 0, 0)), state=history)
    self.assertEqual(_ray(strong), 0)

  def test_consecutive_sampling_scores_the_papers_recurrence(self):
    rng = np.random.default_rng(2)
    mu = 0.9
    params = _params([-1.5])
    plain = _Run(_momentum_opt(mu), params)
    adaptive = _Run(_adam_opt(mu, 0.999), params)
    m_up = m_down = 0.0
    for n in range(1, 25):
      up, down = (float(np.float32(x)) for x in rng.normal(size=2))
      m_up = mu * m_up + (1 - mu) * up
      m_down = mu * m_down + (1 - mu) * down
      _, p_state = plain.visit(params, _edge_row(up, down))
      _, a_state = adaptive.visit(params, _edge_row(up, down))
      self.assertAlmostEqual(_estimate(p_state, PARENT), m_up, places=5)
      self.assertAlmostEqual(_estimate(p_state, INWARD), m_down, places=5)
      self.assertAlmostEqual(
          _estimate(a_state, PARENT), m_up / (1 - mu**n), places=5
      )
      self.assertAlmostEqual(
          _estimate(a_state, INWARD), m_down / (1 - mu**n), places=5
      )

  def test_edge_is_ordinary_momentum_including_stays(self):
    params = _params([-1.5])
    run = _Run(_momentum_opt(0.9), params)
    state = _converged(run.state, up=-0.8, down=0.8)
    for n in range(1, 13):
      updates, state = run.visit(params, _edge_row(0.5, -0.5), state=state)
      expected = 0.9**n * 0.8 - 0.5 * (1 - 0.9**n)
      self.assertAlmostEqual(float(state.history.down[0]), expected, places=6)
      self.assertAlmostEqual(float(state.history.up[0]), -expected, places=6)
      self.assertEqual(_ray(updates), PARENT if expected > 0 else INWARD)
      self.assertFalse(np.any(state.history.occupied))
    mild, _ = run.visit(params, _edge_row(0.5, 0.5), state=state)
    self.assertEqual(_ray(mild), INWARD)
    uphill, after = run.visit(params, _edge_row(5, 5), state=state)
    self.assertEqual(_ray(uphill), STAY)
    self.assertAlmostEqual(
        float(after.history.up[0]),
        0.9 * float(state.history.up[0]) + 0.1 * 5,
        places=6,
    )
    self.assertAlmostEqual(
        float(after.history.down[0]),
        0.9 * float(state.history.down[0]) + 0.1 * 5,
        places=6,
    )

  def test_zero_decay_is_plain_descent(self):
    rng = np.random.default_rng(3)
    params = _params([-1.0])
    run = _Run(_momentum_opt(0.0), params)
    for _ in range(50):
      slopes = [float(np.float32(x)) for x in rng.normal(size=4)]
      history = _with_history(
          run.state,
          tick=7,
          up=rng.normal(),
          up_weight=0.4,
          down=rng.normal(),
          down_weight=0.4,
      )
      h = history.history
      history = dataclasses.replace(
          history,
          history=dataclasses.replace(
              h,
              occupied=h.occupied.at[0, 0].set(True),
              level=h.level.at[0, 0].set(1),
              visited=h.visited.at[0, 0].set(5),
              weight=h.weight.at[0, 0].set(0.3),
              local_down=h.local_down.at[0, 0].set(rng.normal()),
              excess=h.excess.at[0, 0, 0].set(abs(rng.normal())),
          ),
      )
      updates, _ = run.visit(
          params, _vertex_row(slopes[0], slopes[1:]), state=history
      )
      negatives = {q: -s for q, s in zip((PARENT, 0, 1, 2), slopes) if s < 0}
      if negatives:
        best = max(negatives.values())
        self.assertIn(
            _ray(updates), [q for q, s in negatives.items() if s == best]
        )
        self.assertAlmostEqual(_speed(updates), best, places=5)
      else:
        self.assertEqual(_ray(updates), STAY)

  def test_excess_stays_at_the_vertex_and_survives_departure(self):
    params = _params([-1.0])
    run = _Run(_momentum_opt(0.5), params)
    first, state = run.visit(params, _vertex_row(0, (-2, -1, 0)))
    self.assertEqual(_ray(first), 0)
    slot = _slot(state, 1)
    self.assertAlmostEqual(_down_mean(state), -2.0)
    h = state.history
    self.assertAlmostEqual(float(h.local_down[0, slot] / h.weight[0, slot]), -2)
    self.assertEqual(_excess_means(state, slot), [0.0, 1.0, 2.0])
    stored = _slot_fields(state, slot)
    below = _params([-2.0])
    away, state = run.visit(below, _vertex_row(-3, (0, 0, 0)))
    self.assertEqual(_ray(away), PARENT)
    for x, y in zip(_slot_fields(state, slot), stored):
      np.testing.assert_array_equal(x, y)
    back, state = run.visit(params, _vertex_row(0, (0, 0, 0)))
    self.assertIn(1, _candidates(state))
    h = state.history
    self.assertAlmostEqual(
        float(h.local_down[0, slot] / h.weight[0, slot]), -0.25 / 0.625
    )
    self.assertAlmostEqual(
        float(h.excess[0, slot, 1] / h.weight[0, slot]), 0.125 / 0.625
    )
    self.assertEqual(_ray(back), PARENT)

  def test_unselected_history_is_untouched(self):
    params = _params([-1.0, -1.0])
    run = _Run(_momentum_opt(0.5), params)
    before = run.state.history
    _, state = run.visit(
        params,
        _vertex_row(1, (-1, 0, 2)),
        _vertex_row(1, (-1, 0, 2)),
        groups=[0, 0],
    )
    selected = np.asarray(state.last_selection.selected)
    self.assertEqual(selected.sum(), 1)
    other = int(np.argmin(selected))
    _assert_trees_equal(
        self,
        jax.tree_util.tree_map(lambda x: x[other], state.history),
        jax.tree_util.tree_map(lambda x: x[other], before),
    )
    self.assertEqual(int(state.history.tick[1 - other]), 1)

  def test_lazy_decay_matches_the_eager_reference(self):
    rng = np.random.default_rng(11)
    mu = 0.9
    states = [_params([-1.0], [0]), _params([-1.0], [1])]
    run = _Run(_momentum_opt(mu), states[0])
    ref = {}
    for _ in range(60):
      which = int(rng.integers(0, 2))
      slopes = [float(np.float32(x)) for x in rng.normal(size=4)]
      _, state = run.visit(states[which], _vertex_row(slopes[0], slopes[1:]))
      for entry in ref.values():
        entry[0] *= mu
        entry[1] *= mu
        entry[2] = [v * mu for v in entry[2]]
      down = min(slopes[1:])
      entry = ref.setdefault(which, [0.0, 0.0, [0.0, 0.0, 0.0]])
      entry[0] += 1 - mu
      entry[1] += (1 - mu) * down
      entry[2] = [
          v + (1 - mu) * (s - down) for v, s in zip(entry[2], slopes[1:])
      ]
    h = state.history
    tick = int(h.tick[0])
    for center, (weight, local, excess) in ref.items():
      slot = _slot(state, 1, unit=center)
      decay = mu ** (tick - int(h.visited[0, slot]))
      decayed = float(h.weight[0, slot]) * decay
      self.assertAlmostEqual(decayed, weight, places=5)
      self.assertAlmostEqual(
          float(h.local_down[0, slot]) / float(h.weight[0, slot]),
          local / weight,
          places=5,
      )
      for d in range(P):
        self.assertAlmostEqual(
            float(h.excess[0, slot, d]) / float(h.weight[0, slot]),
            excess[d] / weight,
            places=5,
        )

  def test_first_visit_composes_carried_and_stored_parts_by_weight(self):
    params = _params([-1.0])
    run = _Run(_momentum_opt(0.9), params)
    state = _converged(run.state, up=-0.45, down=-0.5)
    updates, state = run.visit(
        params, _vertex_row(-0.45, (-0.5, -0.4, 0.3)), state=state
    )
    speeds = state.last_selection.speeds[0]
    self.assertLess(float(speeds[1]), float(speeds[PARENT]))
    self.assertLess(float(speeds[PARENT]), float(speeds[0]))
    self.assertAlmostEqual(_estimate(state, 1), -0.4, places=6)
    self.assertEqual(_ray(updates), 0)

  def test_a_fresh_vertex_scores_the_full_local_excess(self):
    params = _params([-1.0])
    run = _Run(_momentum_opt(0.9), params)
    history = _converged(run.state, up=-0.45, down=0.45)
    updates, state = run.visit(
        params, _vertex_row(-0.45, (-0.5, -0.4, 0.3)), state=history
    )
    self.assertAlmostEqual(_estimate(state, 0), 0.355, places=6)
    self.assertAlmostEqual(_estimate(state, 1), 0.355 + 0.1, places=6)
    self.assertAlmostEqual(_estimate(state, 2), 0.355 + 0.8, places=6)
    self.assertEqual(_ray(updates), PARENT)
    self.assertNotAlmostEqual(_estimate(state, 1), 0.365, places=6)
    strong, state = run.visit(
        params, _vertex_row(-0.45, (-10, -0.4, 0.3)), state=history
    )
    self.assertAlmostEqual(
        float(state.last_selection.speeds[0, 0]), 0.595, places=5
    )
    self.assertAlmostEqual(_estimate(state, 1), -0.595 + 9.6, places=5)
    self.assertEqual(_ray(strong), 0)

  @parameterized.parameters(1, 20)
  def test_return_discounts_the_old_excess_by_elapsed_updates(self, gap):
    params = _params([-1.0], [0])
    elsewhere = _params([-1.0], [1])
    run = _Run(_momentum_opt(0.9), params)
    run.visit(params, _vertex_row(0, (0, 4, 0)))
    for _ in range(gap):
      run.visit(elsewhere, _vertex_row(0, (0, 0, 0)))
    _, state = run.visit(params, _vertex_row(0, (0, 0, 0)))
    elapsed = gap + 1
    expected = 4 * 0.9**elapsed / (0.9**elapsed + 1)
    slot = _slot(state, 1, unit=0)
    h = state.history
    self.assertAlmostEqual(
        float(h.excess[0, slot, 1] / h.weight[0, slot]), expected, places=5
    )

  def test_nothing_is_dropped_above_precision(self):
    params = _params([-1.0])
    run = _Run(_momentum_opt(0.9), params)
    h = run.state.history
    state = dataclasses.replace(
        run.state,
        history=dataclasses.replace(
            h,
            tick=h.tick.at[0].set(1),
            occupied=h.occupied.at[0, 0].set(True),
            level=h.level.at[0, 0].set(5),
            visited=h.visited.at[0, 0].set(1),
            weight=h.weight.at[0, 0].set(1e-6),
            local_down=h.local_down.at[0, 0].set(-1e-6),
            excess=h.excess.at[0, 0, 1].set(1e-6),
        ),
    )
    _, state = run.visit(params, _vertex_row(0, (-1, 0, 0)), state=state)
    self.assertEqual(_slot(state, 5), 0)
    deep = _params([-5.0])
    _, state = run.visit(deep, _vertex_row(0, (0, 0, 0)), state=state)
    self.assertAlmostEqual(
        float(state.history.weight[0, 0]), 1e-6 * 0.81 + 0.1, places=7
    )
    self.assertAlmostEqual(
        float(state.history.excess[0, 0, 1]), 1e-6 * 0.81, places=9
    )

  def test_a_vertex_below_precision_counts_as_unvisited(self):
    params = _params([-1.0])
    run = _Run(_momentum_opt(0.9), params)
    h = run.state.history
    state = dataclasses.replace(
        run.state,
        history=dataclasses.replace(
            h,
            tick=h.tick.at[0].set(1),
            occupied=h.occupied.at[0, 0].set(True),
            level=h.level.at[0, 0].set(1),
            visited=h.visited.at[0, 0].set(1),
            weight=h.weight.at[0, 0].set(1e-20),
            local_down=h.local_down.at[0, 0].set(-1.0),
            excess=h.excess.at[0, 0, 1].set(-1.0),
        ),
    )
    _, state = run.visit(params, _vertex_row(0, (0, 0, 0)), state=state)
    slot = _slot(state, 1)
    self.assertAlmostEqual(float(state.history.weight[0, slot]), 0.1)
    self.assertAlmostEqual(float(state.history.local_down[0, slot]), 0.0)

  def test_capacity_removes_children_inserts_floor_vertex_and_ranks_parent(
      self,
  ):
    # At radius p**-K with a nonzero unit the next digit does not fit.
    # The capacity mask removes the children, the parent is ranked, and the
    # floor vertex is inserted with zero child weight.
    digits = pml.pinfo(P, jnp.int32).digits
    params = pml.array(
        jnp.asarray([1], jnp.int32), p=P, log_radius=[-float(digits)]
    )
    run = _Run(_momentum_opt(0.5), params)
    state = _converged(run.state, up=-0.8, down=-0.6)
    row = ([-1.0, -1.0, -1.0, 0.5], [True] * (P + 1), 0.0)
    updates, state = run.visit(params, row, state=state)
    self.assertEqual(_candidates(state), {PARENT})
    self.assertEqual(_ray(updates), PARENT)
    self.assertAlmostEqual(_speed(updates), 0.15, places=6)  # 0.4 - 0.25
    self.assertAlmostEqual(float(state.history.down[0]), -0.3)
    self.assertAlmostEqual(float(state.history.down_weight[0]), 0.5)
    slot = _slot(state, digits, unit=1, valuation=0)
    self.assertEqual(float(state.history.weight[0, slot]), 0.0)

  def test_stored_vertices_are_keyed_by_the_disk(self):
    start = _params([-1.0])
    run = _Run(_momentum_opt(0.5, learning_rate=8.0), start)
    down2, _ = run.visit(start, _vertex_row(1, (3, 3, -1)))
    self.assertEqual(_ray(down2), 2)
    at6 = _apply_jit()(start, down2)
    self.assertEqual(float(at6.log_radius[0]), -2.0)
    self.assertEqual((int(at6.unit[0]), int(at6.valuation[0])), (2, 1))
    first, state = run.visit(at6, _vertex_row(1, (-1, 3, 3)))
    self.assertEqual(_ray(first), 0)
    slot = _slot(state, 2, unit=2, valuation=1)
    self.assertEqual(_excess_means(state, slot), [0.0, 4.0, 4.0])
    at6_deeper = _apply_jit()(at6, first)
    self.assertEqual(float(at6_deeper.log_radius[0]), -3.0)
    up, state = run.visit(at6_deeper, _vertex_row(-1, (0, 0, 0)))
    self.assertEqual(_ray(up), PARENT)
    back = _apply_jit()(at6_deeper, up)
    self.assertEqual(float(back.log_radius[0]), -2.0)
    other = pml.array([-3], p=P, log_radius=[-2.0])
    for disk in (back, other):
      _, state = run.visit(disk, _vertex_row(0, (0, 0, 0)))
      self.assertEqual(_slot(state, 2, unit=2, valuation=1), slot)
      self.assertEqual(_candidates(state) - {PARENT}, {0})
    self.assertEqual(int(np.sum(state.history.occupied)), 3)

  def test_a_position_within_an_ulp_of_a_vertex_moves_inward_to_it(self):
    params = pml.array([1, 0, 0], p=P, log_radius=[1e-16, -1.0, -1.0])
    run = _Run(_momentum_opt(0.9), params)
    state = _with_history(
        run.state,
        tick=600,
        up=-1.7e-13,
        up_weight=1.0,
        down=-1.5e-12,
        down_weight=1.0,
    )
    flat = _vertex_row(0, (0, 0, 0))
    updates, _ = run.visit(
        params, _edge_row(0.0, 0.0), flat, flat, state=state, groups=[0, 1, 2]
    )
    self.assertEqual(_ray(updates), INWARD)
    moved = _apply_jit()(params, updates)
    self.assertEqual(float(moved.log_radius[0]), 0.0)

  def test_multistep_margins_accumulate_with_positive_beta(self):
    # With beta = 0.5 over two steps on an edge:
    # Step 1: slope = -1e-4, margin = 2e-4 -> estimate = -0.5e-4,
    # estimate_margin = 1e-4 (descent <= margin -> stay).
    # Step 2: slope = -4e-4, margin = 1e-4 -> carried estimate = -0.25e-4 - 2e-4
    # = -2.25e-4, carried margin = 0.5e-4 + 0.5e-4 = 1.0e-4 (descent > margin ->
    # moves inward).
    params = _params([-1.5])
    run = _Run(_momentum_opt(0.5), params)
    u1, s1 = run.visit(
        params, _edge_row(1.0, -1e-4), margins=[[2e-4, 0.0, 0.0, 0.0]]
    )
    self.assertEqual(_ray(u1), STAY)
    u2, _ = run.visit(
        params, _edge_row(1.0, -4e-4), margins=[[1e-4, 0.0, 0.0, 0.0]]
    )
    self.assertEqual(_ray(u2), INWARD)
    # Negative control: a second step with margin 5e-4 still stays.
    u2_stay, _ = run.visit(
        params,
        _edge_row(1.0, -4e-4),
        state=s1,
        margins=[[5e-4, 0.0, 0.0, 0.0]],
    )
    self.assertEqual(_ray(u2_stay), STAY)


class MomentumEdgeCasesTest(absltest.TestCase):
  """Initialization, pytree, stay and capacity cases."""

  def test_init_is_zero_for_every_coordinate(self):
    params = _params([0.0, 0.0])
    state = _momentum_opt(0.9).init(params)
    self.assertEqual(state.history.tick.tolist(), [0, 0])
    self.assertFalse(np.any(state.history.occupied))
    for name in ('up', 'up_weight', 'down', 'down_weight'):
      self.assertEqual(getattr(state.history, name).tolist(), [0.0, 0.0])
    self.assertIsNone(state.history.second)
    self.assertEqual(int(state.eviction_count), 0)

  def test_state_is_a_pytree(self):
    params = pml.array([1, 2], p=P, log_radius=[0.0, -1.0])
    state = _momentum_opt(0.8).init(params)
    self.assertIsInstance(state, _momentum.MomentumState)
    mapped = jax.tree_util.tree_map(lambda x: x, state)
    self.assertEqual(mapped.rules, state.rules)
    self.assertEqual(mapped.vertex_capacity, state.vertex_capacity)
    self.assertEqual(mapped.second_moment, state.second_moment)
    _assert_trees_equal(self, mapped, state)

  def test_stay_then_upward(self):
    params = _params([-1.0])
    run = _Run(_momentum_opt(0.9), params)
    updates, state = run.visit(params, _vertex_row(1.5, (0.5, 0.5, 0.5)))
    self.assertEqual(_ray(updates), STAY)
    self.assertAlmostEqual(float(state.history.up[0]), 0.15)
    updates, _ = run.visit(params, _vertex_row(-2.0, (0.5, 0.5, 0.5)))
    self.assertEqual(_ray(updates), PARENT)

  def test_capacity_blocks_children(self):
    digits = pml.pinfo(P, jnp.int32).digits
    params = pml.array(
        jnp.asarray([1], jnp.int32), p=P, log_radius=[-float(digits)]
    )
    run = _Run(_momentum_opt(0.9), params)
    row = ([-100.0, -11.0, -12.0, 0.5], [True] * (P + 1), 0.0)
    updates, state = run.visit(params, row)
    self.assertEqual(_candidates(state), {PARENT})
    self.assertEqual(_ray(updates), STAY)
    moved = _apply_jit()(params, updates)
    self.assertEqual(float(moved.log_radius[0]), -float(digits))
    # Negative control: one level up, the same slopes choose child 0.
    roomy = pml.array(
        jnp.asarray([1], jnp.int32), p=P, log_radius=[-float(digits) + 1]
    )
    updates, _ = _Run(_momentum_opt(0.9), roomy).visit(roomy, row)
    self.assertEqual(_ray(updates), 0)

  def test_capacity_allows_a_negative_parent(self):
    digits = pml.pinfo(P, jnp.int32).digits
    params = pml.array(
        jnp.asarray([1], jnp.int32), p=P, log_radius=[-float(digits)]
    )
    run = _Run(_momentum_opt(0.9, learning_rate=10.0), params)
    row = ([-100.0] * 3 + [-1.0], [True] * (P + 1), 0.0)
    updates, _ = run.visit(params, row)
    self.assertEqual(_ray(updates), PARENT)
    moved = _apply_jit()(params, updates)
    self.assertEqual(float(moved.log_radius[0]), -float(digits) + 1)


class AdamRuleTest(parameterized.TestCase):
  """Adam second-moment, scaling and tie cases."""

  def _edge(
      self,
      b1=0.5,
      b2=0.5,
      domain=pml.Domain.Q_P,
      second_moment='paired',
      vertex_capacity=64,
  ):
    params = _params([-1.5])
    return params, _Run(
        _adam_opt(
            b1,
            b2,
            learning_rate=0.01,
            domain=domain,
            vertex_capacity=vertex_capacity,
            second_moment=second_moment,
        ),
        params,
    )

  def test_each_radial_direction_uses_its_own_observations(self):
    params, run = self._edge()
    run.visit(params, _edge_row(-1.0, -4.0))
    updates, _ = run.visit(params, _edge_row(-1.0, 4.0))
    self.assertEqual(_ray(updates), PARENT)
    self.assertAlmostEqual(_speed(updates), 1.0 / (1.0 + 1e-8))

  def test_positive_observed_slopes_contribute_to_the_second_moment(self):
    params, run = self._edge(b1=0.0)
    first, _ = run.visit(params, _edge_row(4.0, 2.0))
    self.assertEqual(_ray(first), STAY)
    updates, _ = run.visit(params, _edge_row(-1.0, -1.0))
    self.assertEqual(_ray(updates), INWARD)
    self.assertAlmostEqual(_speed(updates), 1.0 / (math.sqrt(2.0) + 1e-8))

  def test_quadratic_improvement_can_choose_a_slower_direction(self):
    params, run = self._edge(b1=0.0)
    run.visit(params, _edge_row(math.sqrt(160.0), 1.0))
    updates, _ = run.visit(params, _edge_row(-4.0, -1.0))
    self.assertEqual(_ray(updates), PARENT)
    self.assertAlmostEqual(_speed(updates), 4.0 / (8.0 + 1e-8), places=6)

  def test_adaptation_can_change_the_unscaled_direction_choice(self):
    params, run = self._edge(b1=0.0)
    run.visit(params, _edge_row(math.sqrt(29968.0), 1.0))
    updates, _ = run.visit(params, _edge_row(-4.0, -1.0))
    self.assertEqual(_ray(updates), INWARD)
    self.assertAlmostEqual(_speed(updates), 1.0 / (1.0 + 1e-8), places=6)

  @parameterized.named_parameters(
      ('zero_decay', 0, 1),
      ('half', 1, 2),
      ('nine_tenths', 9, 10),
      ('default', 999, 1000),
  )
  def test_explicit_pairing_distribution_across_vertices_and_edges(
      self, numerator, denominator
  ):
    rng = np.random.default_rng(18)
    beta2 = fractions.Fraction(numerator, denominator)
    observations = []
    first = _params([-1.5])
    run = _Run(_adam_opt(0.5, float(beta2), second_moment='paired'), first)
    for tick in range(1, 36):
      vertex = (tick % 3) if tick % 4 else None
      radius = -1.5 if vertex is None else -1.0 - vertex
      params = _params([radius])
      down = int(rng.integers(-7, 3))
      up = int(rng.integers(-4, 5))
      excess = tuple(int(x) for x in rng.integers(0, 7, size=3))
      if vertex is None:
        row = _edge_row(float(up), float(down))
      else:
        row = _vertex_row(
            float(up), tuple(float(down + e) for e in excess), float(down)
        )
      _, state = run.visit(params, row)
      seconds = state.last_selection.second_moments[0]
      observations.append((vertex, down, excess, up))
      weights = [(1 - beta2) * beta2 ** (tick - 1 - j) for j in range(tick)]
      total = sum(weights)

      def close(actual, expected):
        expected = float(expected)
        self.assertAlmostEqual(
            float(actual), expected, delta=2e-5 * max(1.0, abs(expected))
        )

      close(
          seconds[PARENT],
          sum(w * row[3] ** 2 for w, row in zip(weights, observations)) / total,
      )
      if vertex is None:
        close(
            seconds[INWARD],
            sum(w * row[1] ** 2 for w, row in zip(weights, observations))
            / total,
        )
      else:
        local = [j for j, row in enumerate(observations) if row[0] == vertex]
        local_mass = sum(weights[j] for j in local)
        for digit in range(3):
          expected = fractions.Fraction(0)
          for j, (where, d, e, _) in enumerate(observations):
            if where == vertex:
              expected += weights[j] * (d + e[digit]) ** 2 / total
            else:
              for k in local:
                expected += (
                    weights[j]
                    * weights[k]
                    * (d + observations[k][2][digit]) ** 2
                    / (total * local_mass)
                )
          self.assertGreaterEqual(float(seconds[digit]), 0.0)
          close(seconds[digit], expected)

  def test_missing_parent_is_not_a_zero_observation(self):
    root = _params([0.0])
    run = _Run(_adam_opt(0.5, 0.5, domain=pml.Domain.Z_P), root)
    run.visit(root, _vertex_row(200.0, (0.0, 0.0, 0.0), 0.0))
    edge = _params([-1.5])
    updates, state = run.visit(edge, _edge_row(-2.0, 2.0))
    self.assertEqual(float(state.last_selection.second_moments[0, PARENT]), 4.0)
    self.assertAlmostEqual(_speed(updates), 2.0 / (2.0 + 1e-8))

  def test_exact_cancellation_keeps_a_zero_second_moment(self):
    run = _Run(_adam_opt(0.5, 0.9), _params([-1.0]))
    for radius in (-1.0, -1.5, -2.0, -1.0):
      params = _params([radius])
      if radius == -1.5:
        row = _edge_row(0.0, -1e12)
      else:
        row = _vertex_row(0.0, (0.0, 0.0, 0.0), -1e12)
      _, state = run.visit(params, row)
      if radius != -1.5:
        for digit in range(3):
          self.assertEqual(
              float(state.last_selection.second_moments[0, digit]), 0.0
          )

  def test_second_moment_survives_a_long_absence(self):
    vertex = _params([-1.0])
    edge = _params([-1.5])
    run = _Run(_adam_opt(0.5, 0.99), vertex)
    run.visit(vertex, _vertex_row(0.0, (-4.0, -3.0, -2.0), -4.0))
    for _ in range(128):
      run.visit(edge, _edge_row(1.0, -1.0))
    _, state = run.visit(vertex, _vertex_row(0.0, (0.0, 0.0, 0.0), 0.0))
    self.assertGreater(float(state.last_selection.second_moments[0, 0]), 0.0)

  def test_adam_counts_and_scales_on_every_visit_including_stays(self):
    params = _params([-1.0])
    run = _Run(_adam_opt(0.5, 0.5), params)
    stay, state = run.visit(params, _vertex_row(0, (0, 0, 0)))
    self.assertEqual(_ray(stay), STAY)
    self.assertEqual(int(state.history.tick[0]), 1)
    self.assertEqual(float(state.history.second.down.mean[0]), 0.0)
    move, state = run.visit(params, _vertex_row(0, (-2, 0, 0)))
    self.assertEqual(int(state.history.tick[0]), 2)
    self.assertAlmostEqual(
        float(state.last_selection.second_moments[0, 0]),
        2.0 / 0.75,
        places=6,
    )
    self.assertEqual(_ray(move), 0)
    expected = (1.0 / 0.75) / (np.sqrt(2.0 / 0.75) + 1e-8)
    self.assertAlmostEqual(_speed(move), expected, places=6)
    self.assertAlmostEqual(float(state.history.down[0]), -1.0)

  @parameterized.parameters('scalar', 'paired')
  def test_smooth_line_is_bias_corrected_euclidean_adam(self, second_moment):
    params = _params([-0.5])
    run = _Run(_adam_opt(0.5, 0.75, second_moment=second_moment), params)
    m, v = 0.0, 0.0
    for tick, gradient in enumerate((2.0, -1.0, 3.0, -4.0), 1):
      m = 0.5 * m + 0.5 * gradient
      v = 0.75 * v + 0.25 * gradient * gradient
      updates, _ = run.visit(params, _edge_row(gradient, -gradient))
      expected = abs(m / (1.0 - 0.5**tick)) / (
          math.sqrt(v / (1.0 - 0.75**tick)) + 1e-8
      )
      self.assertAlmostEqual(_speed(updates), expected, places=5)
      self.assertEqual(
          _ray(updates), STAY if m == 0 else INWARD if m > 0 else PARENT
      )

  def test_scalar_observes_before_selection_including_stay(self):
    # Scalar second moment observes before selection, including stay steps:
    # tick 1 steepest = 3 -> total = 0.5 * 9 = 4.5, second = 9;
    # tick 2 all positive (stay, steepest = 0) -> total = 2.25,
    # second = 2.25 / (1 - 0.5**2) = 3.0.
    params = _params([-1.0])
    opt = _adam_opt(0.5, 0.5, vertex_capacity=1, second_moment='scalar')
    run = _Run(opt, params)
    self.assertIsInstance(
        run.state.history.second, _momentum.ScalarSecondMoments
    )
    self.assertEqual(run.state.history.second.total.shape, (1,))
    _, s1 = run.visit(params, _vertex_row(1.0, (-3.0, 0.0, 2.0)))
    self.assertAlmostEqual(
        float(s1.last_selection.second_moments[0, 0]), 9.0, places=6
    )
    u2, s2 = run.visit(params, _vertex_row(5.0, (5.0, 5.0, 5.0)))
    self.assertEqual(_ray(u2), STAY)
    self.assertAlmostEqual(
        float(s2.last_selection.second_moments[0, 0]), 3.0, places=6
    )

  @parameterized.parameters('scalar', 'paired')
  def test_adam_matches_ordinary_adam_on_a_smooth_line(self, second_moment):
    rng = np.random.default_rng(7)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    params = _params([-1.5])
    run = _Run(
        _adam_opt(beta1, beta2, eps=eps, second_moment=second_moment), params
    )
    first = second = 0.0
    for n in range(1, 30):
      gradient = float(np.float32(rng.normal()))
      updates, state = run.visit(params, _edge_row(gradient, -gradient))
      first = beta1 * first + (1 - beta1) * gradient
      second = beta2 * second + (1 - beta2) * gradient**2
      mean = first / (1 - beta1**n)
      square = second / (1 - beta2**n)
      seconds = state.last_selection.second_moments[0]
      self.assertAlmostEqual(float(seconds[PARENT]) / square, 1.0, places=5)
      self.assertAlmostEqual(float(seconds[INWARD]) / square, 1.0, places=5)
      self.assertEqual(_ray(updates), PARENT if mean < 0 else INWARD)
      self.assertAlmostEqual(
          _speed(updates) / (abs(mean) / (math.sqrt(square) + eps)),
          1.0,
          places=4,
      )

  def test_moments_and_selection_are_independent_of_step_budget(self):
    rng = np.random.default_rng(5)
    params = _params([-1.0])
    slow = _Run(_adam_opt(0.9, 0.99, learning_rate=0.001), params)
    fast = _Run(_adam_opt(0.9, 0.99, learning_rate=1e6), params)
    for _ in range(30):
      slopes = [float(np.float32(x)) for x in rng.normal(size=4)]
      row = _vertex_row(slopes[0], slopes[1:])
      a, sa = slow.visit(params, row)
      b, sb = fast.visit(params, row)
      _assert_trees_equal(self, sa.history, sb.history)
      _assert_trees_equal(self, sa.last_selection, sb.last_selection)
      self.assertEqual(_ray(a), _ray(b))
      self.assertEqual(_speed(a), _speed(b))

  def test_product_of_smooth_factors_is_vector_adam(self):
    params = _params([-1.5, -1.5])
    beta1, beta2, eta = 0.7, 0.8, 0.001
    run = _Run(_adam_opt(beta1, beta2), params)
    x = np.array([0.5, -0.4])
    first, second = np.zeros(2), np.zeros(2)
    for tick in range(1, 31):
      gradient = (x[0] + 2 * x[1] - 1) * np.array([1.0, 2.0]) + 0.2 * x
      gradient = gradient.astype(np.float32).astype(np.float64)
      first = beta1 * first + (1 - beta1) * gradient
      second = beta2 * second + (1 - beta2) * gradient**2
      expected = -(first / (1 - beta1**tick)) / (
          np.sqrt(second / (1 - beta2**tick)) + 1e-8
      )
      updates, _ = run.visit(
          params,
          _edge_row(gradient[0], -gradient[0]),
          _edge_row(gradient[1], -gradient[1]),
      )
      actual = [
          _speed(updates, i) * (1 if _ray(updates, i) == PARENT else -1)
          for i in range(2)
      ]
      np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)
      x += eta * expected

  def test_group_changes_keep_coordinate_counters(self):
    params = _params([0.0, 0.0])
    run = _Run(_adam_opt(0.9, 0.99), params)
    before = run.state.history
    row = _vertex_row(1.0, (-1.0, 0.0, 0.0))
    _, first = run.visit(params, row, row, groups=[0, 0])
    self.assertEqual(sorted(first.history.tick.tolist()), [0, 1])
    other = int(np.argmin(first.history.tick))
    _assert_trees_equal(
        self,
        jax.tree_util.tree_map(lambda x: x[other], first.history),
        jax.tree_util.tree_map(lambda x: x[other], before),
    )
    _, second = run.visit(params, row, row, groups=[0, 1])
    self.assertEqual(
        second.history.tick.tolist(),
        [t + 1 for t in first.history.tick.tolist()],
    )

  def test_representatives_of_one_disk_share_their_history(self):
    original = _params([-1.0], [0])
    relabeled = _params([-1.0], [3])
    run = _Run(_adam_opt(0.5, 0.9), original)
    row = _vertex_row(2.0, (-4.0, -1.0, 2.0), -4.0)
    _, history = run.visit(original, row)
    same_update, same = run.visit(original, row, state=history)
    other_update, other = run.visit(relabeled, row, state=history)
    _assert_trees_equal(self, same.history, other.history)
    self.assertEqual(_speed(same_update), _speed(other_update))
    self.assertEqual(_ray(same_update), 0)
    self.assertEqual(_ray(other_update), 0)

  def test_moments_are_float32_and_keys_follow_the_unit_dtype(self):
    params = _params([-1.0])
    run = _Run(_adam_opt(0.9, 0.99), params)
    _, state = run.visit(params, _vertex_row(0.3, (-1.7, 0.2, 0.9)))
    for leaf in jax.tree_util.tree_leaves(state.history):
      if jnp.issubdtype(leaf.dtype, jnp.floating):
        self.assertEqual(leaf.dtype, jnp.float32)
    self.assertEqual(state.history.unit.dtype, params.unit.dtype)


class LossLevelTest(absltest.TestCase):
  """Slopes from `pml.value_and_grad` of the direct loss drive the rule."""

  @staticmethod
  def _slopes(params, x, y):
    _, slopes = _direct_value_and_grad()(params, jnp.asarray(x), jnp.asarray(y))
    return slopes

  def test_loss_level_slopes_drive_the_rule(self):
    params = _params([0.0, 0.0])
    opt = _momentum_opt(0.9)
    slopes = self._slopes(params, [[1, 1]], [1])
    np.testing.assert_allclose(
        np.asarray(slopes.values[0]), [0.0, 0.0, 0.0, 0.5], atol=1e-6
    )
    state = opt.init(params)
    for i in range(2):
      state = _converged(state, i=i, down=-0.8)
    updates, state = _jitted(opt)(slopes, state, params)
    i = int(np.argmax(np.asarray(state.last_selection.selected)))
    self.assertEqual(_ray(updates, i), STAY)
    self.assertEqual(_candidates(state, i) - {PARENT}, set())
    self.assertAlmostEqual(_down_mean(state, i), -0.72, places=5)
    self.assertAlmostEqual(_estimate(state, 0, i), -0.72, places=5)
    slopes = self._slopes(params, [[1, 3]], [1])
    updates, _ = _jitted(opt)(slopes, opt.init(params), params)
    self.assertEqual(_ray(updates, 0), 1)
    self.assertAlmostEqual(_speed(updates, 0), 0.05, places=6)

  def test_vertex_then_edge(self):
    params = _params([0.0])
    opt = _momentum_opt(0.9, learning_rate=0.8)
    x, y = [[1]], [2]
    state = opt.init(params)
    updates, state = _jitted(opt)(self._slopes(params, x, y), state, params)
    self.assertEqual(_ray(updates), 2)
    self.assertAlmostEqual(_estimate(state, 2), -0.05, places=6)
    after = _apply_jit()(params, updates)
    self.assertAlmostEqual(
        float(after.log_radius[0]), math.log(0.96) / math.log(3), places=5
    )
    self.assertEqual((int(after.unit[0]), int(after.valuation[0])), (2, 0))
    updates, _ = _jitted(opt)(self._slopes(after, x, y), state, after)
    self.assertEqual(_ray(updates), INWARD)
    deeper = _apply_jit()(after, updates)
    self.assertEqual(int(deeper.unit[0]), 2)
    self.assertLess(float(deeper.log_radius[0]), float(after.log_radius[0]))

  @staticmethod
  def _counting_step(make, traces):
    def step(slopes, state, params, rate):
      traces.append(rate)
      updates, _ = make(rate).update(slopes, state, params)
      return pml.optimizers.apply_updates(params, updates)

    return step

  def test_learning_rate_array_compiles_once(self):
    params = _params([0.0])
    slopes = self._slopes(params, [[1]], [2])
    makers = {
        'momentum': lambda rate: pml.optimizers.sgd(
            learning_rate=rate, key=0, rules=_rules(), momentum=0.9
        ),
        'adam': lambda rate: pml.optimizers.adam(
            learning_rate=rate, key=0, rules=_rules(), b1=0.9, b2=0.999
        ),
    }
    for name, make in makers.items():
      traces = []
      step = self._counting_step(make, traces)
      state = make(1.0).init(params)
      jitted = jax.jit(step)
      results = {}
      for rate in (0.8, 0.4):
        after = jitted(slopes, state, params, jnp.asarray(rate, jnp.float32))
        results[rate] = float(after.log_radius[0])
      self.assertLen(traces, 1, msg=name)
      self.assertNotEqual(results[0.8], results[0.4], msg=name)
      if name == 'momentum':
        for rate, radius in ((0.8, 0.96), (0.4, 0.98)):
          self.assertAlmostEqual(
              results[rate], math.log(radius) / math.log(3), places=5
          )
        traces.clear()
        static = jax.jit(step, static_argnums=3)
        for rate in (0.8, 0.4):
          after = static(slopes, state, params, rate)
          self.assertEqual(float(after.log_radius[0]), results[rate], msg=name)
        self.assertLen(traces, 2, msg=name)

  def test_learning_rate_array_is_checked_when_concrete(self):
    for rate in (0.0, -1.0, float('nan')):
      with self.assertRaises(ValueError):
        pml.optimizers.sgd(
            learning_rate=jnp.asarray(rate, jnp.float32),
            key=0,
            rules=_rules(),
            momentum=0.9,
        )
    for rate in (jnp.asarray([0.5], jnp.float32), jnp.asarray(1, jnp.int32)):
      with self.assertRaises(TypeError):
        pml.optimizers.sgd(
            learning_rate=rate, key=0, rules=_rules(), momentum=0.9
        )


class VertexCapacityTest(parameterized.TestCase):
  """LRU eviction, current-vertex protection, floor visits, and parity."""

  @parameterized.parameters('scalar', 'paired')
  def test_shared_eviction_and_return(self, second_moment):
    # vertex_capacity=1 evicts -1.0 when visiting -2.0, so returning to -1.0
    # starts fresh (weight = 0.5, local_down = -1.5) and increments
    # eviction_count.
    opt = _adam_opt(0.5, 0.75, vertex_capacity=1, second_moment=second_moment)
    run = _Run(opt, _params([-1.0]))
    _, s1 = run.visit(_params([-1.0]), _vertex_row(2.0, (-2.0, -1.0, 3.0)))
    self.assertEqual(int(s1.eviction_count), 0)
    self.assertEqual(int(s1.history.level[0, 0]), 1)

    _, s2 = run.visit(_params([-2.0]), _vertex_row(2.0, (-2.0, -1.0, 3.0)))
    self.assertEqual(int(s2.eviction_count), 1)
    self.assertEqual(int(s2.history.level[0, 0]), 2)

    _, s3 = run.visit(_params([-1.0]), _vertex_row(2.0, (-3.0, 0.0, 1.0)))
    self.assertEqual(int(s3.eviction_count), 2)
    self.assertEqual(int(s3.history.level[0, 0]), 1)
    self.assertAlmostEqual(float(s3.history.weight[0, 0]), 0.5, places=6)
    self.assertAlmostEqual(float(s3.history.local_down[0, 0]), -1.5, places=6)
    if second_moment == 'paired':
      # Re-entering vertex -1.0 starts paired child moments fresh (weight 0.25).
      self.assertAlmostEqual(
          float(s3.history.second.child.weight[0, 0, 0]), 0.25, places=6
      )

  def test_lru_evicts_least_recently_visited_and_protects_current(self):
    # Capacity 2: visit V1 (tick 1), V2 (tick 2), revisit V1 (tick 3), then
    # visit V3 (tick 4) -> V2 (visited=2) is evicted, V1 (visited=3) and V3
    # (visited=4) survive, and eviction_count == 1.
    opt = _momentum_opt(0.5, vertex_capacity=2)
    run = _Run(opt, _params([-1.0]))
    row = _vertex_row(1.0, (-1.0, 0.0, 0.0))
    run.visit(_params([-1.0]), row)
    run.visit(_params([-2.0]), row)
    run.visit(_params([-1.0]), row)
    _, state = run.visit(_params([-3.0]), row)
    self.assertEqual(int(state.eviction_count), 1)
    stored_levels = set(int(x) for x in state.history.level[0])
    self.assertEqual(stored_levels, {1, 3})
    self.assertNotIn(2, stored_levels)

  @parameterized.parameters('momentum', 'scalar', 'paired')
  def test_childless_floor_visit_inserts_and_evicts_previous_vertex(self, kind):
    # Visiting a vertex at dtype capacity (fits == False, no observed children)
    # inserts and protects the floor vertex; at vertex_capacity=1 it evicts the
    # prior vertex so returning starts fresh.
    digits = pml.pinfo(P, jnp.int32).digits
    parent_disk = pml.array(jnp.asarray([1], jnp.int32), p=P, log_radius=[-1.0])
    floor_disk = pml.array(
        jnp.asarray([1], jnp.int32), p=P, log_radius=[-float(digits)]
    )
    if kind == 'momentum':
      opt = _momentum_opt(0.5, vertex_capacity=1)
    else:
      opt = _adam_opt(0.5, 0.75, vertex_capacity=1, second_moment=kind)
    run = _Run(opt, parent_disk)
    # Step 1: visit parent vertex with strong negative child 0.
    _, s1 = run.visit(parent_disk, _vertex_row(1.0, (-4.0, 2.0, 2.0)))
    self.assertEqual(int(s1.eviction_count), 0)
    self.assertEqual(int(s1.history.level[0, 0]), 1)
    # Step 2: visit capacity-floor vertex (children blocked -> childless).
    _, s2 = run.visit(floor_disk, _vertex_row(-1.0, (-10.0, -10.0, -10.0)))
    self.assertEqual(int(s2.eviction_count), 1)
    self.assertEqual(int(s2.history.level[0, 0]), digits)
    self.assertEqual(float(s2.history.weight[0, 0]), 0.0)
    if kind == 'paired':
      # Evicted parent's paired second moments must be cleared.
      self.assertEqual(float(s2.history.second.child.weight[0, 0, 0]), 0.0)
      self.assertEqual(float(s2.history.second.outside.weight[0, 0]), 0.0)
    # Step 3: return to parent vertex -> starts fresh (weight 0.5, not
    # decayed-old + 0.5).
    _, s3 = run.visit(parent_disk, _vertex_row(1.0, (0.0, 0.0, 0.0)))
    self.assertAlmostEqual(float(s3.history.weight[0, 0]), 0.5, places=6)
    self.assertAlmostEqual(float(s3.history.local_down[0, 0]), 0.0, places=6)
    if kind == 'paired':
      self.assertAlmostEqual(
          float(s3.history.second.child.weight[0, 0, 0]), 0.25, places=6
      )

  @parameterized.parameters('scalar', 'paired')
  def test_nonbinding_capacity_matches_larger_capacity_bit_identically(
      self, second_moment
  ):
    # 3 distinct vertices visited under capacity 4 vs capacity 64 give zero
    # evictions and bit-identical speeds, rays, and radial moments.
    small = _Run(
        _adam_opt(0.5, 0.75, vertex_capacity=4, second_moment=second_moment),
        _params([-1.0]),
    )
    large = _Run(
        _adam_opt(0.5, 0.75, vertex_capacity=64, second_moment=second_moment),
        _params([-1.0]),
    )
    row = _vertex_row(2.0, (-2.0, -1.0, 3.0))
    for radius in (-1.0, -2.0, -1.0, -3.0, -2.0):
      ua, sa = small.visit(_params([radius]), row)
      ub, sb = large.visit(_params([radius]), row)
      self.assertEqual(int(sa.eviction_count), 0)
      self.assertEqual(int(sb.eviction_count), 0)
      np.testing.assert_array_equal(ua.ray, ub.ray)
      np.testing.assert_array_equal(ua.speed, ub.speed)
      np.testing.assert_array_equal(
          sa.last_selection.estimates,
          sb.last_selection.estimates,
      )
      np.testing.assert_array_equal(
          sa.last_selection.second_moments,
          sb.last_selection.second_moments,
      )

  def test_momentum_and_scalar_adam_reuse_faded_slot_while_paired_adam_evicts(
      self,
  ):
    params = _params([-1.0])

    def with_faded_slot(run):
      h = run.state.history
      return dataclasses.replace(
          run.state,
          history=dataclasses.replace(
              h,
              tick=h.tick.at[0].set(1),
              occupied=h.occupied.at[0, 0].set(True),
              level=h.level.at[0, 0].set(5),
              visited=h.visited.at[0, 0].set(1),
              weight=h.weight.at[0, 0].set(1e-20),
          ),
      )

    # Momentum and scalar Adam have no per-vertex second-moment table, so a
    # faded slot is reused without counting an eviction.
    for label, opt in (
        ('momentum', _momentum_opt(0.9, vertex_capacity=1)),
        (
            'scalar_adam',
            _adam_opt(0.9, 0.99, vertex_capacity=1, second_moment='scalar'),
        ),
    ):
      with self.subTest(optimizer=label):
        run = _Run(opt, params)
        updates, state = run.visit(
            params, _vertex_row(1, (-1, 0, 0)), state=with_faded_slot(run)
        )
        self.assertEqual(int(state.eviction_count), 0)
        self.assertEqual(_ray(updates), 0)
        _slot(state, 1)

    # Paired Adam retains per-vertex second moments, so replacing the occupied
    # slot counts as an eviction.
    adm = _Run(
        _adam_opt(0.9, 0.99, vertex_capacity=1, second_moment='paired'), params
    )
    updates_a, state_a = adm.visit(
        params, _vertex_row(1, (-1, 0, 0)), state=with_faded_slot(adm)
    )
    self.assertEqual(int(state_a.eviction_count), 1)
    self.assertEqual(_ray(updates_a), 0)


class FourRowBinaryHeadTest(parameterized.TestCase):
  """Regression parity on a 4-row p = 2 binary head (compact and paired)."""

  @staticmethod
  def _four_row_binary_loss():
    # Exact 4-row p = 2 binary classification fixture:
    # x = [[1, 0], [0, 1], [1, 1], [1, 3]], targets = [1, 0, 1, 0],
    # binary head logits = stack([1, x @ w], axis=-1), temperature = 1.0.
    x = jnp.asarray([[1, 0], [0, 1], [1, 1], [1, 3]], dtype=jnp.int32)
    targets = jnp.asarray([1, 0, 1, 0], dtype=jnp.int32)

    def loss_fn(w):
      ones = pml.array(jnp.ones((4,), dtype=jnp.int32), p=2)
      logits = pml.stack([ones, x @ w], axis=-1)
      return pml.losses.softmax_cross_entropy(
          logits, targets, temperature=1.0
      ).mean()

    return jax.jit(pml.value_and_grad(loss_fn))

  @parameterized.named_parameters(
      (
          'practical_adam',
          'adam',
          1,
          'scalar',
          (-0.41503745317459106, 0.3219280540943146),
          (-1.0, 0.5705364346504211),
          (1.5625000742147677e-05, 1.5625000742147677e-05),
          (3.601753996917978e-05, 2.0053819753229618e-05),
      ),
      (
          'paper_adam',
          'adam',
          64,
          'paired',
          (-0.41503745317459106, 0.3219280540943146),
          (-1.0, 0.5705364346504211),
          None,
          None,
      ),
      (
          'practical_momentum',
          'momentum',
          1,
          None,
          (-0.004515481181442738, 0.004501392133533955),
          (-0.013141147792339325, 0.012980771251022816),
          None,
          None,
      ),
      (
          'paper_momentum',
          'momentum',
          64,
          None,
          (-0.004515481181442738, 0.004501392133533955),
          (-0.013141147792339325, 0.012980771251022816),
          None,
          None,
      ),
  )
  def test_four_row_fixture_updates_1_2_resumed_and_3(
      self,
      kind,
      vertex_capacity,
      second_moment,
      lr_step1,
      lr_step2,
      scalar_tot1,
      scalar_tot2,
  ):
    vg = self._four_row_binary_loss()
    rules = pml.optimizers.MovementRules(
        domain=pml.Domain.Q_P,
        upward_vertex=pml.optimizers.Vertex.STOP,
    )
    if kind == 'adam':
      opt = pml.optimizers.adam(
          learning_rate=0.25,
          key=0,
          rules=rules,
          b1=0.9,
          b2=0.999,
          eps=1e-8,
          vertex_capacity=vertex_capacity,
          second_moment=second_moment,
      )
    else:
      opt = pml.optimizers.sgd(
          learning_rate=0.25,
          key=0,
          rules=rules,
          momentum=0.9,
          vertex_capacity=vertex_capacity,
      )

    w0 = pml.array(
        jnp.asarray([0, 0], dtype=jnp.int32),
        log_radius=jnp.zeros((2,), dtype=jnp.float32),
        p=2,
    )
    state0 = opt.init(w0)
    update_fn = jax.jit(opt.update)

    # Update 1: analytic grouping decouples both coordinates into [0, 1].
    _, sl1 = vg(w0)
    np.testing.assert_array_equal(sl1.groups, [0, 1])
    upd1, state1 = update_fn(sl1, state0, w0)
    w1 = _apply_jit()(w0, upd1)
    np.testing.assert_allclose(w1.log_radius, lr_step1, rtol=1e-6, atol=1e-6)
    np.testing.assert_array_equal(w1.unit, [0, 0])
    np.testing.assert_array_equal(w1.valuation, [0, 0])
    np.testing.assert_array_equal(state1.schedule.awaiting, [False, False])
    self.assertEqual(int(state1.eviction_count), 0)
    np.testing.assert_allclose(
        state1.history.down, [-0.0125, 0.0], rtol=1e-6, atol=1e-7
    )
    np.testing.assert_allclose(
        state1.history.up, [0.0125, -0.0125], rtol=1e-6, atol=1e-7
    )
    if scalar_tot1 is not None:
      np.testing.assert_allclose(
          state1.history.second.total,
          scalar_tot1,
          rtol=1e-6,
          atol=1e-10,
      )

    # Update 2 from live state1 and from a resumed copy of (w1, state1).
    resumed_w1 = pml.PArray(
        unit=jnp.asarray(np.asarray(w1.unit)),
        valuation=jnp.asarray(np.asarray(w1.valuation)),
        log_radius=jnp.asarray(np.asarray(w1.log_radius)),
        p=w1.p,
    )
    resumed_state1 = jax.tree_util.tree_map(
        lambda x: x
        if jax.dtypes.issubdtype(x.dtype, jax.dtypes.prng_key)
        else jnp.asarray(np.asarray(x)),
        state1,
    )
    _, sl2 = vg(w1)
    upd2, state2 = update_fn(sl2, state1, w1)
    w2 = _apply_jit()(w1, upd2)

    _, sl2_res = vg(resumed_w1)
    upd2_res, state2_res = update_fn(sl2_res, resumed_state1, resumed_w1)
    w2_res = _apply_jit()(resumed_w1, upd2_res)
    _assert_trees_equal(self, w2, w2_res)
    _assert_trees_equal(self, state2, state2_res)

    np.testing.assert_allclose(w2.log_radius, lr_step2, rtol=1e-6, atol=1e-6)
    np.testing.assert_array_equal(w2.unit, [0, 0])
    np.testing.assert_array_equal(w2.valuation, [0, 0])
    np.testing.assert_array_equal(state2.schedule.awaiting, [False, False])
    self.assertEqual(int(state2.eviction_count), 0)
    if kind == 'adam':
      np.testing.assert_allclose(
          state2.history.down,
          [-0.025535713881254196, 0.0066666672937572],
          rtol=1e-6,
          atol=1e-7,
      )
      np.testing.assert_allclose(
          state2.history.up,
          [0.025535713881254196, -0.017916666343808174],
          rtol=1e-6,
          atol=1e-7,
      )
      if scalar_tot2 is not None:
        np.testing.assert_allclose(
            state2.history.second.total,
            scalar_tot2,
            rtol=1e-6,
            atol=1e-10,
        )
      else:
        np.testing.assert_allclose(
            state2.history.second.down.mean,
            [-0.13393303751945496, 0.033350009471178055],
            rtol=1e-6,
            atol=1e-7,
        )
        np.testing.assert_allclose(
            state2.history.second.up.mean,
            [0.13393303751945496, -0.09581874310970306],
            rtol=1e-6,
            atol=1e-7,
        )
    else:
      np.testing.assert_allclose(
          state2.history.down,
          [-0.023769561201334, 0.012402739375829697],
          rtol=1e-6,
          atol=1e-7,
      )
      np.testing.assert_allclose(
          state2.history.up,
          [0.023769561201334, -0.023652739822864532],
          rtol=1e-6,
          atol=1e-7,
      )

    # Update 3 (Adam): coordinate 0 landed at vertex log_radius = -1.0 in
    # update 2, so update 3 visits a second distinct vertex on coordinate 0 ->
    # capacity-1 evicts (eviction_count == 1), while capacity-64 retains both
    # (eviction_count == 0).
    if kind == 'adam':
      _, sl3 = vg(w2)
      upd3, state3 = update_fn(sl3, state2, w2)
      _ = _apply_jit()(w2, upd3)
      if vertex_capacity == 1:
        self.assertEqual(int(state3.eviction_count), 1)
        self.assertEqual(int(state3.history.level[0, 0]), 1)
      else:
        self.assertEqual(int(state3.eviction_count), 0)
        self.assertEqual(int(jnp.sum(state3.history.occupied[0])), 2)


class TransformationTest(parameterized.TestCase):

  def test_vmap_over_independent_fits_matches_separate_fits(self):
    opt = _adam_opt(0.9, 0.99)
    fits = [
        (_params([-1.0]), _vertex_row(0.5, (-1.0, 0.25, 2.0))),
        (_params([-1.5]), _edge_row(-0.75, 0.75)),
    ]
    singles = [_jitted(opt)(_slopes([row]), opt.init(x), x) for x, row in fits]
    stack = lambda *xs: jax.tree_util.tree_map(lambda *a: jnp.stack(a), *xs)
    params = stack(*[x for x, _ in fits])
    slopes = stack(*[_slopes([row]) for _, row in fits])
    states = stack(*[opt.init(x) for x, _ in fits])
    updates, new_states = jax.jit(jax.vmap(opt.update))(slopes, states, params)
    for idx, (single_updates, single_state) in enumerate(singles):
      _assert_trees_equal(
          self,
          jax.tree_util.tree_map(lambda a, k=idx: a[k], new_states),
          single_state,
      )
      _assert_trees_equal(
          self,
          jax.tree_util.tree_map(lambda a, k=idx: a[k], updates),
          single_updates,
      )
    self.assertEqual(int(updates.ray[0, 0]), 0)
    self.assertEqual(int(updates.ray[1, 0]), PARENT)

  def test_jit_matches_eager(self):
    opt = _momentum_opt(0.5)
    params = _params([-1.0, -1.5])
    slopes = _slopes([_vertex_row(1.0, (-2.0, 1.0, 1.0)), _edge_row(-1.0, 1.0)])
    eager = opt.update(slopes, opt.init(params), params)
    jitted = _jitted(opt)(slopes, opt.init(params), params)
    _assert_trees_equal(self, eager, jitted)

  def test_exact_ties_and_near_zero_margins(self):
    params = _params([-1.0])
    run = _Run(_momentum_opt(0.0), params)
    unequal_row = _vertex_row(-1.0, (-1.0 + 1e-3, 1.0, 1.0))
    margins = [[1e-3, 0.0, 0.0, 1e-3]]
    for _ in range(8):
      updates, state = run.visit(params, unequal_row, margins=margins)
      self.assertEqual(_ray(updates), PARENT)

    run = _Run(_momentum_opt(0.0), params)
    tied_row = _vertex_row(-1.0, (-1.0, 1.0, 1.0))
    picks = []
    for _ in range(8):
      updates, state = run.visit(params, tied_row, margins=margins)
      picks.append(_ray(updates))
    self.assertEqual(picks, [0, 0, PARENT, PARENT, 0, 0, 0, 0])
    np.testing.assert_array_equal(
        np.asarray(state.schedule.step_count),
        np.array([8, 0], dtype=np.uint32),
    )

    four = _params([-1.0, -1.0, -1.0, -1.0])
    opt4 = _momentum_opt(0.0)
    upd4, _ = _jitted(opt4)(_slopes([tied_row] * 4), opt4.init(four), four)
    np.testing.assert_array_equal(
        np.asarray(upd4.ray), np.array([0, PARENT, 0, 0], dtype=np.int32)
    )

  def test_move_gate_uses_the_chosen_tied_ray(self):
    params = _params([-1.0])
    tied_row = _vertex_row(-1.0, (-1.0, 1.0, 1.0))
    control = _Run(_momentum_opt(0.0), params)
    gated = _Run(_momentum_opt(0.0), params)
    picks = []
    for _ in range(8):
      picked = _ray(control.visit(params, tied_row)[0])
      picks.append(picked)
      updates, _ = gated.visit(
          params, tied_row, margins=[[0.0, 0.0, 0.0, 100.0]]
      )
      self.assertEqual(_ray(updates), 0 if picked == 0 else STAY)
    self.assertEqual(set(picks), {0, PARENT})

  def test_adam_move_gate_and_exact_ties(self):
    opt = _adam_opt(0.0, 0.5)
    for params, row_fn in (
        (_params([-1.5]), lambda s: _edge_row(1.0, s)),
        (_params([-1.0]), lambda s: _vertex_row(1.0, (s, 1.0, 1.0))),
    ):
      run = _Run(opt, params)
      updates, _ = run.visit(
          params, row_fn(-2e-3), margins=[[1e-3, 0.0, 0.0, 0.0]]
      )
      self.assertEqual(_ray(updates), 0)
      run = _Run(opt, params)
      updates, _ = run.visit(
          params, row_fn(-0.5e-3), margins=[[1e-3, 0.0, 0.0, 0.0]]
      )
      self.assertEqual(_ray(updates), STAY)

    params = _params([-1.0])
    run = _Run(opt, params)
    unequal_row = _vertex_row(-1.0, (-1.0 + 1e-3, 1.0, 1.0))
    margins = [[1e-3, 0.0, 0.0, 1e-3]]
    for _ in range(8):
      updates, _ = run.visit(params, unequal_row, margins=margins)
      self.assertEqual(_ray(updates), PARENT)

    run = _Run(opt, params)
    tied_row = _vertex_row(-1.0, (-1.0, 1.0, 1.0))
    adam_picks = []
    for _ in range(8):
      updates, _ = run.visit(params, tied_row, margins=margins)
      adam_picks.append(_ray(updates))
    self.assertEqual(adam_picks, [0, 0, PARENT, PARENT, 0, 0, 0, 0])

  def test_out_of_range_int8_vertex_level_does_not_overflow_key(self):
    params = pml.array(jnp.asarray([0], jnp.int8), p=P, log_radius=[200.0])
    opt = _adam_opt(0.5, 0.5)
    state = opt.init(params)
    self.assertEqual(state.history.level.dtype, jnp.int8)
    row = ([0.0, 0.0, 0.0, -1.0], [False, False, False, True], 0.0)
    updates, state = _jitted(opt)(_slopes([row]), state, params)
    self.assertEqual(_ray(updates), PARENT)
    self.assertEqual(int(state.history.level[0, 0]), 0)

  def test_mismatched_policy_state_or_params_raises(self):
    params = _params([-1.0])
    plain = pml.optimizers.sgd(learning_rate=1.0, key=0, rules=_rules())
    mom = _momentum_opt(0.5, vertex_capacity=2)
    adm_scalar = _adam_opt(0.5, 0.9, vertex_capacity=2, second_moment='scalar')
    adm_paired = _adam_opt(0.5, 0.9, vertex_capacity=2, second_moment='paired')
    adm_cap4 = _adam_opt(0.5, 0.9, vertex_capacity=4, second_moment='scalar')
    slopes = _slopes([_vertex_row(1.0, (-1.0, 0.0, 0.0))])
    # Cross-optimizer and cross-policy mismatches.
    with self.assertRaises(TypeError):
      plain.update(slopes, adm_scalar.init(params), params)
    with self.assertRaises(TypeError):
      plain.update(slopes, mom.init(params), params)
    with self.assertRaises(TypeError):
      adm_scalar.update(slopes, plain.init(params), params)
    with self.assertRaises(TypeError):
      mom.update(slopes, plain.init(params), params)
    with self.assertRaises(ValueError):
      adm_scalar.update(slopes, mom.init(params), params)
    with self.assertRaises(ValueError):
      mom.update(slopes, adm_scalar.init(params), params)
    with self.assertRaises(ValueError):
      adm_paired.update(slopes, mom.init(params), params)
    with self.assertRaises(ValueError):
      mom.update(slopes, adm_paired.init(params), params)
    with self.assertRaises(ValueError):
      adm_scalar.update(slopes, adm_paired.init(params), params)
    with self.assertRaises(ValueError):
      adm_paired.update(slopes, adm_scalar.init(params), params)
    with self.assertRaises(ValueError):
      adm_cap4.update(slopes, adm_scalar.init(params), params)
    # Parameter count and prime mismatches.
    with self.assertRaises(ValueError):
      two = _params([-1.0, -1.0])
      mom.update(
          _slopes([_vertex_row(1.0, (-1.0, 0.0, 0.0))] * 2),
          mom.init(params),
          two,
      )
    with self.assertRaises(ValueError):
      p5 = pml.array([0], p=5, log_radius=[-1.0])
      mom.update(
          _slopes([([0.0] * 6, [True] * 6, 0.0)]),
          mom.init(params),
          p5,
      )

  def test_second_moment_enum_matches_string(self):
    params = _params([-1.0])
    slopes = _slopes([_vertex_row(1.0, (-2.0, 0.5, 1.0))])
    for enum_val, str_val in (
        (pml.optimizers.SecondMoment.SCALAR, 'scalar'),
        (pml.optimizers.SecondMoment.PAIRED, 'paired'),
    ):
      with self.subTest(second_moment=str_val):
        opt_enum = pml.optimizers.adam(
            learning_rate=0.5,
            key=0,
            rules=_rules(),
            b1=0.5,
            b2=0.75,
            vertex_capacity=2,
            second_moment=enum_val,
        )
        opt_str = pml.optimizers.adam(
            learning_rate=0.5,
            key=0,
            rules=_rules(),
            b1=0.5,
            b2=0.75,
            vertex_capacity=2,
            second_moment=str_val,
        )
        s_enum = opt_enum.init(params)
        s_str = opt_str.init(params)
        self.assertIs(s_enum.second_moment, enum_val)
        self.assertIs(s_str.second_moment, enum_val)
        self.assertEqual(s_enum.second_moment, str_val)
        u_enum, ns_enum = opt_enum.update(slopes, s_enum, params)
        u_str, ns_str = opt_str.update(slopes, s_str, params)
        _assert_trees_equal(self, u_enum, u_str)
        _assert_trees_equal(self, ns_enum, ns_str)
    # Negative controls: distinct members, and non-str / None rejected.
    self.assertNotEqual(
        pml.optimizers.SecondMoment.SCALAR, pml.optimizers.SecondMoment.PAIRED
    )
    for bad in (None, True, 0.999, 'unknown'):
      with self.assertRaises((TypeError, ValueError)):
        pml.optimizers.adam(
            learning_rate=1.0,
            key=0,
            rules=_rules(),
            second_moment=bad,  # pyrefly: ignore[bad-argument-type]
        )

  @parameterized.parameters(
      dict(beta=1.0),
      dict(beta=-0.1),
      dict(beta=True),
  )
  def test_invalid_beta_raises(self, beta):
    with self.assertRaises((TypeError, ValueError)):
      _momentum_opt(beta)

  @parameterized.parameters(
      dict(kwargs=dict(b2=1.0)),
      dict(kwargs=dict(b2=-0.1)),
      dict(kwargs=dict(eps=0.0)),
      dict(kwargs=dict(eps=-1e-8)),
      dict(kwargs=dict(eps=1e-50)),
      dict(kwargs=dict(eps=1e40)),
      dict(kwargs=dict(vertex_capacity=0)),
      dict(kwargs=dict(vertex_capacity=-1)),
      dict(kwargs=dict(vertex_capacity=True)),
      dict(kwargs=dict(vertex_capacity=None)),
      dict(kwargs=dict(second_moment='componentwise')),
      dict(kwargs=dict(second_moment='independent')),
      dict(kwargs=dict(second_moment=0.999)),
  )
  def test_invalid_adam_args_raise(self, kwargs):
    with self.assertRaises((TypeError, ValueError)):
      pml.optimizers.adam(learning_rate=1.0, key=0, rules=_rules(), **kwargs)

  def test_missing_vertex_down_raises(self):
    params = _params([-1.0])
    opt = _momentum_opt(0.5)
    slopes = dataclasses.replace(
        _slopes([_vertex_row(1, (0, 0, 0))]), vertex_down=None
    )
    with self.assertRaises(ValueError):
      opt.update(slopes, opt.init(params), params)

  @parameterized.parameters('momentum', 'scalar', 'paired')
  def test_mismatched_rules_groups_or_leaf_shapes_raise(self, kind):
    if kind == 'momentum':
      opt = _momentum_opt(0.9)
    else:
      opt = _adam_opt(0.9, 0.999, second_moment=kind)
    one = _params([-1.0])
    two = _params([-1.0, -1.0])
    valid_slopes = _slopes([_vertex_row(1.0, (-1.0, 0.0, 0.0))])
    two_slopes = _slopes([_vertex_row(1.0, (-1.0, 0.0, 0.0))] * 2)

    # Positive control: matching inputs succeed (reuses cached jit).
    for update_fn in (opt.update, _jitted(opt)):
      upd, _ = update_fn(valid_slopes, opt.init(one), one)
      self.assertEqual(upd.ray.shape, (1,))

    for update_fn in (opt.update, jax.jit(opt.update)):
      # Invalid rules on state.
      bad_rules_state = dataclasses.replace(opt.init(one), rules=None)
      with self.assertRaises(TypeError):
        update_fn(valid_slopes, bad_rules_state, one)

      # Mismatched groups shapes.
      for bad_groups in (
          jnp.zeros((2,), jnp.int32),
          jnp.zeros((), jnp.int32),
          jnp.zeros((1, 1), jnp.int32),
      ):
        with self.assertRaisesRegex(ValueError, 'groups'):
          update_fn(
              dataclasses.replace(valid_slopes, groups=bad_groups),
              opt.init(one),
              one,
          )

      # Coordinate count mismatch under eager and jit.
      with self.assertRaisesRegex(ValueError, 'coordinates'):
        update_fn(two_slopes, opt.init(one), two)
      with self.assertRaisesRegex(ValueError, 'coordinates'):
        update_fn(valid_slopes, opt.init(two), one)

      # Mismatched slopes leaf shape / direction-axis width.
      for bad_shape in ((2, 4), (1, 6), (2, 6)):
        bad_leaf_slopes = pml.Slopes(
            values=-jnp.ones(bad_shape, jnp.float32),
            available=jnp.ones(bad_shape, bool),
            margins=jnp.zeros(bad_shape, jnp.float32),
            groups=jnp.zeros((1,), jnp.int32),
            vertex_down=-jnp.ones((1,), jnp.float32),
        )
        with self.assertRaisesRegex(ValueError, 'shape'):
          update_fn(bad_leaf_slopes, opt.init(one), one)

      # Mismatched vertex_down leaf shape.
      bad_vd_slopes = dataclasses.replace(
          valid_slopes, vertex_down=-jnp.ones((2,), jnp.float32)
      )
      with self.assertRaisesRegex(ValueError, 'vertex_down'):
        update_fn(bad_vd_slopes, opt.init(one), one)

      # Mixed primes across PArray leaves.
      mixed_params = {
          'a': pml.array([0], p=3, log_radius=[-1.0]),
          'b': pml.array([0], p=5, log_radius=[-1.0]),
      }
      mixed_slopes = pml.Slopes(
          values={'a': -jnp.ones((1, 4)), 'b': -jnp.ones((1, 6))},
          available={'a': jnp.ones((1, 4), bool), 'b': jnp.ones((1, 6), bool)},
          margins={'a': jnp.zeros((1, 4)), 'b': jnp.zeros((1, 6))},
          groups=jnp.arange(2, dtype=jnp.int32),
          vertex_down={'a': -jnp.ones((1,)), 'b': -jnp.ones((1,))},
      )
      with self.assertRaisesRegex(ValueError, 'prime'):
        update_fn(mixed_slopes, opt.init(two), mixed_params)


def _nonfinite_opt(kind, domain=pml.Domain.Q_P):
  if kind == 'momentum':
    return _momentum_opt(
        0.9, learning_rate=0.25, domain=domain, vertex_capacity=1
    )
  if kind == 'scalar':
    return _adam_opt(
        0.9,
        0.999,
        learning_rate=0.25,
        domain=domain,
        vertex_capacity=1,
        second_moment='scalar',
    )
  if kind == 'paired':
    return _adam_opt(
        0.9,
        0.999,
        learning_rate=0.25,
        domain=domain,
        vertex_capacity=4,
        second_moment='paired',
    )
  raise ValueError(kind)


def _float_leaves_finite(tree):
  return all(
      bool(np.all(np.isfinite(np.asarray(leaf))))
      for leaf in jax.tree_util.tree_leaves(tree)
      if jnp.issubdtype(leaf.dtype, jnp.floating)
  )


class NonfiniteSlopesTest(parameterized.TestCase):

  _GOOD = (
      [[1.0, -2.0, 0.5, 3.0], [-1.0, 0.0, 0.0, 2.0]],
      [[True, True, True, True], [True, False, False, True]],
      [[1e-6, 1e-6, 1e-6, 1e-6], [1e-6, 0.0, 0.0, 1e-6]],
      [-2.0, 0.0],
  )

  def _make_slopes(self, values, available, margins, vertex_down):
    return pml.Slopes(
        values=jnp.asarray(values, jnp.float32),
        available=jnp.asarray(available, bool),
        margins=jnp.asarray(margins, jnp.float32),
        groups=jnp.arange(len(values), dtype=jnp.int32),
        vertex_down=jnp.asarray(vertex_down, jnp.float32),
    )

  def _bad_spec(self, bad_kind):
    values = [list(r) for r in self._GOOD[0]]
    available = [list(r) for r in self._GOOD[1]]
    margins = [list(r) for r in self._GOOD[2]]
    vertex_down = list(self._GOOD[3])
    nan, inf = float('nan'), float('inf')
    if bad_kind == 'nan_child_slope':
      values[0][1] = nan
    elif bad_kind == 'nan_up_slope':
      values[0][3] = nan
    elif bad_kind == 'neg_inf_child_slope':
      values[0][1] = -inf
    elif bad_kind == 'pos_inf_child_slope':
      values[0][2] = inf
    elif bad_kind == 'inf_margin':
      margins[0][0] = inf
    elif bad_kind == 'nan_margin':
      margins[0][3] = nan
    elif bad_kind == 'nan_vertex_down':
      vertex_down[0] = nan
    elif bad_kind == 'inf_vertex_down':
      vertex_down[0] = -inf
    elif bad_kind == 'all_nan':
      values[0] = [nan] * 4
      margins[0] = [nan] * 4
      vertex_down[0] = nan
    else:
      raise ValueError(bad_kind)
    return values, available, margins, vertex_down

  def _unavailable_spec(self):
    values = [list(r) for r in self._GOOD[0]]
    available = [[False] * 4, list(self._GOOD[1][1])]
    margins = [list(r) for r in self._GOOD[2]]
    vertex_down = list(self._GOOD[3])
    return values, available, margins, vertex_down

  @parameterized.parameters('momentum', 'scalar', 'paired')
  def test_nonfinite_coordinate_keeps_history_and_recovers(self, opt_kind):
    opt = _nonfinite_opt(opt_kind)
    update_fn = _jitted(opt)
    params = _params([-1.0, -0.5])

    def run_seq(specs):
      state = opt.init(params)
      outs = []
      for spec in specs:
        upd, state = update_fn(self._make_slopes(*spec), state, params)
        outs.append((upd, state))
      return outs

    good_two = run_seq([self._GOOD, self._GOOD])
    good_three = run_seq([self._GOOD, self._GOOD, self._GOOD])
    unavail_seq = run_seq([self._GOOD, self._unavailable_spec()])
    # Negative control: a finite unavailable step still ticks and decays.
    np.testing.assert_array_equal(unavail_seq[1][1].history.tick, [2, 2])

    for bad_kind in (
        'nan_child_slope',
        'nan_up_slope',
        'neg_inf_child_slope',
        'pos_inf_child_slope',
        'inf_margin',
        'nan_margin',
        'nan_vertex_down',
        'inf_vertex_down',
        'all_nan',
    ):
      with self.subTest(bad_kind=bad_kind):
        got = run_seq([self._GOOD, self._bad_spec(bad_kind), self._GOOD])
        _, before_state = got[0]
        bad_upd, bad_state = got[1]
        rec_upd, rec_state = got[2]

        np.testing.assert_array_equal(bad_upd.ray, [STAY, INWARD])
        np.testing.assert_array_equal(bad_upd.speed[:1], [0.0])
        np.testing.assert_array_less([0.0], bad_upd.speed[1:])
        self.assertTrue(_float_leaves_finite(bad_state))
        self.assertTrue(_float_leaves_finite(bad_upd))

        # Non-finite coordinate keeps its prior finite history and eviction
        # count intact and zeroes its diagnostics while taking its turn.
        _assert_trees_equal(
            self,
            jax.tree_util.tree_map(lambda x: x[0], bad_state.history),
            jax.tree_util.tree_map(lambda x: x[0], before_state.history),
        )
        np.testing.assert_array_equal(bad_state.history.tick, [1, 2])
        np.testing.assert_array_equal(
            bad_state.eviction_count, before_state.eviction_count
        )
        np.testing.assert_array_equal(
            bad_state.last_selection.selected, [True, True]
        )
        np.testing.assert_array_equal(
            bad_state.last_selection.estimates[0], np.zeros(4, np.float32)
        )
        np.testing.assert_array_equal(
            bad_state.last_selection.candidates[0], np.zeros(4, bool)
        )
        np.testing.assert_array_equal(
            bad_state.last_selection.speeds[0], np.zeros(4, np.float32)
        )
        np.testing.assert_array_equal(
            bad_state.last_selection.second_moments[0], np.zeros(4, np.float32)
        )

        # Good coordinate's history is unaffected across all steps.
        _assert_trees_equal(
            self,
            jax.tree_util.tree_map(lambda x: x[1], bad_state.history),
            jax.tree_util.tree_map(lambda x: x[1], good_two[1][1].history),
        )
        _assert_trees_equal(
            self,
            jax.tree_util.tree_map(lambda x: x[1], rec_state.history),
            jax.tree_util.tree_map(lambda x: x[1], good_three[2][1].history),
        )

        # Recovers on the next good update (child 1 at -2), matching step 2 of
        # a clean good sequence.
        np.testing.assert_array_equal(rec_upd.ray[:1], [1])
        np.testing.assert_array_less([0.0], rec_upd.speed[:1])
        np.testing.assert_array_equal(rec_state.history.tick, [2, 3])
        _assert_trees_equal(
            self,
            jax.tree_util.tree_map(lambda x: x[0], rec_state.history),
            jax.tree_util.tree_map(lambda x: x[0], good_two[1][1].history),
        )

  @parameterized.parameters('momentum', 'scalar', 'paired')
  def test_nonfinite_at_fresh_vertex_preserves_lru_slot_and_debug_nans(
      self, opt_kind
  ):
    if opt_kind == 'momentum':
      opt = _momentum_opt(0.9, learning_rate=0.25, vertex_capacity=1)
    else:
      opt = _adam_opt(
          0.9,
          0.999,
          learning_rate=0.25,
          vertex_capacity=1,
          second_moment=opt_kind,
      )
    params_v1 = _params([-1.0, -0.5])
    params_v2 = _params([-2.0, -0.5])
    _, state1 = opt.update(
        self._make_slopes(*self._GOOD), opt.init(params_v1), params_v1
    )
    self.assertEqual(int(state1.eviction_count), 0)
    self.assertEqual(int(state1.history.level[0, 0]), 1)

    for bad_kind in (
        'neg_inf_child_slope',
        'pos_inf_child_slope',
        'inf_margin',
        'inf_vertex_down',
        'nan_vertex_down',
    ):
      bad_slopes = self._make_slopes(*self._bad_spec(bad_kind))
      with self.subTest(bad_kind=bad_kind), jax.debug_nans(True):
        upd_bad, state_bad = opt.update(bad_slopes, state1, params_v2)
        np.testing.assert_array_equal(upd_bad.ray, [STAY, INWARD])
        self.assertEqual(int(state_bad.eviction_count), 0)
        self.assertEqual(int(state_bad.history.level[0, 0]), 1)
        _assert_trees_equal(
            self,
            jax.tree_util.tree_map(lambda x: x[0], state_bad.history),
            jax.tree_util.tree_map(lambda x: x[0], state1.history),
        )

    upd_nan, state_nan = opt.update(
        self._make_slopes(*self._bad_spec('all_nan')), state1, params_v2
    )
    np.testing.assert_array_equal(upd_nan.ray, [STAY, INWARD])
    self.assertEqual(int(state_nan.eviction_count), 0)
    self.assertEqual(int(state_nan.history.level[0, 0]), 1)
    _assert_trees_equal(
        self,
        jax.tree_util.tree_map(lambda x: x[0], state_nan.history),
        jax.tree_util.tree_map(lambda x: x[0], state1.history),
    )

    # Negative control: a finite unavailable step at the fresh vertex inserts it
    # and evicts the previously cached level-1 vertex.
    _, state_unavail = opt.update(
        self._make_slopes(*self._unavailable_spec()), state1, params_v2
    )
    self.assertEqual(int(state_unavail.eviction_count), 1)
    self.assertEqual(int(state_unavail.history.level[0, 0]), 2)

  @parameterized.parameters('momentum', 'scalar', 'paired')
  def test_nonfinite_on_disallowed_or_unavailable_direction_is_ignored(
      self, opt_kind
  ):
    nan, inf = float('nan'), float('inf')
    # Under Z_P, the Gauss point (log_radius=0) forbids upward moves, and an
    # open edge ignores child slots 1..p-1 and vertex_down.
    opt_zp = _nonfinite_opt(opt_kind, domain=pml.Domain.Z_P)
    params_zp = _params([0.0, -0.5])
    slopes_zp = self._make_slopes(
        values=[[1.0, -2.0, 0.5, nan], [-1.0, nan, nan, 2.0]],
        available=[[True, True, True, True], [True, False, False, True]],
        margins=[[1e-6, 1e-6, 1e-6, nan], [1e-6, inf, 0.0, 1e-6]],
        vertex_down=[-2.0, nan],
    )
    upd_zp, state_zp = _jitted(opt_zp)(
        slopes_zp, opt_zp.init(params_zp), params_zp
    )
    np.testing.assert_array_equal(upd_zp.ray, [1, INWARD])
    self.assertTrue(_float_leaves_finite(state_zp))

    # Partial child availability at a vertex with NaN on an unavailable child
    # slot does not leak into stored excess or second moments.
    opt_qp = _nonfinite_opt(opt_kind)
    params_v = _params([-1.0])
    slopes_partial = self._make_slopes(
        values=[[1.0, nan, -2.0, 0.5]],
        available=[[True, False, True, True]],
        margins=[[1e-6, nan, 1e-6, 1e-6]],
        vertex_down=[-2.0],
    )
    upd_p, state_p = _jitted(opt_qp)(
        slopes_partial, opt_qp.init(params_v), params_v
    )
    np.testing.assert_array_equal(upd_p.ray, [2])
    self.assertTrue(_float_leaves_finite(state_p))

  @parameterized.parameters('momentum', 'scalar', 'paired')
  def test_vmap_over_fits_with_one_nonfinite(self, opt_kind):
    opt = _nonfinite_opt(opt_kind)
    params = _params([-1.0, -0.5])
    _, state = _jitted(opt)(
        self._make_slopes(*self._GOOD), opt.init(params), params
    )
    stack = lambda *xs: jax.tree_util.tree_map(lambda *a: jnp.stack(a), *xs)
    batched_slopes = stack(
        self._make_slopes(*self._GOOD),
        self._make_slopes(*self._bad_spec('all_nan')),
    )
    batched_state = stack(state, state)
    batched_params = stack(params, params)
    updates, new_state = jax.jit(jax.vmap(opt.update))(
        batched_slopes, batched_state, batched_params
    )
    np.testing.assert_array_equal(updates.ray, [[1, INWARD], [STAY, INWARD]])
    self.assertTrue(_float_leaves_finite(new_state))
    single_good_upd, single_good_state = _jitted(opt)(
        self._make_slopes(*self._GOOD), state, params
    )
    single_bad_upd, single_bad_state = _jitted(opt)(
        self._make_slopes(*self._bad_spec('all_nan')), state, params
    )
    _assert_trees_equal(
        self, jax.tree_util.tree_map(lambda a: a[0], updates), single_good_upd
    )
    _assert_trees_equal(
        self,
        jax.tree_util.tree_map(lambda a: a[0], new_state),
        single_good_state,
    )
    _assert_trees_equal(
        self, jax.tree_util.tree_map(lambda a: a[1], updates), single_bad_upd
    )
    _assert_trees_equal(
        self,
        jax.tree_util.tree_map(lambda a: a[1], new_state),
        single_bad_state,
    )
    _assert_trees_equal(
        self,
        jax.tree_util.tree_map(lambda a: a[1, 0], new_state.history),
        jax.tree_util.tree_map(lambda a: a[0], state.history),
    )
    np.testing.assert_array_equal(new_state.history.tick, [[2, 2], [1, 2]])

  @parameterized.parameters('momentum', 'scalar', 'paired')
  def test_out_of_range_radius_from_value_and_grad_keeps_state_finite(
      self, opt_kind
  ):
    opt = _nonfinite_opt(opt_kind)
    update_fn = _jitted(opt)
    vg = _direct_value_and_grad()
    apply_fn = _apply_jit()
    params = pml.array([1, 1], p=P, log_radius=[-200.0, -1.0])
    x = jnp.asarray([[1, 1], [1, 2]], params.unit.dtype)
    y = jnp.asarray([0, 1], params.unit.dtype)

    state = opt.init(params)
    moved = False
    for _ in range(6):
      loss, slopes = vg(params, x, y)
      updates, state = update_fn(slopes, state, params)
      new_params = apply_fn(params, updates)
      np.testing.assert_array_equal(np.isnan(slopes.values[:1, PARENT]), [True])
      np.testing.assert_array_equal(slopes.available[:1, PARENT], [True])
      np.testing.assert_array_equal(np.isfinite(loss), True)
      moved = moved or not np.array_equal(
          new_params.log_radius[1:], params.log_radius[1:]
      )
      params = new_params
      self.assertTrue(_float_leaves_finite(state))
    np.testing.assert_array_equal(params.log_radius[:1], [-200.0])
    self.assertTrue(moved)

  def test_large_finite_slopes_do_not_poison_adam_second_moments(self):
    # direct_loss(x * w, 0) at p=2 with valuation=-70 yields finite float32
    # slopes of [-2**69, 2**69, 2**69] whose square overflows float32.
    def loss_fn(w, x):
      return pml.losses.direct_loss(x * w, 0).mean()

    vg = jax.jit(pml.value_and_grad(loss_fn))
    w = pml.array([0], p=2, log_radius=[0.0])
    x_huge = pml.array(unit=[1], valuation=[-70], p=2)
    x_ok = pml.array(unit=[1], valuation=[0], p=2)
    _, slopes_huge = vg(w, x_huge)
    _, slopes_ok = vg(w, x_ok)
    huge = float(2**69)
    np.testing.assert_array_equal(slopes_huge.values, [[-huge, huge, huge]])
    np.testing.assert_array_equal(slopes_ok.values, [[-0.5, 0.5, 0.5]])

    for name, second_moment, b2 in (
        ('scalar_b2_999', pml.optimizers.SecondMoment.SCALAR, 0.999),
        ('scalar_b2_0', pml.optimizers.SecondMoment.SCALAR, 0.0),
        ('paired_b2_999', pml.optimizers.SecondMoment.PAIRED, 0.999),
        ('paired_b2_0', pml.optimizers.SecondMoment.PAIRED, 0.0),
    ):
      with self.subTest(case=name):
        opt = _adam_opt(
            0.9,
            b2,
            learning_rate=0.5,
            domain=pml.Domain.Q_P,
            second_moment=second_moment,
        )
        state0 = opt.init(w)
        with jax.debug_nans(True):
          upd1, state1 = opt.update(slopes_huge, state0, w)
          np.testing.assert_array_equal(upd1.ray, [STAY])
          np.testing.assert_array_equal(upd1.speed, [0.0])
          self.assertTrue(_float_leaves_finite(state1))
          _assert_trees_equal(self, state1.history, state0.history)

          # Recovers immediately on the next normal finite batch (child 0).
          upd2, state2 = opt.update(slopes_ok, state1, w)
          np.testing.assert_array_equal(upd2.ray, [0])
          np.testing.assert_array_less([0.0], upd2.speed)
          self.assertTrue(_float_leaves_finite(state2))

  def test_large_finite_slope_overflow_is_isolated_per_coordinate(self):
    params = _params([-1.0, -0.5])
    huge = float(2**69)
    overflow_slopes = self._make_slopes(
        values=[[huge, -huge, 0.5, huge], [-1.0, 0.0, 0.0, 2.0]],
        available=[[True, True, True, True], [True, False, False, True]],
        margins=[[1e-6, 1e-6, 1e-6, 1e-6], [1e-6, 0.0, 0.0, 1e-6]],
        vertex_down=[-huge, 0.0],
    )
    good_slopes = self._make_slopes(*self._GOOD)
    for opt_kind in ('scalar', 'paired'):
      with self.subTest(opt_kind=opt_kind):
        opt = _nonfinite_opt(opt_kind)
        state0 = opt.init(params)
        with jax.debug_nans(True):
          upd1, state1 = opt.update(overflow_slopes, state0, params)
          np.testing.assert_array_equal(upd1.ray, [STAY, INWARD])
          np.testing.assert_array_equal(upd1.speed[:1], [0.0])
          np.testing.assert_array_less([0.0], upd1.speed[1:])
          self.assertTrue(_float_leaves_finite(state1))
          np.testing.assert_array_equal(state1.history.tick, [0, 1])

          upd2, state2 = opt.update(good_slopes, state1, params)
          np.testing.assert_array_equal(upd2.ray, [1, INWARD])
          np.testing.assert_array_less([0.0, 0.0], upd2.speed)
          self.assertTrue(_float_leaves_finite(state2))

  def test_paired_adam_welford_difference_square_overflow_keeps_state_finite(
      self,
  ):
    # Step 1 stores finite mean -2**63 (square 2**126 < float32.max); step 2
    # flips sign to +2**63 so difference = 2**64 and difference**2 overflows.
    opt = _nonfinite_opt('paired')
    update_fn = _jitted(opt)
    params = _params([-0.5])
    s63 = float(2**63)
    step1 = self._make_slopes(
        values=[[-s63, 0.0, 0.0, s63]],
        available=[[True, False, False, True]],
        margins=[[1e-6, 0.0, 0.0, 1e-6]],
        vertex_down=[0.0],
    )
    step2_flip = self._make_slopes(
        values=[[s63, 0.0, 0.0, -s63]],
        available=[[True, False, False, True]],
        margins=[[1e-6, 0.0, 0.0, 1e-6]],
        vertex_down=[0.0],
    )
    step3_ok = self._make_slopes(
        values=[[-2.0, 0.0, 0.0, 2.0]],
        available=[[True, False, False, True]],
        margins=[[1e-6, 0.0, 0.0, 1e-6]],
        vertex_down=[0.0],
    )
    with jax.debug_nans(True):
      upd1, state1 = update_fn(step1, opt.init(params), params)
      np.testing.assert_array_equal(upd1.ray, [INWARD])
      np.testing.assert_array_less([0.0], upd1.speed)
      self.assertTrue(_float_leaves_finite(state1))

      upd2, state2 = update_fn(step2_flip, state1, params)
      np.testing.assert_array_equal(upd2.ray, [STAY])
      np.testing.assert_array_equal(upd2.speed, [0.0])
      self.assertTrue(_float_leaves_finite(state2))
      _assert_trees_equal(self, state2.history, state1.history)

      upd3, state3 = update_fn(step3_ok, state2, params)
      np.testing.assert_array_equal(upd3.ray, [INWARD])
      np.testing.assert_array_less([0.0], upd3.speed)
      self.assertTrue(_float_leaves_finite(state3))

  def test_paired_adam_large_vertex_down_does_not_stall_z_p_gauss_point(self):
    # Two disagreeing examples at valuation=-70 cancel child means to 0 while
    # vertex_down is -2**69; under Domain.Z_P at the Gauss point the parent is
    # unavailable, so storing down.mean=-2**69 would overflow every later step.
    def loss_fn(w, x, y):
      return pml.losses.direct_loss(x * w, y).mean()

    vg = jax.jit(pml.value_and_grad(loss_fn))
    w = pml.array([0], p=2, log_radius=[0.0])
    x_huge = pml.array(unit=[1, 1], valuation=[-70, -70], p=2)
    y_huge = pml.array(unit=[0, 1], valuation=[0, -70], p=2)
    x_ok = pml.array(unit=[1, 1], valuation=[0, 0], p=2)
    y_ok = pml.array(unit=[0, 0], valuation=[0, 0], p=2)
    _, slopes_huge = vg(w, x_huge, y_huge)
    _, slopes_ok = vg(w, x_ok, y_ok)
    huge = float(2**69)
    np.testing.assert_array_equal(slopes_huge.values, [[0.0, 0.0, huge]])
    np.testing.assert_array_equal(slopes_huge.vertex_down, [-huge])

    opt = _adam_opt(
        0.9,
        0.999,
        learning_rate=0.25,
        domain=pml.Domain.Z_P,
        second_moment=pml.optimizers.SecondMoment.PAIRED,
    )
    state0 = opt.init(w)
    with jax.debug_nans(True):
      upd1, state1 = opt.update(slopes_huge, state0, w)
      np.testing.assert_array_equal(upd1.ray, [STAY])
      np.testing.assert_array_equal(upd1.speed, [0.0])
      self.assertTrue(_float_leaves_finite(state1))
      _assert_trees_equal(self, state1.history, state0.history)

      # Recovers immediately on the next normal batch (moves into child 0).
      upd2, state2 = opt.update(slopes_ok, state1, w)
      np.testing.assert_array_equal(upd2.ray, [0])
      np.testing.assert_array_less([0.0], upd2.speed)
      self.assertTrue(_float_leaves_finite(state2))

  def test_adam_ranking_overflow_with_finite_speed_still_moves(self):
    # With b2=0.0, a -1e16 slope followed by 0.0 yields finite descent ~4.7e15
    # and finite speed ~4.7e23, whose product ranking = descent * speed
    # (~2.2e39) overflows float32; ranking is only compared, so both steps move.
    params = _params([-0.5])
    step1 = self._make_slopes(
        values=[[-1e16, 0.0, 0.0, 1e16]],
        available=[[True, False, False, True]],
        margins=[[0.0, 0.0, 0.0, 0.0]],
        vertex_down=[0.0],
    )
    step2 = self._make_slopes(
        values=[[0.0, 0.0, 0.0, 0.0]],
        available=[[True, False, False, True]],
        margins=[[0.0, 0.0, 0.0, 0.0]],
        vertex_down=[0.0],
    )
    for second_moment in (
        pml.optimizers.SecondMoment.SCALAR,
        pml.optimizers.SecondMoment.PAIRED,
    ):
      with self.subTest(second_moment=second_moment.value):
        opt = _adam_opt(
            0.9,
            0.0,
            eps=1e-8,
            learning_rate=0.25,
            domain=pml.Domain.Q_P,
            second_moment=second_moment,
        )
        state0 = opt.init(params)
        with jax.debug_nans(True):
          upd1, state1 = opt.update(step1, state0, params)
          np.testing.assert_array_equal(upd1.ray, [INWARD])
          np.testing.assert_array_less([0.0], upd1.speed)
          self.assertTrue(_float_leaves_finite(state1))
          np.testing.assert_array_equal(state1.history.tick, [1])

          upd2, state2 = opt.update(step2, state1, params)
          np.testing.assert_array_equal(upd2.ray, [INWARD])
          np.testing.assert_array_less([0.0], upd2.speed)
          self.assertTrue(bool(np.all(np.isfinite(np.asarray(upd2.speed)))))
          self.assertTrue(_float_leaves_finite(state2))
          np.testing.assert_array_equal(state2.history.tick, [2])

  def test_adam_eps_float32_validation_and_denominator_overflow(self):
    tiny = float(jnp.finfo(jnp.float32).tiny)
    params = _params([-0.5])
    step_ok = _slopes([_edge_row(0.0, -1.0)])
    step_finite = _slopes([_edge_row(0.0, -1e19)])
    step_overflow = _slopes([_edge_row(0.0, -1e38)])

    for second_moment in ('scalar', 'paired'):
      with self.subTest(second_moment=second_moment):
        for bad_val in (
            0.0,
            -1e-8,
            1e-50,
            1e-40,
            1e40,
            10**400,
            -(10**400),
            float('inf'),
            float('nan'),
        ):
          with self.assertRaises(ValueError):
            pml.optimizers.adam(
                learning_rate=1.0,
                key=0,
                rules=_rules(),
                eps=bad_val,
                second_moment=second_moment,
            )
        for bad_type in (True, np.bool_(True), '1e-8', jnp.asarray(1e-8)):
          with self.assertRaises(TypeError):
            pml.optimizers.adam(
                learning_rate=1.0,
                key=0,
                rules=_rules(),
                second_moment=second_moment,
                eps=bad_type,  # pyrefly: ignore[bad-argument-type]
            )

        # Positive control: smallest normal float32 eps steps cleanly.
        opt_tiny = _adam_opt(
            0.0, 0.0, eps=tiny, learning_rate=0.25, second_moment=second_moment
        )
        with jax.debug_nans(True):
          upd_tiny, state_tiny = _jitted(opt_tiny)(
              step_ok, opt_tiny.init(params), params
          )
        np.testing.assert_array_equal(upd_tiny.ray, [INWARD])
        np.testing.assert_array_less([0.0], upd_tiny.speed)
        self.assertTrue(_float_leaves_finite(state_tiny))

        # Large finite eps steps when sqrt(second_moments) + eps is finite,
        # and stays stationary when second_moments / denominator overflows.
        opt_big = _adam_opt(
            0.0, 0.0, eps=3e38, learning_rate=0.25, second_moment=second_moment
        )
        state0 = opt_big.init(params)
        update_fn = _jitted(opt_big)
        with jax.debug_nans(True):
          upd_fin, state_fin = update_fn(step_finite, state0, params)
          np.testing.assert_array_equal(upd_fin.ray, [INWARD])
          np.testing.assert_array_less([0.0], upd_fin.speed)
          self.assertTrue(_float_leaves_finite(state_fin))

          upd_ovf, state_ovf = update_fn(step_overflow, state0, params)
          np.testing.assert_array_equal(upd_ovf.ray, [STAY])
          np.testing.assert_array_equal(upd_ovf.speed, [0.0])
          _assert_trees_equal(self, state_ovf.history, state0.history)
          self.assertTrue(_float_leaves_finite(state_ovf))

  def test_paired_adam_second_sum_overflow_does_not_deadlock_open_edge(self):
    # 100 steps at -1.6e19 followed by 10 steps at -3.4e19 leave
    # second.down.mean**2 and second.down.centered finite at step 10 while
    # _second(second.down) = _variance + mean**2 overflows float32 to +inf.
    opt = _adam_opt(
        0.9,
        0.999,
        learning_rate=0.25,
        vertex_capacity=4,
        second_moment='paired',
    )
    repeat_fn = _jitted_repeat_paired_adam(0.9, 0.999, 0.25, 4)
    update_fn = _jitted(opt)
    params_v = _params([-1.0])
    params_e = _params([-1.5])
    slopes_1 = _slopes([_vertex_row(0.0, (-1.6e19, -1.6e19, -1.6e19), -1.6e19)])
    slopes_2 = _slopes([_vertex_row(0.0, (-1.6e19, -1.6e19, -1.6e19), -3.4e19)])
    slopes_edge = _slopes([_edge_row(0.0, -1.0)])

    with jax.debug_nans(True):
      state100 = repeat_fn(slopes_1, opt.init(params_v), params_v, 100)
      state109 = repeat_fn(slopes_2, state100, params_v, 9)
      np.testing.assert_array_equal(state109.history.tick, [109])
      self.assertTrue(_float_leaves_finite(state109))

      upd10, state10 = update_fn(slopes_2, state109, params_v)
      np.testing.assert_array_equal(upd10.ray, [STAY])
      np.testing.assert_array_equal(upd10.speed, [0.0])
      _assert_trees_equal(self, state10.history, state109.history)
      self.assertTrue(_float_leaves_finite(state10))

      upd_edge, state_edge = update_fn(slopes_edge, state10, params_e)
      np.testing.assert_array_equal(upd_edge.ray, [INWARD])
      np.testing.assert_array_less([0.0], upd_edge.speed)
      np.testing.assert_array_equal(state_edge.history.tick, [110])
      self.assertTrue(_float_leaves_finite(state_edge))

  def test_paired_adam_stored_slot_outside_overflow_recovers_on_revisit(self):
    # A vertex stores excess=1.8e19; an off-vertex step with down=1.8e19 has
    # finite _second(down) and _second(outside) yet overflows
    # (outside + excess)**2 in _child_second, so it stays stationary.
    opt = _adam_opt(
        0.9,
        0.5,
        learning_rate=0.25,
        vertex_capacity=4,
        second_moment='paired',
    )
    update_fn = _jitted(opt)
    v1 = _params([-1.0])
    edge = _params([-1.5])
    s_v1 = _slopes([_vertex_row(0.0, (0.0, 1.8e19, 1.8e19), 0.0)])
    s_edge_poison = _slopes([_edge_row(0.0, 1.8e19)])
    s_v1_ok = _slopes([_vertex_row(0.0, (-1.0, 0.0, 0.0), -1.0)])

    with jax.debug_nans(True):
      _, state1 = update_fn(s_v1, opt.init(v1), v1)
      upd2, state2 = update_fn(s_edge_poison, state1, edge)
      np.testing.assert_array_equal(upd2.ray, [STAY])
      np.testing.assert_array_equal(upd2.speed, [0.0])
      _assert_trees_equal(self, state2.history, state1.history)

      upd3, state3 = update_fn(s_v1_ok, state2, v1)
      np.testing.assert_array_equal(upd3.ray, [0])
      np.testing.assert_array_less([0.0], upd3.speed)
      np.testing.assert_array_equal(state3.history.tick, [2])
      self.assertTrue(_float_leaves_finite(state3))

      # Negative outside mean paired with +inf child_excess does not raise NaN.
      s_v1_zero = _slopes([_vertex_row(0.0, (0.0, 0.0, 0.0), 0.0)])
      _, s_base = update_fn(s_v1_zero, opt.init(v1), v1)
      _, s_out = update_fn(_slopes([_edge_row(0.0, -1.8e19)]), s_base, edge)
      upd_inf, s_inf = update_fn(
          _slopes([_vertex_row(0.0, (3.4e38, 0.0, 0.0), -3.4e38)]), s_out, v1
      )
      np.testing.assert_array_equal(upd_inf.ray, [STAY])
      _assert_trees_equal(self, s_inf.history, s_out.history)
      upd_rec, s_rec = update_fn(s_v1_ok, s_inf, v1)
      np.testing.assert_array_equal(upd_rec.ray, [0])
      np.testing.assert_array_less([0.0], upd_rec.speed)
      self.assertTrue(_float_leaves_finite(s_rec))


if __name__ == '__main__':
  absltest.main()
