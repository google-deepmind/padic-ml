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

"""Momentum and Adam on parameter disks.

Momentum in Euclidean space averages past gradients and steps along the
average. On the tree a coordinate has one slope per available direction, and
the set of directions changes at each vertex. Each coordinate therefore keeps:

* An upward average u_t of the slope D_{e_+} L along the parent direction and a
  downward average d_t of the radial down-slope: on an edge the slope of the
  unique downward direction; at a vertex the vertex down-slope, the mean over
  examples of each example's smallest child slope (`Slopes.vertex_down`). Both
  are updated on every update of the coordinate, including those in which it
  stays, and decay (value and weight together) on an update where their slope
  does not exist.
* At up to `vertex_capacity` recently visited vertices (keyed by the canonical
  disk), the average excess Delta(rho) = D_{e_rho} L - d of every child rho over
  the vertex down-slope, an average of the vertex down-slope observed there, and
  the weight they share. These decay lazily, by beta to the power of the
  coordinate's elapsed updates, when the vertex is next visited. When all slots
  are occupied and a new vertex is visited, the least-recently-visited slot is
  evicted (protecting the current vertex), and `MomentumState.eviction_count`
  counts live-slot evictions.

The momentum estimates are m(+) = u, m(-) = d on an edge, and
m(rho) = d + Delta(rho) at a vertex, each a weight-normalized mean times
1 - beta**n (Momentum, n the coordinate's update counter) or times 1 (Adam,
whose means are its bias-corrected first moments). The speed is
s(q) = max(0, -m(q)); a child is a candidate only if its own average
directional derivative at its vertex is negative.

Adam divides each direction's speed by the root of a second moment plus epsilon
and selects the direction of largest adaptive quadratic improvement
max(0, -m(q)) * s(q). Two second-moment laws are supported:

* `'scalar'` (default): one scalar EMA per coordinate tracking the squared
  steepest descent slope `max(0, -min(admitted slopes))**2`, bias-corrected by
  `1 - b2**n`. No per-vertex second-moment table is allocated.
* `'paired'`: per-direction weighted means of squares, where the up and radial
  down directions use their own observations and a child at a vertex pairs its
  observations at that vertex with radial observations made elsewhere, sharing
  the LRU vertex table with the first-moment entries.

The second moment enters the denominator as a scale preconditioner without a
separate rounding margin; the move gate tests strictly negative first-moment
descent beyond its margin, and exact ties on speed or adaptive improvement break
deterministically from `(seed, step_count, coordinate)`.

If a coordinate has a non-finite slope or margin on an allowed direction, has a
non-finite vertex down-slope where children are allowed, or overflows internal
`float32` moment or estimate arithmetic (such as squaring `|slope| >= 2**64` in
Adam), it stays stationary on that update with its prior finite history intact
and evicts no stored vertex.

Coordinates take turns by cyclic queueing with one coordinate per coupled group,
and each step is clipped at the first vertex arrival.
"""

import dataclasses
import enum
import functools
import math
import numbers
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from padic_ml import _array
from padic_ml import _descent
from padic_ml import _movement
from padic_ml import _selection
from padic_ml import _tangent

_FLOAT = _array.LOG_RADIUS_DTYPE


class SecondMoment(enum.StrEnum):
  """Second-moment law for `adam`."""

  SCALAR = 'scalar'
  PAIRED = 'paired'


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class Moments:
  """Mass, mean and centered square sum of weighted observations.

  Attributes:
    weight: Total weight of the observations.
    mean: Their weighted mean (meaningless where `weight` is 0).
    centered: Weighted sum of squared deviations from `mean`.
  """

  weight: jax.Array
  mean: jax.Array
  centered: jax.Array


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class ScalarSecondMoments:
  """Adam's scalar second-moment state, per coordinate.

  Attributes:
    total: `(d,)` decayed sum of squared steepest descent slopes.
  """

  total: jax.Array


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class SecondMoments:
  """Adam's paired second-moment state, per coordinate.

  Attributes:
    up: `(d,)` moments of the observed upward slopes.
    down: `(d,)` moments of the observed radial down-slopes.
    outside: `(d, vertex_capacity)` moments, per stored vertex, of the radial
      down-slopes observed while the coordinate was elsewhere.
    excess: `(d, vertex_capacity, p)` moments of each child's excess over the
      vertex down-slope, observed at that vertex.
    child: `(d, vertex_capacity, p)` moments of each child's slope, observed at
      that vertex (same weights as `excess`).
  """

  up: Moments
  down: Moments
  outside: Moments
  excess: Moments
  child: Moments


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class History:
  """Per-coordinate averages; leading axis is the flattened coordinate.

  Attributes:
    tick: `(d,)` int32 update counter n of each coordinate.
    up: `(d,)` weighted sum of observed upward slopes.
    up_weight: `(d,)` its weight.
    up_margin: `(d,)` the same weighted sum of the slopes' rounding margins.
    down: `(d,)` weighted sum of observed radial down-slopes.
    down_weight: `(d,)` its weight.
    down_margin: `(d,)` the same weighted sum of their margins.
    occupied: `(d, vertex_capacity)` bool, whether a slot holds a vertex.
    level: `(d, vertex_capacity)` the vertex's n with radius p**-n.
    unit: `(d, vertex_capacity)` unit of the vertex's canonical center.
    valuation: `(d, vertex_capacity)` valuation of that center.
    visited: `(d, vertex_capacity)` int32 counter value at the last visit.
    weight: `(d, vertex_capacity)` weight of the vertex's averages.
    local_down: `(d, vertex_capacity)` weighted sum of the vertex down-slopes
      observed there.
    local_down_margin: `(d, vertex_capacity)` the same sum of their margins.
    excess: `(d, vertex_capacity, p)` weighted sum of each child's excess,
      indexed by the child's digit (`Slopes` ray index).
    excess_margin: `(d, vertex_capacity, p)` weighted sum of each child slope's
      rounding margin observed there.
    second: `ScalarSecondMoments` or `SecondMoments` for Adam, `None` for
      Momentum.
  """

  tick: jax.Array
  up: jax.Array
  up_weight: jax.Array
  up_margin: jax.Array
  down: jax.Array
  down_weight: jax.Array
  down_margin: jax.Array
  occupied: jax.Array
  level: jax.Array
  unit: jax.Array
  valuation: jax.Array
  visited: jax.Array
  weight: jax.Array
  local_down: jax.Array
  local_down_margin: jax.Array
  excess: jax.Array
  excess_margin: jax.Array
  second: ScalarSecondMoments | SecondMoments | None


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class Selection:
  """What the last update computed, per coordinate (zero where not selected).

  Attributes:
    selected: `(d,)` bool, the coordinates that took their turn.
    estimates: `(d, p + 1)` momentum estimates m(q), indexed as `Slopes`.
    candidates: `(d, p + 1)` bool, directions admitted with a speed.
    speeds: `(d, p + 1)` speeds s(q) of the candidates.
    second_moments: `(d, p + 1)` Adam's second moments (0 for Momentum).
  """

  selected: jax.Array
  estimates: jax.Array
  candidates: jax.Array
  speeds: jax.Array
  second_moments: jax.Array


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class MomentumState:
  """Internal optimizer state for `sgd(momentum=...)` and `adam`.

  Attributes:
    rules: Explicit `MovementRules` (static pytree metadata).
    last_events: `MoveEvents` from the most recent update.
    eviction_count: `()` int32 cumulative count of occupied live vertex slots
      evicted by the LRU policy. Checking `state.eviction_count == 0` verifies
      that `vertex_capacity` never bound during a run.
    schedule: Internal coordinate-turn and tie-breaking scheduler state; layout
      may evolve in future releases.
    vertex_capacity: Maximum retained vertices per coordinate (static).
    second_moment: `SecondMoment.SCALAR`, `SecondMoment.PAIRED`, or `None` for
      Momentum (static).
    history: Per-coordinate averages.
    last_selection: What the last update computed.
  """

  rules: _movement.MovementRules = dataclasses.field(metadata=dict(static=True))
  last_events: _movement.MoveEvents
  eviction_count: jax.Array
  schedule: _descent.ScheduleState
  vertex_capacity: int = dataclasses.field(metadata=dict(static=True))
  second_moment: SecondMoment | None = dataclasses.field(
      metadata=dict(static=True)
  )
  history: History
  last_selection: Selection


# ---- moments -----------------------------------------------------------------


def _zero_moments(shape: tuple[int, ...]) -> Moments:
  zeros = jnp.zeros(shape, _FLOAT)
  return Moments(weight=zeros, mean=zeros, centered=zeros)


def _decay(m: Moments, factor: jax.Array) -> Moments:
  weight = m.weight * factor
  return Moments(
      weight=weight,
      mean=jnp.where(weight > 0, m.mean, 0.0 * weight),
      centered=jnp.where(weight > 0, m.centered * factor, 0.0 * weight),
  )


def _add(
    m: Moments, value: jax.Array, weight: jax.Array, observed: jax.Array
) -> Moments:
  """Adds `value` with `weight` where `observed` (Welford's update)."""
  first = m.weight == 0
  total = m.weight + weight
  difference = jnp.where(first, 0.0, value) - jnp.where(first, 0.0, m.mean)
  share = weight / jnp.where(total > 0, total, 1.0)
  added = Moments(
      weight=jnp.where(first, weight + 0.0 * m.weight, total),
      mean=jnp.where(first, value + 0.0 * m.mean, m.mean + share * difference),
      centered=jnp.where(
          first, 0.0 * m.centered, m.centered + m.weight * share * difference**2
      ),
  )
  return jax.tree_util.tree_map(
      lambda a, b: jnp.where(observed, a, b), added, m
  )


def _variance(m: Moments) -> jax.Array:
  safe_centered = jnp.where(m.weight > 0, m.centered, 0.0)
  return jnp.where(
      m.weight > 0, safe_centered / jnp.where(m.weight > 0, m.weight, 1.0), 0.0
  )


def _second(m: Moments) -> jax.Array:
  safe_mean = jnp.where(m.weight > 0, m.mean, 0.0)
  return jnp.where(m.weight > 0, _variance(m) + safe_mean**2, 0.0)


def _child_second(outside: Moments, excess: Moments, child: Moments):
  """A child's second moment: paired local and independent outside parts."""
  total = child.weight + outside.weight
  safe_total = jnp.where(total > 0, total, 1.0)
  paired = child.weight / safe_total
  unpaired = outside.weight / safe_total
  outside_mean = jnp.where(outside.weight > 0, outside.mean, 0.0)
  excess_mean = jnp.where(excess.weight > 0, excess.mean, 0.0)
  both_finite = jnp.isfinite(outside_mean) & jnp.isfinite(excess_mean)
  safe_sum = jnp.where(both_finite, outside_mean, 0.0) + jnp.where(
      both_finite, excess_mean, 0.0
  )
  sum_square = jnp.where(both_finite, safe_sum**2, jnp.inf)
  outside_square = jnp.where(
      outside.weight > 0,
      sum_square + _variance(outside) + _variance(excess),
      0.0,
  )
  child_second = _second(child)
  # Mask both operands before multiplying so 0 * inf cannot raise debug_nans.
  has_child = paired > 0
  has_outside = unpaired > 0
  child_term = jnp.where(has_child, paired, 0.0) * jnp.where(
      has_child, child_second, 0.0
  )
  outside_term = jnp.where(has_outside, unpaired, 0.0) * jnp.where(
      has_outside, outside_square, 0.0
  )
  return jnp.where(
      outside.weight == 0,
      child_second,
      child_term + outside_term,
  )


def _one_minus_pow(beta: float, tick: jax.Array) -> jax.Array:
  """Computes `1 - beta**tick` in `float32` via `expm1` without cancellation."""
  if beta == 0.0:
    return jnp.ones((), _FLOAT)
  log_beta = jnp.asarray(math.log(beta), _FLOAT)
  return -jnp.expm1(tick.astype(_FLOAT) * log_beta)


def _canonical_vertex_key(
    flat: _array.PArray,
    child_unit: jax.Array,
    child_valuation: jax.Array,
    fits: jax.Array,
    key_dtype: jnp.dtype,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
  """Canonical `(level, unit, valuation, in_range)` for every disk in `flat`.

  When children fit the unit dtype, child 0 is already the canonical center
  modulo `p**level` in `[0, p**kept)`. At or below dtype capacity (`fits` is
  False while `in_range` holds, so `unit != 0` and `level - valuation >= k`):
  at `level - valuation == k`, negative units shift by `+p**k = (unit + 1) + B`
  without overflowing `p**k`; at `level - valuation > k`, distinct stored
  centers are already distinct disks modulo `p**level`.

  Args:
    flat: Flattened 1-D `PArray`.
    child_unit: `(n, p)` child units from `_movement.children`.
    child_valuation: `(n, p)` child valuations from `_movement.children`.
    fits: `(n,)` bool mask from `_movement.children`.
    key_dtype: Integer dtype of stored vertex keys.

  Returns:
    `(level, canon_unit, canon_val, in_range)` in `key_dtype` (and `bool`).
  """
  level, in_range = _movement.level_in_range(flat.log_radius, key_dtype)
  p_info = _array.pinfo(flat.p, flat.unit.dtype)
  k = p_info.digits
  bound = jnp.asarray(p_info.bound, dtype=flat.unit.dtype)
  val_in_key = flat.valuation.astype(key_dtype)
  key_info = jnp.iinfo(key_dtype)
  at_exact_k = (level >= int(key_info.min) + k) & (level - k == val_in_key)
  shifted_neg = (flat.unit + jnp.asarray(1, dtype=flat.unit.dtype)) + bound
  floor_unit = jnp.where(at_exact_k & (flat.unit < 0), shifted_neg, flat.unit)
  vanishes = (flat.unit == 0) | (level <= val_in_key)
  fallback_unit = jnp.where(vanishes, jnp.zeros_like(flat.unit), floor_unit)
  fallback_val = jnp.where(
      vanishes, jnp.zeros_like(flat.valuation), flat.valuation
  )
  canon_unit = jnp.where(fits, child_unit[:, 0], fallback_unit).astype(
      key_dtype
  )
  canon_val = jnp.where(fits, child_valuation[:, 0], fallback_val).astype(
      key_dtype
  )
  return level, canon_unit, canon_val, in_range


# ---- one coordinate's turn ---------------------------------------------------


def _visit(
    h: History,
    slopes: jax.Array,
    available: jax.Array,
    margins: jax.Array,
    vertex_down: jax.Array,
    input_finite: jax.Array,
    vertex: jax.Array,
    in_range: jax.Array,
    fits: jax.Array,
    key: tuple[jax.Array, jax.Array, jax.Array],
    seed: jax.Array,
    step_count: jax.Array,
    coordinate: jax.Array,
    *,
    beta: float,
    b2: float | None,
    second_moment: SecondMoment | None,
    epsilon: float,
):
  """One update of one coordinate (unbatched; vmapped over coordinates).

  Args:
    h: The coordinate's history (no leading axis).
    slopes: `(p + 1,)` slopes, indexed as `Slopes.values`.
    available: `(p + 1,)` bool, directions that exist and are allowed.
    margins: `(p + 1,)` the slopes' rounding margins.
    vertex_down: The vertex down-slope (used at a vertex).
    input_finite: Whether all allowed slopes, allowed margins, and (at a vertex
      with allowed children) `vertex_down` are finite.
    vertex: Whether the coordinate sits at a vertex.
    in_range: Whether the vertex's level fits the key dtype and exact float32.
    fits: Whether its children fit the unit dtype.
    key: `(level, unit, valuation)` of the vertex's canonical center.
    seed: Initial JAX PRNG key for deterministic tie breaking.
    step_count: `(2,)` `uint32` `[lo, hi]` committed-step counter.
    coordinate: Scalar `int32` coordinate ID for deterministic tie breaking.
    beta: First-moment decay.
    b2: Adam's second-moment decay, or `None` for Momentum.
    second_moment: `SecondMoment.SCALAR`, `SecondMoment.PAIRED`, or `None` for
      Momentum.
    epsilon: Adam's epsilon.

  Returns:
    `(history, ray, speed, evicted, ok, diagnostics)`.
  """
  adaptive = second_moment is not None
  p = slopes.shape[0] - 1
  one = jnp.ones((), _FLOAT)
  mu = one * beta
  w1 = one * (1.0 - beta)
  resolution = jnp.finfo(_FLOAT).eps
  tick = h.tick + 1
  child_mask = jnp.arange(p + 1) < p

  # Observations.
  at_vertex = vertex & in_range
  up_observed = available[p]
  up_value = jnp.where(up_observed, slopes[p], 0.0)
  up_margin_value = jnp.where(up_observed, margins[p], 0.0)
  children_observed = at_vertex & fits & jnp.any(available[:p])
  safe_child_slopes = jnp.where(
      children_observed & available[:p], slopes[:p], 0.0
  )
  safe_child_margins = jnp.where(
      children_observed & available[:p], margins[:p], 0.0
  )
  smallest = jnp.min(jnp.where(available[:p], slopes[:p], jnp.inf))
  # Exactly, the mean of per-example minima never exceeds the smallest mean;
  # rounding may, and the clamp keeps every excess nonnegative.
  safe_vertex_down = jnp.where(
      children_observed, vertex_down.astype(_FLOAT), 0.0
  )
  common = jnp.minimum(safe_vertex_down, smallest)
  down_observed = jnp.where(vertex, children_observed, available[0])
  safe_edge_down = jnp.where(~vertex & available[0], slopes[0], 0.0)
  down_value = jnp.where(
      down_observed, jnp.where(vertex, common, safe_edge_down), 0.0
  )
  # The margin of a mean of per-example minima is at most the sum of the
  # children's margins.
  down_margin_value = jnp.where(
      vertex,
      jnp.sum(safe_child_margins),
      jnp.where(available[0], margins[0], 0.0),
  )

  # Carried averages: decay value and weight together; add when observed.
  def carry(total, weight, margin, observed, value, value_margin):
    total, weight, margin = mu * total, mu * weight, mu * margin
    return (
        jnp.where(observed, total + w1 * value, total),
        jnp.where(observed, weight + w1, weight),
        jnp.where(observed, margin + w1 * value_margin, margin),
    )

  up, up_weight, up_margin = carry(
      h.up, h.up_weight, h.up_margin, up_observed, up_value, up_margin_value
  )
  down, down_weight, down_margin = carry(
      h.down,
      h.down_weight,
      h.down_margin,
      down_observed,
      down_value,
      down_margin_value,
  )

  # Stored vertex: find it by its canonical disk, decay lazily, add the
  # observation. Every in-range vertex visit inserts and protects the current
  # vertex, even when children do not fit (capacity floor).
  level, unit, valuation = key
  match = (
      h.occupied
      & (h.level == level)
      & (h.unit == unit)
      & (h.valuation == valuation)
      & at_vertex
  )
  found = jnp.any(match)
  elapsed = (tick - h.visited).astype(_FLOAT)
  decay = jnp.where(h.occupied, mu**elapsed, 0.0)
  decayed_weight = h.weight * decay
  # A vertex whose decayed weight is below the resolution of one fresh sample
  # counts as unvisited; for Momentum and scalar Adam its slot is free again.
  faded = h.occupied & (decayed_weight < resolution * w1)
  if second_moment is SecondMoment.PAIRED:
    free = ~h.occupied
  else:
    free = ~h.occupied | faded
  has_free = jnp.any(free)
  lru_slot = jnp.argmin(h.visited)
  slot = jnp.where(
      found,
      jnp.argmax(match),
      jnp.where(has_free, jnp.argmax(free), lru_slot),
  )
  evicted = at_vertex & ~found & ~has_free
  # Slot reads and writes by one-hot masks (cheaper to compile under vmap
  # than gathers and scatters; exact, since the other slots contribute 0).
  onehot = jnp.arange(h.weight.shape[0]) == slot

  def take(array):
    mask = onehot.reshape((-1,) + (1,) * (array.ndim - 1))
    return jnp.sum(jnp.where(mask, array, jnp.zeros_like(array)), axis=0)

  fresh = ~found | jnp.any(onehot & faded)
  slot_decay = take(decay)

  def stored(array):
    return jnp.where(fresh, 0.0, take(array) * slot_decay)

  entry_weight = stored(h.weight)
  entry_down = stored(h.local_down)
  entry_down_margin = stored(h.local_down_margin)
  entry_excess = stored(h.excess)
  entry_slope_margin = stored(h.excess_margin)
  child_excess = jnp.where(
      children_observed, safe_child_slopes - down_value, 0.0
  )
  entry_down = jnp.where(
      children_observed, entry_down + w1 * down_value, entry_down
  )
  entry_down_margin = jnp.where(
      children_observed,
      entry_down_margin + w1 * down_margin_value,
      entry_down_margin,
  )
  entry_weight = jnp.where(children_observed, entry_weight + w1, entry_weight)
  entry_excess = jnp.where(
      children_observed, entry_excess + w1 * child_excess, entry_excess
  )
  entry_slope_margin = jnp.where(
      children_observed,
      entry_slope_margin + w1 * safe_child_margins,
      entry_slope_margin,
  )

  def write(array, value):
    mask = (onehot & at_vertex).reshape((-1,) + (1,) * (array.ndim - 1))
    return jnp.where(mask, jnp.asarray(value, array.dtype), array)

  new = dict(
      tick=tick,
      up=up,
      up_weight=up_weight,
      up_margin=up_margin,
      down=down,
      down_weight=down_weight,
      down_margin=down_margin,
      occupied=write(h.occupied, True),
      level=write(h.level, level),
      unit=write(h.unit, unit),
      valuation=write(h.valuation, valuation),
      visited=write(h.visited, tick),
      weight=write(h.weight, entry_weight),
      local_down=write(h.local_down, entry_down),
      local_down_margin=write(h.local_down_margin, entry_down_margin),
      excess=write(h.excess, entry_excess),
      excess_margin=write(h.excess_margin, entry_slope_margin),
  )

  # Weight-normalized means, one common factor per coordinate.
  if adaptive:
    factor = one
  else:
    factor = _one_minus_pow(beta, tick)

  def mean(total, weight):
    return jnp.where(
        weight > 0, total / jnp.where(weight > 0, weight, 1.0), 0.0
    )

  up_mean, up_mean_margin = mean(up, up_weight), mean(up_margin, up_weight)
  down_mean = mean(down, down_weight)
  down_mean_margin = mean(down_margin, down_weight)
  excess_mean = mean(entry_excess, entry_weight)
  excess_mean_margin = mean(
      entry_slope_margin + entry_down_margin, entry_weight
  )
  child_estimates = factor * (down_mean + excess_mean)
  # At this vertex d_tau + (g_{tau,rho} - d_tau) = g_{tau,rho}, so d_tau's
  # margin cancels on updates made here and enters only on updates elsewhere.
  away_weight = jnp.maximum(0.0, down_weight - entry_weight)
  away_margin = jnp.maximum(0.0, down_margin - entry_down_margin)
  child_margins = factor * mean(
      away_margin + away_weight * excess_mean_margin + entry_slope_margin,
      down_weight,
  )
  edge_down = jnp.zeros((p,), _FLOAT).at[0].set(factor * down_mean)
  edge_down_margin = (
      jnp.zeros((p,), _FLOAT).at[0].set(factor * down_mean_margin)
  )
  estimates = jnp.concatenate([
      jnp.where(vertex, child_estimates, edge_down),
      (factor * up_mean)[None],
  ])
  estimate_margins = jnp.concatenate([
      jnp.where(vertex, child_margins, edge_down_margin),
      (factor * up_mean_margin)[None],
  ])
  # A child is a candidate only if its own average directional derivative at
  # this vertex is negative (same weight for every child: a sign test).
  own = entry_down + entry_excess
  own_margin = entry_slope_margin
  own_negative = own < -own_margin
  is_child = vertex & child_mask
  candidates = available & jnp.where(
      is_child, jnp.concatenate([own_negative, jnp.ones((1,), bool)]), True
  )

  # Adam's second moments, observed before selection.
  if second_moment is SecondMoment.SCALAR:
    s = h.second
    assert isinstance(s, ScalarSecondMoments) and b2 is not None
    beta2 = one * b2
    fresh2 = one * (1.0 - b2)
    # The admitted fan always contains STAY = 0, so masking unavailable rays
    # to 0.0 computes max(0, -min(admitted fan)) over raw slopes.
    min_slope = jnp.min(jnp.where(available, slopes, 0.0))
    steepest = jnp.maximum(0.0, -min_slope)
    scalar_total = beta2 * s.total + fresh2 * steepest * steepest
    second = ScalarSecondMoments(total=scalar_total)
    bias_corr2 = _one_minus_pow(b2, tick)
    scalar_second = scalar_total / bias_corr2
    second_moments = jnp.where(available, scalar_second, 0.0)
    denominator = jnp.sqrt(second_moments) + epsilon
    second_finite = jnp.isfinite(scalar_total)
  elif second_moment is SecondMoment.PAIRED:
    s = h.second
    assert isinstance(s, SecondMoments) and b2 is not None
    beta2 = one * b2
    fresh2 = one * (1.0 - b2)
    radial_before = _decay(s.down, beta2)
    slot_has_adam = h.occupied & jnp.any(s.child.weight > 0, axis=-1)
    adam_found = found & jnp.any(onehot & slot_has_adam)
    outside = _decay(s.outside, beta2)
    outside = _add(
        outside, down_value, fresh2, slot_has_adam & ~match & down_observed
    )
    entry_outside = jax.tree_util.tree_map(
        lambda o, r: jnp.where(adam_found, take(o), r), outside, radial_before
    )
    local_decay = jnp.where(adam_found, beta2 ** take(elapsed), one)

    def child_moments(m, value):
      old = jax.tree_util.tree_map(
          lambda a: jnp.where(adam_found, take(a), 0.0), m
      )
      return _add(_decay(old, local_decay), value, fresh2, children_observed)

    entry_excess2 = child_moments(s.excess, child_excess)
    entry_child2 = child_moments(s.child, safe_child_slopes)

    # On a childless fresh vertex visit (capacity floor), erase any evicted
    # vertex's paired second moments from the reused slot.
    clear_slot = at_vertex & ~children_observed & ~adam_found

    def write_moments(m, value):
      def _write_leaf(arr, val):
        written = write(arr, val)
        clear_mask = (onehot & clear_slot).reshape(
            (-1,) + (1,) * (arr.ndim - 1)
        )
        return jnp.where(clear_mask, jnp.zeros_like(arr), written)

      return jax.tree_util.tree_map(_write_leaf, m, value)

    second = SecondMoments(
        up=_add(_decay(s.up, beta2), up_value, fresh2, up_observed),
        down=_add(radial_before, down_value, fresh2, down_observed),
        outside=write_moments(outside, entry_outside),
        excess=write_moments(s.excess, entry_excess2),
        child=write_moments(s.child, entry_child2),
    )
    child_seconds = _child_second(entry_outside, entry_excess2, entry_child2)
    edge_second = jnp.zeros((p,), _FLOAT).at[0].set(_second(second.down))
    second_moments = jnp.concatenate([
        jnp.where(vertex, child_seconds, edge_second),
        _second(second.up)[None],
    ])
    denominator = jnp.sqrt(second_moments) + epsilon
    outside_col = jax.tree_util.tree_map(lambda a: a[:, None], second.outside)
    second_finite = (
        jnp.isfinite(_second(second.up))
        & jnp.isfinite(second.up.centered)
        & jnp.isfinite(_second(second.down))
        & jnp.isfinite(second.down.centered)
        & jnp.all(jnp.isfinite(_second(second.outside)))
        & jnp.all(jnp.isfinite(second.outside.centered))
        & jnp.all(jnp.isfinite(_second(entry_excess2)))
        & jnp.all(jnp.isfinite(entry_excess2.centered))
        & jnp.all(jnp.isfinite(_second(entry_child2)))
        & jnp.all(jnp.isfinite(entry_child2.centered))
        & jnp.all(
            jnp.isfinite(
                _child_second(outside_col, second.excess, second.child)
            )
        )
    )
  else:
    second = None
    second_moments = jnp.zeros((p + 1,), _FLOAT)
    denominator = one
    second_finite = jnp.asarray(True)

  descent = jnp.maximum(0.0, -estimates)
  safe_descent = jnp.where(jnp.isfinite(descent), descent, 0.0)
  safe_denom = jnp.where(jnp.isfinite(denominator), denominator, 1.0)
  speeds = safe_descent / safe_denom
  ranking = safe_descent * speeds if adaptive else speeds
  ranking = jnp.where(candidates, ranking, -jnp.inf)
  best = jnp.max(ranking)
  tied = candidates & (ranking == best)
  ray = _selection.select_tied_ray(tied, seed, step_count, coordinate)
  # Tied rays share the ranking but not the descent or margin (under Adam,
  # descent * speed ties without descent tying): gate on the chosen ray's.
  moves = jnp.any(candidates) & (descent[ray] > estimate_margins[ray])
  speed = jnp.where(moves, speeds[ray], 0.0).astype(_FLOAT)
  ray = jnp.where(moves & (speed > 0.0), ray, -1)

  history = History(second=second, **new)
  # If an allowed input is non-finite, or finite slopes overflow internal moment
  # or estimate arithmetic (for example squaring |slope| >= 2**64 in float32),
  # keep the prior finite history intact without evicting any stored vertex
  # (via selected & ok in update) and stay stationary on this update.
  out_finite = (
      second_finite
      & jnp.isfinite(up)
      & jnp.isfinite(down)
      & jnp.isfinite(entry_down)
      & jnp.all(jnp.isfinite(entry_excess))
      & jnp.all(jnp.isfinite(estimates))
      & jnp.all(jnp.isfinite(estimate_margins))
      & jnp.all(jnp.isfinite(second_moments))
      & jnp.all(jnp.isfinite(denominator))
      & jnp.all(jnp.isfinite(speeds))
      & jnp.isfinite(speed)
  )
  ok = input_finite & out_finite
  ray = jnp.where(ok, ray, -1)
  speed = jnp.where(ok, speed, 0.0).astype(_FLOAT)
  evicted = evicted & ok
  diagnostics = (
      jnp.where(ok, estimates, jnp.zeros_like(estimates)),
      candidates & ok,
      jnp.where(ok & candidates, speeds, jnp.zeros_like(speeds)),
      jnp.where(ok, second_moments, jnp.zeros_like(second_moments)),
  )
  return history, ray, speed, evicted, ok, diagnostics


# ---- validation & transformations --------------------------------------------


def check_second_moment(second_moment: Any) -> SecondMoment:
  """Validates and normalizes `second_moment` into a `SecondMoment` member."""
  if isinstance(second_moment, SecondMoment):
    return second_moment
  if not isinstance(second_moment, str):
    raise TypeError(
        'second_moment must be a SecondMoment or str, got'
        f' {type(second_moment).__name__}.'
    )
  try:
    return SecondMoment(second_moment)
  except ValueError:
    raise ValueError(
        f"second_moment must be 'scalar' or 'paired', got {second_moment!r}."
    ) from None


def check_vertex_capacity(vertex_capacity: Any) -> int:
  """Validates `vertex_capacity` as a positive integer (not `bool`)."""
  if (
      isinstance(vertex_capacity, bool)
      or not isinstance(vertex_capacity, int)
      or vertex_capacity < 1
  ):
    raise ValueError(
        f'vertex_capacity must be a positive integer, got {vertex_capacity!r}.'
    )
  return vertex_capacity


def _check_decay(name: str, value: Any) -> float:
  if isinstance(value, bool) or not isinstance(value, numbers.Real):
    raise TypeError(f'{name} must be a real number, got {value!r}.')
  f = float(value)
  if not (math.isfinite(f) and 0.0 <= f < 1.0):
    raise ValueError(f'{name} must lie in [0, 1), got {value!r}.')
  return f


def _flat_parrays(params: Any):
  leaves, treedef = jax.tree_util.tree_flatten(
      params, is_leaf=_movement.is_parray
  )
  return leaves, treedef


def _transformation(
    *,
    learning_rate: Any,
    key: Any,
    rules: _movement.MovementRules,
    beta: float,
    beta_name: str,
    b2: float | None,
    second_moment: SecondMoment | str | None,
    epsilon: float,
    vertex_capacity: int = 1,
) -> _descent.GradientTransformation:
  """Builds Momentum (`second_moment=None`) or Adam (`SCALAR` / `PAIRED`)."""
  _movement.check_rules(rules)
  _descent.check_learning_rate(learning_rate)
  device_rate = _descent.device_time(learning_rate)
  beta = _check_decay(beta_name, beta)
  if second_moment is not None:
    second_moment = check_second_moment(second_moment)
    b2 = _check_decay('b2', b2)
    if isinstance(epsilon, (bool, np.bool_)) or not isinstance(
        epsilon, numbers.Real
    ):
      raise TypeError(f'eps must be a real number, got {epsilon!r}.')
    try:
      as_float = float(epsilon)
    except OverflowError:
      raise ValueError(
          f'eps must be positive and finite in {_FLOAT.name}, got {epsilon!r}.'
      ) from None
    with np.errstate(over='ignore', under='ignore'):
      eps_f = float(_FLOAT.type(as_float))
    if not (math.isfinite(eps_f) and eps_f >= float(jnp.finfo(_FLOAT).tiny)):
      raise ValueError(
          f'eps must be positive and finite in {_FLOAT.name}, got {epsilon!r}.'
      )
    epsilon = eps_f
  else:
    epsilon = float(epsilon)
  vertex_capacity = check_vertex_capacity(vertex_capacity)
  init_key = _descent.normalize_key(key)

  def init(params: Any) -> MomentumState:
    leaves, _ = _flat_parrays(params)
    p_leaves = [x for x in leaves if _movement.is_parray(x)]
    primes = {x.p for x in p_leaves}
    if len(primes) > 1:
      raise ValueError(f'All PArray parameters must share one prime: {primes}.')
    p = primes.pop() if primes else 2
    d = sum(x.unit.size for x in p_leaves)
    if p_leaves:
      key_dtype = jnp.result_type(
          *[x.unit.dtype for x in p_leaves],
          *[x.valuation.dtype for x in p_leaves],
      )
    else:
      key_dtype = jnp.int32
    slots = (d, vertex_capacity)
    zeros = jnp.zeros((d,), _FLOAT)
    if second_moment is None:
      second = None
    elif second_moment is SecondMoment.SCALAR:
      second = ScalarSecondMoments(total=zeros)
    else:
      second = SecondMoments(
          up=_zero_moments((d,)),
          down=_zero_moments((d,)),
          outside=_zero_moments(slots),
          excess=_zero_moments((*slots, p)),
          child=_zero_moments((*slots, p)),
      )
    history = History(
        tick=jnp.zeros((d,), jnp.int32),
        up=zeros,
        up_weight=zeros,
        up_margin=zeros,
        down=zeros,
        down_weight=zeros,
        down_margin=zeros,
        occupied=jnp.zeros(slots, bool),
        level=jnp.zeros(slots, key_dtype),
        unit=jnp.zeros(slots, key_dtype),
        valuation=jnp.zeros(slots, key_dtype),
        visited=jnp.zeros(slots, jnp.int32),
        weight=jnp.zeros(slots, _FLOAT),
        local_down=jnp.zeros(slots, _FLOAT),
        local_down_margin=jnp.zeros(slots, _FLOAT),
        excess=jnp.zeros((*slots, p), _FLOAT),
        excess_margin=jnp.zeros((*slots, p), _FLOAT),
        second=second,
    )
    sel_shape = (d, p + 1)
    return MomentumState(
        rules=rules,
        last_events=_movement.MoveEvents(
            moved=jnp.zeros((d,), bool),
            arrived=jnp.zeros((d,), bool),
            clipped=jnp.asarray(False),
            released=jnp.asarray(False),
        ),
        eviction_count=jnp.zeros((), jnp.int32),
        schedule=_descent.ScheduleState(
            key=init_key,
            seed=init_key,
            step_count=_selection.init_step(),
            awaiting=jnp.ones((d,), bool),
        ),
        vertex_capacity=vertex_capacity,
        second_moment=second_moment,
        history=history,
        last_selection=Selection(
            selected=jnp.zeros((d,), bool),
            estimates=jnp.zeros(sel_shape, _FLOAT),
            candidates=jnp.zeros(sel_shape, bool),
            speeds=jnp.zeros(sel_shape, _FLOAT),
            second_moments=jnp.zeros(sel_shape, _FLOAT),
        ),
    )

  def update(
      slopes: _tangent.Slopes,
      state: MomentumState,
      params: Any,
  ) -> tuple[_movement.Update, MomentumState]:
    if not isinstance(slopes, _tangent.Slopes):
      raise TypeError(f'slopes must be Slopes, got {type(slopes).__name__}.')
    if getattr(slopes, 'vertex_down', None) is None:
      raise ValueError('slopes must carry vertex_down (pml.value_and_grad).')
    if not isinstance(state, MomentumState):
      raise TypeError(
          f'state must be a MomentumState, got {type(state).__name__}.'
      )
    if not isinstance(state.schedule, _descent.ScheduleState):
      raise TypeError(
          'state.schedule must be a ScheduleState, got'
          f' {type(state.schedule).__name__}.'
      )
    _movement.check_rules(state.rules)
    sched = state.schedule
    if state.second_moment != second_moment:
      raise ValueError(
          'state was initialized with'
          f' second_moment={state.second_moment!r}, optimizer expects'
          f' {second_moment!r}.'
      )
    h = state.history
    expected_second_cls = {
        None: type(None),
        SecondMoment.SCALAR: ScalarSecondMoments,
        SecondMoment.PAIRED: SecondMoments,
    }[second_moment]
    if not isinstance(h.second, expected_second_cls):
      raise ValueError(
          f'state.history.second has type {type(h.second).__name__},'
          f' expected {expected_second_cls.__name__}.'
      )
    if (
        state.vertex_capacity != vertex_capacity
        or h.occupied.shape[1] != vertex_capacity
    ):
      raise ValueError(
          f'state has vertex_capacity={state.vertex_capacity} (table width'
          f' {h.occupied.shape[1]}), optimizer has {vertex_capacity}.'
      )
    leaves, treedef = _flat_parrays(params)
    value_leaves = treedef.flatten_up_to(slopes.values)
    avail_leaves = treedef.flatten_up_to(slopes.available)
    margin_leaves = treedef.flatten_up_to(slopes.margins)
    down_leaves = treedef.flatten_up_to(slopes.vertex_down)
    key_dtype = h.unit.dtype

    (
        slope_leaves,
        avails,
        margins,
        downs,
        nonfinites,
        vertices,
        in_ranges,
        fits,
        keys,
    ) = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        [],
        ([], [], []),
    )
    p_leaves = []
    for leaf, v, a, m, vd in zip(
        leaves,
        value_leaves,
        avail_leaves,
        margin_leaves,
        down_leaves,
        strict=True,
    ):
      if not _movement.is_parray(leaf):
        continue
      p_leaves.append(leaf)
      num_directions = leaf.p + 1
      expected_shape = (*leaf.shape, num_directions)
      values = jnp.asarray(v, _FLOAT)
      avail = jnp.asarray(a, bool)
      value_margins = jnp.asarray(m, _FLOAT)
      vertex_downs = jnp.asarray(vd, _FLOAT)
      for field_name, arr in (
          ('values', values),
          ('available', avail),
          ('margins', value_margins),
      ):
        if arr.shape != expected_shape:
          raise ValueError(
              f'slopes.{field_name} leaf has shape {arr.shape}, expected'
              f' {expected_shape} for parameter leaf of shape {leaf.shape} and'
              f' p={leaf.p}.'
          )
      if vertex_downs.shape != leaf.shape:
        raise ValueError(
            f'slopes.vertex_down leaf has shape {vertex_downs.shape}, expected'
            f' {leaf.shape}.'
        )
      values = values.reshape(-1, num_directions)
      slope_leaves.append(values)
      geometry = _descent.ray_availability(leaf, state.rules)
      allowed = (avail & geometry).reshape(-1, num_directions)
      value_margins = value_margins.reshape(-1, num_directions)
      margins.append(value_margins)
      vertex_downs = vertex_downs.reshape(-1)
      downs.append(vertex_downs)
      flat = _array.PArray(
          unit=leaf.unit.reshape(-1),
          valuation=leaf.valuation.reshape(-1),
          log_radius=leaf.log_radius.reshape(-1),
          p=leaf.p,
      )
      child_unit, child_valuation, fit = _movement.children(flat)
      log_r = flat.log_radius
      is_vertex = _movement.is_vertex(log_r)
      vertices.append(is_vertex)
      # A coordinate with a non-finite slope or margin on an allowed direction,
      # or a non-finite vertex down-slope where children are allowed, stays
      # stationary with its prior finite history intact and evicts no stored
      # vertex. Clear allowed here so _visit never touches NaN/inf entries.
      nonfinite = jnp.any(
          allowed & ~(jnp.isfinite(values) & jnp.isfinite(value_margins)),
          axis=1,
      ) | (
          is_vertex
          & jnp.any(allowed[:, : leaf.p], axis=1)
          & ~jnp.isfinite(vertex_downs)
      )
      allowed = allowed & ~nonfinite[:, None]
      nonfinites.append(nonfinite)
      avails.append(allowed)
      fits.append(fit)
      level, canon_u, canon_v, level_ok = _canonical_vertex_key(
          flat, child_unit, child_valuation, fit, key_dtype
      )
      in_ranges.append(level_ok)
      keys[0].append(level)
      keys[1].append(canon_u)
      keys[2].append(canon_v)

    primes = {x.p for x in p_leaves}
    if len(primes) > 1:
      raise ValueError(f'All PArray parameters must share one prime: {primes}.')
    d = h.tick.shape[0]
    if sum(x.unit.size for x in p_leaves) != d:
      raise ValueError(
          f'params has {sum(x.unit.size for x in p_leaves)} coordinates,'
          f' state has {d}.'
      )
    if (
        p_leaves
        and p_leaves[0].p + 1 != state.last_selection.estimates.shape[1]
    ):
      raise ValueError(
          f'params prime p={p_leaves[0].p} disagrees with state'
          f' (p={state.last_selection.estimates.shape[1] - 1}).'
      )
    if slopes.groups.shape != (d,):
      raise ValueError(
          f'slopes.groups has shape {slopes.groups.shape}, expected {(d,)}.'
      )

    select_key, next_key = jax.random.split(sched.key)
    next_step_count = _selection.increment_step(sched.step_count)
    if not p_leaves:
      empty = treedef.unflatten([None] * len(leaves))
      updates = _movement.clip(
          params,
          empty,
          empty,
          jnp.asarray(device_rate, dtype=_array.LOG_RADIUS_DTYPE),
          state.rules,
      )
      return updates, dataclasses.replace(
          state,
          schedule=dataclasses.replace(
              sched, key=next_key, step_count=next_step_count
          ),
      )

    slopes_flat = jnp.concatenate(slope_leaves)
    available = jnp.concatenate(avails)
    margin = jnp.concatenate(margins)
    vertex_down = jnp.concatenate(downs)
    input_finite = ~jnp.concatenate(nonfinites)
    vertex = jnp.concatenate(vertices)
    in_range = jnp.concatenate(in_ranges)
    fit = jnp.concatenate(fits)
    vertex_key = (
        jnp.concatenate(keys[0]),
        jnp.concatenate(keys[1]),
        jnp.concatenate(keys[2]),
    )
    coord_ids = jnp.arange(d, dtype=jnp.int32)

    selected, next_awaiting = _selection.select_coordinates(
        sched.awaiting, slopes.groups, select_key
    )
    visit = functools.partial(
        _visit,
        beta=beta,
        b2=b2,
        second_moment=second_moment,
        epsilon=epsilon,
    )
    visited, ray, speed, evicted, ok, diagnostics = jax.vmap(
        visit,
        in_axes=(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, None, None, 0),
    )(
        h,
        slopes_flat,
        available,
        margin,
        vertex_down,
        input_finite,
        vertex,
        in_range,
        fit,
        vertex_key,
        sched.seed,
        sched.step_count,
        coord_ids,
    )

    keep = selected & ok

    def pick(new, old):
      mask = keep.reshape((d,) + (1,) * (new.ndim - 1))
      return jnp.where(mask, new, old)

    history = jax.tree_util.tree_map(pick, visited, h)
    ray = jnp.where(selected, ray, -1)
    speed = jnp.where(selected, speed, 0.0)

    ray_leaves, speed_leaves, offset = [], [], 0
    for leaf in leaves:
      if not _movement.is_parray(leaf):
        ray_leaves.append(None)
        speed_leaves.append(None)
        continue
      n = leaf.unit.size
      ray_leaves.append(ray[offset : offset + n].reshape(leaf.shape))
      speed_leaves.append(speed[offset : offset + n].reshape(leaf.shape))
      offset += n
    updates, moved, arrived, clipped = _movement.clip_with_events(
        params,
        treedef.unflatten(ray_leaves),
        treedef.unflatten(speed_leaves),
        device_rate,
        state.rules,
    )

    def masked(x):
      mask = selected.reshape((d,) + (1,) * (x.ndim - 1))
      return jnp.where(mask, x, jnp.zeros_like(x))

    next_state = MomentumState(
        rules=state.rules,
        last_events=_movement.MoveEvents(
            moved=moved,
            arrived=arrived,
            clipped=clipped,
            released=jnp.asarray(False),
        ),
        eviction_count=(
            state.eviction_count
            + jnp.sum(
                jnp.where(selected, evicted.astype(jnp.int32), 0),
                dtype=jnp.int32,
            )
        ),
        schedule=_descent.ScheduleState(
            key=next_key,
            seed=sched.seed,
            step_count=next_step_count,
            awaiting=next_awaiting,
        ),
        vertex_capacity=state.vertex_capacity,
        second_moment=state.second_moment,
        history=history,
        last_selection=Selection(selected, *(masked(x) for x in diagnostics)),
    )
    return updates, next_state

  return _descent.GradientTransformation(init=init, update=update)


def momentum(
    *,
    learning_rate: Any,
    key: Any,
    rules: _movement.MovementRules,
    beta: float,
    vertex_capacity: int = 1,
) -> _descent.GradientTransformation:
  """Internal Momentum builder backing `optimizers.sgd(momentum=...)`."""
  return _transformation(
      learning_rate=learning_rate,
      key=key,
      rules=rules,
      beta=beta,
      beta_name='momentum',
      b2=None,
      second_moment=None,
      epsilon=1.0,
      vertex_capacity=vertex_capacity,
  )


def adam(
    *,
    learning_rate: Any,
    key: Any,
    rules: _movement.MovementRules,
    b1: float = 0.9,
    b2: float = 0.999,
    eps: float = 1e-8,
    vertex_capacity: int = 1,
    second_moment: SecondMoment | str = SecondMoment.SCALAR,
) -> _descent.GradientTransformation:
  """Adam on parameter disks.

  Each update selects one coordinate per coupled group, updates its first and
  second moments from `Slopes`, and moves along the direction maximizing
  adaptive quadratic improvement `max(0, -m(q)) * s(q)` where
  `s(q) = max(0, -m(q)) / (sqrt(v(q)) + eps)`, clipped at the first vertex.
  If a coordinate has a non-finite slope or margin on an allowed direction, has
  a non-finite `vertex_down` where children are allowed, or overflows `float32`
  moment or estimate arithmetic, it stays stationary on that update with its
  prior finite history intact and evicts no stored vertex.

  Args:
    learning_rate: Requested time of each step: a positive `int`, float, or
      scalar floating `jax.Array`. An array can be an argument of a jitted step,
      so that one compilation serves many values.
    key: Integer seed or typed `jax.random.key(...)` for turn selection and tie
      breaks. Legacy `jax.random.PRNGKey` arrays are not supported.
    rules: Movement choices (`MovementRules`).
    b1: First-moment exponential decay in `[0, 1)`.
    b2: Second-moment exponential decay in `[0, 1)`.
    eps: Positive constant added to the root of the second moment.
    vertex_capacity: Positive integer number of recently visited vertices
      retained per coordinate under LRU eviction (default `1`). Set larger (e.g.
      `64`) and check `state.eviction_count == 0` for unbounded vertex memory.
    second_moment: Second-moment law: `SecondMoment.SCALAR` (`'scalar'`,
      default, one scalar EMA per coordinate, no per-vertex second-moment table)
      or `SecondMoment.PAIRED` (`'paired'`, paired radial/local per-vertex
      second moments).

  Returns:
    The optimizer (`GradientTransformation`). `update(slopes, state, params)`
    requires `Slopes` with `vertex_down` from `pml.value_and_grad` and an
    `OptState` from `init(params)`.
  """
  return _transformation(
      learning_rate=learning_rate,
      key=key,
      rules=rules,
      beta=b1,
      beta_name='b1',
      b2=b2,
      second_moment=check_second_moment(second_moment),
      epsilon=eps,
      vertex_capacity=vertex_capacity,
  )
