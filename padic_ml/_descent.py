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

"""Coordinate descent over coupled parameter groups."""

from collections.abc import Callable
import dataclasses
import math
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from padic_ml import _array
from padic_ml import _movement
from padic_ml import _selection
from padic_ml import _tangent

_LOG_RADIUS_SCALAR = _array.LOG_RADIUS_DTYPE.type


# Opaque PyTree alias matching optax.OptState; concrete structure depends on
# the optimizer.
OptState = Any


class GradientTransformation(NamedTuple):
  """An optimizer as an `init`/`update` pair, as in Optax."""

  init: Callable[[Any], OptState]
  update: Callable[..., tuple[Any, OptState]]


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class ScheduleState:
  """Internal coordinate-turn and tie-breaking scheduler state.

  Attributes:
    key: JAX PRNG key used for coordinate turn selection.
    seed: Initial JAX PRNG key used for deterministic tie breaking.
    step_count: `(2,)` `uint32` `[lo, hi]` committed-step counter for tie
      breaking.
    awaiting: `(num_params,)` bool mask of coordinates awaiting a turn.
  """

  key: jax.Array
  seed: jax.Array
  step_count: jax.Array
  awaiting: jax.Array


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class DescentState:
  """Internal optimizer state for plain `sgd` (`momentum=None`).

  Attributes:
    rules: Explicit `MovementRules` (static pytree metadata).
    last_events: `MoveEvents` from the most recent update.
    schedule: Internal coordinate-turn and tie-breaking scheduler state; layout
      may evolve in future releases.
  """

  rules: _movement.MovementRules = dataclasses.field(metadata=dict(static=True))
  last_events: _movement.MoveEvents
  schedule: ScheduleState


def device_time(learning_rate: Any) -> Any:
  """Converts a host int or float `learning_rate` to `LOG_RADIUS_DTYPE`.

  Python `int` and `float` scalars and NumPy `np.integer` and `np.floating`
  scalars (excluding booleans) are converted to `LOG_RADIUS_DTYPE` scalars.
  Other values, including concrete or traced `jax.Array`s, are returned
  unchanged.

  Args:
    learning_rate: Requested step time.

  Returns:
    `learning_rate` converted to `LOG_RADIUS_DTYPE` if it is a host int or
    float scalar, otherwise `learning_rate` unchanged.
  """
  if isinstance(learning_rate, (bool, np.bool_)):
    return learning_rate
  if isinstance(learning_rate, (int, float, np.integer, np.floating)):
    try:
      as_float = float(learning_rate)
    except OverflowError:
      return _LOG_RADIUS_SCALAR(np.inf if learning_rate > 0 else -np.inf)
    with np.errstate(over='ignore'):
      return _LOG_RADIUS_SCALAR(as_float)
  return learning_rate


def normalize_key(key: Any) -> jax.Array:
  """Converts an integer seed or typed JAX PRNG key into a typed JAX PRNG key.

  A seed may be a Python `int`, a scalar NumPy integer, or a 0-d integer
  `jax.Array` (including a traced one under `jax.jit` or `jax.vmap`). Typed
  keys must be scalar (`shape == ()`). Legacy `jax.random.PRNGKey` arrays are
  not supported.

  Args:
    key: Integer seed or scalar typed `jax.random.key(...)`.

  Returns:
    Normalized scalar typed JAX PRNG key array.
  """
  return _selection.normalize_key(key)


def check_learning_rate(learning_rate: Any) -> None:
  """Raises unless `learning_rate` is positive, finite, and normal.

  Accepts an `int`, `float`, `np.integer`, `np.floating`, or scalar floating
  `jax.Array`. Values must be finite and at least the normal minimum of
  `LOG_RADIUS_DTYPE` after conversion (subnormals are treated as zero by
  movement checks). An array's value is checked when it is concrete; a traced
  array (a learning rate passed into a jitted step) is not checked, so that
  one compiled step serves every value.

  Args:
    learning_rate: The requested time.

  Raises:
    TypeError: If `learning_rate` is a boolean or not a scalar real/array.
    ValueError: If a concrete `learning_rate` is non-positive, non-finite,
      subnormal, or overflows `LOG_RADIUS_DTYPE`.
  """
  if isinstance(learning_rate, (bool, np.bool_)):
    raise TypeError('learning_rate must be numeric, not bool.')
  if isinstance(learning_rate, jax.Array):
    if learning_rate.shape or not jnp.issubdtype(
        learning_rate.dtype, jnp.floating
    ):
      raise TypeError(
          'An array learning_rate must be a floating scalar, got shape'
          f' {learning_rate.shape} and dtype {learning_rate.dtype}.'
      )
    try:
      rate = float(learning_rate)
    except jax.errors.ConcretizationTypeError:
      return
    if not (math.isfinite(rate) and rate > 0.0):
      raise ValueError(
          f'learning_rate must be positive and finite, got {learning_rate!r}.'
      )
    rate32 = float(learning_rate.astype(_array.LOG_RADIUS_DTYPE))
  elif isinstance(learning_rate, (int, float, np.integer, np.floating)):
    rate32 = float(device_time(learning_rate))
  else:
    raise TypeError(
        'learning_rate must be a Python or NumPy int or float scalar, or a'
        f' scalar floating jax.Array, got {type(learning_rate).__name__}.'
    )
  min_normal = float(jnp.finfo(_array.LOG_RADIUS_DTYPE).tiny)
  if not (math.isfinite(rate32) and rate32 >= min_normal):
    raise ValueError(
        'learning_rate must be positive, finite, and normal in'
        f' {_array.LOG_RADIUS_DTYPE.name} (>= {min_normal:.3e}), got'
        f' {learning_rate!r}.'
    )


def ray_availability(
    leaf: _array.PArray, rules: _movement.MovementRules
) -> jax.Array:
  """Per-element directions the movement rules allow, `(*leaf_shape, p + 1)`.

  Indexed as `Slopes.values`. Downward directions need a finite radius below
  capacity; the upward one a finite radius (or a point under `Vertex.CROSS`)
  and, under `Domain.Z_P`, a negative log radius.

  Args:
    leaf: Parameter `PArray`.
    rules: Movement choices (`MovementRules`).

  Returns:
    Boolean availability mask of shape `(*leaf.shape, leaf.p + 1)`.
  """
  p = leaf.p
  log_r = leaf.log_radius
  is_finite = jnp.isfinite(log_r)
  is_neginf = jnp.isneginf(log_r)
  at_cap = _movement.at_capacity(leaf)

  down_ok = is_finite & (~at_cap)
  up_ok = is_finite
  if rules.upward_vertex is _movement.Vertex.CROSS:
    up_ok = up_ok | is_neginf
  if rules.domain is _movement.Domain.Z_P:
    up_ok = up_ok & ~_movement.is_nonneg(log_r)

  down_mask = jnp.broadcast_to(down_ok[..., None], (*leaf.shape, p))
  up_mask = up_ok[..., None]
  return jnp.concatenate([down_mask, up_mask], axis=-1)


def descent(
    *,
    learning_rate: Any,
    key: Any,
    rules: _movement.MovementRules,
) -> GradientTransformation:
  """Plain steepest coordinate descent without momentum.

  Args:
    learning_rate: Requested time of each step: a positive Python or NumPy int
      or float scalar (converted to `LOG_RADIUS_DTYPE`), or a scalar floating
      `jax.Array`. An array can be an argument of a jitted step, so that one
      compilation serves many values.
    key: Integer seed or typed `jax.random.key(...)` for turn selection and tie
      breaks. Legacy `jax.random.PRNGKey` arrays are not supported.
    rules: Movement choices.

  Returns:
    The optimizer. `update(slopes, state, params)` takes `Slopes`.
  """
  _movement.check_rules(rules)
  check_learning_rate(learning_rate)
  device_rate = device_time(learning_rate)
  init_key = normalize_key(key)

  def init(params: Any) -> DescentState:
    leaves, _ = jax.tree_util.tree_flatten(params, is_leaf=_movement.is_parray)
    p_leaves = [leaf for leaf in leaves if _movement.is_parray(leaf)]
    primes = {leaf.p for leaf in p_leaves}
    if len(primes) > 1:
      raise ValueError(
          f'All PArray parameter leaves must share prime p, got {primes}.'
      )
    num_params = sum(leaf.unit.size for leaf in p_leaves)
    return DescentState(
        rules=rules,
        last_events=_movement.MoveEvents(
            moved=jnp.zeros((num_params,), dtype=jnp.bool_),
            arrived=jnp.zeros((num_params,), dtype=jnp.bool_),
            clipped=jnp.asarray(False, dtype=jnp.bool_),
            released=jnp.asarray(False, dtype=jnp.bool_),
        ),
        schedule=ScheduleState(
            key=init_key,
            seed=init_key,
            step_count=_selection.init_step(),
            awaiting=jnp.ones((num_params,), dtype=jnp.bool_),
        ),
    )

  def update(
      slopes: _tangent.Slopes,
      state: DescentState,
      params: Any,
  ) -> tuple[_movement.Update, DescentState]:
    """One step from `slopes`.

    Args:
      slopes: `Slopes` from `pml.value_and_grad`.
      state: The optimizer state (`OptState` from `init`).
      params: The parameters.

    Returns:
      `(updates, state)`.
    """
    if slopes is None:
      raise ValueError('Slopes are required.')
    if not isinstance(slopes, _tangent.Slopes):
      raise TypeError(f'slopes must be Slopes, got {type(slopes).__name__}.')
    if not isinstance(state, DescentState):
      raise TypeError(
          f'state must be a DescentState, got {type(state).__name__}.'
      )
    if not isinstance(state.schedule, ScheduleState):
      raise TypeError(
          'state.schedule must be a ScheduleState, got'
          f' {type(state.schedule).__name__}.'
      )
    _movement.check_rules(state.rules)
    sched = state.schedule

    leaves, treedef = jax.tree_util.tree_flatten(
        params, is_leaf=_movement.is_parray
    )
    val_leaves = treedef.flatten_up_to(slopes.values)
    avail_leaves = treedef.flatten_up_to(slopes.available)
    margin_leaves = treedef.flatten_up_to(slopes.margins)

    flat_vals_list = []
    flat_avail_list = []
    flat_margins_list = []
    flat_bad_list = []
    p_leaves = []
    for leaf, v_leaf, a_leaf, m_leaf in zip(
        leaves, val_leaves, avail_leaves, margin_leaves, strict=True
    ):
      if not _movement.is_parray(leaf):
        continue
      p_leaves.append(leaf)
      p_plus_1 = leaf.p + 1
      expected_shape = (*leaf.shape, p_plus_1)
      v_arr = jnp.asarray(v_leaf, dtype=_array.LOG_RADIUS_DTYPE)
      a_arr = jnp.asarray(a_leaf, dtype=jnp.bool_)
      m_arr = jnp.asarray(m_leaf, dtype=_array.LOG_RADIUS_DTYPE)
      for field_name, arr in (
          ('values', v_arr),
          ('available', a_arr),
          ('margins', m_arr),
      ):
        if arr.shape != expected_shape:
          raise ValueError(
              f'slopes.{field_name} leaf has shape {arr.shape}, expected'
              f' {expected_shape} for parameter leaf of shape {leaf.shape} and'
              f' p={leaf.p}.'
          )
      v_arr = v_arr.reshape(-1, p_plus_1)
      a_arr = a_arr.reshape(-1, p_plus_1)
      m_arr = m_arr.reshape(-1, p_plus_1)
      geom_a = ray_availability(leaf, state.rules).reshape(-1, p_plus_1)
      allowed = a_arr & geom_a
      nonfinite = allowed & (~jnp.isfinite(v_arr) | ~jnp.isfinite(m_arr))
      flat_vals_list.append(v_arr)
      flat_avail_list.append(
          allowed & jnp.isfinite(v_arr) & jnp.isfinite(m_arr)
      )
      flat_margins_list.append(m_arr)
      flat_bad_list.append(jnp.any(nonfinite, axis=1))

    primes = {leaf.p for leaf in p_leaves}
    if len(primes) > 1:
      raise ValueError(
          f'All PArray parameter leaves must share prime p, got {primes}.'
      )
    num_params = sched.awaiting.shape[0]
    param_count = sum(leaf.unit.size for leaf in p_leaves)
    if param_count != num_params:
      raise ValueError(
          f'params has {param_count} coordinates, state has {num_params}.'
      )
    if slopes.groups.shape != (num_params,):
      raise ValueError(
          f'slopes.groups has shape {slopes.groups.shape}, expected'
          f' {(num_params,)}.'
      )

    select_key, next_key = jax.random.split(sched.key)
    next_step_count = _selection.increment_step(sched.step_count)

    if not p_leaves:
      empty_ray = treedef.unflatten([None] * len(leaves))
      empty_speed = treedef.unflatten([None] * len(leaves))
      updates = _movement.clip(
          params,
          empty_ray,
          empty_speed,
          jnp.asarray(device_rate, dtype=_array.LOG_RADIUS_DTYPE),
          state.rules,
      )
      next_state = DescentState(
          rules=state.rules,
          last_events=_movement.MoveEvents(
              moved=jnp.zeros((0,), dtype=jnp.bool_),
              arrived=jnp.zeros((0,), dtype=jnp.bool_),
              clipped=jnp.asarray(False, dtype=jnp.bool_),
              released=jnp.asarray(False, dtype=jnp.bool_),
          ),
          schedule=ScheduleState(
              key=next_key,
              seed=sched.seed,
              step_count=next_step_count,
              awaiting=sched.awaiting,
          ),
      )
      return updates, next_state

    flat_vals = jnp.concatenate(flat_vals_list, axis=0)
    flat_avail = jnp.concatenate(flat_avail_list, axis=0)
    flat_margins = jnp.concatenate(flat_margins_list, axis=0)
    has_nonfinite = jnp.concatenate(flat_bad_list, axis=0)

    selected_mask, next_awaiting = _selection.select_coordinates(
        sched.awaiting, slopes.groups, select_key
    )

    any_avail = jnp.any(flat_avail, axis=1) & ~has_nonfinite
    masked_vals = jnp.where(flat_avail, flat_vals, jnp.inf)
    s_best = jnp.min(masked_vals, axis=1)
    tied = flat_avail & (flat_vals == s_best[:, None])

    coord_ids = jnp.arange(flat_vals.shape[0], dtype=jnp.int32)
    chosen_ray = jax.vmap(
        lambda t_row, c_id: _selection.select_tied_ray(
            t_row, sched.seed, sched.step_count, c_id
        )
    )(tied, coord_ids)
    chosen_slope = jnp.take_along_axis(flat_vals, chosen_ray[:, None], axis=1)[
        :, 0
    ]
    # Tied rays share the slope but not the margin: gate on the chosen ray's.
    chosen_margin = jnp.take_along_axis(
        flat_margins, chosen_ray[:, None], axis=1
    )[:, 0]
    stay = (~any_avail) | (chosen_slope >= -chosen_margin)

    active_move = selected_mask & (~stay)
    speed_vec = jnp.where(
        active_move, jnp.maximum(0.0, -chosen_slope), 0.0
    ).astype(_array.LOG_RADIUS_DTYPE)
    ray_vec = jnp.where(
        active_move & (speed_vec > 0.0),
        chosen_ray,
        jnp.asarray(-1, dtype=jnp.int32),
    )

    ray_leaves = []
    speed_leaves = []
    offset = 0
    for leaf in leaves:
      if not _movement.is_parray(leaf):
        ray_leaves.append(None)
        speed_leaves.append(None)
        continue
      n = leaf.unit.size
      ray_leaves.append(ray_vec[offset : offset + n].reshape(leaf.shape))
      speed_leaves.append(speed_vec[offset : offset + n].reshape(leaf.shape))
      offset += n

    ray_tree = treedef.unflatten(ray_leaves)
    speed_tree = treedef.unflatten(speed_leaves)
    updates, moved_vec, arrived_vec, step_clipped = _movement.clip_with_events(
        params, ray_tree, speed_tree, device_rate, state.rules
    )

    last_events = _movement.MoveEvents(
        moved=moved_vec,
        arrived=arrived_vec,
        clipped=step_clipped,
        released=jnp.asarray(False, dtype=jnp.bool_),
    )
    next_state = DescentState(
        rules=state.rules,
        last_events=last_events,
        schedule=ScheduleState(
            key=next_key,
            seed=sched.seed,
            step_count=next_step_count,
            awaiting=next_awaiting,
        ),
    )
    return updates, next_state

  return GradientTransformation(init=init, update=update)
