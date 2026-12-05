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

"""Movement of parameter disks along their tangent directions, with clipping."""

import dataclasses
import enum
import functools
from typing import Any

import jax
import jax.numpy as jnp
from padic_ml import _array


class Domain(enum.Enum):
  """Parameter domain: the closed unit disk Z_p, or all of Q_p."""

  Z_P = 'Z_p'
  Q_P = 'Q_p'


class Vertex(enum.Enum):
  """What an upward move does when it reaches a vertex.

  An exact point (log radius -inf) has vertices arbitrarily close above it, so
  under `STOP` it stays fixed.
  """

  STOP = 'stop'
  CROSS = 'cross'


@dataclasses.dataclass(frozen=True, kw_only=True)
class MovementRules:
  """Explicit movement choices; every field is required.

  Attributes:
    domain: `Domain.Z_P` forbids moving above the Gauss point.
    upward_vertex: Whether an upward move stops at the next vertex.
  """

  domain: Domain
  upward_vertex: Vertex

  def __post_init__(self):
    for name, kind in (
        ('domain', Domain),
        ('upward_vertex', Vertex),
    ):
      if not isinstance(getattr(self, name), kind):
        raise TypeError(f'{name} must be a {kind.__name__}.')


@functools.partial(
    jax.tree_util.register_dataclass,
    data_fields=('ray', 'speed', 'time', 'landed'),
    meta_fields=('rules',),
)
@dataclasses.dataclass(frozen=True)
class Update:
  """Parameter update produced by an optimizer and consumed by `apply_updates`.

  Attributes:
    ray: PyTree matching `params`'s `PArray`-leaf structure; each leaf is an
      integer array matching the leaf's unit dtype, of shape `(*leaf_shape,)`,
      giving the ray index (`0..p-1` down via digit at a vertex or `0` down on
      an open edge, `p` up, `-1` stationary). Non-PArray leaves are `None`.
    speed: PyTree matching `params`'s `PArray`-leaf structure; each leaf is a
      non-negative float array of shape `(*leaf_shape,)`. Non-PArray leaves are
      `None`.
    time: Scalar float common clipped step time `h >= 0`.
    rules: `MovementRules` governing the domain and upward vertices (static
      pytree metadata).
    landed: Optional PyTree matching `ray` of `bool` arrays marking coordinates
      that arrived at a vertex, or `None`.
  """

  ray: Any
  speed: Any
  time: Any
  rules: MovementRules
  landed: Any = None


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class MoveEvents:
  """Per-step movement and scheduling events.

  Arrival times are compared in the log radius dtype (`float32`). Two arrivals
  whose times round to the same value land in the same step, and an arrival
  within a few units in the last place (ULPs) of another may be ordered either
  way.

  Attributes:
    moved: `(num_params,)` bool mask of coordinates that moved.
    arrived: `(num_params,)` bool mask of coordinates that landed at a vertex.
    clipped: `()` bool indicating whether the step was clipped before the
      requested time.
    released: `()` bool indicating whether arrival holds were released.
  """

  moved: jax.Array
  arrived: jax.Array
  clipped: jax.Array
  released: jax.Array


def is_parray(x: Any) -> bool:
  """Whether `x` is a parameter disk array (`PArray`)."""
  return isinstance(x, _array.PArray)


def check_rules(rules: MovementRules) -> None:
  """Raises unless `rules` is a `MovementRules`."""
  if not isinstance(rules, MovementRules):
    raise TypeError(
        f'rules must be a MovementRules, got {type(rules).__name__}.'
    )


# IEEE-754 layout per float dtype: (unsigned bits dtype, significand bits,
# exponent mask, exponent bias).
_FLOAT_LAYOUTS = {
    jnp.dtype(jnp.float32): (jnp.uint32, 23, 0xFF, 127),
    jnp.dtype(jnp.float64): (jnp.uint64, 52, 0x7FF, 1023),
}


def _bits(x: jax.Array) -> tuple[jax.Array, int, int, int]:
  """Raw IEEE-754 bits of `x`, with its significand bits, exponent mask, bias.

  Reading the bits avoids float comparisons and rounding, which treat subnormals
  as zero on backends that flush them (denormals-are-zero, DAZ, and
  flush-to-zero, FTZ).

  Args:
    x: `float32` or `float64` array.

  Returns:
    `(bits, mant_bits, exp_mask, bias)`.
  """
  if x.dtype not in _FLOAT_LAYOUTS:
    raise TypeError(f'Expected float32 or float64, got {x.dtype}.')
  uint, mant_bits, exp_mask, bias = _FLOAT_LAYOUTS[x.dtype]
  return jax.lax.bitcast_convert_type(x, uint), mant_bits, exp_mask, bias


def _sign_and_exponent(x: jax.Array) -> tuple[jax.Array, jax.Array]:
  """Sign bit and raw exponent field of each value of `x`."""
  bits, mant_bits, exp_mask, _ = _bits(x)
  t = bits.dtype.type
  sign = bits >> t(8 * bits.dtype.itemsize - 1)
  return sign, (bits >> t(mant_bits)) & t(exp_mask)


def is_pos_finite(x: jax.Array) -> jax.Array:
  """Whether each value is positive, finite and normal (`>= finfo.tiny`).

  Subnormals count as zero, so callers never divide by them.

  Args:
    x: `float32` or `float64` array.

  Returns:
    Boolean mask.
  """
  sign, exp = _sign_and_exponent(x)
  exp_mask = _FLOAT_LAYOUTS[x.dtype][2]
  return (sign == 0) & (exp > 0) & (exp < exp_mask)


def is_nonneg(x: jax.Array) -> jax.Array:
  """Whether each value is +0.0, -0.0 or positive (including subnormals).

  +inf counts as nonnegative; NaN of either sign does not.

  Args:
    x: `float32` or `float64` array.

  Returns:
    Boolean mask.
  """
  bits, mant_bits, exp_mask, _ = _bits(x)
  t = bits.dtype.type
  sign_bit = t(1) << t(8 * bits.dtype.itemsize - 1)
  _, exp = _sign_and_exponent(x)
  is_nan = (exp == t(exp_mask)) & ((bits & t((1 << mant_bits) - 1)) != 0)
  return (((bits & sign_bit) == 0) | (bits == sign_bit)) & ~is_nan


def _subnormal_masks(x: jax.Array) -> tuple[jax.Array, jax.Array]:
  """Returns `(pos_subnormal, neg_subnormal)` masks from raw bits."""
  bits, mant_bits, _, _ = _bits(x)
  t = bits.dtype.type
  sign, exp = _sign_and_exponent(x)
  nonzero = (bits & t((1 << mant_bits) - 1)) != 0
  sub_nz = (exp == 0) & nonzero
  return sub_nz & (sign == 0), sub_nz & (sign != 0)


def floor(x: jax.Array) -> jax.Array:
  """Evaluates `floor(x)` without flushing subnormals to zero."""
  pos_sub, neg_sub = _subnormal_masks(x)
  return jnp.where(neg_sub, -1.0, jnp.where(pos_sub, 0.0, jnp.floor(x)))


def ceil(x: jax.Array) -> jax.Array:
  """Evaluates `ceil(x)` without flushing subnormals to zero."""
  pos_sub, neg_sub = _subnormal_masks(x)
  return jnp.where(pos_sub, 1.0, jnp.where(neg_sub, 0.0, jnp.ceil(x)))


def is_vertex(log_radius: jax.Array) -> jax.Array:
  """Whether each radius p**log_radius is a vertex (integer log radius)."""
  bits, mant_bits, exp_mask, bias = _bits(log_radius)
  t = bits.dtype.type
  _, exp = _sign_and_exponent(log_radius)
  mant = bits & t((1 << mant_bits) - 1)
  is_zero = (bits << t(1)) == 0
  # Exponents at or above int_exp leave no fractional significand bits.
  int_exp = bias + mant_bits
  all_integer = (exp >= int_exp) & (exp < exp_mask)
  mid_range = (exp >= bias) & (exp < int_exp)
  frac_bits = jnp.where(mid_range, t(int_exp) - exp, t(1))
  frac_mask = (t(1) << frac_bits) - t(1)
  return is_zero | all_integer | (mid_range & ((mant & frac_mask) == 0))


def level_in_range(
    log_radius: jax.Array, dtype: jnp.dtype
) -> tuple[jax.Array, jax.Array]:
  """The level n = -log_p r as `dtype`, and whether it is in range.

  In range means finite, inside the valuation dtype, and such that the log
  radius dtype holds both n and the child level n + 1 exactly: n in
  [-2**24, 2**24 - 1] for `float32`. Past 2**24 - 1, the child's log radius
  -(n + 1) would round back to -n, so descent would land on the same radius
  forever. Out-of-range levels are returned as 0.

  Args:
    log_radius: Array of log radii.
    dtype: Target integer dtype for the returned level.

  Returns:
    `(level, in_range)`: integer levels (0 where out of range) and boolean mask.
  """
  info = jnp.iinfo(dtype)
  # Every integer in [-exact_max, exact_max] is exact in the log radius dtype.
  exact_max = 1 << (jnp.finfo(log_radius.dtype).nmant + 1)
  safe_min = max(int(info.min), -exact_max)
  safe_max = min(int(info.max), exact_max - 1)
  raw = jnp.where(jnp.isfinite(log_radius), -jnp.round(log_radius), 0.0)
  in_range = jnp.isfinite(log_radius) & (raw >= safe_min) & (raw <= safe_max)
  return jnp.where(in_range, raw, 0.0).astype(dtype), in_range


def _child_parts(
    x: _array.PArray,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
  """Digit-independent parts of the children below each vertex of `x`.

  The child via digit rho is `rho` (with valuation `level`, or 0 for rho = 0)
  where `vanishes`, else `residue + rho * p_kept` with the valuation of `x`.

  Args:
    x: Parameter disks.

  Returns:
    `(residue, p_kept, level, vanishes, fits)`.
  """
  p = x.p
  unit, valuation = x.unit, x.valuation
  k = _array.pinfo(p, unit.dtype).digits
  info = jnp.iinfo(valuation.dtype)
  level, in_range = level_in_range(x.log_radius, valuation.dtype)
  # c is 0 modulo p**n: every child is rho p**n.
  vanishes = (unit == 0) | (level <= valuation)
  # kept = level - valuation digits survive; compare without overflow.
  short = jnp.where(
      level >= int(info.min) + (k - 1), level - (k - 1) <= valuation, True
  )
  fits = in_range & (vanishes | short)
  kept = jnp.where(vanishes | ~fits, 0, level - valuation)
  p_kept = jnp.asarray(p, dtype=unit.dtype) ** kept.astype(unit.dtype)
  # The remainder is in [0, p**kept), so it holds the kept digits of a negative
  # unit as well; it is coprime to p because the unit is.
  residue = jnp.remainder(unit, p_kept)
  return residue, p_kept, level, vanishes, fits


def children(
    x: _array.PArray,
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Centers of the p child disks below each vertex, as (unit, valuation).

  For a disk zeta_{c, r} with r = p**-n, the child via digit rho has center
  c' + rho p**n, where c' is c with every digit at depth >= n set to zero
  (c modulo p**n). Exact integer operations; any representative c of the disk
  gives the same children. The child via digit 0 has the canonical center c'
  of the disk itself.

  Args:
    x: Parameter disks. Elements whose log radius is not an integer give
      unspecified children.

  Returns:
    `(unit, valuation, fits)`: the canonical unit and valuation of each child,
    with the digit on a new last axis of length p, and whether the vertex is in
    range and its children's units fit the unit dtype (`pinfo(p, dtype)`).
    Where `fits` is False the children are unspecified and the disk does not
    descend.
  """
  residue, p_kept, level, vanishes, fits = _child_parts(x)
  rho = jnp.arange(x.p, dtype=x.unit.dtype)
  child_unit = jnp.where(
      vanishes[..., None],
      rho,
      residue[..., None] + rho * p_kept[..., None],
  )
  child_valuation = jnp.where(
      vanishes[..., None],
      jnp.where(rho == 0, 0, level[..., None]).astype(x.valuation.dtype),
      jnp.broadcast_to(x.valuation[..., None], child_unit.shape),
  )
  return child_unit, child_valuation, fits


def at_capacity(x: _array.PArray) -> jax.Array:
  """Whether each vertex's next digit exceeds the unit dtype's capacity.

  Args:
    x: Parameter `PArray`.

  Returns:
    Boolean mask: `True` at a vertex whose children do not fit (`children`),
    including a level outside the valuation dtype or the log radius dtype's
    exact integers; `False` off vertices.
  """
  _, _, _, _, fits = _child_parts(x)
  return is_vertex(x.log_radius) & ~fits


def child_substitution(
    x: _array.PArray, digit: jax.Array, mask: jax.Array
) -> tuple[jax.Array, jax.Array]:
  """`(unit, valuation)` of the child via `digit` where `mask`, else of `x`."""
  residue, p_kept, level, vanishes, _ = _child_parts(x)
  rho = jnp.clip(jnp.where(mask, digit, 0), 0, x.p - 1).astype(x.unit.dtype)
  unit = jnp.where(vanishes, rho, residue + rho * p_kept)
  valuation = jnp.where(
      vanishes, jnp.where(rho == 0, 0, level), x.valuation
  ).astype(x.valuation.dtype)
  return jnp.where(mask, unit, x.unit), jnp.where(mask, valuation, x.valuation)


# ---- leaf geometry, clipping, and movement updates ---------------------------


@dataclasses.dataclass(frozen=True)
class _LeafGeometry:
  """Movement masks, vertex arrival times and target levels for one leaf.

  Attributes:
    active: Coordinates that move for a positive step time.
    is_up: Coordinates on the upward ray.
    is_down: Coordinates on a downward ray.
    is_finite: Coordinates with a finite log radius.
    is_exact: Exact points (log radius -inf).
    is_vertex: Coordinates at a vertex.
    clips: Active coordinates with a vertex or domain endpoint ahead.
    t_hit: Arrival time at that vertex (`inf` where `clips` is False).
    target_level: Log radius of that vertex.
    log_radius: Log radii.
    speed: Speeds.
  """

  active: jax.Array
  is_up: jax.Array
  is_down: jax.Array
  is_finite: jax.Array
  is_exact: jax.Array
  is_vertex: jax.Array
  clips: jax.Array
  t_hit: jax.Array
  target_level: jax.Array
  log_radius: jax.Array
  speed: jax.Array


def _log_pos(x: jax.Array) -> jax.Array:
  """`log(x)` where `x > 0`, else `-inf`, without calling `log` on `<= 0`."""
  pos = x > 0.0
  return jnp.where(pos, jnp.log(jnp.where(pos, x, 1.0)), -jnp.inf)


def _leaf_geometry(
    x: _array.PArray,
    ray: jax.Array,
    speed: jax.Array,
    rules: MovementRules,
) -> _LeafGeometry:
  """Computes movement masks, vertex arrival times, and target levels."""
  float_dtype = x.log_radius.dtype
  log_radius = x.log_radius
  s = speed.astype(float_dtype)
  p = jnp.asarray(x.p, dtype=float_dtype)
  log_p = jnp.log(p)
  is_up = ray == x.p
  is_down = (ray >= 0) & (ray < x.p)
  is_finite = jnp.isfinite(log_radius)
  is_exact = jnp.isneginf(log_radius)
  vertex = is_vertex(log_radius)

  if rules.domain is Domain.Z_P:
    # The bit test keeps a subnormal negative log radius below the Gauss point.
    zp_blocked = is_up & is_nonneg(log_radius)
  else:
    zp_blocked = jnp.zeros_like(is_up)

  if rules.upward_vertex is Vertex.STOP:
    exact_up_blocked = is_exact & is_up
  else:
    exact_up_blocked = jnp.zeros_like(is_up)

  active = (
      (is_up | is_down)
      & is_pos_finite(s)
      & ~zp_blocked
      & ~(is_down & at_capacity(x))
      & ~(is_down & is_exact)
      & ~exact_up_blocked
      & (is_finite | is_exact)
  )

  # Downward vertex distance delta_down = p**log_radius - p**target_down.
  safe_log_radius = jnp.where(is_finite, log_radius, 0.0)
  r_finite = p**safe_log_radius
  target_down = jnp.where(vertex, safe_log_radius - 1.0, floor(safe_log_radius))
  gap_down = jnp.where(vertex, 1.0, safe_log_radius - target_down)
  expm1_down = jnp.expm1(gap_down * log_p)
  delta_down = jnp.where(
      vertex,
      r_finite * (1.0 - 1.0 / p),
      p**target_down * expm1_down,
  )
  log_delta_down = jnp.where(
      vertex,
      safe_log_radius * log_p + jnp.log1p(-1.0 / p),
      target_down * log_p + _log_pos(expm1_down),
  )

  # Upward vertex or domain-endpoint distance delta_up.
  if rules.upward_vertex is Vertex.STOP:
    target_up = jnp.where(vertex, safe_log_radius + 1.0, ceil(safe_log_radius))
    # Stop when the next integer log radius is not representable in float_dtype
    # (target_up rounds back to safe_log_radius or skips by 2).
    up_unrepresentable = (
        is_up & is_finite & vertex & ((target_up - safe_log_radius) != 1.0)
    )
    active = active & ~up_unrepresentable
    gap_up = jnp.where(vertex, 1.0, target_up - safe_log_radius)
    neg_expm1_up = -jnp.expm1(-gap_up * log_p)
    delta_up = jnp.where(
        vertex,
        r_finite * (p - 1.0),
        (p**target_up) * neg_expm1_up,
    )
    log_delta_up = jnp.where(
        vertex,
        safe_log_radius * log_p + jnp.log(p - 1.0),
        target_up * log_p + _log_pos(neg_expm1_up),
    )
    clips_up = is_finite
  elif rules.domain is Domain.Z_P:
    target_up = jnp.zeros_like(safe_log_radius)
    delta_up = jnp.where(
        is_exact,
        jnp.ones_like(safe_log_radius),
        -jnp.expm1(jnp.minimum(safe_log_radius, 0.0) * log_p),
    )
    log_delta_up = jnp.where(is_exact, 0.0, _log_pos(delta_up))
    clips_up = jnp.ones_like(is_up)
  else:
    target_up = jnp.zeros_like(safe_log_radius)
    delta_up = jnp.full_like(safe_log_radius, jnp.inf)
    log_delta_up = jnp.full_like(safe_log_radius, jnp.inf)
    clips_up = jnp.zeros_like(is_up)

  clips = active & (is_down | (is_up & clips_up))
  delta = jnp.where(is_down, delta_down, delta_up)
  log_delta = jnp.where(is_down, log_delta_down, log_delta_up)
  safe_s = jnp.where(active, s, 1.0)
  # When delta overflows or underflows (including subnormals), compute
  # delta / speed in log space so normal arrival times remain accurate.
  use_log_t = clips & ~is_pos_finite(delta)
  safe_log_delta = jnp.where(use_log_t, log_delta, 0.0)
  raw_t_hit = jnp.where(
      use_log_t,
      jnp.exp(safe_log_delta - jnp.log(safe_s)),
      delta / safe_s,
  )
  # A distance that underflows to 0 still takes a positive time, so the
  # coordinate moves and lands on its vertex instead of stopping for good.
  t_hit = jnp.where(
      clips,
      jnp.maximum(raw_t_hit, jnp.finfo(float_dtype).tiny),
      jnp.inf,
  )

  return _LeafGeometry(
      active=active,
      is_up=is_up,
      is_down=is_down,
      is_finite=is_finite,
      is_exact=is_exact,
      is_vertex=vertex,
      clips=clips,
      t_hit=t_hit,
      target_level=jnp.where(is_down, target_down, target_up),
      log_radius=log_radius,
      speed=s,
  )


def clip_with_events(
    params: Any,
    ray: Any,
    speed: Any,
    requested_time: Any,
    rules: MovementRules,
) -> tuple[Update, jax.Array, jax.Array, jax.Array]:
  """Clips `requested_time` at the first vertex arrival across all leaves.

  Each moving coordinate's arrival time is its distance to the next vertex
  divided by its speed, in the log radius dtype (see `MoveEvents` for the
  limit). Exact points stay fixed under `Vertex.STOP`.

  Args:
    params: Parameter pytree (`PArray` leaves).
    ray: Per-leaf ray index pytree.
    speed: Per-leaf physical speed pytree.
    requested_time: Positive requested step duration.
    rules: Movement choices (`MovementRules`).

  Returns:
    `(update, moved, arrived, clipped)`: the `Update`, `(num_params,)` masks of
    coordinates that move and that land on a vertex, and whether the step was
    clipped before the requested time.
  """
  check_rules(rules)
  leaves, treedef = jax.tree_util.tree_flatten(params, is_leaf=is_parray)
  rays = treedef.flatten_up_to(ray)
  speeds = treedef.flatten_up_to(speed)

  parray_leaves = [leaf for leaf in leaves if is_parray(leaf)]
  primes = {leaf.p for leaf in parray_leaves}
  if len(primes) > 1:
    raise ValueError(f'All PArray parameters must share one prime: {primes}.')
  if parray_leaves:
    float_dtype = jnp.result_type(
        *(leaf.log_radius.dtype for leaf in parray_leaves)
    )
  else:
    float_dtype = jnp.asarray(requested_time).dtype
  requested_time = jnp.asarray(requested_time, dtype=float_dtype)

  geoms: list[_LeafGeometry | None] = []
  leaf_rays: list[jax.Array | None] = []
  min_t = jnp.asarray(jnp.inf, dtype=float_dtype)
  for leaf, ray_leaf, s_leaf in zip(leaves, rays, speeds, strict=True):
    if is_parray(leaf):
      ray = jnp.asarray(ray_leaf, dtype=leaf.unit.dtype)
      g = _leaf_geometry(
          leaf, ray, jnp.asarray(s_leaf, dtype=float_dtype), rules
      )
      geoms.append(g)
      leaf_rays.append(ray)
      if leaf.unit.size:
        min_t = jnp.minimum(min_t, jnp.min(g.t_hit))
    else:
      geoms.append(None)
      leaf_rays.append(None)

  h = jnp.minimum(requested_time, min_t)
  step_clipped = h < requested_time

  out_rays = []
  out_speeds = []
  out_landed = []
  moved_flat = []
  arrived_flat = []
  for g, ray in zip(geoms, leaf_rays, strict=True):
    if g is None or ray is None:
      out_rays.append(None)
      out_speeds.append(None)
      out_landed.append(None)
      continue
    landed = g.active & g.clips & (g.t_hit <= h)
    moved = g.active & is_pos_finite(h)
    out_rays.append(jnp.where(g.active, ray, -1))
    out_speeds.append(jnp.where(g.active, g.speed, 0.0))
    out_landed.append(landed)
    moved_flat.append(moved.reshape(-1))
    arrived_flat.append((moved & landed).reshape(-1))

  if moved_flat:
    moved_vec = jnp.concatenate(moved_flat)
    arrived_vec = jnp.concatenate(arrived_flat)
  else:
    moved_vec = jnp.zeros((0,), dtype=jnp.bool_)
    arrived_vec = jnp.zeros((0,), dtype=jnp.bool_)

  update = Update(
      ray=treedef.unflatten(out_rays),
      speed=treedef.unflatten(out_speeds),
      time=h,
      rules=rules,
      landed=treedef.unflatten(out_landed),
  )
  return update, moved_vec, arrived_vec, step_clipped


def clip(
    params: Any,
    ray: Any,
    speed: Any,
    requested_time: Any,
    rules: MovementRules,
) -> Update:
  """Clips `requested_time` at the first vertex any moving coordinate hits.

  Exact points stay fixed under `Vertex.STOP`; see `clip_with_events`.

  Args:
    params: Parameter pytree (`PArray` leaves).
    ray: Per-leaf ray index pytree.
    speed: Per-leaf physical speed pytree.
    requested_time: Positive requested step duration.
    rules: Movement choices (`MovementRules`).

  Returns:
    The clipped `Update`.
  """
  update, _, _, _ = clip_with_events(params, ray, speed, requested_time, rules)
  return update


def apply_updates(params: Any, updates: Update) -> Any:
  """Moves each parameter disk by its update, with child substitution."""
  if not isinstance(updates, Update):
    raise TypeError(f'updates must be an Update, got {type(updates).__name__}.')
  check_rules(updates.rules)

  leaves, treedef = jax.tree_util.tree_flatten(params, is_leaf=is_parray)
  rays = treedef.flatten_up_to(updates.ray)
  speeds = treedef.flatten_up_to(updates.speed)
  landed_leaves = (
      treedef.flatten_up_to(updates.landed)
      if updates.landed is not None
      else [None] * len(leaves)
  )

  out_leaves = []
  for leaf, ray_leaf, s_leaf, landed_leaf in zip(
      leaves, rays, speeds, landed_leaves, strict=True
  ):
    if not is_parray(leaf):
      out_leaves.append(leaf)
      continue

    float_dtype = leaf.log_radius.dtype
    h = jnp.asarray(updates.time, dtype=float_dtype)
    ray = jnp.asarray(ray_leaf, dtype=leaf.unit.dtype)
    g = _leaf_geometry(
        leaf, ray, jnp.asarray(s_leaf, dtype=float_dtype), updates.rules
    )
    moving = g.active & is_pos_finite(h)

    descend_vertex = moving & g.is_down & g.is_vertex
    new_unit, new_valuation = child_substitution(leaf, ray, descend_vertex)

    log_radius = g.log_radius
    p = jnp.asarray(leaf.p, dtype=float_dtype)
    log_p = jnp.log(p)
    if landed_leaf is not None:
      landed_mask = moving & jnp.asarray(landed_leaf, dtype=jnp.bool_)
    else:
      landed_mask = moving & g.clips & (g.t_hit <= h)

    # Compute the physical step in log space so large steps do not overflow to
    # +inf and tiny steps from exact points do not underflow to 0.
    safe_speed = jnp.where(moving, g.speed, 1.0)
    safe_h = jnp.where(is_pos_finite(h), h, 1.0)
    log_step_nat = jnp.log(safe_speed) + jnp.log(safe_h)
    log_step = log_step_nat / log_p

    safe_log_radius_down = jnp.where(moving & g.is_down, log_radius, 0.0)
    log_ratio = log_step_nat - safe_log_radius_down * log_p
    # A downward move that does not land stops short of the next vertex below,
    # so step < r (log_ratio < 0). Rounding near arrival can push log_ratio >= 0
    # or exp(log_ratio) >= 1, or let the interior update cross target_level;
    # clamp to target_level in both cases so the coordinate neither stalls nor
    # overshoots.
    down_interior = moving & g.is_down & ~landed_mask & (log_ratio < 0.0)
    safe_log_ratio = jnp.where(down_interior, log_ratio, -jnp.inf)
    ratio = jnp.exp(safe_log_ratio)
    down_strict = down_interior & (ratio < 1.0)
    safe_ratio = jnp.where(down_strict, ratio, 0.0)
    interior_log_down = safe_log_radius_down + jnp.log1p(-safe_ratio) / log_p
    log_down = jnp.where(
        down_strict,
        jnp.maximum(interior_log_down, g.target_level),
        g.target_level,
    )

    safe_log_radius_up = jnp.where(
        moving & g.is_up & g.is_finite, log_radius, 0.0
    )
    hi = jnp.maximum(safe_log_radius_up, log_step)
    diff = -jnp.abs(safe_log_radius_up - log_step)
    log_up = jnp.where(
        g.is_exact,
        log_step,
        hi + jnp.log1p(jnp.exp(diff * log_p)) / log_p,
    )
    log_up = jnp.where(g.clips, jnp.minimum(log_up, g.target_level), log_up)

    moved_log = jnp.where(
        landed_mask,
        g.target_level,
        jnp.where(g.is_down, log_down, log_up),
    )
    new_log_radius = jnp.where(moving, moved_log, log_radius).astype(
        float_dtype
    )

    out_leaves.append(
        _array.PArray(
            unit=new_unit,
            valuation=new_valuation,
            log_radius=new_log_radius,
            p=leaf.p,
        )
    )

  return treedef.unflatten(out_leaves)
