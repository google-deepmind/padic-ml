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

"""Slopes of a loss along every tangent direction of every parameter disk.

A parameter state theta_i = zeta_{c, r} has directions up (+), down (-) on an
open edge, and down via a digit rho in {0, ..., p - 1} at an inner vertex
r = p**-n. Their unit-speed paths change the radius at rate +1 or -1; down via
rho moves toward the child disk with center c + rho p**n, where c is taken with
digit a_n = 0. The slope of the loss L along a direction q of coordinate i is
the one-sided directional derivative D_{e_q} L along the unit velocity e_q that
moves theta_i alone.

Slopes are computed with `jax.jvp` through the `ops` code that computes the
forward radius rule, so the derivative of a maximum at a tie is the maximum
over the tied terms' derivatives (the one-sided maximum
`_numerics.one_sided_max`).
"""

from collections.abc import Callable, Iterable, Mapping, Sequence, Set as AbstractSet
import dataclasses
import fractions
import math
import operator
from typing import Any, NamedTuple, SupportsIndex

import jax
import jax.numpy as jnp
import jaxtyping as jt
from padic_ml import _array
from padic_ml import _grouping
from padic_ml import _movement
from padic_ml import _numerics

PArray = _array.PArray
typed = _array.typed

# Maximum number of rays evaluated in one inner jax.vmap chunk inside
# value_and_grad, bounding per-chunk parameter intermediates to O(d).
_RAY_CHUNK = 64

# Largest exact integer count and rounding unit in LOG_RADIUS_DTYPE.
_LOG_RADIUS_FINFO = jnp.finfo(_array.LOG_RADIUS_DTYPE)
_MAX_MEAN_COUNT = 1 << (int(_LOG_RADIUS_FINFO.nmant) + 1)
_ROUNDING_UNIT = float(_LOG_RADIUS_FINFO.eps) / 2.0


class _LeafSpec(NamedTuple):
  """Flattened per-leaf arrays and metadata used by ray evaluation."""

  shape: tuple[int, ...]
  offset: int
  size: int
  unit: jax.Array
  valuation: jax.Array
  log_radius_dtype: jnp.dtype
  child_unit: jax.Array
  child_valuation: jax.Array
  vertex: jax.Array
  finite: jax.Array
  out_of_range: jax.Array
  pos_speed: jax.Array
  neg_speed: jax.Array
  element: jax.Array


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class Slopes:
  """Slopes of the loss, one per parameter element and direction.

  Attributes:
    values: The parameters' structure, with `None` in place of every leaf that
      is not a `PArray` (such leaves are not parameters). Each `PArray` leaf
      becomes an array of shape `(*leaf_shape, p + 1)` holding the slope D_{e_q}
      L of the loss along direction q, with the dtype of the loss. Index `rho <
      p` is the downward direction via digit `rho` at a vertex (on an open edge,
      index 0 is down), index `p` is up. Entries of unavailable directions are
      0; available directions whose unit-speed derivative factor `1 / (r ln p)`
      overflows or underflows `float32` are `NaN`.
    available: Same structure, bool: whether each direction exists. At a vertex
      (integer log radius) all `p + 1` directions exist, except that the `p`
      downward directions are unavailable when the next digit exceeds the unit
      dtype's capacity. On an open edge, indices 0 and `p` exist. A point or an
      overflowed disk (non-finite log radius) has none. The domain
      (`MovementRules.domain`, e.g. no parent above the Gauss point under
      `Domain.Z_P`) is applied by the optimizer, not here.
    margins: Same structure and shape as `values`: the rounding bound (n + 40)
      2**-24 sum_i |x_i| of each slope, where x_i are the n contributions to the
      loss, one per entry of the loss array (n is the batch size times the
      number of outputs per example; each entry's tangent, divided by n when the
      loss is a mean). A slope within its margin of 0 is treated as 0 when
      deciding whether a coordinate moves; ties among candidate slopes use exact
      equality. Entries of unavailable directions are 0.
    groups: `(num_params,)` int32 coupled-group label per flattened coordinate
      (JAX flattening order over the `PArray` leaves, row-major within a leaf):
      the smallest coordinate index in its group.
    vertex_down: The parameters' structure, with `None` for leaves that are not
      `PArray`s. Each `PArray` leaf has the leaf's shape and the loss dtype: at
      a vertex whose children are available, each loss entry's smallest tangent
      among the p downward directions, reduced over the entries as the loss
      reduces them (mean or sum); 0 elsewhere.
  """

  values: Any
  available: Any
  margins: Any
  groups: jax.Array
  vertex_down: Any = None


def single_loss_record(
    records: Sequence[_array.LossRecord], total: Any = None
) -> _array.LossRecord:
  """Returns the unique recorded loss call or raises `ValueError`."""
  if len(records) != 1:
    raise ValueError(
        'The loss must call exactly one loss function (e.g.'
        ' `pml.losses.direct_loss(outputs, targets).mean()`) directly, not'
        ' inside a nested jax.jit, vmap or scan of the loss; found'
        f' {len(records)} calls.'
    )
  record = records[0]
  if total is not None:
    record_trace = getattr(record.losses, '_trace', None)
    total_trace = getattr(total, '_trace', None)
    if (
        record_trace is not None
        and total_trace is not None
        and record_trace is not total_trace
    ):
      raise ValueError(
          'The loss must call its loss function directly, not inside a nested'
          ' jax.jit, vmap or scan of the loss.'
      )
  if record.losses.ndim < 1:
    raise ValueError(
        'The loss function must return per-example losses with at least one'
        f' axis (batch, ...), got shape {record.losses.shape}.'
    )
  return record


def check_scalar(total: Any) -> jax.Array:
  """Validates that `total` is a scalar array."""
  total = jnp.asarray(total)
  if total.ndim != 0:
    raise ValueError(
        'The loss must return a scalar: the mean (or sum) of a loss function,'
        ' e.g. `pml.losses.direct_loss(outputs, targets).mean()`; got shape'
        f' {total.shape}.'
    )
  return total


def reduction_scale(
    jaxpr: Any, losses: Any, total: Any, batch: int
) -> fractions.Fraction:
  """How the scalar loss reduces the per-example losses: 1/count or 1.

  Walks the traced program backward from `total` to `losses` and accepts
  exactly `losses.sum()` or `losses.mean()` (a `reduce_sum` over all loss
  axes, optionally divided by the entry count), with float conversions in
  between.

  Args:
    jaxpr: Traced `jax.extend.core.Jaxpr` for the loss function.
    losses: `jax.extend.core.Var` in `jaxpr` for the per-example losses.
    total: `jax.extend.core.Var` in `jaxpr` for the scalar loss.
    batch: Fallback entry count when `losses.aval` has no `.size`.

  Returns:
    `Fraction(1, count)` for a mean, `Fraction(1)` for a sum.

  Raises:
    ValueError: When anything else follows the loss call, or when `.mean()` is
      taken over zero entries or more than `2**24` entries.
  """
  producer = {}
  for eqn in jaxpr.eqns:
    for var in eqn.outvars:
      producer[var] = eqn

  def fail(why: str) -> None:
    raise ValueError(
        'After the loss call, the loss must be exactly `.mean()` or `.sum()`'
        f' of its per-example losses ({why}).'
    )

  def literal(atom: Any) -> Any:
    return getattr(atom, 'val', None) if hasattr(atom, 'val') else None

  aval = getattr(losses, 'aval', None)
  ndim = int(aval.ndim) if aval is not None and hasattr(aval, 'ndim') else 1
  count = (
      int(aval.size)
      if aval is not None and hasattr(aval, 'size')
      else int(batch)
  )
  expected_axes = tuple(range(ndim))
  divided = summed = False
  var = total
  while var is not losses:
    if hasattr(var, 'val') or var not in producer:
      fail('the scalar does not come from the per-example losses')
    eqn = producer[var]
    name = eqn.primitive.name
    if name == 'convert_element_type' and jnp.issubdtype(
        eqn.params['new_dtype'], jnp.floating
    ):
      var = eqn.invars[0]
    elif name == 'div' and not summed and not divided:
      if count == 0:
        fail('cannot take the mean of zero loss entries')
      if count > _MAX_MEAN_COUNT:
        fail(
            f'mean over {count} loss entries exceeds the exact float32 count'
            f' limit {_MAX_MEAN_COUNT}'
        )
      divisor = literal(eqn.invars[1])
      if divisor is None or float(divisor) != float(count):
        fail(
            'found a division by something other than the number of loss'
            ' entries'
        )
      divided = True
      var = eqn.invars[0]
    elif name == 'reduce_sum' and not summed:
      if tuple(sorted(eqn.params['axes'])) != expected_axes:
        fail('found a sum over other than all loss axes')
      summed = True
      var = eqn.invars[0]
    else:
      fail(f'found {name!r}')
  if not summed:
    fail('found no sum over the loss axes')
  return fractions.Fraction(1, count) if divided else fractions.Fraction(1)


@typed
def child(
    x: jt.Shaped[PArray, '*N'], digit: jt.Int[jax.Array, '*#N'] | int
) -> jt.Shaped[PArray, '*N']:
  """The disk with the same radius, centered on the child via `digit`.

  At a vertex r = p**-n this is D(c' + digit p**n, r), with c' = c modulo
  p**n: the same disk as `x`, written with the representative that the
  downward path via `digit` keeps. Elements whose log radius is not an integer
  are returned unchanged.

  Args:
    x: Parameter disks.
    digit: Digit in [0, p), broadcastable to `x.shape`.

  Returns:
    The re-centered disks. Where the children do not fit (see
    `_movement.children`), the result is unspecified.
  """
  unit, valuation = _movement.child_substitution(
      x, jnp.asarray(digit), _movement.is_vertex(x.log_radius)
  )
  return PArray(unit=unit, valuation=valuation, log_radius=x.log_radius, p=x.p)


@typed
def available(x: jt.Shaped[PArray, '*N']) -> jt.Bool[jax.Array, '*N q']:
  """Whether each of the `p + 1` directions of each disk exists.

  Args:
    x: Parameter disks.

  Returns:
    Bool array of shape `(*x.shape, p + 1)`, indexed as `Slopes.values`.
  """
  _, _, fits = _movement.children(x)
  finite = jnp.isfinite(x.log_radius)
  vertex = _movement.is_vertex(x.log_radius)
  rho = jnp.arange(x.p)
  down = jnp.where(
      vertex[..., None], fits[..., None], finite[..., None] & (rho == 0)
  )
  return jnp.concatenate([down, finite[..., None]], axis=-1)


def _check_argnums(argnums: Any) -> int | tuple[int, ...]:
  """Validates `argnums`, returning an `int` or a tuple of distinct `int`s."""
  if isinstance(argnums, (bool, str, bytes, Mapping, AbstractSet)):
    raise TypeError(
        'argnums must be an integer or an ordered iterable of integers, got'
        f' {argnums!r}.'
    )
  try:
    return operator.index(argnums)
  except TypeError:
    pass
  try:
    items = tuple(argnums)
  except TypeError:
    raise TypeError(
        'argnums must be an integer or an iterable of integers, got'
        f' {argnums!r}.'
    ) from None
  if not items:
    raise ValueError('argnums must not be empty.')
  indices = []
  for item in items:
    if isinstance(item, bool):
      raise TypeError(f'argnums must hold integers, got {item!r}.')
    try:
      indices.append(operator.index(item))
    except TypeError:
      raise TypeError(f'argnums must hold integers, got {item!r}.') from None
  if len(set(indices)) != len(indices):
    raise ValueError(f'argnums must be distinct, got {tuple(indices)}.')
  return tuple(indices)


def _resolve_argnums(
    checked_argnums: int | tuple[int, ...], num_args: int
) -> int | tuple[int, ...]:
  """Maps `checked_argnums` to nonnegative indices among `num_args` args."""
  indices = (
      (checked_argnums,)
      if isinstance(checked_argnums, int)
      else checked_argnums
  )
  for i in indices:
    if not -num_args <= i < num_args:
      raise TypeError(
          f'Differentiating with respect to argnums={checked_argnums} requires'
          f' that argument to be passed positionally, but only {num_args}'
          ' positional arguments were passed.'
      )
  resolved = tuple(i % num_args for i in indices)
  if len(set(resolved)) != len(resolved):
    raise ValueError(
        f'argnums={checked_argnums} names the same argument twice among'
        f' {num_args} positional arguments.'
    )
  return resolved[0] if isinstance(checked_argnums, int) else resolved


def value_and_grad(
    fun: Callable[..., Any],
    argnums: SupportsIndex | Iterable[SupportsIndex] = 0,
    has_aux: bool = False,
) -> Callable[..., tuple[Any, Slopes]]:
  """Returns a function computing `fun` and its `Slopes`.

  `fun` returns a scalar loss: the mean (or sum) over examples of one loss
  function, e.g. `pml.losses.direct_loss(model(params, x), y).mean()` (or a
  pair `(loss, aux)` with `has_aux=True`). The loss records its per-example
  losses while `fun` is traced, and for every `PArray` element theta_j of the
  arguments selected by `argnums` and every direction q, the slope D_{e_q} L of
  the loss is computed as follows:

  1. Down via digit rho at a vertex r = p**-n substitutes the child center
     c' + rho p**n (where c' is c modulo p**n). Up and edge moves keep the
     center.
  2. `jax.jvp` of the per-example losses as a function of all log radii
     u = log_p r, with tangent du_j = +-1 / (r_j ln p) on theta_j (the
     unit-speed path changes r_j at rate +-1) and zero elsewhere; the mean
     (or sum, following `fun`) of the per-example tangents is the slope.
  3. `jax.lax.map` over chunks of directions, in two traces: the downward
     digit directions with batched centers, and the center-keeping
     directions (up, and the probes below) with one shared center, so the
     integer center path runs once for all of them. A third trace (with
     `jax.make_jaxpr`) checks that `fun` reduces the loss by exactly
     `.mean()` or `.sum()`.

  For `losses.direct_loss` and `losses.softmax_cross_entropy` over recognized
  affine expressions or disjoint two-layer square networks whose constant
  operands are exact points, `Slopes.groups` uses analytic coupled coordinate
  groups, which can split a strictly attaining product unit or cancel matching
  affine directional terms across examples. This analytic grouping requires
  standard IEEE-754 `float32` arithmetic without algebraic reassociation (XLA
  fast-math off, the default), and falls back to probe groups if reassociation
  is detected. Other losses (including expressions with finite-radius constant
  operands) also fall back to a conservative probe in the second trace:
  tangents du_j = +1 and -1 at the unsubstituted state, for every coordinate
  regardless of which directions are available or allowed by the domain.
  Coordinate j touches loss entry i when either probe gives entry i a nonzero
  tangent; coordinates touching a common entry are coupled, and groups are the
  connected components. Each scalar entry of the loss counts on its own, so
  with losses of shape `(batch, K)`, coordinates that only reach different
  outputs are not coupled through a shared example.

  Radius range: when a finite `log_radius` makes the unit-speed derivative
  factor `1 / (r ln p) = p**(-log_radius) / ln p` overflow or underflow
  normal `float32` (`>= finfo(float32).tiny`), the coordinate's available
  slopes, margins, and `vertex_down` are masked to `NaN`, and probe grouping
  marks the coordinate as touching every loss entry so it stays conservatively
  coupled. On flush-to-zero backends (such as XLA CPU with default flags), if
  `1 / (r ln p)` stays in range while a residual's radius `p**log_radius`
  underflows normal `float32` (`< finfo(float32).tiny`), `losses.direct_loss`
  flushes that residual term and its tangent to `0.0`. Leaves with a non-finite
  log radius (points, overflow) get du_j = 0 and no available direction. All
  leaves that are `PArray`s must share one prime. Wrap the returned function
  with `jax.jit` when either trace has more than 64 rays (`d * p` digit
  directions, or `3 * d` center-keeping directions and probes) so its chunked
  `jax.lax.map` loops are compiled once rather than on every eager call.

  Args:
    fun: Function of the parameters returning the scalar loss.
    argnums: Positional argument index or indices holding the parameters
      (negative indices count from the end of positional arguments). Keyword
      arguments are forwarded to `fun` without differentiation.
    has_aux: Whether `fun` returns `(loss, aux)`.

  Returns:
    A function with `fun`'s signature returning `(loss, slopes)`, or
    `((loss, aux), slopes)` with `has_aux=True`.

  Raises:
    TypeError: If `argnums` is not an integer or iterable of integers, or if a
      selected argument is not passed positionally when the wrapper is called.
    ValueError: If `argnums` is empty or names the same argument twice, or if
      `fun` does not return a scalar, does not call exactly one loss function,
      or reduces it by anything but `.mean()` or `.sum()`.
  """
  checked_argnums = _check_argnums(argnums)

  def value_and_grad_f(*args, **kwargs):
    resolved_argnums = _resolve_argnums(checked_argnums, len(args))
    if isinstance(resolved_argnums, int):
      params = args[resolved_argnums]
    else:
      params = tuple(args[i] for i in resolved_argnums)

    leaves, treedef = jax.tree_util.tree_flatten(
        params, is_leaf=_movement.is_parray
    )
    positions = [
        i for i, leaf in enumerate(leaves) if _movement.is_parray(leaf)
    ]
    primes = {leaves[i].p for i in positions}
    if len(primes) > 1:
      raise ValueError(f'All PArray parameters must share one prime: {primes}.')

    def call(param_leaves, record_loss: bool = False):
      new_params = jax.tree_util.tree_unflatten(treedef, param_leaves)
      new_args = list(args)
      if isinstance(resolved_argnums, int):
        new_args[resolved_argnums] = new_params
      else:
        for i, value in zip(resolved_argnums, new_params, strict=True):
          new_args[i] = value
      with _array.record_losses() as records:
        out = fun(*new_args, **kwargs)
      if has_aux:
        total, aux = out
      else:
        total, aux = out, None
      total = check_scalar(total)
      record = single_loss_record(records, total)
      if record_loss:
        return record.losses, total, aux, record
      return record.losses, total, aux

    def maybe_pack_aux(value, aux, slopes):
      return ((value, aux), slopes) if has_aux else (value, slopes)

    params_list = [leaves[i] for i in positions]
    sizes = [x.unit.size for x in params_list]
    offsets = [sum(sizes[:n]) for n in range(len(sizes))]
    d = sum(sizes)

    def split(*parrays):
      new_leaves = list(leaves)
      for n, i in enumerate(positions):
        new_leaves[i] = parrays[n]
      losses, total, _ = call(new_leaves)
      return losses, total

    closed = jax.make_jaxpr(split)(*params_list)
    loss_aval: Any = closed.out_avals[0]
    loss_size = int(loss_aval.size)
    scale = reduction_scale(
        closed.jaxpr,
        closed.jaxpr.outvars[0],
        closed.jaxpr.outvars[1],
        loss_size,
    )

    if not positions or d == 0:
      _, total, aux = call(leaves)
      empty_values: list[Any] = [None] * len(leaves)
      empty_avail: list[Any] = [None] * len(leaves)
      empty_margins: list[Any] = [None] * len(leaves)
      empty_vdown: list[Any] = [None] * len(leaves)
      for i in positions:
        x = leaves[i]
        q = x.p + 1
        empty_values[i] = jnp.zeros((*x.shape, q), total.dtype)
        empty_avail[i] = jnp.zeros((*x.shape, q), jnp.bool_)
        empty_margins[i] = jnp.zeros((*x.shape, q), total.dtype)
        empty_vdown[i] = jnp.zeros(x.shape, total.dtype)
      empty = Slopes(
          values=jax.tree_util.tree_unflatten(treedef, empty_values),
          available=jax.tree_util.tree_unflatten(treedef, empty_avail),
          margins=jax.tree_util.tree_unflatten(treedef, empty_margins),
          groups=jnp.zeros((0,), jnp.int32),
          vertex_down=jax.tree_util.tree_unflatten(treedef, empty_vdown),
      )
      return maybe_pack_aux(total, aux, empty)

    (p,) = primes
    num_directions = p + 1
    log_p = math.log(p)
    float_dtype = params_list[0].log_radius.dtype
    # scale is 1 for .sum() and 1 / loss_size for .mean(), over all loss_size
    # entries of the losses.
    reduce = jnp.sum if scale == 1 else jnp.mean

    leaf_specs: list[_LeafSpec] = []
    units, valuations, avails, vertices, out_of_ranges = [], [], [], [], []
    for x, offset, size in zip(params_list, offsets, sizes):
      unit = x.unit.reshape(-1)
      valuation = x.valuation.reshape(-1)
      log_radius = x.log_radius.reshape(-1)
      flat = PArray(unit=unit, valuation=valuation, log_radius=log_radius, p=p)
      child_unit, child_valuation, _ = _movement.children(flat)
      vertex = _movement.is_vertex(log_radius)
      finite = jnp.isfinite(log_radius)
      # du = 1 / (r ln p); zero in JVP where log_radius is non-finite or where
      # 1 / (r ln p) overflows or underflows normal float32.
      raw_speed = jnp.where(
          finite,
          jnp.asarray(p, log_radius.dtype)
          ** (-jnp.where(finite, log_radius, 0.0))
          / log_p,
          0.0,
      ).astype(log_radius.dtype)
      speed_in_range = _movement.is_pos_finite(raw_speed)
      out_of_range = finite & ~speed_in_range
      safe_speed = jnp.where(finite & speed_in_range, raw_speed, 0.0).astype(
          log_radius.dtype
      )
      pos_speed = safe_speed
      neg_speed = (-safe_speed).astype(log_radius.dtype)
      element = offset + jnp.arange(size, dtype=jnp.int32)
      leaf_specs.append(
          _LeafSpec(
              shape=x.shape,
              offset=offset,
              size=size,
              unit=unit,
              valuation=valuation,
              log_radius_dtype=log_radius.dtype,
              child_unit=child_unit,
              child_valuation=child_valuation,
              vertex=vertex,
              finite=finite,
              out_of_range=out_of_range,
              pos_speed=pos_speed,
              neg_speed=neg_speed,
              element=element,
          )
      )
      units.append(unit)
      valuations.append(valuation)
      avails.append(available(flat))
      vertices.append(vertex)
      out_of_ranges.append(out_of_range)

    log_radii = [x.log_radius for x in params_list]

    def at_centers(units, valuations, record_groups: bool = False):
      def at(log_radii):
        new_leaves = list(leaves)
        new_parrays = []
        for n, i in enumerate(positions):
          shape = params_list[n].shape
          pa = PArray(
              unit=units[n].reshape(shape),
              valuation=valuations[n].reshape(shape),
              log_radius=log_radii[n],
              p=p,
          )
          new_leaves[i] = pa
          new_parrays.append(pa)
        # One tangent per scalar loss entry, so that margins, vertex_down and
        # grouping see each output of a multi-output loss separately.
        if record_groups:
          with _grouping.trace_parray_graph(new_parrays, offsets, d) as graph:
            losses, total, aux, record = call(new_leaves, record_loss=True)
          group_inputs = _grouping.extract_group_inputs(graph, record)
          return (losses.reshape(-1), total), (aux, group_inputs)
        losses, total, aux = call(new_leaves)
        return (losses.reshape(-1), total), aux

      return at

    chunk_size = max(1, int(_RAY_CHUNK))

    def eval_rays(
        ray_fn: Callable[[jax.Array], jax.Array], num_rays: int
    ) -> jax.Array:
      if num_rays <= chunk_size:
        return jax.vmap(ray_fn)(jnp.arange(num_rays, dtype=jnp.int32))
      num_chunks = (num_rays + chunk_size - 1) // chunk_size
      padded_total = num_chunks * chunk_size
      ray_ids = jnp.minimum(
          jnp.arange(padded_total, dtype=jnp.int32),
          jnp.int32(num_rays - 1),
      ).reshape(num_chunks, chunk_size)
      chunked = jax.lax.map(jax.vmap(ray_fn), ray_ids)
      return chunked.reshape(padded_total, *chunked.shape[2:])[:num_rays]

    # Directions that substitute a child center: down via digit rho < p of
    # each coordinate (at a vertex; on an open edge, index 0 keeps the center).
    def digit_ray_fn(ray_id: jax.Array) -> jax.Array:
      coord = ray_id // p
      dig = ray_id % p
      ray_units = []
      ray_valuations = []
      ray_tangents_leaf = []
      for spec in leaf_specs:
        if spec.size == 0:
          ray_units.append(spec.unit)
          ray_valuations.append(spec.valuation)
          ray_tangents_leaf.append(
              jnp.zeros(spec.shape, dtype=spec.log_radius_dtype)
          )
          continue
        safe_idx = jnp.clip(coord - spec.offset, 0, spec.size - 1)
        on_ray = spec.element == coord
        substitute = on_ray & spec.vertex
        ray_units.append(
            jnp.where(substitute, spec.child_unit[safe_idx, dig], spec.unit)
        )
        ray_valuations.append(
            jnp.where(
                substitute, spec.child_valuation[safe_idx, dig], spec.valuation
            )
        )
        ray_tangents_leaf.append(
            jnp.where(on_ray, spec.neg_speed, 0.0)
            .astype(spec.log_radius_dtype)
            .reshape(spec.shape)
        )
      _, (dlosses, _), _ = jax.jvp(
          at_centers(ray_units, ray_valuations),
          (log_radii,),
          (ray_tangents_leaf,),
          has_aux=True,
      )
      return dlosses

    # Two traces of fun. The center-keeping directions share one unbatched
    # center and primal log_radii, so jax.linearize runs the integer center
    # path and primal forward once for all of them and vmaps only the JVP
    # pushforward; only the downward digit directions batch over centers.
    digit_dlosses = eval_rays(digit_ray_fn, d * p)
    (_, value), kept_jvp, (aux, group_inputs) = jax.linearize(
        at_centers(units, valuations, record_groups=True),
        log_radii,
        has_aux=True,
    )
    analytic_groups = _grouping.coupled_groups_from_extracted(
        group_inputs, log_radii
    )

    # Directions that keep every center: up on each coordinate (0..d - 1),
    # then the grouping probes du_j = +1, -1 for each coordinate (d..3d - 1).
    def kept_ray_fn(ray_id: jax.Array) -> jax.Array:
      is_up = ray_id < d
      probe = ray_id - d
      coord = jnp.where(is_up, ray_id, probe // 2)
      probe_sign = jnp.where(probe % 2 == 0, 1.0, -1.0).astype(float_dtype)
      ray_tangents_leaf = []
      for spec in leaf_specs:
        if spec.size == 0:
          ray_tangents_leaf.append(
              jnp.zeros(spec.shape, dtype=spec.log_radius_dtype)
          )
          continue
        on_coord = spec.element == coord
        # Points and overflowed disks get du = 0 in the probe as well.
        active = jnp.where(is_up, on_coord, on_coord & spec.finite)
        ray_val = jnp.where(
            is_up, spec.pos_speed, probe_sign.astype(spec.log_radius_dtype)
        )
        ray_tangents_leaf.append(
            jnp.where(active, ray_val, 0.0)
            .astype(spec.log_radius_dtype)
            .reshape(spec.shape)
        )
      dlosses, _ = kept_jvp(ray_tangents_leaf)
      return dlosses

    kept_dlosses = eval_rays(kept_ray_fn, 3 * d)

    # (d (p + 1), loss_size) tangents of the loss entries: digit directions at
    # indices 0..p-1 of each coordinate, up at index p. The reductions below
    # run on this one array, so the summation order does not depend on how the
    # directions were batched.
    ray_tangents = jnp.concatenate(
        [digit_dlosses.reshape(d, p, loss_size), kept_dlosses[:d, None, :]],
        axis=1,
    ).reshape(d * num_directions, loss_size)
    slopes_flat = reduce(ray_tangents, axis=1).reshape(d, num_directions)
    # A sum of n contributions plus up to 20 units in the last place (ULPs) for
    # transcendental ops (exp2/log1p) per contribution is within
    # (n + 40) * (eps / 2) sum_i |x_i|.
    margins_flat = (
        (loss_size + 40)
        * _ROUNDING_UNIT
        * reduce(jnp.abs(ray_tangents), axis=1)
    ).reshape(d, num_directions)
    # Each loss entry's smallest downward (digit) tangent, then the reduction.
    vertex_down_flat = reduce(
        jnp.min(digit_dlosses.reshape(d, p, loss_size), axis=1), axis=1
    )
    up = kept_dlosses[d::2]
    down = kept_dlosses[d + 1 :: 2]
    out_of_range_flat = jnp.concatenate(out_of_ranges, axis=0)
    # A NaN tangent (a loss row hit by an overflow) or an out-of-range radius
    # counts as touching, which can only couple more coordinates.
    touch = (up != 0) | (down != 0) | out_of_range_flat[:, None]
    if analytic_groups is None:
      groups = _grouping.groups_from_touch(touch)
    else:
      consts_ok = _grouping.extracted_consts_exact_ok(group_inputs, log_radii)
      if consts_ok is None:
        groups = analytic_groups
      else:
        probe_groups = _grouping.groups_from_touch(touch)
        groups = jnp.where(consts_ok, analytic_groups, probe_groups)

    values_leaves: list[Any] = [None] * len(leaves)
    avail_leaves: list[Any] = [None] * len(leaves)
    margin_leaves: list[Any] = [None] * len(leaves)
    vertex_down_leaves: list[Any] = [None] * len(leaves)
    for n, i in enumerate(positions):
      x = params_list[n]
      leaf_values = slopes_flat[offsets[n] : offsets[n] + sizes[n]]
      avail = avails[n]
      oor = out_of_ranges[n]
      leaf_values = jnp.where(avail, leaf_values, jnp.zeros_like(leaf_values))
      leaf_values = _numerics.mask_nan(avail & oor[:, None], leaf_values)
      margin = margins_flat[offsets[n] : offsets[n] + sizes[n]]
      margin = jnp.where(avail, margin, jnp.zeros_like(margin))
      margin = _numerics.mask_nan(avail & oor[:, None], margin)
      values_leaves[i] = leaf_values.reshape(*x.shape, num_directions)
      margin_leaves[i] = margin.reshape(*x.shape, num_directions)
      avail_leaves[i] = avail.reshape(*x.shape, num_directions)
      descends = vertices[n] & avail[:, 0]
      vertex_down = vertex_down_flat[offsets[n] : offsets[n] + sizes[n]]
      vertex_down = jnp.where(
          descends, vertex_down, jnp.zeros_like(vertex_down)
      )
      vertex_down = _numerics.mask_nan(descends & oor, vertex_down)
      vertex_down_leaves[i] = vertex_down.reshape(x.shape)
    slopes = Slopes(
        values=jax.tree_util.tree_unflatten(treedef, values_leaves),
        available=jax.tree_util.tree_unflatten(treedef, avail_leaves),
        margins=jax.tree_util.tree_unflatten(treedef, margin_leaves),
        groups=groups,
        vertex_down=jax.tree_util.tree_unflatten(treedef, vertex_down_leaves),
    )
    return maybe_pack_aux(value, aux, slopes)

  return value_and_grad_f


def grad(
    fun: Callable[..., Any],
    argnums: SupportsIndex | Iterable[SupportsIndex] = 0,
    has_aux: bool = False,
) -> Callable[..., Any]:
  """Returns a function computing the `Slopes` of the scalar loss `fun`.

  Args:
    fun: Scalar loss function.
    argnums: Positional argument index or indices holding parameter trees
      (negative indices count from the end of positional arguments). Keyword
      arguments are forwarded to `fun` without differentiation.
    has_aux: Whether `fun` returns `(loss, aux)`.

  Returns:
    A function with `fun`'s signature returning `slopes`, or `(slopes, aux)`
    when `has_aux=True`.

  Raises:
    TypeError: If `argnums` is not an integer or iterable of integers, or if a
      selected argument is not passed positionally when the wrapper is called.
    ValueError: If `argnums` is empty or names the same argument twice, or if
      `fun` violates `value_and_grad`'s loss contract.
  """
  value_and_grad_f = value_and_grad(fun, argnums=argnums, has_aux=has_aux)

  def grad_f(*args, **kwargs):
    out, slopes = value_and_grad_f(*args, **kwargs)
    if has_aux:
      return slopes, out[1]
    return slopes

  return grad_f
