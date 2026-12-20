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

"""Deterministic counter-based tie breaking and coordinate queueing."""

from collections.abc import Sequence
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

_SINGLE_COORD_MULTIPLIER = 100003
_MULTI_COORD_TAG = 0x54494553


def _u64_mul_u32_u32(a: jax.Array, b: jax.Array) -> tuple[jax.Array, jax.Array]:
  """Exact `(hi, lo)` `uint32` product of two `uint32` values in 32-bit."""
  mask16 = jnp.uint32(0xFFFF)
  shift16 = jnp.uint32(16)
  a_lo, a_hi = a & mask16, a >> shift16
  b_lo, b_hi = b & mask16, b >> shift16
  p0 = a_lo * b_lo
  p1 = a_lo * b_hi
  p2 = a_hi * b_lo
  p3 = a_hi * b_hi
  mid = (p0 >> shift16) + (p1 & mask16) + (p2 & mask16)
  lo = (p0 & mask16) | (mid << shift16)
  hi = p3 + (p1 >> shift16) + (p2 >> shift16) + (mid >> shift16)
  return hi, lo


def init_step() -> jax.Array:
  """Returns the initial `(2,)` `uint32` `[lo, hi]` step counter (`0`)."""
  return jnp.zeros((2,), dtype=jnp.uint32)


def increment_step(step_count: jax.Array) -> jax.Array:
  """Increments a `(2,)` `uint32` `[lo, hi]` step counter by `1` in 32-bit."""
  lo = step_count[0] + jnp.uint32(1)
  carry = (lo == jnp.uint32(0)).astype(jnp.uint32)
  hi = step_count[1] + carry
  return jnp.stack([lo, hi])


def select_key(cond: jax.Array, a: jax.Array, b: jax.Array) -> jax.Array:
  """Selects between two typed JAX PRNG keys without branching."""
  data_a = jax.random.key_data(a)
  data_b = jax.random.key_data(b)
  cond_b = jnp.expand_dims(cond, tuple(range(cond.ndim, data_a.ndim)))
  data = jnp.where(cond_b, data_a, data_b)
  return jax.random.wrap_key_data(data, impl=jax.random.key_impl(a))


def normalize_key(key: Any, *, name: str = 'key') -> jax.Array:
  """Converts an integer seed or typed JAX PRNG key into a typed JAX PRNG key.

  A seed may be a Python `int`, a scalar NumPy integer, or a 0-d integer
  `jax.Array` (including a traced one under `jax.jit` or `jax.vmap`). Typed
  keys must be scalar (`shape == ()`). Legacy `jax.random.PRNGKey` arrays are
  not supported; pass an integer seed or a scalar typed `jax.random.key(...)`
  instead.

  Args:
    key: Integer seed or scalar typed `jax.random.key(...)`.
    name: Argument name used in error messages.

  Returns:
    Scalar typed JAX PRNG key.

  Raises:
    TypeError: If `key` is not an integer seed or typed `jax.random.key(...)`.
    ValueError: If `key` is a non-scalar typed `jax.random.key(...)` array.
  """
  if isinstance(key, (bool, np.bool_)):
    raise TypeError(
        f'{name} must be an integer seed or a scalar typed'
        ' jax.random.key(...), not bool.'
    )
  if isinstance(key, (int, np.integer)):
    return jax.random.key(int(key))
  if isinstance(key, jax.Array):
    if jax.dtypes.issubdtype(key.dtype, jax.dtypes.prng_key):
      if key.shape:
        raise ValueError(
            f'{name} must be a scalar typed jax.random.key(...), got'
            f' shape={key.shape}.'
        )
      return key
    if (
        not key.shape
        and jnp.issubdtype(key.dtype, jnp.integer)
        and key.dtype != jnp.bool_
    ):
      return jax.random.key(key)
    if key.dtype == jnp.uint32 and key.shape == (2,):
      raise TypeError(
          f'{name} must be an integer seed or a scalar typed'
          ' jax.random.key(...); legacy jax.random.PRNGKey arrays are not'
          ' supported.'
      )
    raise TypeError(
        f'{name} array must be a scalar typed jax.random.key(...) or a 0-d'
        f' integer seed, got dtype={key.dtype}, shape={key.shape}.'
    )
  raise TypeError(
      f'{name} must be an int or scalar typed jax.random.key(...), got'
      f' {type(key).__name__}.'
  )


def _check_nonneg_py_int(value: Any) -> int | None:
  """Validates a nonnegative Python `int`, returning `None` for other types."""
  if isinstance(value, bool):
    raise ValueError(
        'Counters and coordinate IDs must be nonnegative integers.'
    )
  if isinstance(value, int):
    if value < 0:
      raise ValueError(
          'Counters and coordinate IDs must be nonnegative integers.'
      )
    return value
  return None


def _to_u64_halves(value: Any) -> tuple[jax.Array, jax.Array]:
  """Converts a nonnegative integer or `(2,)` `uint32` pair to `(lo, hi)`."""
  py_val = _check_nonneg_py_int(value)
  if py_val is not None:
    if py_val >= (1 << 64):
      raise ValueError(f'Integer exceeds 64-bit counter range: {py_val}.')
    return (
        jnp.uint32(py_val & 0xFFFFFFFF),
        jnp.uint32((py_val >> 32) & 0xFFFFFFFF),
    )
  if isinstance(value, jax.Array):
    if value.dtype == jnp.uint32 and value.shape == (2,):
      return value[0], value[1]
    if (
        not value.shape
        and jnp.issubdtype(value.dtype, jnp.integer)
        and value.dtype != jnp.bool_
    ):
      try:
        concrete = int(value)
      except jax.errors.ConcretizationTypeError:
        concrete = None
      if concrete is not None and concrete < 0:
        raise ValueError(
            'Counters and coordinate IDs must be nonnegative integers.'
        )
      if value.dtype in (
          jnp.int8,
          jnp.uint8,
          jnp.int16,
          jnp.uint16,
          jnp.int32,
          jnp.uint32,
      ):
        return value.astype(jnp.uint32), jnp.uint32(0)
      u = value.astype(jnp.uint64)
      return (
          (u & jnp.uint64(0xFFFFFFFF)).astype(jnp.uint32),
          (u >> jnp.uint64(32)).astype(jnp.uint32),
      )
  raise ValueError('Counters and coordinate IDs must be nonnegative integers.')


def _fold_py_int(key: jax.Array, value: int) -> jax.Array:
  """Folds a nonnegative `int` into `key` in 32-bit little-endian words."""
  if value < 0:
    raise ValueError(
        'Counters and coordinate IDs must be nonnegative integers.'
    )
  key = jax.random.fold_in(key, jnp.uint32(value & 0xFFFFFFFF))
  value >>= 32
  while value:
    key = jax.random.fold_in(key, jnp.uint32(value & 0xFFFFFFFF))
    value >>= 32
  return key


def _fold_u64(key: jax.Array, lo: jax.Array, hi: jax.Array) -> jax.Array:
  """Folds `lo + (hi << 32)` into `key` without Python branching."""
  k0 = jax.random.fold_in(key, lo)
  k1 = jax.random.fold_in(k0, hi)
  return select_key(hi != jnp.uint32(0), k1, k0)


def _fold_u96(
    key: jax.Array, w0: jax.Array, w1: jax.Array, w2: jax.Array
) -> jax.Array:
  """Folds `w0 + (w1 << 32) + (w2 << 64)` into `key` in 32-bit words."""
  k0 = jax.random.fold_in(key, w0)
  has_w1 = (w1 != jnp.uint32(0)) | (w2 != jnp.uint32(0))
  k1 = select_key(has_w1, jax.random.fold_in(k0, w1), k0)
  return select_key(w2 != jnp.uint32(0), jax.random.fold_in(k1, w2), k1)


def _fold_value(key: jax.Array, value: Any) -> jax.Array:
  """Folds a Python `int` or `(2,)` `uint32` / scalar counter into `key`."""
  py_val = _check_nonneg_py_int(value)
  if py_val is not None:
    return _fold_py_int(key, py_val)
  lo, hi = _to_u64_halves(value)
  return _fold_u64(key, lo, hi)


def _validate_count(count: Any) -> int | None:
  """Validates `count`, returning the Python `int` if static or `None`."""
  if isinstance(count, bool):
    raise ValueError('A tie set must be nonempty.')
  if isinstance(count, int):
    if count < 1:
      raise ValueError('A tie set must be nonempty.')
    return count
  if isinstance(count, jax.Array):
    if (
        count.shape
        or not jnp.issubdtype(count.dtype, jnp.integer)
        or count.dtype == jnp.bool_
    ):
      raise ValueError('count must be a positive scalar integer.')
    try:
      concrete = int(count)
    except jax.errors.ConcretizationTypeError:
      return None
    if concrete < 1:
      raise ValueError('A tie set must be nonempty.')
    return None
  raise ValueError('count must be a positive scalar integer.')


def tied_index(
    count: Any,
    run_seed: Any,
    step_count: Any,
    coordinates: Sequence[Any],
) -> jax.Array:
  """Selects uniformly among `count` tied candidates using 32-bit folding.

  Hashes `(run_seed, step_count, coordinates)` via 32-bit `jax.random.fold_in`
  words so 64-bit step counters (such as `2**40`) and
  `step_count * 100003 + coordinate` run under `jax.jit` with
  `jax_enable_x64=False`. Draws with `dtype=jnp.int32` whether `jax_enable_x64`
  is off or on.

  Args:
    count: Positive number of tied candidates (Python `int` or 0-d integer
      `jax.Array`).
    run_seed: Typed `jax.random.key(...)`, or an integer seed accepted by
      `jax.random.key`: a 0-d integer array or a Python `int` in [-2**63,
      2**63), reduced modulo 2**32 when `jax_enable_x64` is off.
    step_count: Nonnegative committed-step counter (Python `int`, 0-d integer
      `jax.Array`, or `(2,)` `uint32` `[lo, hi]` pair).
    coordinates: Nonempty sequence of nonnegative coordinate IDs in canonical
      ascending order.

  Returns:
    Scalar `int32` index in `[0, count)`.
  """
  count_py = _validate_count(count)
  coords = tuple(coordinates)
  if not coords:
    raise ValueError('coordinates must be nonempty.')
  step_py = _check_nonneg_py_int(step_count)
  coords_py = [_check_nonneg_py_int(c) for c in coords]
  if count_py == 1:
    if step_py is None:
      _to_u64_halves(step_count)
    for c, c_py in zip(coords, coords_py, strict=True):
      if c_py is None:
        _to_u64_halves(c)
    normalize_key(run_seed, name='run_seed')
    return jnp.int32(0)

  key = normalize_key(run_seed, name='run_seed')
  if len(coords) == 1:
    if step_py is not None and coords_py[0] is not None:
      key = _fold_py_int(key, step_py * _SINGLE_COORD_MULTIPLIER + coords_py[0])
    else:
      step_lo, step_hi = _to_u64_halves(step_count)
      c_lo, c_hi = _to_u64_halves(coords[0])
      mul = jnp.uint32(_SINGLE_COORD_MULTIPLIER)
      p0_hi, p0_lo = _u64_mul_u32_u32(step_lo, mul)
      p1_hi, p1_lo = _u64_mul_u32_u32(step_hi, mul)
      m0 = p0_lo
      m1 = p0_hi + p1_lo
      carry1 = (m1 < p0_hi).astype(jnp.uint32)
      m2 = p1_hi + carry1

      w0 = m0 + c_lo
      carry0 = (w0 < m0).astype(jnp.uint32)
      s1 = m1 + c_hi
      carry1a = (s1 < m1).astype(jnp.uint32)
      w1 = s1 + carry0
      carry1b = (w1 < s1).astype(jnp.uint32)
      w2 = m2 + carry1a + carry1b
      key = _fold_u96(key, w0, w1, w2)
  else:
    key = jax.random.fold_in(key, jnp.uint32(_MULTI_COORD_TAG))
    key = _fold_value(key, step_count)
    key = jax.random.fold_in(key, jnp.uint32(len(coords)))
    for c in coords:
      key = _fold_value(key, c)

  c_arr = jnp.asarray(count, dtype=jnp.int32)
  return jnp.where(
      c_arr <= jnp.int32(1),
      jnp.int32(0),
      jax.random.randint(key, (), jnp.int32(0), c_arr, dtype=jnp.int32),
  )


def select_tied_ray(
    tied: jax.Array,
    run_seed: Any,
    step_count: Any,
    coordinate: Any,
) -> jax.Array:
  """Picks one ray from `(p + 1,)` boolean `tied` in canonical ray order.

  Canonical single-coordinate order places the upward ray (`p`) before the
  downward rays (`0, 1, ..., p - 1`).

  Args:
    tied: `(p + 1,)` boolean mask of tied directions (`0..p-1` down, `p` up).
    run_seed: Integer run seed or typed `jax.random.key(...)`.
    step_count: Committed-step counter (`int`, 0-d array, or `(2,)` `uint32`).
    coordinate: Scalar nonnegative coordinate ID.

  Returns:
    Scalar `int32` ray index in `0..p` (unspecified when `tied` is all-`False`).
  """
  p = tied.shape[0] - 1
  canonical_rays = jnp.asarray([p, *range(p)], dtype=jnp.int32)
  tied_canon = tied[canonical_rays]
  count = jnp.sum(tied_canon, dtype=jnp.int32)
  safe_count = jnp.maximum(count, jnp.int32(1))
  chosen_rank = tied_index(safe_count, run_seed, step_count, (coordinate,))
  ranks = jnp.cumsum(tied_canon.astype(jnp.int32)) - jnp.int32(1)
  canon_pos = jax.lax.argmax(
      (tied_canon & (ranks == chosen_rank)).astype(jnp.int32),
      axis=0,
      index_dtype=jnp.int32,
  )
  return jax.lax.dynamic_index_in_dim(
      canonical_rays, canon_pos, axis=0, keepdims=False
  )


def select_from_order(
    awaiting: jax.Array, groups: jax.Array, order: jax.Array
) -> tuple[jax.Array, jax.Array]:
  """Selects one awaiting coordinate per group using permutation `order`.

  Implements cyclic queueing in O(d) memory: if no coordinate in a group awaits
  a turn, every coordinate in that group is first marked awaiting; each group
  then selects the awaiting member appearing earliest in `order`, and selected
  coordinates stop awaiting.

  Args:
    awaiting: `(d,)` boolean mask of coordinates awaiting a turn.
    groups: `(d,)` integer group IDs.
    order: `(d,)` permutation of `0..d - 1`.

  Returns:
    `(selected_mask, next_awaiting)` boolean arrays of shape `(d,)`.
  """
  d = awaiting.shape[0]
  if d == 0:
    return jnp.zeros((0,), dtype=jnp.bool_), awaiting
  perm = jnp.argsort(groups)
  sorted_groups = groups[perm]
  is_start = jnp.concatenate([
      jnp.ones((1,), dtype=jnp.bool_),
      sorted_groups[1:] != sorted_groups[:-1],
  ])
  seg_ids = jnp.cumsum(is_start.astype(jnp.int32)) - 1
  inv_seg = jnp.zeros_like(seg_ids).at[perm].set(seg_ids)
  seg_has_await = (
      jax.ops.segment_max(awaiting.astype(jnp.int32), inv_seg, num_segments=d)
      > 0
  )
  group_has_awaiting = seg_has_await[inv_seg]
  effective_awaiting = jnp.where(group_has_awaiting, awaiting, True)
  ranks = jnp.zeros_like(seg_ids).at[order].set(jnp.arange(d, dtype=jnp.int32))
  score = jnp.where(effective_awaiting, ranks, d)
  seg_min_score = jax.ops.segment_min(score, inv_seg, num_segments=d)
  min_score = seg_min_score[inv_seg]
  selected_mask = score == min_score
  next_awaiting = effective_awaiting & (~selected_mask)
  return selected_mask, next_awaiting


def select_coordinates(
    awaiting: jax.Array, groups: jax.Array, key: jax.Array
) -> tuple[jax.Array, jax.Array]:
  """Draws a uniform permutation from `key` and selects one per group."""
  d = awaiting.shape[0]
  if d == 0:
    return jnp.zeros((0,), dtype=jnp.bool_), awaiting
  order = jax.random.permutation(key, d)
  return select_from_order(awaiting, groups, order)
