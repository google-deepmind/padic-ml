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

"""Functional arithmetic operations for PArray (Berkovich disk algebra).

Operations are branch-free with respect to operand values so that they compose
with `jax.jit`, `jax.vmap`, and other JAX transformations.
"""

from collections.abc import Callable, Sequence
import math
import operator
from typing import SupportsIndex

import jax
import jax.numpy as jnp
import jaxtyping as jt
from padic_ml import _array
from padic_ml import _numerics

IntOperand = _array.IntOperand
PArray = _array.PArray
typed = _array.typed

__all__ = [
    'absolute',
    'add',
    'concatenate',
    'ispadic',
    'matmul',
    'multiply',
    'negative',
    'power',
    'reshape',
    'stack',
    'subtract',
    'sum',
    'to_expansion',
    'transpose',
    'where',
]


@typed
def absolute(x: jt.Shaped[PArray, '*N']) -> jt.Float[jax.Array, '*N']:
  """Computes the Berkovich disk seminorm max(|c|_p, r) of D(c, r).

  This is the Berkovich point zeta_{c, r} evaluated at the coordinate t: the
  supremum of |t|_p over the closed disk {t in C_p : |t - c|_p <= r}. For an
  exact point (r = 0) it is the p-adic norm |c|_p = p^{-v_p(c)}, which is 0 for
  c = 0. D(0, 1) has seminorm 1, and equal disks such as D(1, 1) = D(0, 1) have
  equal seminorms.

  The result has the float dtype of `log_radius`, so it underflows to 0 or
  overflows to inf where p**-v_p(c) or the radius leaves that dtype's range.
  """
  float_dtype = x.log_radius.dtype
  center_log_norm = jnp.where(
      x.unit == 0,
      jnp.asarray(-jnp.inf, dtype=float_dtype),
      -x.valuation.astype(float_dtype),
  )
  p_float = jnp.asarray(x.p, dtype=float_dtype)
  return p_float ** _numerics.one_sided_max(center_log_norm, x.log_radius)


@typed
def ispadic(x: jt.Shaped[PArray, '*N']) -> jt.Bool[jax.Array, '*N']:
  """Checks if the array is strictly p-adic (log_radius -inf)."""
  return jnp.isneginf(x.log_radius)


def _coerce_parrays(
    operands: Sequence[jt.Shaped[PArray, '...'] | IntOperand['...']],
    op_name: str,
) -> tuple[int, tuple[PArray, ...]]:
  """Converts PArray and integer operands to a common prime base and dtype."""
  first = next((x for x in operands if isinstance(x, PArray)), None)
  if first is None:
    raise ValueError(f'At least one operand to {op_name} must be a PArray.')

  # Python ints are weakly typed in JAX and adopt the array operands' dtype.
  typed_operands = [
      x.dtype if isinstance(x, PArray) else x
      for x in operands
      if not isinstance(x, int)
  ]
  target_dtype = jnp.result_type(*typed_operands)

  parrays = []
  for x in operands:
    if isinstance(x, bool):
      raise TypeError(
          f'Operands to {op_name} must be PArrays or signed integers, got bool.'
      )
    if isinstance(x, int):
      x = jnp.asarray(x, dtype=target_dtype)
    elif (
        isinstance(x, jax.Array)
        and jnp.issubdtype(x.dtype, jnp.signedinteger)
        and jnp.iinfo(x.dtype).bits < jnp.iinfo(target_dtype).bits
    ):
      # Decomposing a narrower array at its own width would reduce its centers
      # modulo a smaller p**K, or find no base-p digit at all; widening first
      # keeps them exact.
      x = x.astype(target_dtype)
    elif (
        isinstance(x, jax.Array)
        and x.weak_type
        and jnp.issubdtype(x.dtype, jnp.signedinteger)
        and jnp.iinfo(x.dtype).bits > jnp.iinfo(target_dtype).bits
    ):
      # A weakly typed integer tracer wider than target_dtype (e.g. a Python
      # int passed to jax.jit) is decomposed at its own width, then reduced
      # modulo p**K with a widened radius.
      u, v = _numerics.decompose_int(x, first.p)
      info = _array.pinfo(first.p, target_dtype)
      float_dtype = first.log_radius.dtype
      beyond = (u > info.bound) | (u < -info.bound)
      log_radius = jnp.where(
          beyond,
          jnp.asarray(
              -(v.astype(float_dtype) + info.digits), dtype=float_dtype
          ),
          jnp.asarray(-jnp.inf, dtype=float_dtype),
      )
      u = jnp.where(
          beyond, _numerics.mod_reduce(u, first.p, info.bound), u
      ).astype(target_dtype)
      parrays.append(
          PArray(
              unit=u,
              valuation=v.astype(target_dtype),
              log_radius=log_radius,
              p=first.p,
          )
      )
      continue
    x = _array.asarray(x, p=first.p)
    if x.dtype != target_dtype:
      # Inline widening until PArray.astype is added.
      x = PArray(
          unit=x.unit.astype(target_dtype),
          valuation=x.valuation.astype(target_dtype),
          log_radius=x.log_radius,
          p=x.p,
      )
    parrays.append(x)
  return first.p, tuple(parrays)


def _add_coerced(a: PArray, b: PArray) -> PArray:
  """Adds two coerced PArrays with identical prime base and dtype."""
  p = a.p
  dtype = a.dtype
  float_dtype = a.log_radius.dtype
  u1, u2, v1, v2 = a.unit, b.unit, a.valuation, b.valuation
  info = _array.pinfo(p, dtype)

  combined, reduced, v_common = _numerics.add_scaled_units(u1, v1, u2, v2, p)
  unit, v_offset = _numerics.decompose_int(combined, p)
  # v_offset >= 0 (and v_offset == 0 when unit == 0), so v_common + v_offset
  # can only overflow above iinfo.max.
  valuation_overflow = v_common > jnp.iinfo(dtype).max - v_offset
  # Canonical PArray pins valuation to 0 when the center is 0.
  valuation = jnp.where(unit == 0, 0, v_common + v_offset)

  # Reducing modulo p**K at v_common shifts the center by a multiple of
  # p**(v_common + K), requiring radius at least p**-(v_common + K).
  reduction_log_radius = jnp.where(
      reduced, -(v_common.astype(float_dtype) + info.digits), -jnp.inf
  )
  log_radius = _numerics.one_sided_max(
      a.log_radius, b.log_radius, reduction_log_radius
  )
  log_radius = _numerics.mask_nan(valuation_overflow, log_radius)
  if _array.is_recording_top_op():
    _array.record_op_reduced(reduced | valuation_overflow)
  return PArray(
      unit=unit,
      valuation=valuation,
      log_radius=log_radius,
      p=p,
  )


@_array.record_op('add')
@typed
def add(
    a: jt.Shaped[PArray, '*#N'] | IntOperand['*#N'],
    b: jt.Shaped[PArray, '*#N'] | IntOperand['*#N'],
) -> jt.Shaped[PArray, '*N']:
  """Adds two Berkovich disks on the affine line over Q_p.

  Computes D(c_1, r_1) + D(c_2, r_2) = D(c_1 + c_2, max(r_1, r_2)). This is
  exact for independent operands and an over-approximation when operands share
  variables: for x = D(c, r) with r > 0, `subtract(x, x)` returns D(0, r).

  Operands are rescaled to the smaller valuation v before adding. If the
  resulting unit leaves [-B, B] (see `pinfo`), it is reduced modulo p**K and
  `log_radius` widens to at least -(v + K); if the result's valuation exceeds
  the integer dtype's maximum, `log_radius` is NaN. At least one operand must
  be a `PArray`; a Python int operand takes the other operand's dtype, and a
  narrower signed integer array operand is widened to it.

  Raises:
    OverflowError: If an eager Python int operand does not fit in the target
      dtype (under `jax.jit`, a weakly typed integer tracer wider than the
      target dtype is reduced modulo p**K and widens `log_radius`).
    ValueError: If neither operand is a `PArray` or if prime bases differ.
  """
  _, (a, b) = _coerce_parrays((a, b), 'add')
  return _add_coerced(a, b)


def _product_log_radius_terms(
    a: PArray, b: PArray
) -> tuple[jax.Array, jax.Array, jax.Array]:
  """Log-radius terms (log_p(|c_1|_p r_2), log_p(|c_2|_p r_1), log_p(r_1 r_2)).

  For disks D(c_1, r_1) and D(c_2, r_2) with r_i = p**log_r_i, the product disk
  has radius max(|c_1|_p r_2, |c_2|_p r_1, r_1 r_2). A zero radius (`log_radius`
  -inf) is an exact factor and +inf is the whole line. The term r_1 r_2 is 0
  whenever either radius is 0, including against +inf (exact zero times the
  whole line is exact zero, while a nonzero exact c_1 times the whole line
  reaches +inf via |c_1|_p r_2); adding log radii directly would evaluate
  -inf + inf = NaN.

  Args:
    a: First disk operand.
    b: Second disk operand.

  Returns:
    Three float32 log-radius candidate arrays ready for `one_sided_max`.
  """
  float_dtype = a.log_radius.dtype
  neg_inf = jnp.asarray(-jnp.inf, dtype=float_dtype)
  log_r1, log_r2 = a.log_radius, b.log_radius
  c1_r2 = jnp.where(
      a.unit == 0, neg_inf, -a.valuation.astype(float_dtype) + log_r2
  )
  c2_r1 = jnp.where(
      b.unit == 0, neg_inf, -b.valuation.astype(float_dtype) + log_r1
  )
  exact_times_line = ((log_r1 == -jnp.inf) & (log_r2 == jnp.inf)) | (
      (log_r1 == jnp.inf) & (log_r2 == -jnp.inf)
  )
  zero = jnp.zeros((), dtype=float_dtype)
  safe_r1 = jnp.where(exact_times_line, zero, log_r1)
  safe_r2 = jnp.where(exact_times_line, zero, log_r2)
  r1_r2 = jnp.where(exact_times_line, neg_inf, safe_r1 + safe_r2)
  return c1_r2, c2_r1, r1_r2


@_array.record_op('multiply')
@typed
def multiply(
    a: jt.Shaped[PArray, '*#N'] | IntOperand['*#N'],
    b: jt.Shaped[PArray, '*#N'] | IntOperand['*#N'],
) -> jt.Shaped[PArray, '*N']:
  """Multiplies two Berkovich disks on the affine line over Q_p.

  Computes D(c_1, r_1) * D(c_2, r_2) = D(c_1 c_2, max(|c_1|_p r_2, |c_2|_p r_1,
  r_1 r_2)). Unit products in [-B, B] (see `pinfo`) are exact; larger ones are
  reduced modulo p**K and `log_radius` widens to at least -(valuation + K) in a
  single `one_sided_max` pass so the disk still contains the exact product. If a
  nonzero product's valuation leaves the integer dtype, `log_radius` is NaN.

  At least one operand must be a `PArray`. A Python int operand takes the dtype
  of the other operand, as a weakly typed scalar does in JAX, and a narrower
  signed integer array operand is widened to it.

  Raises:
    OverflowError: If an eager Python int operand does not fit in the target
      dtype (under `jax.jit`, a weakly typed integer tracer wider than the
      target dtype is reduced modulo p**K and widens `log_radius`).
    ValueError: If neither operand is a `PArray` or if prime bases differ.
  """
  p, (a, b) = _coerce_parrays((a, b), 'multiply')
  dtype = a.dtype
  float_dtype = a.log_radius.dtype
  u1, u2, v1, v2 = a.unit, b.unit, a.valuation, b.valuation
  info = _array.pinfo(p, dtype)
  iinfo = jnp.iinfo(dtype)

  unit, reduced = _numerics.multiply_units(u1, u2, p)
  zero_product = (u1 == 0) | (u2 == 0)
  valuation_overflow = ~zero_product & (
      ((v1 > 0) & (v2 > iinfo.max - v1)) | ((v1 < 0) & (v2 < iinfo.min - v1))
  )
  valuation = jnp.where(zero_product, 0, v1 + v2)

  # Reducing the unit modulo p**K shifts the center by a multiple of
  # p**(valuation + K).
  reduction_log_radius = jnp.where(
      reduced, -(valuation.astype(float_dtype) + info.digits), -jnp.inf
  )
  log_radius = _numerics.one_sided_max(
      *_product_log_radius_terms(a, b), reduction_log_radius
  )
  log_radius = _numerics.mask_nan(valuation_overflow, log_radius)
  if _array.is_recording_top_op():
    _array.record_op_reduced(reduced | valuation_overflow)
  return PArray(
      unit=unit,
      valuation=valuation,
      log_radius=log_radius,
      p=p,
  )


@_array.record_op('negative')
@typed
def negative(a: jt.Shaped[PArray, '*N']) -> jt.Shaped[PArray, '*N']:
  """Negates the center of each disk; radii are unchanged."""
  return PArray(
      unit=-a.unit, valuation=a.valuation, log_radius=a.log_radius, p=a.p
  )


@_array.record_op('power')
@typed
def power(a: jt.Shaped[PArray, '*N'], exponent: int) -> jt.Shaped[PArray, '*N']:
  """Non-negative integer power on the Berkovich line.

  The center is computed with `multiply`, so it widens the same way when its
  unit outgrows the dtype; `a**0` is exact 1 (preserving NaN `log_radius`).

  Raises:
    ValueError: If `exponent` is negative.
  """
  if exponent < 0:
    raise ValueError(f'Negative exponents are not supported, got {exponent}.')
  if exponent == 0:
    return PArray(
        unit=jnp.ones_like(a.unit),
        valuation=jnp.zeros_like(a.valuation),
        log_radius=jnp.where(jnp.isnan(a.log_radius), a.log_radius, -jnp.inf),
        p=a.p,
    )

  base = _to_exact_points(a)
  # Initialize center on the first set bit of exponent to avoid an identity
  # multiply by 1.
  center, remaining = None, exponent
  while remaining:
    if remaining & 1:
      center = base if center is None else multiply(center, base)
    remaining >>= 1
    if remaining:
      base = multiply(base, base)
  assert center is not None

  valuation = a.valuation.astype(a.log_radius.dtype)
  terms_list = [center.log_radius]
  for j in range(1, exponent + 1):
    # Factor in Python ints: comb(exponent, j) can exceed a.dtype.
    comb, v_comb = math.comb(exponent, j), 0
    while comb % a.p == 0:
      comb //= a.p
      v_comb += 1
    v_term = v_comb + (exponent - j) * valuation
    is_zero_term = (a.unit == 0) & (j < exponent)
    terms_list.append(
        jnp.where(is_zero_term, -jnp.inf, -v_term + j * a.log_radius)
    )
  log_radius = _numerics.one_sided_max(*terms_list)
  if exponent > 1 and _array.is_recording_top_op():
    _array.record_op_reduced(~jnp.isneginf(center.log_radius))

  return PArray(
      unit=center.unit,
      valuation=center.valuation,
      log_radius=log_radius,
      p=a.p,
  )


@_array.record_op('subtract')
@typed
def subtract(
    a: jt.Shaped[PArray, '*#N'] | IntOperand['*#N'],
    b: jt.Shaped[PArray, '*#N'] | IntOperand['*#N'],
) -> jt.Shaped[PArray, '*N']:
  """Ultrametric subtraction on the Berkovich line: `add(a, negative(b))`.

  Raises:
    OverflowError: If an eager Python int operand does not fit in the target
      dtype (under `jax.jit`, a weakly typed integer tracer wider than the
      target dtype is reduced modulo p**K and widens `log_radius`).
    ValueError: If neither operand is a `PArray` or if prime bases differ.
  """
  # Convert before negating: the most negative value has no positive
  # counterpart in its dtype (in int8, -(-128) is -128), whereas a PArray unit
  # lies in [-B, B] and negates exactly.
  _, (a, b) = _coerce_parrays((a, b), 'subtract')
  return _add_coerced(a, negative(b))


def _require_int(value: SupportsIndex, name: str) -> int:
  """Converts `value` to an int index, rejecting booleans."""
  if isinstance(value, bool):
    raise TypeError(f'{name} must be an integer, got {value!r}.')
  return operator.index(value)


def _map_fields(x: PArray, fn: Callable[[jax.Array], jax.Array]) -> PArray:
  """Applies `fn` to each array field of `x`, preserving `p`."""
  return PArray(
      unit=fn(x.unit),
      valuation=fn(x.valuation),
      log_radius=fn(x.log_radius),
      p=x.p,
  )


def _to_exact_points(x: PArray) -> PArray:
  """Returns `x` with all radii set to zero (-inf log-radius)."""
  return PArray(
      unit=x.unit,
      valuation=x.valuation,
      log_radius=jnp.full_like(x.log_radius, -jnp.inf),
      p=x.p,
  )


def _exact_zeros(shape: tuple[int, ...], like: PArray) -> PArray:
  """Returns exact 0 of `shape` with the dtypes and prime of `like`."""
  zeros = jnp.zeros(shape, dtype=like.dtype)
  return PArray(
      unit=zeros,
      valuation=zeros,
      log_radius=jnp.full(shape, -jnp.inf, dtype=like.log_radius.dtype),
      p=like.p,
  )


def _normalize_axes(
    axis: SupportsIndex | Sequence[SupportsIndex] | None, ndim: int
) -> tuple[int, ...]:
  """Normalizes `axis` to a sorted tuple of non-negative axis indices."""
  if axis is None:
    return tuple(range(ndim))
  if isinstance(axis, (str, bytes)):
    raise TypeError(
        f'Axis must be an integer or sequence of integers, got {axis!r}.'
    )
  raw = tuple(axis) if isinstance(axis, Sequence) else (axis,)
  axes = []
  for ax in raw:
    idx = _require_int(ax, 'Axis')
    norm = idx + ndim if idx < 0 else idx
    if not 0 <= norm < ndim:
      raise ValueError(
          f'Axis {idx} is out of bounds for array of dimension {ndim}.'
      )
    if norm in axes:
      raise ValueError(f'Duplicate axis {idx}.')
    axes.append(norm)
  return tuple(sorted(axes))


# Scan along axis 0 so compiled graph size does not grow with axis length.
# Callers pass exact-point inputs so input log_radius stays out of scan
# while any radius widening or NaN from add and multiply still propagates.
@jax.jit
def _sum_centers(x: PArray) -> PArray:
  """Adds exact-point disks along axis 0 (length >= 1)."""

  def step(total: PArray, term: PArray):
    return add(total, term), None

  total, _ = jax.lax.scan(step, x[0], x[1:])
  return total


@_array.record_op('sum')
@typed
def sum(  # pylint: disable=redefined-builtin
    x: jt.Shaped[PArray, '*N'],
    axis: SupportsIndex | Sequence[SupportsIndex] | None = None,
    keepdims: bool = False,
) -> jt.Shaped[PArray, '...']:
  """Sums disks along `axis` on the Berkovich line.

  The sum of D(c_i, r_i) is D(sum_i c_i, max_i r_i). Centers are added as in
  `add`: a unit leaving [-B, B] is reduced modulo p**K and widens `log_radius`,
  and a valuation leaving the integer dtype makes `log_radius` NaN. Where
  several r_i tie for the maximum, the forward-mode derivative of `log_radius`
  is the largest tangent among them. Summing over an empty axis gives exact 0.

  Args:
    x: Input PArray.
    axis: Axis or axes along which to sum. `None` sums over all axes.
    keepdims: If True, reduced axes are retained with size 1.

  Returns:
    A PArray with the reduced shape (or with size-1 reduced axes if
    `keepdims` is True).

  Raises:
    TypeError: If an axis is a bool or not an integer.
    ValueError: If an axis is out of bounds or repeated.
  """
  axes = _normalize_axes(axis, x.ndim)
  if not axes:
    return x

  kept_shape = tuple(n for i, n in enumerate(x.shape) if i not in axes)
  out_shape = (
      tuple(1 if i in axes else n for i, n in enumerate(x.shape))
      if keepdims
      else kept_shape
  )
  reduce_size = math.prod(x.shape[i] for i in axes)
  if reduce_size == 0:
    return _exact_zeros(out_shape, x)

  # Move the reduced axes to the front and flatten them into axis 0.
  def flatten(a: jax.Array) -> jax.Array:
    front = jnp.moveaxis(a, axes, tuple(range(len(axes))))
    return front.reshape((reduce_size,) + kept_shape)

  centers = _sum_centers(_map_fields(_to_exact_points(x), flatten))
  log_radius = _numerics.one_sided_max(
      _numerics.one_sided_max_reduce(x.log_radius, axes), centers.log_radius
  )
  if _array.is_recording_top_op():
    _array.record_op_reduced(
        ~jnp.isneginf(centers.log_radius).reshape(out_shape)
    )
  return PArray(
      unit=centers.unit.reshape(out_shape),
      valuation=centers.valuation.reshape(out_shape),
      log_radius=log_radius.reshape(out_shape),
      p=x.p,
  )


@jax.jit
def _matmul_centers(a: PArray, b: PArray) -> PArray:
  """Adds exact-point products a[k] * b[k] along axis 0 (length >= 1)."""

  def step(total: PArray, terms: tuple[PArray, PArray]):
    return add(total, multiply(*terms)), None

  total, _ = jax.lax.scan(step, multiply(a[0], b[0]), (a[1:], b[1:]))
  return total


# Caps the temporary (..., m, chunk, n) broadcast array at 32x the output size
# instead of k times (when k > 32); unrolls ceil(k / 32) chunks. 32 has not
# been tuned.
_MATMUL_LOG_RADIUS_CHUNK = 32


@_array.record_op('matmul')
@typed
def matmul(
    a: jt.Shaped[PArray, '...'] | IntOperand['...'],
    b: jt.Shaped[PArray, '...'] | IntOperand['...'],
) -> jt.Shaped[PArray, '...']:
  """Matrix product on the Berkovich line with `jnp.matmul` shape semantics.

  Each output entry is sum_k a_ik * b_kj computed as in `multiply` and `add`:
  its radius is the maximum over k of the product radii, a unit leaving
  [-B, B] is reduced modulo p**K and widens `log_radius`, and a valuation
  leaving the integer dtype makes `log_radius` NaN. Where several candidates tie
  for the maximum radius, the forward-mode derivative of `log_radius` is the
  largest tangent among them. Either operand may be a signed integer array or a
  `PArray`, with at least one `PArray`; integer operands are converted as in
  `add`.

  Raises:
    ValueError: If neither operand is a `PArray`, if prime bases differ, if
      either operand is 0-D, or if contraction or batch shapes are incompatible.
  """
  p, (a, b) = _coerce_parrays((a, b), 'matmul')
  a_ndim = a.ndim
  b_ndim = b.ndim
  if a_ndim == 0 or b_ndim == 0:
    raise ValueError(
        f'matmul requires at least 1D operands, got {a_ndim}D and {b_ndim}D.'
    )

  a_contract = a.shape[-1]
  b_contract = b.shape[0] if b_ndim == 1 else b.shape[-2]
  if a_contract != b_contract:
    raise ValueError(
        f'matmul contraction dimensions do not match: {a.shape} and {b.shape}.'
    )

  a_2d = _map_fields(a, lambda x: x[None, :]) if a_ndim == 1 else a
  b_2d = _map_fields(b, lambda x: x[:, None]) if b_ndim == 1 else b
  batch_shape = jnp.broadcast_shapes(a_2d.shape[:-2], b_2d.shape[:-2])
  contract_size = a_2d.shape[-1]

  squeeze_axes = (-2,) * (a_ndim == 1) + (-1,) * (b_ndim == 1)
  if contract_size == 0:
    out_2d_shape = batch_shape + (a_2d.shape[-2], b_2d.shape[-1])
    out_2d = _exact_zeros(out_2d_shape, a)
  else:
    # Move k to axis 0, giving a terms of shape (k, ..., m, 1) and b terms of
    # shape (k, ..., 1, n) that broadcast to (..., m, n). The terms are exact
    # points at the centers.
    centers = _matmul_centers(
        _map_fields(
            _to_exact_points(a_2d), lambda x: jnp.moveaxis(x, -1, 0)[..., None]
        ),
        _map_fields(
            _to_exact_points(b_2d),
            lambda x: jnp.moveaxis(x, -2, 0)[..., None, :],
        ),
    )
    if _array.is_recording_top_op():
      reduced = ~jnp.isneginf(centers.log_radius)
      if squeeze_axes:
        reduced = jnp.squeeze(reduced, axis=squeeze_axes)
      _array.record_op_reduced(reduced)

    max_log_r = centers.log_radius
    for start in range(0, contract_size, _MATMUL_LOG_RADIUS_CHUNK):
      end = min(start + _MATMUL_LOG_RADIUS_CHUNK, contract_size)
      a_chunk = _map_fields(
          a_2d, lambda x, s=start, e=end: x[..., :, s:e, None]
      )
      b_chunk = _map_fields(
          b_2d, lambda x, s=start, e=end: x[..., None, s:e, :]
      )
      prod_log_r = _numerics.one_sided_max(
          *_product_log_radius_terms(a_chunk, b_chunk)
      )
      chunk_log_r = _numerics.one_sided_max_reduce(prod_log_r, axis=-2)
      max_log_r = _numerics.one_sided_max(max_log_r, chunk_log_r)

    out_2d = PArray(
        unit=centers.unit,
        valuation=centers.valuation,
        log_radius=max_log_r,
        p=p,
    )

  if squeeze_axes:
    return _map_fields(out_2d, lambda x: jnp.squeeze(x, axis=squeeze_axes))
  return out_2d


@_array.record_op('where')
@typed
def where(
    cond: jt.Bool[jt.Array, '*#N'] | IntOperand['*#N'],
    a: jt.Shaped[PArray, '*#N'] | IntOperand['*#N'],
    b: jt.Shaped[PArray, '*#N'] | IntOperand['*#N'],
) -> jt.Shaped[PArray, '*N']:
  """Selects elementwise from `a` where `cond` is nonzero, else from `b`.

  `cond` may be a boolean or integer array. All fields (`unit`, `valuation`,
  `log_radius`) are selected together with NumPy/JAX broadcasting. At least one
  branch must be a `PArray`, and any two `PArray` branches must share the same
  prime base `p`. Integer branches are converted as in `add`.

  Raises:
    OverflowError: If an eager Python int branch does not fit in the target
      dtype (under `jax.jit`, a weakly typed integer tracer wider than the
      target dtype is reduced modulo p**K and widens `log_radius`).
    ValueError: If neither branch is a `PArray` or if prime bases differ.
  """
  p, (a, b) = _coerce_parrays((a, b), 'where')
  cond_arr = jnp.asarray(cond, dtype=bool)
  return PArray(
      unit=jnp.where(cond_arr, a.unit, b.unit),
      valuation=jnp.where(cond_arr, a.valuation, b.valuation),
      log_radius=jnp.where(cond_arr, a.log_radius, b.log_radius),
      p=p,
  )


def _join_parrays(
    arrays: Sequence[jt.Shaped[PArray, '...'] | IntOperand['...']],
    op_name: str,
    join_fn: Callable[[Sequence[jax.Array]], jax.Array],
) -> PArray:
  """Coerces operands to a common prime and dtype, then joins their fields."""
  p, parrays = _coerce_parrays(arrays, op_name)
  return PArray(
      unit=join_fn([a.unit for a in parrays]),
      valuation=join_fn([a.valuation for a in parrays]),
      log_radius=join_fn([a.log_radius for a in parrays]),
      p=p,
  )


@_array.record_op('concatenate')
@typed
def concatenate(
    arrays: Sequence[jt.Shaped[PArray, '...'] | IntOperand['...']],
    axis: SupportsIndex | None = 0,
) -> jt.Shaped[PArray, '...']:
  """Joins a sequence of PArrays (or integers) along an existing axis.

  At least one element must be a `PArray`, and all `PArray` elements must share
  the same prime base `p`. Integer elements are converted as in `add`. When
  `axis=None`, inputs are flattened before joining.

  Raises:
    OverflowError: If an eager Python int element does not fit in the target
      dtype (under `jax.jit`, a weakly typed integer tracer wider than the
      target dtype is reduced modulo p**K and widens `log_radius`).
    TypeError: If `axis` is neither an integer nor `None`, or if operand shapes
      do not match along non-concatenation dimensions.
    ValueError: If `arrays` is empty, if no element is a `PArray`, if prime
      bases differ, if concatenating 0-D arrays with `axis` not `None`, or if
      `axis` is out of bounds.
  """
  if not arrays:
    raise ValueError('Need at least one array to concatenate.')
  axis_idx = None if axis is None else _require_int(axis, 'Axis')
  return _join_parrays(
      arrays,
      'concatenate',
      lambda xs: jnp.concatenate(xs, axis=axis_idx),
  )


@_array.record_op('stack')
@typed
def stack(
    arrays: Sequence[jt.Shaped[PArray, '...'] | IntOperand['...']],
    axis: SupportsIndex = 0,
) -> jt.Shaped[PArray, '...']:
  """Joins a sequence of same-shape PArrays (or integers) along a new axis.

  At least one element must be a `PArray`, and all `PArray` elements must share
  the same prime base `p`. Integer elements are converted as in `add`.

  Raises:
    OverflowError: If an eager Python int element does not fit in the target
      dtype (under `jax.jit`, a weakly typed integer tracer wider than the
      target dtype is reduced modulo p**K and widens `log_radius`).
    TypeError: If `axis` is not an integer.
    ValueError: If `arrays` is empty, if no element is a `PArray`, if prime
      bases differ, if shapes do not match, or if `axis` is out of bounds.
  """
  if not arrays:
    raise ValueError('Need at least one array to stack.')
  axis_idx = _require_int(axis, 'Axis')
  return _join_parrays(
      arrays,
      'stack',
      lambda xs: jnp.stack(xs, axis=axis_idx),
  )


@_array.record_op('reshape')
@typed
def reshape(
    x: jt.Shaped[PArray, '*N'],
    shape: SupportsIndex | Sequence[SupportsIndex],
) -> jt.Shaped[PArray, '...']:
  """Returns a PArray with the same elements and the requested shape.

  `shape` is an int or a sequence of ints, as in `jnp.reshape`; one entry may
  be -1, which is inferred from the size of `x`.
  """
  if isinstance(shape, (str, bytes)):
    raise TypeError(
        f'Shape must be an integer or sequence of integers, got {shape!r}.'
    )
  dims = shape if isinstance(shape, Sequence) else (shape,)
  target_shape = tuple(_require_int(dim, 'Shape dimension') for dim in dims)
  return _map_fields(x, lambda a: jnp.reshape(a, target_shape))


@_array.record_op('transpose')
@typed
def transpose(
    x: jt.Shaped[PArray, '*N'],
    axes: Sequence[SupportsIndex] | None = None,
) -> jt.Shaped[PArray, '...']:
  """Permutes PArray axes (reversing all axes when `axes=None`)."""
  if isinstance(axes, (str, bytes)):
    raise TypeError(f'Axes must be a sequence of integers, got {axes!r}.')
  perm = (
      None if axes is None else tuple(_require_int(ax, 'Axis') for ax in axes)
  )
  return _map_fields(x, lambda a: jnp.transpose(a, perm))


# ---------------------------------------------------------------------------
# Non-PArray utility functions
# ---------------------------------------------------------------------------


@typed
def to_expansion(
    value: int | jt.Int[jt.Array, ''],
    p: int,
    terms: int = 8,
) -> str:
  """Formats a standard integer into a p-adic string for representation."""
  value_modulo = int(value) % (p**terms)
  digits_list = []
  for _ in range(terms):
    digits_list.append(str(value_modulo % p))
    value_modulo //= p
  return '...' + ''.join(reversed(digits_list))
