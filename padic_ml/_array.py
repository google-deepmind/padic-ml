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

"""Data structures for Berkovich space representation and auto-diff."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
import contextlib
import contextvars
import dataclasses
import functools
from typing import Any, SupportsIndex, TypeVar, cast

import beartype
import jax
import jax.numpy as jnp
import jaxtyping as jt
import numpy as np
from padic_ml import _numerics
import sympy

# Runtime check of jaxtyping annotations (dtype, shape and broadcasting) by
# beartype. Defined here because every internal module will likely import
# `_array`. `jt.jaxtyped` checks annotations only when given a typechecker; a
# bare `@jt.jaxtyped` warns at import instead.
typed = jt.jaxtyped(typechecker=beartype.beartype)

_Fn = TypeVar('_Fn', bound=Callable[..., Any])


@dataclasses.dataclass
class _OpRecorderState:
  callback: Callable[
      [str, tuple[Any, ...], dict[str, Any], PArray, jax.Array | None], None
  ]
  depth: int = 0
  reduced: jax.Array | None = None


_OP_RECORDER: contextvars.ContextVar[_OpRecorderState | None] = (
    contextvars.ContextVar('padic_ml_op_recorder', default=None)
)


@contextlib.contextmanager
def record_ops(
    callback: Callable[
        [str, tuple[Any, ...], dict[str, Any], PArray, jax.Array | None], None
    ],
) -> Iterator[None]:
  """Activates `callback` for top-level `PArray` ops in this context."""
  token = _OP_RECORDER.set(_OpRecorderState(callback=callback))
  try:
    yield
  finally:
    _OP_RECORDER.reset(token)


def is_recording_top_op() -> bool:
  """Returns whether a recorder is active and the running op is top-level.

  False inside recorded ops called by another recorded op.
  """
  recorder = _OP_RECORDER.get()
  return recorder is not None and recorder.depth == 1


def record_op_reduced(reduced: jax.Array) -> None:
  """Records a per-entry capacity-reduction mask for the active top-level op."""
  recorder = _OP_RECORDER.get()
  if recorder is not None and recorder.depth == 1:
    recorder.reduced = reduced


# Maps each `@record_op`-wrapped callable to its recorded operation name.
RECORDED_OPS: dict[Callable[..., Any], str] = {}


def record_op(name: str) -> Callable[[_Fn], _Fn]:
  """Decorates a `PArray` op so an active `record_ops` context observes it.

  A recorded op whose arithmetic can reduce a unit modulo p**K or overflow a
  valuation reports the affected output entries with `record_op_reduced`;
  `_grouping` relies on that mask.

  Args:
    name: Operation name passed to the active recorder callback.

  Returns:
    A decorator wrapping a `PArray` op for top-level observation.
  """

  def decorator(fn: _Fn) -> _Fn:
    @functools.wraps(fn)
    def wrapped(*args: Any, **kwargs: Any) -> Any:
      recorder = _OP_RECORDER.get()
      if recorder is None:
        return fn(*args, **kwargs)
      recorder.depth += 1
      is_top = recorder.depth == 1
      if is_top:
        recorder.reduced = None
      try:
        out = fn(*args, **kwargs)
        if is_top:
          reduced = recorder.reduced
          recorder.reduced = None
          recorder.callback(name, args, kwargs, out, reduced)
      finally:
        if is_top:
          recorder.reduced = None
        recorder.depth -= 1
      return out

    RECORDED_OPS[wrapped] = name
    return cast(_Fn, wrapped)

  return decorator


@functools.cache
def _is_prime(p: int) -> bool:
  """Cached primality check using sympy.isprime."""
  return bool(sympy.isprime(p))


@dataclasses.dataclass(frozen=True)
class PInfo:
  """Base-p unit limits for a signed integer dtype, analogous to `jnp.iinfo`.

  Where `jnp.iinfo` reports `bits` and [min, max] in base 2, PInfo reports
  `digits` and [-bound, bound] in base p.

  Attributes:
    p: Prime base.
    dtype: Signed integer `jnp.dtype`.
    digits: K, the largest integer with p**K - 1 <= iinfo(dtype).max.
    bound: B = p**K - 1. Units in [-B, B] are stored exactly.
  """

  p: int
  dtype: jnp.dtype
  digits: int
  bound: int


def pinfo(p: int, dtype: jax.typing.DTypeLike) -> PInfo:
  """Returns base-p unit bounds for `dtype`, analogous to `jnp.iinfo`.

  Inspects `jnp.dtype(dtype)` directly. `jnp.int64` reports 64-bit bounds even
  when `jax_enable_x64` is disabled, matching `jnp.iinfo`.

  Args:
    p: Prime base (prime integer >= 2).
    dtype: Signed integer dtype or dtype-like object.

  Returns:
    A `PInfo(p, dtype, digits, bound)` with bound = p**digits - 1.

  Raises:
    ValueError: If `p` is not prime, if `dtype` is not a signed integer dtype,
      or if no base-p digit fits in `dtype` (p - 1 > iinfo(dtype).max).
  """
  if not _is_prime(p):
    raise ValueError(f'Prime base p must be a prime >= 2, got {p}.')
  resolved = jnp.dtype(dtype)
  if not jnp.issubdtype(resolved, jnp.signedinteger):
    raise ValueError(f'dtype must be a signed integer dtype, got {resolved}.')
  digits, bound = _numerics.max_digits(p, resolved)
  if digits == 0:
    raise ValueError(f'No base-{p} digit fits in {resolved}.')
  return PInfo(p=p, dtype=resolved, digits=digits, bound=bound)


def _asarray_signed_int(
    x, name: str, dtype: jnp.dtype | None = None
) -> jax.Array:
  """Converts `x` to a signed-integer `jax.Array`, rejecting host overflow."""
  if isinstance(x, jax.Array):
    if not jnp.issubdtype(x.dtype, jnp.signedinteger):
      raise ValueError(f'{name} must have signed integer dtype, got {x.dtype}.')
    return x
  # Validate host inputs (int, sequence, ndarray) before transferring to JAX,
  # since jnp.asarray silently wraps int64 ndarrays to int32 when x64 is off.
  host = np.asarray(x)
  if not np.issubdtype(host.dtype, np.signedinteger):
    raise ValueError(
        f'{name} must have signed integer dtype, got {host.dtype}.'
    )
  target = jax.dtypes.canonicalize_dtype(host.dtype if dtype is None else dtype)
  info = np.iinfo(target)
  if host.size and (host.min() < info.min or host.max() > info.max):
    raise OverflowError(f'{name} has values outside {target}.')
  return jnp.asarray(host, dtype=target)


# float32 for every unit dtype, even under x64. Rounding drops a radius step
# below ~|ln r| * 2**-(m+1) of the radius: 0.05-1% for float16, close to tuned
# steps at the radii classifiers start from (2**6 = 64 in the paper), but ~1e-7
# for float32, ~4 orders below them. float64 helps only steps smaller still,
# at twice the memory, low GPU throughput, and software emulation on TPU.
LOG_RADIUS_DTYPE = jnp.dtype(jnp.float32)


class IntOperand:
  """Union type alias for int | jt.Int[jt.Array, Shape].

  Usage:
    IntOperand['*N']   -> int | jt.Int[jt.Array, '*N']
    IntOperand['*#N']  -> int | jt.Int[jt.Array, '*#N']
    IntOperand['...']  -> int | jt.Int[jt.Array, '...']
  """

  def __class_getitem__(cls, shape):
    return int | jt.Int[jt.Array, shape]


class FloatOperand:
  """Union type alias for float | jt.Float[jt.Array, Shape].

  Usage:
    FloatOperand['*N']   -> float | jt.Float[jt.Array, '*N']
    FloatOperand['*#N']  -> float | jt.Float[jt.Array, '*#N']
    FloatOperand['...']  -> float | jt.Float[jt.Array, '...']
  """

  def __class_getitem__(cls, shape):
    return float | jt.Float[jt.Array, shape]


@functools.partial(
    jax.tree_util.register_dataclass,
    data_fields=('unit', 'valuation', 'log_radius'),
    meta_fields=('p',),
)
@dataclasses.dataclass(eq=False, frozen=True, kw_only=True)
class PArray:
  """Array of Berkovich disks D(unit * p**valuation, p**log_radius) over Q_p.

  Construct via `array` or `asarray`, which validate and canonicalize inputs.
  Call `PArray(...)` directly only with already-canonical fields. (JAX invokes
  `PArray(...)` on every pytree unflatten without validation.)

  Each element represents the closed disk (Berkovich point)
  zeta_{unit * p**valuation, p**log_radius} with center c = unit * p**valuation
  in Z[1/p]. In canonical form, `unit` is coprime to p in [-B, B] (where
  B = p**K - 1 from `pinfo`), or `(unit, valuation) = (0, 0)` when c = 0. Units
  outside [-B, B] are reduced modulo p**K and `log_radius` widens to at least
  -(valuation + K), so ops under `jax.jit` widen the radius rather than raise.
  Details on unit-valuation representation:
  https://doc.sagemath.org/html/en/reference/padics/sage/rings/padics/tutorial.html#terminology-and-types-of-p-adics
  https://flintlib.org/doc/padic.html

  Attributes:
    unit: Integer unit coprime to p in [-B, B] (or 0 if center is 0).
    valuation: Exact p-adic valuation v_p(c) (or 0 if center is 0).
    log_radius: Base-p log-radius log_p(r) of the disk, -inf for an exact point
      (r = 0), +inf for the whole line, or NaN if a valuation left the integer
      dtype. Always float32, even under `jax_enable_x64`.
    p: Prime base.
  """

  unit: jt.Int[jt.Array, '*N']
  valuation: jt.Int[jt.Array, '*N']
  log_radius: jt.Float[jt.Array, '*N']
  p: int

  # Makes NumPy binary operators (e.g. np_array @ x) defer to the reflected
  # PArray method instead of building an object array of PArray elements.
  __array_ufunc__ = None

  @property
  def center(self) -> jt.Int[jt.Array, '*N']:
    """Reconstructs the integer center u * p^v. Requires valuation >= 0."""
    p_pow = jnp.asarray(self.p, dtype=self.unit.dtype) ** jnp.maximum(
        0, self.valuation
    )
    return self.unit * p_pow

  # The below two properties (shape and dtype) give a duck-typed array for JAX
  # typing. See: https://docs.kidger.site/jaxtyping/api/array/#array

  @property
  def shape(self) -> tuple[int, ...]:
    """Returns the shape of the array."""
    return self.unit.shape

  @property
  def ndim(self) -> int:
    """Returns the number of dimensions of the array."""
    return self.unit.ndim

  @property
  def size(self) -> int:
    """Returns the total number of elements in the array."""
    return self.unit.size

  @property
  def dtype(self) -> jnp.dtype:
    """Returns the data type of the unit array."""
    return self.unit.dtype

  @property
  def T(self) -> PArray:  # pylint: disable=invalid-name
    """Returns the array with its axes reversed."""
    return self.transpose()

  def __len__(self) -> int:
    """Returns the length of the leading axis."""
    return len(self.unit)

  def __bool__(self) -> bool:
    """Raises TypeError because truthiness of a disk is ambiguous."""
    raise TypeError('The truth value of a PArray is ambiguous.')

  def __iter__(self) -> Iterator[PArray]:
    """Iterates over the leading axis, as `jax.Array` does."""
    if self.ndim == 0:
      raise TypeError('iteration over a 0-d PArray')
    return (self[i] for i in range(len(self)))

  @record_op('getitem')
  def __getitem__(self, index: Any) -> PArray:
    """Indexes or slices all fields together, preserving `p`.

    Static integer, slice, `None`, and `...` indexing lowers to slicing and
    reshaping; array indexing lowers to `gather`.

    Args:
      index: An integer, slice, `None`, `...`, or tuple/array index.

    Returns:
      The indexed or sliced `PArray`.
    """
    return PArray(
        unit=self.unit[index],
        valuation=self.valuation[index],
        log_radius=self.log_radius[index],
        p=self.p,
    )

  # These forwarding methods import ops locally to break the _array / ops import
  # cycle. Because ops constructs and returns PArray instances, splitting out a
  # field-only base class would either lose operators on op results or require
  # generic type(x)(...) construction across ops; attaching methods at package
  # init instead hides signatures from static type checkers without extra stubs.
  #
  # We do not add shape annotations for these wrappers, as such annotations only
  # get used in runtime type checking. We consolidate those in `ops`. Also see
  # warning which discourages strings or from __future__ import annotations as
  # array terms of the jt type annotation.
  # https://docs.kidger.site/jaxtyping/api/runtime-type-checking/.
  #
  # pylint: disable=g-import-not-at-top

  def __abs__(self) -> jt.Array:
    from padic_ml import ops

    return ops.absolute(self)

  def __add__(self, other: PArray | IntOperand['...']) -> PArray:
    from padic_ml import ops

    return ops.add(self, other)

  def __radd__(self, other: PArray | IntOperand['...']) -> PArray:
    return self.__add__(other)

  def __matmul__(self, other: PArray | IntOperand['...']) -> PArray:
    from padic_ml import ops

    return ops.matmul(self, other)

  def __rmatmul__(self, other: PArray | IntOperand['...']) -> PArray:
    from padic_ml import ops

    return ops.matmul(other, self)

  def __mul__(self, other: PArray | IntOperand['...']) -> PArray:
    from padic_ml import ops

    return ops.multiply(self, other)

  def __rmul__(self, other: PArray | IntOperand['...']) -> PArray:
    return self.__mul__(other)

  def __neg__(self) -> PArray:
    from padic_ml import ops

    return ops.negative(self)

  def __pow__(self, power: int) -> PArray:
    from padic_ml import ops

    return ops.power(self, power)

  def __sub__(self, other: PArray | IntOperand['...']) -> PArray:
    from padic_ml import ops

    return ops.subtract(self, other)

  def __rsub__(self, other: PArray | IntOperand['...']) -> PArray:
    from padic_ml import ops

    return ops.subtract(other, self)

  def sum(
      self,
      axis: SupportsIndex | Sequence[SupportsIndex] | None = None,
      keepdims: bool = False,
  ) -> PArray:
    """Returns the ultrametric sum reduction along `axis`."""
    from padic_ml import ops

    return ops.sum(self, axis=axis, keepdims=keepdims)

  def reshape(self, *shape: SupportsIndex | Sequence[SupportsIndex]) -> PArray:
    """Returns a PArray with the same elements and the requested shape.

    Args:
      *shape: One int or sequence of ints, or separate ints, as in
        `jax.Array.reshape`.
    """
    from padic_ml import ops

    if not shape:
      raise TypeError('reshape() takes at least 1 argument (0 given).')
    if len(shape) == 1:
      return ops.reshape(self, shape[0])
    # Several arguments are separate dimensions, as in reshape(3, 2).
    return ops.reshape(self, cast(tuple[SupportsIndex, ...], shape))

  def transpose(
      self, *axes: SupportsIndex | Sequence[SupportsIndex] | None
  ) -> PArray:
    """Returns a PArray with permuted axes.

    Args:
      *axes: One sequence of ints or `None` (reversing all axes), or separate
        ints, as in `jax.Array.transpose`.
    """
    from padic_ml import ops

    if not axes:
      return ops.transpose(self, None)
    if len(axes) == 1 and (axes[0] is None or isinstance(axes[0], Sequence)):
      return ops.transpose(self, axes[0])
    # Several arguments are separate axes, as in transpose(1, 0).
    return ops.transpose(self, cast(tuple[SupportsIndex, ...], axes))

  # pylint: enable=g-import-not-at-top


def array(
    center: IntOperand['*N'] | None = None,
    radius: FloatOperand['*#N'] | None = None,
    *,
    p: int,
    log_radius: FloatOperand['*#N'] | None = None,
    unit: IntOperand['*N'] | None = None,
    valuation: IntOperand['*#N'] | None = None,
) -> PArray:
  """Constructs a PArray, validating and canonicalizing its arguments.

  Eager entry point analogous to `jnp.array`. Accepts either a disk (`center`
  and non-negative `radius`) or its stored base-p fields (`unit`, `valuation`,
  `log_radius`), and stores canonical `unit`, `valuation`, and `log_radius`
  fields on the returned PArray.

  Supported invocation modes:
    1. From an integer center:
       `array(center, radius=None, *, p, log_radius=None)`
    2. From pre-decomposed unit and valuation (e.g. elements of Z[1/p]):
       `array(radius=None, *, p, log_radius=None, unit=..., valuation=...)`

  Args:
    center: Integer center c = unit * p**valuation, factored on entry into
      (`unit`, `valuation`).
    radius: Non-negative disk radius r = p**log_radius (r >= 0). Mutually
      exclusive with `log_radius`; converted to log_p(r) (-inf when r = 0).
    p: Prime base (prime integer >= 2).
    log_radius: Stored base-p log-radius log_p(r) (float32). Defaults to -inf
      (an exact p-adic point, r = 0) when both `radius` and `log_radius` are
      omitted.
    unit: Stored base-p integer unit coprime to p (or 0 when center is 0).
      Provided together with `valuation` when `center` is omitted. A Python int
      or sequence takes the dtype of an array `valuation`; two arrays promote to
      a common dtype. Coprimality is an unchecked precondition; a unit divisible
      by p represents the same center, while `valuation` understates v_p(c) and
      `ops.absolute` overstates |c|_p.
    valuation: Stored p-adic valuation v_p(c) (pinned to 0 when `unit` is 0).
      Provided together with `unit` when `center` is omitted. A Python int or
      sequence takes the dtype of an array `unit`.

  Returns:
    A `PArray` in canonical form (see the `PArray` class docstring), with any
    unit outside [-B, B] reduced modulo p**K and `log_radius` widened
    accordingly.

  Raises:
    OverflowError: If a Python or NumPy integer `center`, `unit`, or `valuation`
      does not fit in the target signed integer dtype.
    ValueError: If `p` is not prime, if both `radius` and `log_radius` are
      given, if a Python int or float `radius` is negative, if the integer
      arguments are not of signed integer dtype, if neither `center` nor
      (`unit`, `valuation`) is provided, or if no base-p digit fits in the dtype
      (p - 1 > iinfo(dtype).max).
  """
  if not _is_prime(p):
    raise ValueError(f'Prime base p must be a prime >= 2, got {p}.')
  if radius is not None and log_radius is not None:
    raise ValueError('Cannot specify both radius and log_radius.')

  # Resolve the canonical (unit, valuation) pair.
  if unit is not None and valuation is not None:
    # A Python int or sequence takes the dtype of the other argument, as a
    # weakly typed scalar does in JAX; two arrays promote to a common dtype.
    if hasattr(unit, 'dtype') and not hasattr(valuation, 'dtype'):
      u = _asarray_signed_int(unit, 'unit')
      v = _asarray_signed_int(valuation, 'valuation', dtype=u.dtype)
    elif hasattr(valuation, 'dtype') and not hasattr(unit, 'dtype'):
      v = _asarray_signed_int(valuation, 'valuation')
      u = _asarray_signed_int(unit, 'unit', dtype=v.dtype)
    else:
      u = _asarray_signed_int(unit, 'unit')
      v = _asarray_signed_int(valuation, 'valuation')
    dtype = jnp.result_type(u, v)
    u, v = u.astype(dtype), v.astype(dtype)
    v = jnp.broadcast_to(v, u.shape)
  elif center is not None:
    c = _asarray_signed_int(center, 'center')
    u, v = _numerics.decompose_int(c, p)
  else:
    raise ValueError('Either center or (unit, valuation) must be provided.')

  float_dtype = LOG_RADIUS_DTYPE
  if log_radius is not None:
    log_r = jnp.asarray(log_radius, dtype=float_dtype)
  elif radius is not None:
    # Check Python numeric scalars eagerly; for jax.Array inputs (including
    # under jax.jit), jnp.log maps negative radii to NaN.
    if isinstance(radius, (int, float)) and radius < 0:
      raise ValueError('Radius must be non-negative.')
    radius = jnp.asarray(radius, dtype=float_dtype)
    log_p = jnp.log(jnp.asarray(p, dtype=float_dtype))
    log_r = jnp.where(
        radius == 0,
        jnp.asarray(-jnp.inf, dtype=float_dtype),
        jnp.log(radius) / log_p,
    )
  else:
    log_r = jnp.full(u.shape, -jnp.inf, dtype=float_dtype)

  log_r = jnp.broadcast_to(log_r, u.shape)
  info = pinfo(p, u.dtype)
  # Compare against -info.bound and info.bound directly: abs(iinfo.min)
  # overflows.
  outside_bound = (u < -info.bound) | (u > info.bound)
  log_r = jnp.where(
      outside_bound,
      _numerics.one_sided_max(log_r, -(v.astype(float_dtype) + info.digits)),
      log_r,
  )
  u = jnp.where(outside_bound, _numerics.mod_reduce(u, p, info.bound), u)
  # Zero has no valuation; pin it to 0 so equal values compare equal.
  v = jnp.where(u == 0, 0, v)
  return PArray(unit=u, valuation=v, log_radius=log_r, p=p)


def asarray(
    x: jt.Shaped[PArray, '*N'] | IntOperand['*N'],
    *,
    p: int,
) -> jt.Shaped[PArray, '*N']:
  """Converts an integer or integer array operand to a PArray with prime base p.

  Idempotent on PArray inputs, analogous to `jnp.asarray`.

  Args:
    x: A PArray, or an integer array-like (an int, list, NumPy or JAX array) to
      use as the center.
    p: Prime base p.

  Returns:
    `x` if it is a PArray, otherwise `array(x, p=p)`.

  Raises:
    ValueError: If x is a PArray whose prime base differs from p. For other
      inputs, see `array`.
  """
  if isinstance(x, PArray):
    if x.p != p:
      raise ValueError(
          f'Cannot convert PArray with prime base p={x.p} to p={p}.'
      )
    return x
  return array(x, p=p)


@dataclasses.dataclass(frozen=True)
class DirectLossRecord:
  """Recorded call to `losses.direct_loss`."""

  prime: int
  residual: PArray
  losses: jax.Array


@dataclasses.dataclass(frozen=True)
class SoftmaxCrossEntropyRecord:
  """Recorded call to `losses.softmax_cross_entropy`."""

  prime: int
  outputs: PArray
  labels: jax.Array
  temperature: float
  losses: jax.Array


LossRecord = DirectLossRecord | SoftmaxCrossEntropyRecord

_LOSS_RECORDER: contextvars.ContextVar[list[LossRecord] | None] = (
    contextvars.ContextVar('padic_ml_loss_recorder', default=None)
)


@contextlib.contextmanager
def record_losses() -> Iterator[list[LossRecord]]:
  """Records calls to `losses` functions within this context."""
  records: list[LossRecord] = []
  token = _LOSS_RECORDER.set(records)
  try:
    yield records
  finally:
    _LOSS_RECORDER.reset(token)


def record_loss(record: LossRecord) -> None:
  """Appends `record` to the active `record_losses` context, if any."""
  records = _LOSS_RECORDER.get()
  if records is not None:
    records.append(record)
