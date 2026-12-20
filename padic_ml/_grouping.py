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

"""Analytic coupled coordinate grouping for affine and two-layer square losses.

Two coordinates are coupled when moving both at once changes the loss
differently from the sum of moving each alone (for example, when both attain the
maximum radius in the same loss entry). Optimizers step one coordinate per
coupled
group at a time, letting separate groups update in parallel (see the paper's
"Approximation via Parameter Groups" section).

Recognizes affine expressions and disjoint two-layer square networks with exact
(`log_radius == -inf`) constants inside a traced forward pass
(`trace_parray_graph`) and computes coupled coordinate groups on device for
`losses.direct_loss` and `losses.softmax_cross_entropy`. Losses with
unsupported ops or primes above `2**31 - 1` return `None`, and finite-radius
constants return `None` or, when traced, a False `consts_ok` flag, so callers
can fall back to tangent probes.
"""

from collections.abc import Callable, Iterator, Sequence
import contextlib
import contextvars
import dataclasses
import fractions
import functools
import math
import operator
from typing import Any, NamedTuple, SupportsIndex, overload

import jax
import jax.numpy as jnp
import numpy as np
from padic_ml import _array
from padic_ml import _movement
from padic_ml import _numerics
from padic_ml import ops

PArray = _array.PArray

if _array.LOG_RADIUS_DTYPE != jnp.dtype(jnp.float32):
  raise NotImplementedError(
      'Analytic grouping bitcasts and TwoSum arithmetic require float32'
      f' LOG_RADIUS_DTYPE, got {_array.LOG_RADIUS_DTYPE}.'
  )

_TwoSumPair = tuple[jax.Array, jax.Array]
_TwoSumTriple = tuple[jax.Array, jax.Array, jax.Array]
_AnyTwoSum = _TwoSumPair | _TwoSumTriple


def _chunk_step_limit(rows: int, num_params: int, limit: int) -> int:
  if max(1, rows) * max(1, num_params) <= limit:
    return max(1, num_params)
  return max(64, limit // max(1, rows))


def select_crt_primes(p: int) -> tuple[int, ...]:
  """Selects eight 16-bit CRT primes coprime to `p`."""
  # Nine 16-bit primes <= _SQRT_INT32_BOUND whose squares fit in signed int32
  # (< 46340.95**2 < 2**31). At least 8 are coprime to any model prime `p`,
  # with fixed product M > 2.10e37 (> 2**123). In `_affine_groups_kernel`, the
  # 8-prime Chinese Remainder Theorem (CRT) cancellation check is deterministic
  # for `losses.direct_loss` whenever the cleared-numerator spread guard
  # (< 2**123) holds; for `losses.softmax_cross_entropy` (whose examples carry
  # distinct denominators), a false zero requires the cleared numerator to be
  # divisible by M > 2**123.
  all_crt_primes = (
      46337,
      46327,
      46309,
      46307,
      46301,
      46279,
      46273,
      46271,
      46261,
  )
  return tuple(q for q in all_crt_primes if q != p)[:8]


def _in_int_range(x: jax.Array, lo: int, hi: int) -> jax.Array:
  """Checks `lo <= x <= hi` in `x.dtype` without narrowing or overflow."""
  info = jnp.iinfo(x.dtype)
  if info.min >= lo and info.max <= hi:
    return jnp.ones(x.shape, dtype=jnp.bool_)
  return (x >= jnp.asarray(lo, dtype=x.dtype)) & (
      x <= jnp.asarray(hi, dtype=x.dtype)
  )


def _fits_int32(x: jax.Array) -> jax.Array:
  """Checks whether `x` fits in signed `int32` without narrowing or overflow."""
  info = jnp.iinfo(jnp.int32)
  return _in_int_range(x, info.min, info.max)


def int32_from_float(x: jax.Array) -> tuple[jax.Array, jax.Array]:
  """Returns `(int32_value, fits)` for exact integers with `|x| < 2**30`."""
  if x.dtype != _array.LOG_RADIUS_DTYPE:
    raise TypeError(
        f'int32_from_float requires {_array.LOG_RADIUS_DTYPE}, got {x.dtype}.'
    )
  bits = jax.lax.bitcast_convert_type(x, jnp.uint32)
  exp_raw = (bits >> jnp.uint32(23)) & jnp.uint32(0xFF)
  # Reject |x| >= 2**30, inf, and NaN via biased exponent 157 = 127 + 30.
  fits = _movement.is_vertex(x) & (exp_raw < jnp.uint32(157))
  val = jnp.where(fits, x, jnp.float32(0.0)).astype(jnp.int32)
  return val, fits


# ----------------------------------------------------------------------------
# Error-free 2-term float32 Knuth TwoSum pairs `(hi, lo)` for log-radius
# differences and lexicographic comparisons (assuming standard IEEE-754
# float32 rounding without fast-math reassociation).

# Maximum |coeff_val| handled by exact float32 Knuth TwoSum subtraction.
_COEFF_VAL_LIMIT = 1 << 24
# Tighter valuation bound for square-network products so two-radius sums stay
# representable in three float32 TwoSum terms.
_COEFF_SQ_LIMIT = 1 << 20

# Pre-scaling inputs by 2**32 maps every nonzero IEEE-754 float32 input
# (>= 2**-149) and every TwoSum rounding residual onto normal float32 values
# (>= 2**-117 >> 2**-126), preventing subnormal flushing on
# denormals-are-zero / flush-to-zero (DAZ/FTZ) backends while keeping
# |x| < 2**94 overflow-free.
_TWOSUM_SCALE = np.float32(2.0**32)


def two_sum_finite(a: jax.Array, b: jax.Array) -> _TwoSumPair:
  """Knuth error-free `a + b == s + e` on finite `float32` arrays."""
  s = a + b
  a_prime = s - b
  b_prime = s - a_prime
  da = a - a_prime
  db = b - b_prime
  e = da + db
  return s, e


@functools.partial(jax.jit, static_argnums=(1,))
def _twosum_canary(
    seed: jax.Array,
    two_sum: Callable[[jax.Array, jax.Array], _TwoSumPair] = two_sum_finite,
) -> jax.Array:
  """Checks compiled `two_sum` keeps a 2**-30 residual.

  Detects fast-math reassociation.
  """
  s = jax.lax.optimization_barrier(seed.astype(_array.LOG_RADIUS_DTYPE))
  bit = jax.lax.bitcast_convert_type(s, jnp.uint32) & jnp.uint32(1)
  a = jnp.float32(1.0) + bit.astype(jnp.float32)
  b = a * jnp.float32(2.0**-30)
  hi, lo = two_sum(a, b)
  return (hi == a) & (lo == b)


def scale_daz_safe(x: jax.Array) -> tuple[jax.Array, jax.Array]:
  """Returns `(x * 2**32, is_finite_in_range)` without flushing subnormals."""
  if x.dtype != _array.LOG_RADIUS_DTYPE:
    raise TypeError(
        f'scale_daz_safe requires {_array.LOG_RADIUS_DTYPE}, got {x.dtype}.'
    )
  bits = jax.lax.bitcast_convert_type(x, jnp.uint32)
  exp_raw = (bits >> jnp.uint32(23)) & jnp.uint32(0xFF)
  mant = bits & jnp.uint32(0x7FFFFF)
  in_range = exp_raw < jnp.uint32(221)
  is_sub = (exp_raw == jnp.uint32(0)) & (mant != jnp.uint32(0))
  sign = jnp.where(
      (bits >> jnp.uint32(31)) != jnp.uint32(0),
      jnp.float32(-1.0),
      jnp.float32(1.0),
  )
  sub_scaled = sign * mant.astype(jnp.float32) * jnp.float32(2.0**-117)
  safe_norm = jnp.where(in_range & ~is_sub, x, jnp.float32(0.0))
  scaled = jnp.where(is_sub, sub_scaled, safe_norm * jnp.float32(_TWOSUM_SCALE))
  return scaled, in_range


def _pair_neg_int32(val: jax.Array, active_mask: jax.Array) -> _TwoSumPair:
  """Exact normalized `(hi, lo)` of `-val * 2**32` where `active_mask`."""
  val_b = jnp.broadcast_to(val.astype(jnp.int32), active_mask.shape)
  val_hi = jax.lax.shift_right_arithmetic(val_b, jnp.int32(8)) << jnp.int32(8)
  val_lo = val_b - val_hi
  zero = jnp.float32(0.0)
  scale = jnp.float32(_TWOSUM_SCALE)
  hi0 = jnp.where(active_mask, -val_hi.astype(jnp.float32) * scale, zero)
  lo0 = jnp.where(active_mask, -val_lo.astype(jnp.float32) * scale, zero)
  hi, lo = two_sum_finite(hi0, lo0)
  return (
      jnp.where(active_mask, hi, jnp.float32(-jnp.inf)),
      jnp.where(active_mask, lo, zero),
  )


def pair_sub_int32(
    scaled_log_r: jax.Array, coeff_val: jax.Array, active_mask: jax.Array
) -> _TwoSumPair:
  """Exact `(hi, lo)` of `scaled_log_r - coeff_val * 2**32`, |v| <= 2**24."""
  log_r_b = jnp.broadcast_to(scaled_log_r, active_mask.shape)
  val_b = jnp.broadcast_to(coeff_val.astype(jnp.int32), active_mask.shape)
  lim = jnp.int32(_COEFF_VAL_LIMIT)
  in_range = (val_b >= -lim) & (val_b <= lim)
  mask = active_mask & in_range
  zero = jnp.float32(0.0)
  log_r_safe = jnp.where(mask, log_r_b, zero)
  val_safe = jnp.where(mask, val_b, jnp.int32(0))
  neg_val_scaled = -val_safe.astype(jnp.float32) * jnp.float32(_TWOSUM_SCALE)
  hi, lo = two_sum_finite(log_r_safe, neg_val_scaled)
  return (
      jnp.where(mask, hi, jnp.float32(-jnp.inf)),
      jnp.where(mask, lo, zero),
  )


def _pair_neg_inf(shape: tuple[int, ...]) -> _TwoSumPair:
  return (
      jnp.full(shape, -jnp.inf, dtype=jnp.float32),
      jnp.zeros(shape, dtype=jnp.float32),
  )


def _pair_from_float(x: jax.Array) -> _TwoSumPair:
  scaled, fin = scale_daz_safe(x)
  return (
      jnp.where(fin, scaled, jnp.float32(-jnp.inf)),
      jnp.zeros_like(scaled),
  )


def _as_triple(a: _AnyTwoSum) -> _TwoSumTriple:
  if len(a) == 3:
    return a  # type: ignore[return-value]
  return a[0], a[1], jnp.zeros_like(a[0])


def _pair_add(a: _TwoSumPair, b: _TwoSumPair) -> _TwoSumPair:
  """2-term canonical TwoSum sum for `float32 + int` (`|int| < 2**23`)."""
  fin = jnp.isfinite(a[0]) & jnp.isfinite(b[0])
  zero = jnp.float32(0.0)
  ah = jnp.where(fin, a[0], zero)
  al = jnp.where(fin, a[1], zero)
  bh = jnp.where(fin, b[0], zero)
  bl = jnp.where(fin, b[1], zero)
  s, e = two_sum_finite(ah, bh)
  hi, lo = two_sum_finite(s, e + (al + bl))
  return (
      jnp.where(fin, hi, jnp.float32(-jnp.inf)),
      jnp.where(fin, lo, zero),
  )


def two_sum_add_triple(
    a: _TwoSumPair, b: _TwoSumPair
) -> tuple[_TwoSumTriple, jax.Array]:
  """Canonical 3-term sum `((h0, h1, h2), inexact)` for two-radius sums.

  Whenever `inexact` is False the triple is the exact sum of the pre-scaled
  `(float32 - int)` expansions `a` and `b` (`|int| <= _COEFF_SQ_LIMIT`) in
  canonical form. `inexact` is True where combining residuals or the tie
  canonicalization leaves a nonzero fourth-term residual or overflows
  `float32`; a few sums that would fit in three terms are flagged as well.

  Args:
    a: First 2-term `(hi, lo)` TwoSum expansion.
    b: Second 2-term `(hi, lo)` TwoSum expansion.

  Returns:
    `((h0, h1, h2), inexact)`: the canonical 3-term sum (`h0 = -inf` when an
    input is not finite) and a bool mask of rows flagged inexact.
  """
  fin = jnp.isfinite(a[0]) & jnp.isfinite(b[0])
  zero = jnp.float32(0.0)
  ah = jnp.where(fin, a[0], zero)
  al = jnp.where(fin, a[1], zero)
  bh = jnp.where(fin, b[0], zero)
  bl = jnp.where(fin, b[1], zero)
  s0, e0 = two_sum_finite(ah, bh)
  s1, e1 = two_sum_finite(al, bl)
  c1, c2 = two_sum_finite(e0, s1)
  h0, d1 = two_sum_finite(s0, c1)
  d2, e2 = two_sum_finite(c2, e1)
  h1, f2 = two_sum_finite(d1, d2)
  h2, r3 = two_sum_finite(f2, e2)
  h1, h2 = two_sum_finite(h1, h2)
  h0, h1 = two_sum_finite(h0, h1)
  # Canonicalize odd/even halfway tie when |h1| == 0.5 * ulp(h0) and h1*h2 > 0.
  h1_pow2 = (
      jax.lax.bitcast_convert_type(h1, jnp.uint32) & jnp.uint32(0x7FFFFF)
  ) == jnp.uint32(0)
  same_sgn = ((h1 > zero) & (h2 > zero)) | ((h1 < zero) & (h2 < zero))
  h1_try = jnp.where(h1_pow2 & same_sgn, h1 * jnp.float32(1.0 + 2.0**-23), h1)
  h0_c = h0 + h1_try
  d0 = h0 - h0_c
  h1_a, e1_a = two_sum_finite(d0, h1)
  e12, r4 = two_sum_finite(e1_a, h2)
  h1_c, h2_c = two_sum_finite(h1_a, e12)
  inexact = fin & ((r3 != zero) | (r4 != zero) | ~jnp.isfinite(h0_c))
  return (
      (
          jnp.where(fin, h0_c, jnp.float32(-jnp.inf)),
          jnp.where(fin, h1_c, zero),
          jnp.where(fin, h2_c, zero),
      ),
      inexact,
  )


@overload
def _two_sum_mul2(a: _TwoSumPair) -> _TwoSumPair:
  ...


@overload
def _two_sum_mul2(a: _TwoSumTriple) -> _TwoSumTriple:
  ...


def _two_sum_mul2(a: _AnyTwoSum) -> _AnyTwoSum:
  """Exact multiplication by `2.0`, preserving `(-inf, 0, ...)`."""
  fin = jnp.isfinite(a[0])
  two = jnp.float32(2.0)
  zero = jnp.float32(0.0)
  if len(a) == 2:
    return (
        jnp.where(fin, two * a[0], jnp.float32(-jnp.inf)),
        jnp.where(fin, two * a[1], zero),
    )
  return (
      jnp.where(fin, two * a[0], jnp.float32(-jnp.inf)),
      jnp.where(fin, two * a[1], zero),
      jnp.where(fin, two * a[2], zero),
  )


def _pair_eq(a: _AnyTwoSum, b: _AnyTwoSum) -> jax.Array:
  if len(a) == 2 and len(b) == 2:
    return (a[0] == b[0]) & (a[1] == b[1])
  a3, b3 = _as_triple(a), _as_triple(b)
  return (a3[0] == b3[0]) & (a3[1] == b3[1]) & (a3[2] == b3[2])


def _pair_le(a: _AnyTwoSum, b: _AnyTwoSum) -> jax.Array:
  if len(a) == 2 and len(b) == 2:
    return (a[0] < b[0]) | ((a[0] == b[0]) & (a[1] <= b[1]))
  a3, b3 = _as_triple(a), _as_triple(b)
  return (
      (a3[0] < b3[0])
      | ((a3[0] == b3[0]) & (a3[1] < b3[1]))
      | ((a3[0] == b3[0]) & (a3[1] == b3[1]) & (a3[2] <= b3[2]))
  )


def _pair_gt(a: _AnyTwoSum, b: _AnyTwoSum) -> jax.Array:
  if len(a) == 2 and len(b) == 2:
    return (a[0] > b[0]) | ((a[0] == b[0]) & (a[1] > b[1]))
  a3, b3 = _as_triple(a), _as_triple(b)
  return (
      (a3[0] > b3[0])
      | ((a3[0] == b3[0]) & (a3[1] > b3[1]))
      | ((a3[0] == b3[0]) & (a3[1] == b3[1]) & (a3[2] > b3[2]))
  )


@overload
def _pair_max2(a: _TwoSumPair, b: _TwoSumPair) -> _TwoSumPair:
  ...


@overload
def _pair_max2(a: _AnyTwoSum, b: _TwoSumTriple) -> _TwoSumTriple:
  ...


@overload
def _pair_max2(a: _TwoSumTriple, b: _AnyTwoSum) -> _TwoSumTriple:
  ...


def _pair_max2(a: _AnyTwoSum, b: _AnyTwoSum) -> _AnyTwoSum:
  if len(a) == 2 and len(b) == 2:
    take_b = _pair_gt(b, a)
    return jnp.where(take_b, b[0], a[0]), jnp.where(take_b, b[1], a[1])
  a3, b3 = _as_triple(a), _as_triple(b)
  take_b = _pair_gt(b3, a3)
  return (
      jnp.where(take_b, b3[0], a3[0]),
      jnp.where(take_b, b3[1], a3[1]),
      jnp.where(take_b, b3[2], a3[2]),
  )


@overload
def _pair_max_axis(x: _TwoSumPair, axis: int) -> _TwoSumPair:
  ...


@overload
def _pair_max_axis(x: _TwoSumTriple, axis: int) -> _TwoSumTriple:
  ...


def _pair_max_axis(x: _AnyTwoSum, axis: int) -> _AnyTwoSum:
  """Lexicographic maximum of 2- or 3-term TwoSum expansions along `axis`."""
  if len(x) == 2:
    hi, lo = x
    max_hi = jnp.max(hi, axis=axis, keepdims=True)
    max_lo = jnp.max(
        jnp.where(hi == max_hi, lo, jnp.float32(-jnp.inf)), axis=axis
    )
    out_hi = jnp.squeeze(max_hi, axis=axis)
    out_lo = jnp.where(jnp.isfinite(out_hi), max_lo, jnp.float32(0.0))
    return out_hi, out_lo
  h0, h1, h2 = x
  m0 = jnp.max(h0, axis=axis, keepdims=True)
  tie0 = h0 == m0
  m1 = jnp.max(
      jnp.where(tie0, h1, jnp.float32(-jnp.inf)), axis=axis, keepdims=True
  )
  tie1 = tie0 & (h1 == m1)
  m2 = jnp.max(jnp.where(tie1, h2, jnp.float32(-jnp.inf)), axis=axis)
  out0 = jnp.squeeze(m0, axis=axis)
  fin = jnp.isfinite(out0)
  out1 = jnp.where(fin, jnp.squeeze(m1, axis=axis), jnp.float32(0.0))
  out2 = jnp.where(fin, m2, jnp.float32(0.0))
  return out0, out1, out2


# ----------------------------------------------------------------------------
# Modular arithmetic utilities (overflow-safe for primes up to 2**31 - 1).

# Largest integer whose square fits in signed int32 without overflow.
_SQRT_INT32_BOUND = math.isqrt(jnp.iinfo(jnp.int32).max)  # 46340


def _mod_prime(x: jax.Array, p: int) -> jax.Array:
  """Computes `x mod p` in `[0, p - 1]` in `x.dtype`, then narrows to int32."""
  return jnp.remainder(x, jnp.asarray(p, dtype=x.dtype)).astype(jnp.int32)


def _mod_mul_prime(a: jax.Array, b: jax.Array, p: int) -> jax.Array:
  """Computes `(a * b) % p` in `int32` for `a`, `b` in `[0, p - 1]`."""
  if p <= _SQRT_INT32_BOUND:
    return (a * b) % jnp.int32(p)
  a_b, b_b = jnp.broadcast_arrays(a, b)
  return _numerics.mod_multiply(a_b, b_b, p, 1, p - 1)


def _pow_mod_step(
    large_prime: int | None,
    _: int,
    state: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
  """One binary-exponentiation step for `_pow_mod_pos_vec`."""
  res, cur, rem, mod = state
  odd = (rem & jnp.int32(1)) != jnp.int32(0)
  if large_prime is not None:
    res_mul = _numerics.mod_multiply(res, cur, large_prime, 1, large_prime - 1)
    cur_sq = _numerics.mod_multiply(cur, cur, large_prime, 1, large_prime - 1)
  else:
    res_mul = (res * cur) % mod
    cur_sq = (cur * cur) % mod
  return jnp.where(odd, res_mul, res), cur_sq, rem >> jnp.int32(1), mod


@functools.partial(jax.jit, static_argnames=('large_prime',))
def _pow_mod_pos_vec(
    base: jax.Array,
    exp: jax.Array,
    mod: jax.Array,
    *,
    large_prime: int | None = None,
) -> jax.Array:
  """Vectorized `(base ** exp) % mod` in `int32` via `fori_loop`."""
  shape = jnp.broadcast_shapes(base.shape, exp.shape, mod.shape)
  mod_b = jnp.broadcast_to(mod.astype(jnp.int32), shape)
  cur0 = jnp.broadcast_to(jnp.remainder(base.astype(jnp.int32), mod_b), shape)
  rem0 = jnp.broadcast_to(exp.astype(jnp.int32), shape)
  res0 = jnp.ones(shape, dtype=jnp.int32)
  res, _, _, _ = jax.lax.fori_loop(
      0,
      31,
      functools.partial(_pow_mod_step, large_prime),
      (res0, cur0, rem0, mod_b),
  )
  return res


def _mod_inv_prime(a: jax.Array, p: int) -> jax.Array:
  """Modular inverse `a**(p - 2) % p` in `int32` for any `int32` prime `p`."""
  a_pos = _mod_prime(a, p)
  a_safe = jnp.where(a_pos == 0, jnp.int32(1), a_pos)
  inv = _pow_mod_pos_vec(
      a_safe,
      jnp.full_like(a_safe, p - 2),
      jnp.int32(p),
      large_prime=p if p > _SQRT_INT32_BOUND else None,
  )
  return jnp.where(a_pos == 0, jnp.int32(0), inv)


def sum_mod_axis1(x: jax.Array, pm_vec: jax.Array) -> jax.Array:
  """Returns `sum(x, axis=1, keepdims=True) % pm_vec` without overflow."""
  batch_size, length, num_crt = x.shape
  block = 32768
  while length > block:
    num_blocks = (length + block - 1) // block
    pad = num_blocks * block - length
    if pad:
      x = jnp.pad(x, ((0, 0), (0, pad), (0, 0)))
    x = jnp.sum(
        x.reshape(batch_size, num_blocks, block, num_crt),
        axis=2,
        dtype=jnp.int32,
    )
    x = x % pm_vec[None, None, :]
    length = num_blocks
  total = jnp.sum(x, axis=1, keepdims=True, dtype=jnp.int32)
  return total % pm_vec[None, None, :]


# ----------------------------------------------------------------------------
# Exact point arithmetic on `(unit, valuation)` coefficient pairs.


def _exact_point(unit: jax.Array, valuation: jax.Array, p: int) -> PArray:
  return PArray(
      unit=unit,
      valuation=valuation,
      log_radius=jnp.full(unit.shape, -jnp.inf, dtype=_array.LOG_RADIUS_DTYPE),
      p=p,
  )


def _zero_point(shape: tuple[int, ...], dtype: jnp.dtype, p: int) -> PArray:
  zeros = jnp.zeros(shape, dtype=dtype)
  return _exact_point(zeros, zeros, p)


def _check_all_true(mask: jax.Array) -> tuple[bool, jax.Array | None]:
  """Checks whether boolean array `mask` is identically True."""
  if isinstance(mask, jax.core.Tracer):
    return True, jnp.all(mask)
  return bool(np.all(np.asarray(mask))), None


def _add_points_checked(
    u1: jax.Array,
    v1: jax.Array,
    u2: jax.Array,
    v2: jax.Array,
    p: int,
    overlap_mask: jax.Array,
) -> tuple[jax.Array, jax.Array, tuple[jax.Array, ...]] | None:
  """Adds exact coefficient points, rejecting widening or cancellation."""
  # Combining two symbolic terms on the same parameter coordinate `c1*w + c2*w`
  # agrees with `(c1 + c2)*w` in Berkovich disk arithmetic only when neither
  # capacity reduction (`log_radius != -inf`) nor leading-digit cancellation
  # (`c1 + c2 == 0` or `v_p(c1 + c2) > min(v_p(c1), v_p(c2))`) occurs.
  summed = ops.add(_exact_point(u1, v1, p), _exact_point(u2, v2, p))
  ok_exact, exact_check = _check_all_true(jnp.isneginf(summed.log_radius))
  if not ok_exact:
    return None
  both_nz = overlap_mask & (u1 != 0) & (u2 != 0)
  no_cancel = ~both_nz | (
      (summed.unit != 0) & (summed.valuation == jnp.minimum(v1, v2))
  )
  ok_cancel, cancel_check = _check_all_true(no_cancel)
  if not ok_cancel:
    return None
  extra = tuple(c for c in (exact_check, cancel_check) if c is not None)
  return summed.unit, summed.valuation, extra


def _mul_points_checked(
    u1: jax.Array, v1: jax.Array, u2: jax.Array, v2: jax.Array, p: int
) -> tuple[jax.Array, jax.Array, tuple[jax.Array, ...]] | None:
  """Multiplies exact coefficient points, rejecting capacity widening."""
  prod = ops.multiply(_exact_point(u1, v1, p), _exact_point(u2, v2, p))
  ok_exact, exact_check = _check_all_true(jnp.isneginf(prod.log_radius))
  if not ok_exact:
    return None
  extra = (exact_check,) if exact_check is not None else ()
  return prod.unit, prod.valuation, extra


# ----------------------------------------------------------------------------
# Symbolic PArray affine AST nodes for trace-time recognition.


def _merge_const_checks(*seqs: Sequence[jax.Array]) -> tuple[jax.Array, ...]:
  dedup: dict[int, jax.Array] = {}
  for seq in seqs:
    for arr in seq:
      dedup.setdefault(id(arr), arr)
  return tuple(dedup.values())


def _scatter_sparse(
    coord_id: np.ndarray,
    coeff_unit: jax.Array,
    coeff_val: jax.Array,
    out_shape: tuple[int, ...],
    num_params: int,
    dtype: jnp.dtype,
) -> tuple[jax.Array, jax.Array, np.ndarray]:
  """Scatters distinct `(rows, k)` sparse coordinates into `(*out_shape, P)`."""
  flat_rows = coord_id.shape[0]
  support = np.zeros((flat_rows, num_params), dtype=bool)
  dense_u = jnp.zeros((flat_rows, num_params), dtype=dtype)
  dense_v = jnp.zeros((flat_rows, num_params), dtype=dtype)
  rr, tt = np.nonzero(coord_id >= 0)
  if rr.size > 0:
    cc = coord_id[rr, tt]
    support[rr, cc] = True
    rr_j = jnp.asarray(rr, dtype=jnp.int32)
    tt_j = jnp.asarray(tt, dtype=jnp.int32)
    cc_j = jnp.asarray(cc, dtype=jnp.int32)
    dense_u = dense_u.at[rr_j, cc_j].set(coeff_unit[rr_j, tt_j])
    dense_v = dense_v.at[rr_j, cc_j].set(coeff_val[rr_j, tt_j])
  full_shape = (*out_shape, num_params)
  return (
      dense_u.reshape(full_shape),
      dense_v.reshape(full_shape),
      support.reshape(full_shape),
  )


@dataclasses.dataclass(frozen=True, kw_only=True)
class _AffineBase:
  """Shared fields for sparse and dense affine `PArray` expressions."""

  num_params: int
  bias: PArray
  coeff_unit: jax.Array
  coeff_val: jax.Array
  const_checks: tuple[jax.Array, ...] = ()
  zero_bias: bool = False

  @property
  def shape(self) -> tuple[int, ...]:
    return self.bias.shape

  @property
  def p(self) -> int:
    return self.bias.p

  @property
  def dtype(self) -> jnp.dtype:
    return self.bias.dtype


@dataclasses.dataclass(frozen=True, kw_only=True)
class _SparseAffine(_AffineBase):
  """1-sparse affine expression `bias + coeff * theta[coord_id]`, O(size)."""

  coord_id: np.ndarray  # int32, shape `shape`; -1 where constant
  unit_one: bool = False

  def to_dense(self) -> '_DenseAffine':
    """Materializes `(*shape, num_params)` coefficients."""
    flat_n = math.prod(self.shape)
    dense_u, dense_v, support = _scatter_sparse(
        self.coord_id.reshape(flat_n, 1),
        self.coeff_unit.reshape(flat_n, 1),
        self.coeff_val.reshape(flat_n, 1),
        self.shape,
        self.num_params,
        self.dtype,
    )
    return _DenseAffine(
        num_params=self.num_params,
        bias=self.bias,
        coeff_unit=dense_u,
        coeff_val=dense_v,
        support=support,
        const_checks=self.const_checks,
        zero_bias=self.zero_bias,
    )


@dataclasses.dataclass(frozen=True, kw_only=True)
class _DenseAffine(_AffineBase):
  """Collected affine expression `bias + sum_j coeff[..., j] * theta_j`."""

  support: np.ndarray  # bool, shape `(*shape, num_params)`


_AffineExpr = _SparseAffine | _DenseAffine


@dataclasses.dataclass(frozen=True)
class _SquaredAffine:
  """Exact square `base ** 2` carrying `base`'s runtime `PArray`."""

  base: _AffineExpr
  base_value: PArray

  @property
  def shape(self) -> tuple[int, ...]:
    return self.base.shape

  @property
  def p(self) -> int:
    return self.base.p


@dataclasses.dataclass(frozen=True)
class _SquareExpr:
  """Disjoint-parameter square network `linear + sum_k v_k * h_k**2`."""

  shape: tuple[int, ...]
  p: int
  num_params: int
  dtype: jnp.dtype
  # Each unit is (v_sparse, h_dense, h_value, v_value).
  units: tuple[tuple[_SparseAffine, _DenseAffine, PArray, PArray], ...]
  linear: _DenseAffine
  linear_value: PArray
  const_checks: tuple[jax.Array, ...] = ()


@dataclasses.dataclass(frozen=True)
class _StackedSingleSquare:
  """Single `_SquareExpr` stacked alongside exact constant classes."""

  square: _SquareExpr
  output: PArray

  @property
  def shape(self) -> tuple[int, ...]:
    return self.output.shape

  @property
  def p(self) -> int:
    return self.square.p


_AnyExpr = (
    _SparseAffine
    | _DenseAffine
    | _SquaredAffine
    | _SquareExpr
    | _StackedSingleSquare
)


def _is_const_expr(expr: _AnyExpr) -> bool:
  if isinstance(expr, _SparseAffine):
    return not np.any(expr.coord_id >= 0)
  if isinstance(expr, _DenseAffine):
    return not np.any(expr.support)
  return False


def _as_dense_affine(expr: _AnyExpr) -> _DenseAffine | None:
  if isinstance(expr, _DenseAffine):
    return expr
  if isinstance(expr, _SparseAffine):
    return expr.to_dense()
  return None


def _check_expr_consts_exact(
    expr: _DenseAffine | _SquareExpr,
) -> tuple[bool, jax.Array | None]:
  """Verifies all constant `PArray`s in `expr` have `log_radius == -inf`."""
  checks: list[jax.Array] = list(expr.const_checks)
  if isinstance(expr, _DenseAffine):
    bias_log_radii = [expr.bias.log_radius]
  else:
    checks.extend(expr.linear.const_checks)
    bias_log_radii = [expr.linear.bias.log_radius]
    for v_sp, h_dn, _, _ in expr.units:
      checks.extend(v_sp.const_checks)
      checks.extend(h_dn.const_checks)
      bias_log_radii.append(h_dn.bias.log_radius)
      bias_log_radii.append(v_sp.bias.log_radius)
  for log_r in bias_log_radii:
    ok, tr = _check_all_true(jnp.isneginf(log_r))
    if not ok:
      return False, None
    if tr is not None:
      checks.append(tr)
  dedup = _merge_const_checks(checks)
  if not dedup:
    return True, None
  return True, functools.reduce(jnp.logical_and, dedup)


def _check_square_disjoint(
    units: Sequence[tuple[_SparseAffine, _DenseAffine, PArray, PArray]],
    linear: _DenseAffine,
) -> bool:
  """Verifies square-network parameter disjointness per scalar output."""
  if not units:
    return False
  flat_n = math.prod(linear.shape)
  used = linear.support.reshape(flat_n, linear.num_params).copy()
  rows = np.arange(flat_n)
  for v_sp, h_dn, _, _ in units:
    cid = v_sp.coord_id.reshape(flat_n)
    if np.any(cid < 0):
      return False
    h_sup = h_dn.support.reshape(flat_n, linear.num_params)
    if np.any(used & h_sup):
      return False
    used |= h_sup
    if np.any(used[rows, cid]):
      return False
    used[rows, cid] = True
  return True


def _broadcast_parray(x: PArray, shape: tuple[int, ...]) -> PArray:
  if x.shape == shape:
    return x
  return PArray(
      unit=jnp.broadcast_to(x.unit, shape),
      valuation=jnp.broadcast_to(x.valuation, shape),
      log_radius=jnp.broadcast_to(x.log_radius, shape),
      p=x.p,
  )


def _map_expr(
    expr: _AffineExpr,
    bias: PArray,
    fn_jax: Callable[[jax.Array], jax.Array],
    fn_np: Callable[[np.ndarray], np.ndarray],
) -> _AffineExpr:
  """Applies array transforms `fn_jax` and `fn_np` across an affine expr."""
  if isinstance(expr, _SparseAffine):
    return dataclasses.replace(
        expr,
        bias=bias,
        coord_id=np.asarray(fn_np(expr.coord_id), dtype=np.int32),
        coeff_unit=fn_jax(expr.coeff_unit),
        coeff_val=fn_jax(expr.coeff_val),
    )
  return dataclasses.replace(
      expr,
      bias=bias,
      coeff_unit=fn_jax(expr.coeff_unit),
      coeff_val=fn_jax(expr.coeff_val),
      support=np.asarray(fn_np(expr.support), dtype=bool),
  )


def _broadcast_expr(expr: _AffineExpr, shape: tuple[int, ...]) -> _AffineExpr:
  if expr.shape == shape:
    return expr
  target = (
      shape if isinstance(expr, _SparseAffine) else (*shape, expr.num_params)
  )
  return _map_expr(
      expr,
      _broadcast_parray(expr.bias, shape),
      lambda a: jnp.broadcast_to(a, target),
      lambda a: np.broadcast_to(a, target).copy(),
  )


def _add_bias(
    a: _AffineExpr,
    b: _AffineExpr,
    shape: tuple[int, ...],
    dtype: jnp.dtype,
    p: int,
) -> tuple[PArray, bool]:
  """Adds the bias terms of `a` and `b`, tracking whether the result is zero."""

  def _cast(x: PArray) -> PArray:
    if x.dtype == dtype:
      return x
    return PArray(
        unit=x.unit.astype(dtype),
        valuation=x.valuation.astype(dtype),
        log_radius=x.log_radius,
        p=x.p,
    )

  if a.zero_bias and b.zero_bias:
    return _zero_point(shape, dtype, p), True
  if a.zero_bias:
    return _cast(b.bias), False
  if b.zero_bias:
    return _cast(a.bias), False
  return ops.add(_cast(a.bias), _cast(b.bias)), False


def _broadcast_square(s: _SquareExpr, shape: tuple[int, ...]) -> _SquareExpr:
  """Broadcasts a square-network expression to `shape`."""
  if s.shape == shape:
    return s
  units = []
  for v_sp, h_dn, h_val, v_val in s.units:
    vb = _broadcast_expr(v_sp, shape)
    hb = _broadcast_expr(h_dn, shape)
    assert isinstance(vb, _SparseAffine) and isinstance(hb, _DenseAffine)
    units.append((
        vb,
        hb,
        _broadcast_parray(h_val, shape),
        _broadcast_parray(v_val, shape),
    ))
  lin_b = _broadcast_expr(s.linear, shape)
  assert isinstance(lin_b, _DenseAffine)
  return _SquareExpr(
      shape=shape,
      p=s.p,
      num_params=s.num_params,
      dtype=s.dtype,
      units=tuple(units),
      linear=lin_b,
      linear_value=_broadcast_parray(s.linear_value, shape),
      const_checks=s.const_checks,
  )


def _expr_neg(expr: _AnyExpr) -> _AnyExpr | None:
  """Negates a symbolic affine or square-network expression."""
  if isinstance(expr, (_SparseAffine, _DenseAffine)):
    bias = (
        _zero_point(expr.shape, expr.dtype, expr.p)
        if expr.zero_bias
        else ops.negative(expr.bias)
    )
    if isinstance(expr, _SparseAffine):
      return dataclasses.replace(
          expr, bias=bias, coeff_unit=-expr.coeff_unit, unit_one=False
      )
    return dataclasses.replace(expr, bias=bias, coeff_unit=-expr.coeff_unit)
  if isinstance(expr, _SquareExpr):
    new_units = []
    for v_sp, h_dn, h_val, v_val in expr.units:
      neg_v = _expr_neg(v_sp)
      assert isinstance(neg_v, _SparseAffine)
      new_units.append((neg_v, h_dn, h_val, ops.negative(v_val)))
    neg_lin = _expr_neg(expr.linear)
    assert isinstance(neg_lin, _DenseAffine)
    has_lin_sup = bool(np.any(expr.linear.support))
    return _SquareExpr(
        shape=expr.shape,
        p=expr.p,
        num_params=expr.num_params,
        dtype=expr.dtype,
        units=tuple(new_units),
        linear=neg_lin,
        linear_value=(
            ops.negative(expr.linear_value)
            if has_lin_sup
            else _zero_point(expr.shape, expr.dtype, expr.p)
        ),
        const_checks=expr.const_checks,
    )
  return None


def _combine_coeff_sum(
    u1: jax.Array,
    v1: jax.Array,
    u2: jax.Array,
    v2: jax.Array,
    a_mask: np.ndarray,
    overlap: np.ndarray,
    p: int,
    dtype: jnp.dtype,
) -> tuple[jax.Array, jax.Array, tuple[jax.Array, ...]] | None:
  """Combines coefficient arrays from two affine expressions."""
  u1_d, v1_d = u1.astype(dtype), v1.astype(dtype)
  u2_d, v2_d = u2.astype(dtype), v2.astype(dtype)
  a_j = jnp.asarray(a_mask)
  base_u = jnp.where(a_j, u1_d, u2_d)
  base_v = jnp.where(a_j, v1_d, v2_d)
  if not np.any(overlap):
    return base_u, base_v, ()
  ov_j = jnp.asarray(overlap)
  added = _add_points_checked(
      jnp.where(ov_j, u1_d, 0),
      jnp.where(ov_j, v1_d, 0),
      jnp.where(ov_j, u2_d, 0),
      jnp.where(ov_j, v2_d, 0),
      p,
      ov_j,
  )
  if added is None:
    return None
  sum_u, sum_v, extra = added
  return jnp.where(ov_j, sum_u, base_u), jnp.where(ov_j, sum_v, base_v), extra


def _align_add_operands(
    a: _AffineExpr, b: _AffineExpr, shape: tuple[int, ...]
) -> tuple[_AffineExpr, _AffineExpr, np.ndarray, np.ndarray]:
  """Broadcasts and aligns two affine expressions for sparse or dense add."""
  if isinstance(a, _SparseAffine) and isinstance(b, _SparseAffine):
    ab_s = _broadcast_expr(a, shape)
    bb_s = _broadcast_expr(b, shape)
    assert isinstance(ab_s, _SparseAffine) and isinstance(bb_s, _SparseAffine)
    a_const, b_const = ab_s.coord_id < 0, bb_s.coord_id < 0
    if np.all(a_const | b_const | (ab_s.coord_id == bb_s.coord_id)):
      same = (~a_const) & (~b_const) & (ab_s.coord_id == bb_s.coord_id)
      return ab_s, bb_s, ~a_const, same
  ab_d = _as_dense_affine(a)
  bb_d = _as_dense_affine(b)
  assert ab_d is not None and bb_d is not None
  ab_d = _broadcast_expr(ab_d, shape)
  bb_d = _broadcast_expr(bb_d, shape)
  assert isinstance(ab_d, _DenseAffine) and isinstance(bb_d, _DenseAffine)
  return ab_d, bb_d, ab_d.support, ab_d.support & bb_d.support


def _expr_add_affine(a: _AffineExpr, b: _AffineExpr) -> _AffineExpr | None:
  """Adds two symbolic affine expressions when exact and cancellation-free."""
  shape = jnp.broadcast_shapes(a.shape, b.shape)
  ab, bb, a_mask, overlap = _align_add_operands(a, b, shape)
  dtype = jnp.result_type(ab.dtype, bb.dtype)
  new_bias, zero_bias = _add_bias(ab, bb, shape, dtype, a.p)
  combined = _combine_coeff_sum(
      ab.coeff_unit,
      ab.coeff_val,
      bb.coeff_unit,
      bb.coeff_val,
      a_mask,
      overlap,
      a.p,
      dtype,
  )
  if combined is None:
    return None
  cu, cv, extra = combined
  checks = _merge_const_checks(ab.const_checks, bb.const_checks, extra)
  if isinstance(ab, _SparseAffine) and isinstance(bb, _SparseAffine):
    return dataclasses.replace(
        ab,
        bias=new_bias,
        coord_id=np.where(a_mask, ab.coord_id, bb.coord_id).astype(np.int32),
        coeff_unit=cu,
        coeff_val=cv,
        const_checks=checks,
        zero_bias=zero_bias,
        unit_one=False,
    )
  assert isinstance(ab, _DenseAffine) and isinstance(bb, _DenseAffine)
  return dataclasses.replace(
      ab,
      bias=new_bias,
      coeff_unit=cu,
      coeff_val=cv,
      support=ab.support | bb.support,
      const_checks=checks,
      zero_bias=zero_bias,
  )


def _add_square_affine(
    sq: _SquareExpr, aff: _DenseAffine, aff_val: PArray, shape: tuple[int, ...]
) -> _SquareExpr | None:
  """Adds an affine skip or bias expression into a `_SquareExpr`."""
  sq_b = _broadcast_square(sq, shape)
  aff_b = _broadcast_expr(aff, shape)
  assert isinstance(aff_b, _DenseAffine)
  new_lin = _expr_add_affine(sq_b.linear, aff_b)
  if new_lin is None:
    return None
  assert isinstance(new_lin, _DenseAffine)
  if not np.any(aff_b.support):
    new_lin_val = sq_b.linear_value
  else:
    pure_param_val = (
        aff_val if aff_b.zero_bias else ops.subtract(aff_val, aff_b.bias)
    )
    new_lin_val = (
        pure_param_val
        if not np.any(sq_b.linear.support)
        else ops.add(sq_b.linear_value, pure_param_val)
    )
  if not _check_square_disjoint(sq_b.units, new_lin):
    return None
  return _SquareExpr(
      shape=shape,
      p=sq.p,
      num_params=sq.num_params,
      dtype=new_lin.dtype,
      units=sq_b.units,
      linear=new_lin,
      linear_value=new_lin_val,
      const_checks=_merge_const_checks(
          sq_b.const_checks, aff_b.const_checks, new_lin.const_checks
      ),
  )


def _expr_add(
    a: _AnyExpr, b: _AnyExpr, a_val: PArray, b_val: PArray
) -> _AnyExpr | None:
  """Adds two symbolic expressions when closed under addition."""
  if isinstance(a, (_SparseAffine, _DenseAffine)) and isinstance(
      b, (_SparseAffine, _DenseAffine)
  ):
    return _expr_add_affine(a, b)
  shape = jnp.broadcast_shapes(a.shape, b.shape)
  a_aff = _as_dense_affine(a)
  b_aff = _as_dense_affine(b)
  if isinstance(a, _SquareExpr) and b_aff is not None:
    return _add_square_affine(a, b_aff, _broadcast_parray(b_val, shape), shape)
  if isinstance(b, _SquareExpr) and a_aff is not None:
    return _add_square_affine(b, a_aff, _broadcast_parray(a_val, shape), shape)
  if isinstance(a, _SquareExpr) and isinstance(b, _SquareExpr):
    sa = _broadcast_square(a, shape)
    sb = _broadcast_square(b, shape)
    lin = _expr_add_affine(sa.linear, sb.linear)
    if lin is None:
      return None
    assert isinstance(lin, _DenseAffine)
    units = sa.units + sb.units
    lin_val = (
        ops.add(sa.linear_value, sb.linear_value)
        if np.any(lin.support)
        else _zero_point(shape, lin.dtype, sa.p)
    )
    if _check_square_disjoint(units, lin):
      return _SquareExpr(
          shape=shape,
          p=sa.p,
          num_params=sa.num_params,
          dtype=lin.dtype,
          units=units,
          linear=lin,
          linear_value=lin_val,
          const_checks=_merge_const_checks(
              sa.const_checks, sb.const_checks, lin.const_checks
          ),
      )
  return None


def _mul_const_affine(
    const_val: PArray,
    const_checks: Sequence[jax.Array],
    aff: _AffineExpr,
    shape: tuple[int, ...],
) -> _AffineExpr | None:
  """Scales an affine expression by an exact constant `PArray`."""
  ok, log_r_check = _check_all_true(jnp.isneginf(const_val.log_radius))
  if not ok:
    return None
  extra = (log_r_check,) if log_r_check is not None else ()
  checks = _merge_const_checks(aff.const_checks, const_checks, extra)
  p = aff.p
  ab = _broadcast_expr(aff, shape)
  is_sparse = isinstance(ab, _SparseAffine)
  dtype = jnp.result_type(const_val.dtype, ab.dtype)
  const_u = const_val.unit.astype(dtype)
  const_v = const_val.valuation.astype(dtype)
  bias = (
      _zero_point(shape, dtype, p)
      if ab.zero_bias
      else ops.multiply(const_val, ab.bias)
  )
  if isinstance(ab, _SparseAffine) and ab.unit_one:
    cu, cv = const_u, const_v
  elif _is_const_expr(ab):
    coeff_shape = shape if is_sparse else (*shape, ab.num_params)
    cu = jnp.zeros(coeff_shape, dtype=dtype)
    cv = jnp.zeros(coeff_shape, dtype=dtype)
  else:
    prod = _mul_points_checked(
        const_u if is_sparse else const_u[..., None],
        const_v if is_sparse else const_v[..., None],
        ab.coeff_unit.astype(dtype),
        ab.coeff_val.astype(dtype),
        p,
    )
    if prod is None:
      return None
    cu, cv, mul_checks = prod
    checks = _merge_const_checks(checks, mul_checks)
  if isinstance(ab, _SparseAffine):
    return dataclasses.replace(
        ab,
        bias=bias,
        coeff_unit=cu,
        coeff_val=cv,
        const_checks=checks,
        unit_one=False,
    )
  return dataclasses.replace(
      ab, bias=bias, coeff_unit=cu, coeff_val=cv, const_checks=checks
  )


def _make_single_square(
    v_sp: _SparseAffine,
    h_aff: _AffineExpr,
    v_val: PArray,
    h_val: PArray,
    shape: tuple[int, ...],
) -> _SquareExpr | None:
  """Builds a single-unit `_SquareExpr` when parameters are disjoint."""
  vb = _broadcast_expr(v_sp, shape)
  assert isinstance(vb, _SparseAffine)
  if not vb.zero_bias:
    return None
  h_dense = _as_dense_affine(h_aff)
  assert h_dense is not None
  hd = _broadcast_expr(h_dense, shape)
  assert isinstance(hd, _DenseAffine)
  hb_val = _broadcast_parray(h_val, shape)
  vb_val = _broadcast_parray(v_val, shape)
  dtype = jnp.result_type(vb.dtype, hd.dtype)
  zero_lin = _DenseAffine(
      num_params=vb.num_params,
      bias=_zero_point(shape, dtype, vb.p),
      coeff_unit=jnp.zeros((*shape, vb.num_params), dtype=dtype),
      coeff_val=jnp.zeros((*shape, vb.num_params), dtype=dtype),
      support=np.zeros((*shape, vb.num_params), dtype=bool),
      zero_bias=True,
  )
  units = ((vb, hd, hb_val, vb_val),)
  if not _check_square_disjoint(units, zero_lin):
    return None
  return _SquareExpr(
      shape=shape,
      p=vb.p,
      num_params=vb.num_params,
      dtype=dtype,
      units=units,
      linear=zero_lin,
      linear_value=_zero_point(shape, dtype, vb.p),
      const_checks=_merge_const_checks(vb.const_checks, hd.const_checks),
  )


def _expr_mul(
    a: _AnyExpr, b: _AnyExpr, a_val: PArray, b_val: PArray
) -> _AnyExpr | None:
  """Multiplies two symbolic expressions when affine or a disjoint square."""
  shape = jnp.broadcast_shapes(a.shape, b.shape)
  if isinstance(a, _SquaredAffine) and isinstance(b, _SparseAffine):
    return _make_single_square(b, a.base, b_val, a.base_value, shape)
  if isinstance(b, _SquaredAffine) and isinstance(a, _SparseAffine):
    return _make_single_square(a, b.base, a_val, b.base_value, shape)
  # ops.multiply(h, h) has radius max(|c|_p r, r^2) with no |2|_p factor, so it
  # matches ops.power(h, 2) only for odd primes; at p == 2 fall back to probes.
  if (
      a is b
      and isinstance(a, (_SparseAffine, _DenseAffine))
      and a_val.p != 2
      and _parray_key(a_val) == _parray_key(b_val)
      and not _is_const_expr(a)
  ):
    return _SquaredAffine(a, a_val)
  if isinstance(a, (_SparseAffine, _DenseAffine)) and isinstance(
      b, (_SparseAffine, _DenseAffine)
  ):
    if _is_const_expr(a):
      return _mul_const_affine(
          _broadcast_parray(a_val, shape), a.const_checks, b, shape
      )
    if _is_const_expr(b):
      return _mul_const_affine(
          _broadcast_parray(b_val, shape), b.const_checks, a, shape
      )
  return None


def _make_const_expr(
    x: PArray,
    num_params: int,
    const_checks: tuple[jax.Array, ...] = (),
    zero_bias: bool = False,
) -> _SparseAffine:
  zeros = jnp.zeros(x.shape, dtype=x.dtype)
  return _SparseAffine(
      num_params=num_params,
      bias=x,
      coord_id=np.full(x.shape, -1, dtype=np.int32),
      coeff_unit=zeros,
      coeff_val=zeros,
      const_checks=const_checks,
      zero_bias=zero_bias,
  )


def _contains_jax_array(index: Any) -> bool:
  """Returns whether `index` contains a `jax.Array` or JAX tracer."""
  if isinstance(index, (jax.Array, jax.core.Tracer)):
    return True
  if (
      index is None
      or index is Ellipsis
      or isinstance(index, (int, np.integer, np.bool_, np.ndarray))
  ):
    return False
  if isinstance(index, slice):
    return (
        _contains_jax_array(index.start)
        or _contains_jax_array(index.stop)
        or _contains_jax_array(index.step)
    )
  if isinstance(index, (tuple, list)):
    return any(_contains_jax_array(item) for item in index)
  return any(
      isinstance(leaf, (jax.Array, jax.core.Tracer))
      for leaf in jax.tree_util.tree_leaves(index)
  )


def _expr_getitem(expr: _AnyExpr, index: Any) -> _AnyExpr | None:
  """Slices a symbolic expression with a static NumPy or Python index."""
  if _contains_jax_array(index):
    return None
  if isinstance(expr, _SparseAffine):
    bias_sub = expr.bias[index]
    return _map_expr(expr, bias_sub, lambda a: a[index], lambda a: a[index])
  if isinstance(expr, _DenseAffine):
    bias_sub = expr.bias[index]
    if index is Ellipsis or (isinstance(index, tuple) and Ellipsis in index):
      return None
    ext = (index if isinstance(index, tuple) else (index,)) + (slice(None),)
    if expr.coeff_unit[ext].shape != (*bias_sub.shape, expr.num_params):
      return None
    return _map_expr(expr, bias_sub, lambda a: a[ext], lambda a: a[ext])
  if isinstance(expr, _SquaredAffine):
    sub = _expr_getitem(expr.base, index)
    if isinstance(sub, (_SparseAffine, _DenseAffine)):
      return _SquaredAffine(sub, expr.base_value[index])
  return None


def _expr_reshape(expr: _AnyExpr, shape: tuple[int, ...]) -> _AnyExpr | None:
  """Reshapes a symbolic expression to `shape`."""
  if isinstance(expr, (_SparseAffine, _DenseAffine)):
    target = (
        shape if isinstance(expr, _SparseAffine) else (*shape, expr.num_params)
    )
    return _map_expr(
        expr,
        ops.reshape(expr.bias, shape),
        lambda a: a.reshape(target),
        lambda a: a.reshape(target),
    )
  if isinstance(expr, _SquaredAffine):
    sub = _expr_reshape(expr.base, shape)
    if isinstance(sub, (_SparseAffine, _DenseAffine)):
      return _SquaredAffine(sub, ops.reshape(expr.base_value, shape))
  if isinstance(expr, _SquareExpr):
    units = []
    for v_sp, h_dn, h_val, v_val in expr.units:
      vr = _expr_reshape(v_sp, shape)
      hr = _expr_reshape(h_dn, shape)
      assert isinstance(vr, _SparseAffine) and isinstance(hr, _DenseAffine)
      units.append(
          (vr, hr, ops.reshape(h_val, shape), ops.reshape(v_val, shape))
      )
    lin = _expr_reshape(expr.linear, shape)
    assert isinstance(lin, _DenseAffine)
    return _SquareExpr(
        shape=shape,
        p=expr.p,
        num_params=expr.num_params,
        dtype=expr.dtype,
        units=tuple(units),
        linear=lin,
        linear_value=ops.reshape(expr.linear_value, shape),
        const_checks=expr.const_checks,
    )
  return None


def _expr_transpose(
    expr: _AnyExpr, axes: Sequence[SupportsIndex] | None
) -> _AnyExpr | None:
  """Permutes axes of a symbolic expression."""
  if isinstance(expr, _StackedSingleSquare):
    return None
  ndim = len(expr.shape)
  if axes is None:
    perm = tuple(reversed(range(ndim)))
  else:
    perm = tuple(
        ax + ndim if ax < 0 else ax for ax in (operator.index(a) for a in axes)
    )
  if isinstance(expr, (_SparseAffine, _DenseAffine)):
    ext = perm if isinstance(expr, _SparseAffine) else perm + (ndim,)
    return _map_expr(
        expr,
        ops.transpose(expr.bias, perm),
        lambda a: jnp.transpose(a, ext),
        lambda a: np.transpose(a, ext),
    )
  if isinstance(expr, _SquaredAffine):
    sub = _expr_transpose(expr.base, perm)
    if isinstance(sub, (_SparseAffine, _DenseAffine)):
      return _SquaredAffine(sub, ops.transpose(expr.base_value, perm))
  return None


def _expr_sum(
    expr: _AnyExpr,
    axis: SupportsIndex | Sequence[SupportsIndex] | None,
    keepdims: bool,
) -> _AnyExpr | None:
  """Reduces a symbolic expression by summation over `axis`."""
  if not isinstance(expr, (_SparseAffine, _DenseAffine, _SquareExpr)):
    return None
  ndim = len(expr.shape)
  if axis is None:
    axes = tuple(range(ndim))
  else:
    raw = tuple(axis) if isinstance(axis, Sequence) else (axis,)
    axes = tuple(
        sorted(
            ax + ndim if ax < 0 else ax
            for ax in (operator.index(a) for a in raw)
        )
    )
  if not axes:
    return expr
  kept = tuple(i for i in range(ndim) if i not in axes)
  kept_shape = tuple(expr.shape[i] for i in kept)
  out_shape = (
      tuple(1 if i in axes else expr.shape[i] for i in range(ndim))
      if keepdims
      else kept_shape
  )
  reduce_size = math.prod(expr.shape[i] for i in axes)
  if reduce_size == 0:
    return _make_const_expr(
        _zero_point(out_shape, expr.dtype, expr.p),
        expr.num_params,
        const_checks=expr.const_checks,
        zero_bias=True,
    )

  if isinstance(expr, _SquareExpr):
    perm = kept + axes
    new_units = []
    for v_sp, h_dn, h_val, v_val in expr.units:
      vp = _expr_transpose(v_sp, perm)
      hp = _expr_transpose(h_dn, perm)
      assert isinstance(vp, _SparseAffine) and isinstance(hp, _DenseAffine)
      vp_r = _expr_reshape(vp, (*kept_shape, reduce_size))
      hp_r = _expr_reshape(hp, (*kept_shape, reduce_size))
      hval_r = ops.reshape(
          ops.transpose(h_val, perm), (*kept_shape, reduce_size)
      )
      vval_r = ops.reshape(
          ops.transpose(v_val, perm), (*kept_shape, reduce_size)
      )
      assert isinstance(vp_r, _SparseAffine) and isinstance(hp_r, _DenseAffine)
      for t in range(reduce_size):
        idx = (slice(None),) * len(kept_shape) + (t,)
        vs_t = _expr_getitem(vp_r, idx)
        hd_t = _expr_getitem(hp_r, idx)
        assert isinstance(vs_t, _SparseAffine) and isinstance(
            hd_t, _DenseAffine
        )
        hval_t = hval_r[idx]
        vval_t = vval_r[idx]
        if keepdims:
          vs_t = _expr_reshape(vs_t, out_shape)
          hd_t = _expr_reshape(hd_t, out_shape)
          assert isinstance(vs_t, _SparseAffine) and isinstance(
              hd_t, _DenseAffine
          )
          hval_t = ops.reshape(hval_t, out_shape)
          vval_t = ops.reshape(vval_t, out_shape)
        new_units.append((vs_t, hd_t, hval_t, vval_t))
    new_lin_expr = _expr_sum(expr.linear, axes, keepdims)
    if new_lin_expr is None:
      return None
    new_lin = _as_dense_affine(new_lin_expr)
    assert new_lin is not None
    new_lin_val = (
        ops.sum(expr.linear_value, axis=axes, keepdims=keepdims)
        if np.any(new_lin.support)
        else _zero_point(out_shape, expr.dtype, expr.p)
    )
    units_tup = tuple(new_units)
    if _check_square_disjoint(units_tup, new_lin):
      return _SquareExpr(
          shape=out_shape,
          p=expr.p,
          num_params=expr.num_params,
          dtype=expr.dtype,
          units=units_tup,
          linear=new_lin,
          linear_value=new_lin_val,
          const_checks=_merge_const_checks(
              expr.const_checks, new_lin.const_checks
          ),
      )
    return None

  new_bias = (
      _zero_point(out_shape, expr.dtype, expr.p)
      if expr.zero_bias
      else ops.sum(expr.bias, axis=axes, keepdims=keepdims)
  )
  if isinstance(expr, _SparseAffine):
    perm = kept + axes
    flat_kept = math.prod(kept_shape)
    cid_perm = np.transpose(expr.coord_id, perm).reshape(flat_kept, reduce_size)
    sorted_cid = np.sort(cid_perm, axis=1)
    distinct = reduce_size <= 1 or not np.any(
        (sorted_cid[:, :-1] >= 0) & (sorted_cid[:, :-1] == sorted_cid[:, 1:])
    )
    if distinct:
      cu_perm = jnp.transpose(expr.coeff_unit, perm).reshape(
          flat_kept, reduce_size
      )
      cv_perm = jnp.transpose(expr.coeff_val, perm).reshape(
          flat_kept, reduce_size
      )
      dense_u, dense_v, support = _scatter_sparse(
          cid_perm, cu_perm, cv_perm, out_shape, expr.num_params, expr.dtype
      )
      return _DenseAffine(
          num_params=expr.num_params,
          bias=new_bias,
          coeff_unit=dense_u,
          coeff_val=dense_v,
          support=support,
          const_checks=expr.const_checks,
          zero_bias=expr.zero_bias,
      )
    expr = expr.to_dense()

  if not np.any(expr.support):
    return _make_const_expr(
        new_bias,
        expr.num_params,
        const_checks=expr.const_checks,
        zero_bias=expr.zero_bias,
    )

  coeffs = _exact_point(expr.coeff_unit, expr.coeff_val, expr.p)
  summed_coeff = ops.sum(coeffs, axis=axes, keepdims=keepdims)
  ok_exact, exact_check = _check_all_true(jnp.isneginf(summed_coeff.log_radius))
  if not ok_exact:
    return None
  checks = _merge_const_checks(
      expr.const_checks, (exact_check,) if exact_check is not None else ()
  )
  if np.any(np.sum(expr.support, axis=axes) > 1):
    nz = expr.coeff_unit != 0
    has_nz = jnp.any(nz, axis=axes, keepdims=keepdims)
    v_max = jnp.asarray(jnp.iinfo(expr.dtype).max, dtype=expr.dtype)
    min_v = jnp.min(
        jnp.where(nz, expr.coeff_val, v_max), axis=axes, keepdims=keepdims
    )
    no_cancel = ~has_nz | (
        (summed_coeff.unit != 0) & (summed_coeff.valuation == min_v)
    )
    ok_cancel, cancel_check = _check_all_true(no_cancel)
    if not ok_cancel:
      return None
    if cancel_check is not None:
      checks = _merge_const_checks(checks, (cancel_check,))

  return _DenseAffine(
      num_params=expr.num_params,
      bias=new_bias,
      coeff_unit=summed_coeff.unit,
      coeff_val=summed_coeff.valuation,
      support=np.any(expr.support, axis=axes, keepdims=keepdims),
      const_checks=checks,
      zero_bias=expr.zero_bias,
  )


def _expr_matmul(
    a: _AnyExpr, b: _AnyExpr, a_val: PArray, b_val: PArray
) -> _AnyExpr | None:
  """Multiplies two symbolic array expressions with `ops.matmul` semantics."""
  a_ndim, b_ndim = len(a.shape), len(b.shape)
  if a_ndim == 0 or b_ndim == 0:
    return None
  a_2d = _expr_reshape(a, (1, a.shape[0])) if a_ndim == 1 else a
  b_2d = _expr_reshape(b, (b.shape[0], 1)) if b_ndim == 1 else b
  if a_2d is None or b_2d is None:
    return None
  a_val_2d = ops.reshape(a_val, (1, a_val.shape[0])) if a_ndim == 1 else a_val
  b_val_2d = ops.reshape(b_val, (b_val.shape[0], 1)) if b_ndim == 1 else b_val
  a_3d = (*a_2d.shape[:-2], a_2d.shape[-2], a_2d.shape[-1], 1)
  b_3d = (*b_2d.shape[:-2], 1, b_2d.shape[-2], b_2d.shape[-1])
  a_3d_expr = _expr_reshape(a_2d, a_3d)
  b_3d_expr = _expr_reshape(b_2d, b_3d)
  if a_3d_expr is None or b_3d_expr is None:
    return None
  prod = _expr_mul(
      a_3d_expr,
      b_3d_expr,
      ops.reshape(a_val_2d, a_3d),
      ops.reshape(b_val_2d, b_3d),
  )
  out_2d = None if prod is None else _expr_sum(prod, axis=-2, keepdims=False)
  if out_2d is None:
    return None
  if a_ndim == 1 and b_ndim == 1:
    return _expr_reshape(out_2d, out_2d.shape[:-2])
  if a_ndim == 1:
    return _expr_reshape(out_2d, (*out_2d.shape[:-2], out_2d.shape[-1]))
  return _expr_reshape(out_2d, out_2d.shape[:-1]) if b_ndim == 1 else out_2d


# ----------------------------------------------------------------------------
# ContextVar-backed symbolic recorder hooked via `_array.record_ops`.


def _parray_key(x: PArray) -> tuple[int, int, int]:
  return (id(x.unit), id(x.valuation), id(x.log_radius))


def _tracer_trace_id(leaf: jax.core.Tracer) -> int | None:
  """Returns the identity of `leaf`'s JAX trace, or `None` if unavailable."""
  # JAX does not expose a public API for tracer-to-trace identity or trace
  # nesting (`Tracer._trace` and `Trace.parent_trace` are private). Reading
  # them via `getattr` fails safe: if JAX renames or removes either attribute,
  # trace IDs resolve to `None`, so tracers are treated as unrecognized and
  # grouping returns `None` to fall back to tangent probes.
  trace = getattr(leaf, '_trace', None)
  return None if trace is None else id(trace)


def _iter_tracers(obj: Any) -> Iterator[jax.core.Tracer]:
  """Yields all `jax.core.Tracer` leaves reachable from `obj`."""
  if isinstance(obj, jax.core.Tracer):
    yield obj
  elif isinstance(obj, PArray):
    for leaf in (obj.unit, obj.valuation, obj.log_radius):
      if isinstance(leaf, jax.core.Tracer):
        yield leaf
  elif isinstance(obj, slice):
    yield from _iter_tracers(obj.start)
    yield from _iter_tracers(obj.stop)
    yield from _iter_tracers(obj.step)
  elif isinstance(obj, (tuple, list)):
    for item in obj:
      yield from _iter_tracers(item)
  elif isinstance(obj, dict):
    for val in obj.values():
      yield from _iter_tracers(val)


_UNKNOWN_EXPR = object()


def _or_reduced(
    shape: tuple[int, ...], *masks: jax.Array | None
) -> jax.Array | None:
  """Broadcasts and ORs non-None boolean reduction masks to `shape`."""
  present = [jnp.broadcast_to(m, shape) for m in masks if m is not None]
  if not present:
    return None
  return functools.reduce(jnp.logical_or, present)


@dataclasses.dataclass
class CapturedGraph:
  """Recorded symbolic `PArray` expressions from `trace_parray_graph`."""

  nodes: dict[tuple[int, int, int], Any]
  keepalive: list[Any]
  param_traces: frozenset[int] = frozenset()
  allowed_traces: frozenset[int] = frozenset()
  reduced: dict[tuple[int, int, int], jax.Array] = dataclasses.field(
      default_factory=dict
  )


class _TraceState:
  """Per-context symbolic graph builder fed by `record_ops` callbacks."""

  def __init__(
      self,
      num_params: int,
      param_traces: set[int],
      enclosing_traces: set[int],
  ):
    self.num_params = num_params
    self.param_traces = frozenset(param_traces)
    self.allowed_traces = self.param_traces | frozenset(enclosing_traces)
    self.nodes: dict[tuple[int, int, int], Any] = {}
    self.reduced: dict[tuple[int, int, int], jax.Array] = {}
    self.keepalive: list[Any] = []
    self._handlers: dict[str, Callable[..., _AnyExpr | None]] = {
        'add': functools.partial(self._on_binary, _expr_add),
        'subtract': functools.partial(
            self._on_binary,
            lambda ea, eb, va, vb: (
                None
                if (neg_b := _expr_neg(eb)) is None
                else _expr_add(ea, neg_b, va, ops.negative(vb))
            ),
        ),
        'negative': self._on_negative,
        'multiply': functools.partial(self._on_binary, _expr_mul),
        'power': self._on_power,
        'sum': functools.partial(
            self._on_unary,
            lambda ex, _out, axis=None, keepdims=False: _expr_sum(
                ex, axis, keepdims
            ),
        ),
        'matmul': functools.partial(self._on_binary, _expr_matmul),
        'where': self._on_where,
        'concatenate': functools.partial(self._on_join, is_stack=False),
        'stack': functools.partial(self._on_join, is_stack=True),
        'reshape': self._on_reshape,
        'transpose': functools.partial(
            self._on_unary,
            lambda ex, _out, axes=None: _expr_transpose(ex, axes),
        ),
        'getitem': functools.partial(
            self._on_unary, lambda ex, _out, index: _expr_getitem(ex, index)
        ),
    }
    self._reduced_handlers: dict[str, Callable[..., jax.Array | None]] = {
        'add': self._reduced_binary,
        'subtract': self._reduced_binary,
        'multiply': self._reduced_binary,
        'negative': lambda _out, _op_red, a: self._lookup_reduced(a),
        'power': self._reduced_power,
        'sum': self._reduced_sum,
        'matmul': self._reduced_matmul,
        'where': self._reduced_where,
        'concatenate': functools.partial(self._reduced_join, is_stack=False),
        'stack': functools.partial(self._reduced_join, is_stack=True),
        'reshape': self._reduced_reshape,
        'transpose': self._reduced_transpose,
        'getitem': self._reduced_getitem,
    }

  def handled_op_names(self) -> frozenset[str]:
    """Returns recorded op names after checking handler parity."""
    names = frozenset(self._handlers)
    reduced_names = frozenset(self._reduced_handlers)
    if names != reduced_names:
      raise RuntimeError(f'Grouping handler mismatch: {names ^ reduced_names}.')
    return names

  def _has_inner_tracer(self, obj: Any) -> bool:
    return any(
        _tracer_trace_id(leaf) not in self.allowed_traces
        for leaf in _iter_tracers(obj)
    )

  def _lookup_reduced(self, x: Any) -> jax.Array | None:
    return self.reduced.get(_parray_key(x)) if isinstance(x, PArray) else None

  def _reduced_binary(
      self, out: PArray, op_red: jax.Array | None, a: Any, b: Any
  ) -> jax.Array | None:
    return _or_reduced(
        out.shape,
        self._lookup_reduced(a),
        self._lookup_reduced(b),
        op_red,
    )

  def _reduced_power(
      self, out: PArray, op_red: jax.Array | None, a: PArray, exponent: int
  ) -> jax.Array | None:
    if exponent == 0:
      return None
    if exponent == 1:
      return self._lookup_reduced(a)
    return _or_reduced(out.shape, self._lookup_reduced(a), op_red)

  def _reduced_sum(
      self,
      out: PArray,
      op_red: jax.Array | None,
      x: PArray,
      axis: SupportsIndex | Sequence[SupportsIndex] | None = None,
      keepdims: bool = False,
  ) -> jax.Array | None:
    """Propagates capacity-reduction masks across `ops.sum`."""
    ndim = x.ndim
    if axis is None:
      axes = tuple(range(ndim))
    else:
      raw = tuple(axis) if isinstance(axis, Sequence) else (axis,)
      axes = tuple(
          sorted(
              ax + ndim if ax < 0 else ax
              for ax in (operator.index(a) for a in raw)
          )
      )
    if not axes:
      return self._lookup_reduced(x)
    if math.prod(x.shape[i] for i in axes) == 0:
      return None
    rx = self._lookup_reduced(x)
    if rx is not None:
      rx = jnp.any(rx, axis=axes, keepdims=keepdims)
    return _or_reduced(out.shape, rx, op_red)

  def _reduced_matmul(
      self, out: PArray, op_red: jax.Array | None, a: Any, b: Any
  ) -> jax.Array | None:
    """Propagates capacity-reduction masks across `ops.matmul`."""
    a_shape = a.shape if isinstance(a, PArray) else jnp.shape(a)
    b_shape = b.shape if isinstance(b, PArray) else jnp.shape(b)
    a_ndim, b_ndim = len(a_shape), len(b_shape)
    if a_ndim == 0 or b_ndim == 0 or a_shape[-1] == 0:
      return None
    ra, rb = self._lookup_reduced(a), self._lookup_reduced(b)
    if ra is None and rb is None:
      return op_red
    a_2d_shape = (1, a_shape[0]) if a_ndim == 1 else a_shape
    b_2d_shape = (b_shape[0], 1) if b_ndim == 1 else b_shape
    batch_shape = jnp.broadcast_shapes(a_2d_shape[:-2], b_2d_shape[:-2])
    out_2d_shape = (*batch_shape, a_2d_shape[-2], b_2d_shape[-1])
    ra_red = (
        None
        if ra is None
        else jnp.any(ra[None, :] if a_ndim == 1 else ra, axis=-1, keepdims=True)
    )
    rb_red = (
        None
        if rb is None
        else jnp.any(rb[:, None] if b_ndim == 1 else rb, axis=-2, keepdims=True)
    )
    in_red = _or_reduced(out_2d_shape, ra_red, rb_red)
    assert in_red is not None
    squeeze_axes = (-2,) * (a_ndim == 1) + (-1,) * (b_ndim == 1)
    if squeeze_axes:
      in_red = jnp.squeeze(in_red, axis=squeeze_axes)
    return _or_reduced(out.shape, in_red, op_red)

  def _reduced_where(
      self, out: PArray, op_red: jax.Array | None, cond: Any, a: Any, b: Any
  ) -> jax.Array | None:
    """Propagates capacity-reduction masks across `ops.where`."""
    del op_red
    ra, rb = self._lookup_reduced(a), self._lookup_reduced(b)
    if ra is None and rb is None:
      return None
    ra_b = (
        jnp.zeros(out.shape, dtype=jnp.bool_)
        if ra is None
        else jnp.broadcast_to(ra, out.shape)
    )
    rb_b = (
        jnp.zeros(out.shape, dtype=jnp.bool_)
        if rb is None
        else jnp.broadcast_to(rb, out.shape)
    )
    return jnp.where(jnp.asarray(cond, dtype=jnp.bool_), ra_b, rb_b)

  def _reduced_join(
      self,
      out: PArray,
      op_red: jax.Array | None,
      arrays: Sequence[Any],
      axis: SupportsIndex | None = 0,
      *,
      is_stack: bool,
  ) -> jax.Array | None:
    """Propagates capacity-reduction masks across `concatenate` and `stack`."""
    del out, op_red
    reds = [self._lookup_reduced(x) for x in arrays]
    if all(r is None for r in reds):
      return None
    masks = []
    for x, r in zip(arrays, reds):
      if r is None:
        shape = x.shape if isinstance(x, PArray) else jnp.shape(x)
        masks.append(jnp.zeros(shape, dtype=jnp.bool_))
      else:
        masks.append(r)
    if is_stack:
      assert axis is not None
      return jnp.stack(masks, axis=operator.index(axis))
    axis_idx = None if axis is None else operator.index(axis)
    return jnp.concatenate(masks, axis=axis_idx)

  def _reduced_reshape(
      self, out: PArray, op_red: jax.Array | None, x: PArray, shape: Any
  ) -> jax.Array | None:
    del op_red, shape
    rx = self._lookup_reduced(x)
    return None if rx is None else rx.reshape(out.shape)

  def _reduced_transpose(
      self,
      out: PArray,
      op_red: jax.Array | None,
      x: PArray,
      axes: Sequence[SupportsIndex] | None = None,
  ) -> jax.Array | None:
    """Propagates capacity-reduction masks across `ops.transpose`."""
    del out, op_red
    rx = self._lookup_reduced(x)
    if rx is None:
      return None
    perm = None if axes is None else tuple(operator.index(a) for a in axes)
    return jnp.transpose(rx, perm)

  def _reduced_getitem(
      self, out: PArray, op_red: jax.Array | None, x: PArray, index: Any
  ) -> jax.Array | None:
    del out, op_red
    rx = self._lookup_reduced(x)
    return None if rx is None else rx[index]

  def register(self, x: PArray, expr: _AnyExpr | None) -> PArray:
    self.keepalive.append(x)
    self.nodes[_parray_key(x)] = _UNKNOWN_EXPR if expr is None else expr
    return x

  def on_op(
      self,
      name: str,
      args: tuple[Any, ...],
      kwargs: dict[str, Any],
      out: PArray,
      reduced: jax.Array | None = None,
  ) -> None:
    """Dispatches a recorded `PArray` op unless it carries an inner tracer."""
    # Ops inside an inner `jit`, `scan`, or `vmap` carry tracers from a deeper
    # trace; skip them without retaining inner-trace references so
    # `extract_group_inputs` returns `None` cleanly instead of leaking tracers.
    if self._has_inner_tracer((args, kwargs, out, reduced)):
      return
    handler = self._handlers.get(name)
    expr = handler(out, *args, **kwargs) if handler is not None else None
    self.register(out, expr)
    if expr is not None:
      red_handler = self._reduced_handlers.get(name)
      out_red = (
          red_handler(out, reduced, *args, **kwargs)
          if red_handler is not None
          else reduced
      )
      if out_red is not None:
        self.reduced[_parray_key(out)] = out_red

  def _target_dtype(self, operands: Sequence[Any]) -> tuple[int, jnp.dtype]:
    first = next((z for z in operands if isinstance(z, PArray)), None)
    assert first is not None
    typed_ops = [
        z.unit if isinstance(z, PArray) else z
        for z in operands
        if not isinstance(z, int)
    ]
    return first.p, jnp.result_type(*typed_ops)

  def _lookup(
      self, x: Any, p: int, target_dtype: jnp.dtype
  ) -> tuple[PArray, _AnyExpr | None]:
    """Looks up or materializes the symbolic expression for operand `x`."""
    if isinstance(x, PArray):
      key = _parray_key(x)
      if key not in self.nodes:
        if self._has_inner_tracer(x):
          return x, None
        # Without JAX trace provenance (untraced eager call), unregistered
        # PArrays cannot be distinguished from untracked parameter transforms.
        is_untracked = (not self.param_traces and self.num_params > 0) or any(
            isinstance(leaf, jax.core.Tracer)
            and _tracer_trace_id(leaf) in self.param_traces
            for leaf in (x.unit, x.valuation, x.log_radius)
        )
        if is_untracked:
          self.register(x, None)
          return x, None
        return x, _make_const_expr(x, self.num_params)
      expr = self.nodes[key]
      return x, (None if expr is _UNKNOWN_EXPR else expr)
    if isinstance(x, jax.core.Tracer):
      tid = _tracer_trace_id(x)
      if tid in self.param_traces or tid not in self.allowed_traces:
        return _zero_point((), target_dtype, p), None
    if isinstance(x, int) and not isinstance(x, bool):
      val = _array.asarray(jnp.asarray(x, dtype=target_dtype), p=p)
    elif isinstance(x, jax.Array) and jnp.issubdtype(
        x.dtype, jnp.signedinteger
    ):
      x_bits, t_bits = jnp.iinfo(x.dtype).bits, jnp.iinfo(target_dtype).bits
      if x_bits < t_bits:
        val = _array.asarray(x.astype(target_dtype), p=p)
      elif x.weak_type and x_bits > t_bits:
        val = ops.add(_zero_point((), target_dtype, p), x)
      else:
        val = _array.asarray(x, p=p)
    else:
      val = _array.asarray(x, p=p)
    return val, _make_const_expr(val, self.num_params)

  def _on_binary(
      self,
      combine: Callable[[_AnyExpr, _AnyExpr, PArray, PArray], _AnyExpr | None],
      out: PArray,
      a: Any,
      b: Any,
  ) -> _AnyExpr | None:
    """Dispatches a binary op after looking up both symbolic operands."""
    del out
    p, dt = self._target_dtype((a, b))
    val_a, ea = self._lookup(a, p, dt)
    val_b, eb = self._lookup(b, p, dt)
    if ea is None or eb is None:
      return None
    return combine(ea, eb, val_a, val_b)

  def _on_unary(
      self,
      fn: Callable[..., _AnyExpr | None],
      out: PArray,
      x: PArray,
      *args: Any,
      **kwargs: Any,
  ) -> _AnyExpr | None:
    _, ex = self._lookup(x, x.p, x.dtype)
    return fn(ex, out, *args, **kwargs) if ex is not None else None

  def _on_negative(self, out: PArray, a: PArray) -> _AnyExpr | None:
    del out
    _, ea = self._lookup(a, a.p, a.dtype)
    return _expr_neg(ea) if ea is not None else None

  def _on_reshape(self, out: PArray, x: PArray, shape: Any) -> _AnyExpr | None:
    del shape
    _, ex = self._lookup(x, x.p, x.dtype)
    return _expr_reshape(ex, out.shape) if ex is not None else None

  def _on_power(self, out: PArray, a: PArray, exponent: int) -> _AnyExpr | None:
    """Records constant, unit-exponent, or affine-square powers."""
    val_a, ea = self._lookup(a, a.p, a.dtype)
    if exponent == 0:
      return _make_const_expr(out, self.num_params)
    if exponent == 1:
      return ea
    if ea is not None and isinstance(ea, (_SparseAffine, _DenseAffine)):
      if _is_const_expr(ea):
        return _make_const_expr(
            out, self.num_params, const_checks=ea.const_checks
        )
      if exponent == 2:
        return _SquaredAffine(ea, val_a)
    return None

  def _on_where(
      self, out: PArray, cond: Any, a: Any, b: Any
  ) -> _AnyExpr | None:
    """Records `ops.where` when `cond` is a static array over affine inputs."""
    if isinstance(cond, jax.core.Tracer):
      return None
    p, dt = self._target_dtype((a, b))
    _, ea = self._lookup(a, p, dt)
    _, eb = self._lookup(b, p, dt)
    if ea is None or eb is None:
      return None
    da_raw = _as_dense_affine(ea)
    db_raw = _as_dense_affine(eb)
    if da_raw is None or db_raw is None:
      return None
    da = _broadcast_expr(da_raw, out.shape)
    db = _broadcast_expr(db_raw, out.shape)
    assert isinstance(da, _DenseAffine) and isinstance(db, _DenseAffine)
    cond_b = np.broadcast_to(np.asarray(cond, dtype=bool), out.shape)
    cond_j = jnp.asarray(cond_b)
    cond_col = cond_j[..., None]
    dtype = jnp.result_type(da.dtype, db.dtype)
    return _DenseAffine(
        num_params=self.num_params,
        bias=ops.where(cond_j, da.bias, db.bias),
        coeff_unit=jnp.where(
            cond_col, da.coeff_unit.astype(dtype), db.coeff_unit.astype(dtype)
        ),
        coeff_val=jnp.where(
            cond_col, da.coeff_val.astype(dtype), db.coeff_val.astype(dtype)
        ),
        support=np.where(cond_b[..., None], da.support, db.support),
        const_checks=_merge_const_checks(da.const_checks, db.const_checks),
        zero_bias=da.zero_bias and db.zero_bias,
    )

  def _on_join(
      self,
      out: PArray,
      arrays: Sequence[Any],
      axis: SupportsIndex | None = 0,
      *,
      is_stack: bool,
  ) -> _AnyExpr | None:
    """Records `ops.concatenate` or `ops.stack` over affine or square inputs."""
    p, dt = self._target_dtype(arrays)
    looked_up = [self._lookup(x, p, dt) for x in arrays]
    vals = [v for v, _ in looked_up]
    exprs = [e for _, e in looked_up]
    if any(ex is None for ex in exprs):
      return None
    non_none = [ex for ex in exprs if ex is not None]
    if not is_stack and axis is None:
      reshaped = [_expr_reshape(ex, (math.prod(ex.shape),)) for ex in non_none]
      if any(ex is None for ex in reshaped):
        return None
      non_none = [ex for ex in reshaped if ex is not None]
      ax = 0
    else:
      assert axis is not None
      ax = operator.index(axis)
      ax = ax + out.ndim if ax < 0 else ax
    if all(isinstance(e, (_SparseAffine, _DenseAffine)) for e in non_none):
      np_fn, jnp_fn, ops_fn = (
          (np.stack, jnp.stack, ops.stack)
          if is_stack
          else (np.concatenate, jnp.concatenate, ops.concatenate)
      )
      affine_exprs: list[_AffineExpr] = [
          e for e in non_none if isinstance(e, (_SparseAffine, _DenseAffine))
      ]
      all_sparse = all(isinstance(e, _SparseAffine) for e in affine_exprs)
      if all_sparse:
        items: list[_AffineExpr] = affine_exprs
      else:
        items = [
            d for e in affine_exprs if (d := _as_dense_affine(e)) is not None
        ]
      dtype = jnp.result_type(*(e.dtype for e in items))
      common: dict[str, Any] = dict(
          num_params=self.num_params,
          bias=ops_fn([e.bias for e in items], axis=ax),
          coeff_unit=jnp_fn(
              [e.coeff_unit.astype(dtype) for e in items], axis=ax
          ),
          coeff_val=jnp_fn([e.coeff_val.astype(dtype) for e in items], axis=ax),
          const_checks=_merge_const_checks(*(e.const_checks for e in items)),
          zero_bias=all(e.zero_bias for e in items),
      )
      if all_sparse:
        sparse = [e for e in items if isinstance(e, _SparseAffine)]
        return _SparseAffine(
            coord_id=np_fn([e.coord_id for e in sparse], axis=ax).astype(
                np.int32
            ),
            unit_one=all(e.unit_one for e in sparse),
            **common,
        )
      dense = [e for e in items if isinstance(e, _DenseAffine)]
      return _DenseAffine(
          support=np_fn([e.support for e in dense], axis=ax), **common
      )
    sq_indices = [
        idx for idx, e in enumerate(non_none) if isinstance(e, _SquareExpr)
    ]
    if (
        is_stack
        and ax == out.ndim - 1
        and len(sq_indices) == 1
        and all(
            idx == sq_indices[0] or _is_const_expr(e)
            for idx, e in enumerate(non_none)
        )
    ):
      k_sq = sq_indices[0]
      sq_e = non_none[k_sq]
      assert isinstance(sq_e, _SquareExpr)
      extra_checks: list[jax.Array] = []
      for idx, e in enumerate(non_none):
        if idx == k_sq:
          continue
        ce = _as_dense_affine(e)
        assert ce is not None
        ok, tr = _check_expr_consts_exact(ce)
        if not ok:
          return None
        if tr is not None:
          extra_checks.append(tr)
      if extra_checks:
        sq_e = dataclasses.replace(
            sq_e,
            const_checks=_merge_const_checks(sq_e.const_checks, extra_checks),
        )
      return _StackedSingleSquare(square=sq_e, output=vals[k_sq])
    return None


def handled_op_names() -> frozenset[str]:
  """Returns the op names handled by analytic grouping."""
  return _TraceState(0, set(), set()).handled_op_names()


_ACTIVE_GRAPH: contextvars.ContextVar[_TraceState | None] = (
    contextvars.ContextVar('padic_ml_active_graph', default=None)
)


@contextlib.contextmanager
def trace_parray_graph(
    params_list: Sequence[PArray], offsets: Sequence[int], num_params: int
) -> Iterator[CapturedGraph]:
  """Records symbolic affine expressions during a traced forward pass."""
  existing = _ACTIVE_GRAPH.get()
  if existing is not None:
    yield CapturedGraph(
        existing.nodes,
        existing.keepalive,
        existing.param_traces,
        existing.allowed_traces,
        existing.reduced,
    )
    return
  # Collect the trace of each parameter's `log_radius` (differentiated by
  # `jax.linearize`) and its enclosing ancestor traces (e.g. an outer `jax.jit`)
  # so enclosing-trace constants stay recognized while untracked transforms on
  # parameters and inner `jit`/`scan`/`vmap` traces fall back cleanly to `None`.
  param_traces: set[int] = set()
  enclosing_traces: set[int] = set()
  for pa in params_list:
    if isinstance(pa.log_radius, jax.core.Tracer):
      trace = getattr(pa.log_radius, '_trace', None)
      if trace is not None:
        param_traces.add(id(trace))
        parent = getattr(trace, 'parent_trace', None)
        while parent is not None:
          enclosing_traces.add(id(parent))
          parent = getattr(parent, 'parent_trace', None)
    for leaf in (pa.unit, pa.valuation):
      if isinstance(leaf, jax.core.Tracer):
        tid = _tracer_trace_id(leaf)
        if tid is not None and tid not in param_traces:
          enclosing_traces.add(tid)
  state = _TraceState(
      num_params=num_params,
      param_traces=param_traces,
      enclosing_traces=enclosing_traces,
  )
  for pa, offset in zip(params_list, offsets):
    cid = (offset + np.arange(pa.size, dtype=np.int32)).reshape(pa.shape)
    state.register(
        pa,
        _SparseAffine(
            num_params=num_params,
            bias=_zero_point(pa.shape, pa.dtype, pa.p),
            coord_id=cid,
            coeff_unit=jnp.ones(pa.shape, dtype=pa.dtype),
            coeff_val=jnp.zeros(pa.shape, dtype=pa.dtype),
            zero_bias=True,
            unit_one=True,
        ),
    )
  token = _ACTIVE_GRAPH.set(state)
  try:
    with _array.record_ops(state.on_op):
      yield CapturedGraph(
          state.nodes,
          state.keepalive,
          state.param_traces,
          state.allowed_traces,
          state.reduced,
      )
  finally:
    _ACTIVE_GRAPH.reset(token)


# ----------------------------------------------------------------------------
# Coupled groups from a touch matrix.


def _touch_cc_cond(
    state: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
) -> jax.Array:
  _, changed, rounds, touch_mask = state
  return changed & (rounds < touch_mask.shape[0])


def _touch_cc_body(
    state: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
  labels, _, rounds, touch_mask = state
  sentinel = jnp.int32(touch_mask.shape[0])
  entry_min = jnp.min(jnp.where(touch_mask, labels[:, None], sentinel), axis=0)
  neighbour = jnp.min(
      jnp.where(touch_mask, entry_min[None, :], sentinel), axis=1
  )
  new = jnp.minimum(labels, neighbour)
  new = new[new]
  return new, jnp.any(new != labels), rounds + 1, touch_mask


@jax.jit
def _groups_from_touch_jit(touch_mask: jax.Array) -> jax.Array:
  labels = jnp.arange(touch_mask.shape[0], dtype=jnp.int32)
  labels, _, _, _ = jax.lax.while_loop(
      _touch_cc_cond,
      _touch_cc_body,
      (labels, jnp.asarray(True), jnp.int32(0), touch_mask),
  )
  return labels


def groups_from_touch(touch: jax.Array) -> jax.Array:
  """Coupled-group labels from a `(d, loss_size)` touch matrix.

  Propagates minimum coordinate indices across the `(d, loss_size)` bipartite
  incidence graph between coordinates and loss entries, followed by pointer
  jumping. Labels only decrease and stay inside the coordinate's component, so
  the loop ends after at most `d` rounds.

  Args:
    touch: `(d, loss_size)` boolean incidence array.

  Returns:
    `(d,)` int32: the smallest coordinate index in each coupled component.
  """
  d, loss_size = touch.shape
  if d == 0:
    return jnp.zeros((0,), dtype=jnp.int32)
  if loss_size == 0:
    return jnp.arange(d, dtype=jnp.int32)
  return _groups_from_touch_jit(jnp.asarray(touch, dtype=jnp.bool_))


# ----------------------------------------------------------------------------
# On-device affine coupled grouping (TwoSum maxima + 8-prime CRT cancellation).


@dataclasses.dataclass(frozen=True)
class TrivialGroupSpec:
  """Static spec for an empty-row or zero-parameter grouping."""

  num_params: int


# Maximum `(rows * num_params)` entries processed in one vectorized slice
# (~1 MB in float32); larger parameter spaces slice along `num_params` so
# intermediate buffers remain linear in `num_params`.
_MAX_FULL_ENTRIES = 262_144


@dataclasses.dataclass(frozen=True)
class AffineGroupSpec:
  """Static spec for `_affine_groups_kernel` (hashable for `@jax.jit`)."""

  prime: int
  num_params: int
  is_direct_loss: bool
  num_rows: int
  num_classes: int
  batch_size: int
  temp_is_one: bool
  max_entries: int = dataclasses.field(
      default_factory=lambda: _MAX_FULL_ENTRIES
  )


class AffineGroupArrays(NamedTuple):
  """Primal tensors for on-device affine coupled grouping."""

  center_unit: jax.Array
  center_val: jax.Array
  labels: jax.Array
  coeff_unit: jax.Array
  coeff_val: jax.Array
  bias_log_radius: jax.Array
  target_log_radius: jax.Array
  row_reduced: jax.Array


def _chunk_candidates(
    nonzero_sub: jax.Array,
    coeff_val_sub: jax.Array,
    log_r_scaled_sub: jax.Array,
    log_r_finite_sub: jax.Array,
) -> tuple[_TwoSumPair, jax.Array, jax.Array]:
  """Computes candidate TwoSum log-radii `(cand_pair, active_mask, cv_in)`."""
  cv_in = _in_int_range(coeff_val_sub, -_COEFF_VAL_LIMIT, _COEFF_VAL_LIMIT)
  mask = nonzero_sub & log_r_finite_sub[None, :] & cv_in
  cv_safe = jnp.where(mask, coeff_val_sub, 0).astype(jnp.int32)
  cand = pair_sub_int32(log_r_scaled_sub[None, :], cv_safe, mask)
  return cand, mask, cv_in


def _normalized_chunk_terms(
    act: jax.Array,
    coeff_val_sub: jax.Array,
    coeff_unit_sub: jax.Array,
    pivot_val_rows: jax.Array,
    inv_pivot_rows: jax.Array,
    prime: int,
) -> tuple[jax.Array, jax.Array]:
  """Computes pivot-normalized `(dv, res)` for a chunk of rows and params."""
  cv_safe = jnp.where(
      act & _in_int_range(coeff_val_sub, -_COEFF_VAL_LIMIT, _COEFF_VAL_LIMIT),
      coeff_val_sub,
      0,
  ).astype(jnp.int32)
  dv = pivot_val_rows - cv_safe
  cu = _mod_prime(coeff_unit_sub, prime)
  res = _mod_mul_prime(cu, jnp.broadcast_to(inv_pivot_rows, cu.shape), prime)
  return dv, res


def _seg_mod_op(
    pm_row: jax.Array,
    left: tuple[jax.Array, jax.Array],
    right: tuple[jax.Array, jax.Array],
) -> tuple[jax.Array, jax.Array]:
  seg_l, val_l = left
  seg_r, val_r = right
  same = (seg_l == seg_r)[:, None]
  return seg_r, jnp.where(same, (val_l + val_r) % pm_row, val_r)


def _scale_log_radius(
    x: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
  """Returns `(scaled, in_range, is_neg_inf, bad)` for float32 log radius."""
  scaled, in_range = scale_daz_safe(x)
  neginf = jnp.isneginf(x)
  return scaled, in_range, neginf, ~in_range & ~neginf


@functools.partial(jax.jit, static_argnums=(0,))
def _affine_groups_kernel(
    spec: AffineGroupSpec,
    param_log_radii: jax.Array,
    arrays: AffineGroupArrays,
) -> jax.Array:
  """JIT-cached on-device affine coupled grouping kernel."""
  prime, num_params = spec.prime, spec.num_params
  num_rows, num_classes, batch_size = (
      spec.num_rows,
      spec.num_classes,
      spec.batch_size,
  )
  (
      center_unit,
      center_val,
      labels,
      coeff_unit,
      coeff_val,
      bias_log_r,
      target_log_r,
      row_reduced,
  ) = arrays

  nonzero = coeff_unit != 0
  center_nonzero = center_unit != 0
  center_val_fits = _fits_int32(center_val)
  center_val_bad = center_nonzero & ~center_val_fits
  center_val_clamped = jnp.where(center_val_fits, center_val, 0).astype(
      jnp.int32
  )

  log_r = param_log_radii
  log_r_scaled, log_r_finite, log_r_neginf, log_r_bad = _scale_log_radius(log_r)
  bias_scaled, bias_finite, _, bias_bad = _scale_log_radius(bias_log_r)
  _, _, _, target_bad = _scale_log_radius(target_log_r)
  is_vert = _movement.is_vertex(log_r)
  log_r_int, log_r_fits_int = int32_from_float(log_r)
  chunk_step = _chunk_step_limit(num_rows, num_params, spec.max_entries)

  param_log_r = (
      jnp.full((num_rows,), -jnp.inf, dtype=jnp.float32),
      jnp.zeros((num_rows,), dtype=jnp.float32),
  )
  # Any row that reduced a unit modulo p**K or overflowed a valuation at the
  # recorded centers enters row_bad so it stays conservatively coupled even when
  # the widened log_radius ties or stays below the symbolic total_log_r.
  row_bad = bias_bad | target_bad | center_val_bad | row_reduced
  for start in range(0, num_params, chunk_step):
    end = min(start + chunk_step, num_params)
    nz_sub = nonzero[:, start:end]
    cand_pair, _, cv_in = _chunk_candidates(
        nz_sub,
        coeff_val[:, start:end],
        log_r_scaled[start:end],
        log_r_finite[start:end],
    )
    nonpoint_c = nz_sub & ~log_r_neginf[None, start:end]
    row_bad = row_bad | jnp.any(
        nonpoint_c & (log_r_bad[None, start:end] | ~cv_in), axis=1
    )
    param_log_r = _pair_max2(param_log_r, _pair_max_axis(cand_pair, axis=1))

  bias_pair = (
      jnp.where(bias_finite, bias_scaled, jnp.float32(-jnp.inf)),
      jnp.zeros_like(bias_scaled),
  )
  total_log_r = _pair_max2(param_log_r, bias_pair)
  total_log_r_finite = jnp.isfinite(total_log_r[0])
  tied_bias_row = jnp.isfinite(bias_pair[0]) & _pair_eq(bias_pair, total_log_r)
  total_log_r_col = (total_log_r[0][:, None], total_log_r[1][:, None])

  active_chunks: list[jax.Array] = []
  first_active = jnp.full((num_rows,), num_params, dtype=jnp.int32)
  any_vert_row = jnp.zeros((num_rows,), dtype=jnp.bool_)
  all_vert_row = jnp.ones((num_rows,), dtype=jnp.bool_)
  for start in range(0, num_params, chunk_step):
    end = min(start + chunk_step, num_params)
    nz_sub = nonzero[:, start:end]
    nonpoint_sub = nz_sub & ~log_r_neginf[None, start:end]
    cand_pair, mask_c, _ = _chunk_candidates(
        nz_sub,
        coeff_val[:, start:end],
        log_r_scaled[start:end],
        log_r_finite[start:end],
    )
    act_c = (
        mask_c
        & total_log_r_finite[:, None]
        & _pair_eq(cand_pair, total_log_r_col)
    )
    ids_c = jnp.arange(start, end, dtype=jnp.int32)[None, :]
    first_active = jnp.minimum(
        first_active,
        jnp.min(jnp.where(act_c, ids_c, jnp.int32(num_params)), axis=1),
    )
    vert_c = is_vert[None, start:end]
    any_vert_row = any_vert_row | jnp.any(act_c & vert_c, axis=1)
    all_vert_row = all_vert_row & jnp.all(~act_c | vert_c, axis=1)
    active_chunks.append(jnp.where(row_bad[:, None], nonpoint_sub, act_c).T)
  active = jnp.concatenate(active_chunks, axis=0)
  any_active = (first_active < num_params) | jnp.any(active, axis=0)
  mixed_vert_row = any_active & (any_vert_row != all_vert_row)
  safe_first = jnp.minimum(first_active, num_params - 1)
  row_arange = jnp.arange(num_rows, dtype=jnp.int32)

  pivot_val_raw = coeff_val[row_arange, safe_first]
  pivot_val_in = _in_int_range(
      pivot_val_raw, -_COEFF_VAL_LIMIT, _COEFF_VAL_LIMIT
  )
  pivot_val = jnp.where(pivot_val_in, pivot_val_raw, 0).astype(jnp.int32)
  pivot_unit = coeff_unit[row_arange, safe_first]
  is_vert_row = any_active & all_vert_row & ~row_bad
  vert_overflow_row = is_vert_row & ~log_r_fits_int[safe_first]
  row_log_r_int = log_r_int[safe_first] - pivot_val

  center_log_norm = _pair_neg_int32(center_val_clamped, center_nonzero)
  center_le_radius = _pair_le(center_log_norm, total_log_r)
  score_pair = _pair_max2(center_log_norm, total_log_r)

  inv_pivot = _mod_inv_prime(_mod_prime(pivot_unit, prime), prime)
  # |row_log_r_int| <= 2**30 + 2**24 < 2**31 - 1, so -row_log_r_int cannot
  # overflow int32 even when center_val_clamped is at iinfo(int32).max.
  center_at_boundary = center_nonzero & (center_val_clamped == -row_log_r_int)
  raw_center_res = jnp.where(
      center_at_boundary, _mod_prime(center_unit, prime), jnp.int32(0)
  )
  norm_center_res = _mod_mul_prime(raw_center_res, inv_pivot, prime)

  crt_primes = select_crt_primes(prime)
  num_crt = len(crt_primes)
  pm_vec = jnp.asarray(crt_primes, dtype=jnp.int32)
  p_mod_vec = jnp.asarray([prime % q for q in crt_primes], dtype=jnp.int32)
  unqual_mask = tied_bias_row | mixed_vert_row | vert_overflow_row | row_bad

  if spec.is_direct_loss:
    qual_row = any_active & ~unqual_mask
    unqual_slot = any_active & unqual_mask
    open_inside = qual_row & center_le_radius & ~is_vert_row
    vert_slot = qual_row & center_le_radius & is_vert_row
    kind0 = jnp.where(qual_row, jnp.int32(1), jnp.int32(0))
    inv2_vec = (pm_vec + jnp.int32(1)) // jnp.int32(2)
    p_inv_vec = jnp.asarray(
        [pow(prime % q, q - 2, q) for q in crt_primes], dtype=jnp.int32
    )
    neg_exp = (-pivot_val)[:, None]
    scale_mod = _pow_mod_pos_vec(
        jnp.where(neg_exp < 0, p_inv_vec, p_mod_vec), jnp.abs(neg_exp), pm_vec
    )
    half_scale = (scale_mod * inv2_vec[None, :]) % pm_vec[None, :]
    neg_half_scale = (pm_vec[None, :] - half_scale) % pm_vec[None, :]
    coeffs0 = jnp.where(
        qual_row[:, None],
        jnp.where(open_inside[:, None], half_scale, neg_half_scale),
        jnp.int32(0),
    )
    coeffs1 = jnp.where(vert_slot[:, None], scale_mod, jnp.int32(0))
    den_zero1 = jnp.zeros((num_rows, num_crt), dtype=jnp.bool_)
    row_exp = pivot_val
  else:
    label_is_int = (
        jnp.isfinite(labels) & (labels == jnp.floor(labels))
        if jnp.issubdtype(labels.dtype, jnp.floating)
        else jnp.ones_like(labels, dtype=jnp.bool_)
    )
    valid_label = label_is_int & (labels >= 0) & (labels < num_classes)
    safe_labels = jnp.where(valid_label, labels, 0).astype(jnp.int32)
    valid_label_row = jnp.repeat(valid_label, num_classes)

    s2d = (batch_size, num_classes)
    log_r_2d = (total_log_r[0].reshape(s2d), total_log_r[1].reshape(s2d))
    center_2d = (
        center_log_norm[0].reshape(s2d),
        center_log_norm[1].reshape(s2d),
    )
    inv_scale = jnp.float32(np.float32(1.0) / _TWOSUM_SCALE)
    m_hi_int, m_hi_fits = int32_from_float(
        score_pair[0].reshape(s2d) * inv_scale
    )
    m_lo_int, m_lo_fits = int32_from_float(
        score_pair[1].reshape(s2d) * inv_scale
    )
    score_fits = (
        m_hi_fits
        & m_lo_fits
        & (jnp.abs(m_hi_int + m_lo_int) < jnp.int32(1 << 29))
    )
    m_int = jnp.where(score_fits, m_hi_int + m_lo_int, jnp.int32(0))
    # Integrality of log_r = u_j - c_j follows from the attaining parameter
    # log_r bits (c_j is integral); a row without attaining parameters inherits
    # integrality from its bias log radius.
    log_r_is_int = jnp.where(
        any_active, all_vert_row, _movement.is_vertex(bias_log_r)
    ).reshape(s2d)
    score_is_int = (
        jnp.isfinite(center_2d[0]) & _pair_gt(center_2d, log_r_2d)
    ) | (log_r_is_int & _pair_le(center_2d, log_r_2d))
    obs_ok = (
        score_fits
        & score_is_int
        & (~any_active.reshape(s2d) | log_r_is_int)
        & ~unqual_mask.reshape(s2d)
    )
    qual_ex = (
        jnp.asarray(spec.temp_is_one, dtype=jnp.bool_)
        & valid_label
        & jnp.all(obs_ok, axis=1)
    )
    qual_row_ex = jnp.repeat(qual_ex, num_classes)
    keep_row = any_active & (~valid_label_row | center_le_radius | row_bad)
    vert_slot = keep_row & qual_row_ex
    unqual_slot = keep_row & ~qual_row_ex

    # Every qualified active row satisfies `log_r_is_int` (`is_vert_row`), so
    # only the vertex slot (`kind1`) can be active for softmax cross-entropy.
    kind0 = jnp.zeros((num_rows,), dtype=jnp.int32)
    diff_exp = jnp.maximum(0, jnp.max(m_int, axis=1, keepdims=True) - m_int)
    is_target = (
        jnp.arange(num_classes, dtype=jnp.int32)[None, :]
        == safe_labels[:, None]
    )
    pm_3d = pm_vec[None, None, :]
    p_ic = _pow_mod_pos_vec(
        p_mod_vec[None, None, :], diff_exp[:, :, None], pm_3d
    )
    denom_i = sum_mod_axis1(p_ic, pm_vec)
    inv_denom = _pow_mod_pos_vec(
        jnp.where(denom_i == 0, jnp.int32(1), denom_i),
        (pm_vec - jnp.int32(2))[None, None, :],
        pm_3d,
    )
    num_ik = jnp.remainder(
        jnp.where(is_target[:, :, None], denom_i, jnp.int32(0)) - p_ic, pm_3d
    )
    weight_ik = ((num_ik * inv_denom) % pm_3d).reshape(num_rows, num_crt)
    coeffs0 = jnp.zeros((num_rows, num_crt), dtype=jnp.int32)
    coeffs1 = jnp.where(vert_slot[:, None], weight_ik, jnp.int32(0))
    den_zero1 = vert_slot[:, None] & jnp.repeat(
        denom_i[:, 0, :] == 0, num_classes, axis=0
    )
    row_exp = jnp.repeat(jnp.max(diff_exp, axis=1), num_classes)

  kind1 = jnp.where(
      unqual_slot,
      jnp.int32(3),
      jnp.where(vert_slot, jnp.int32(2), jnp.int32(0)),
  )
  center_res0 = jnp.zeros((num_rows,), dtype=jnp.int32)
  center_res1 = jnp.where(
      unqual_slot, row_arange, jnp.where(vert_slot, norm_center_res, 0)
  )
  den_zero0 = jnp.zeros((num_rows, num_crt), dtype=jnp.bool_)

  # Four 32-bit odd multipliers and offsets for 128-bit polynomial row hashing.
  hash_adds = np.asarray(
      (0x7F4A7C15, 0x165667B1, 0xD3A2646C, 0xFD7046C5), dtype=np.uint32
  )
  hash_mults = np.asarray(
      (0x9E3779B1, 0x85EBCA77, 0xC2B2AE3D, 0x27D4EB2F), dtype=np.uint32
  )
  hash_rad = jnp.broadcast_to(hash_adds[None, :], (num_rows, 4))
  hash_ver = hash_rad ^ norm_center_res.astype(jnp.uint32)[:, None]
  for start in range(0, num_params, chunk_step):
    end = min(start + chunk_step, num_params)
    act_c = active[start:end].T
    dv_c, res_c = _normalized_chunk_terms(
        act_c,
        coeff_val[:, start:end],
        coeff_unit[:, start:end],
        pivot_val[:, None],
        inv_pivot[:, None],
        prime,
    )
    j_ids = np.arange(start + 1, end + 1, dtype=np.uint32)[None, :, None]
    mix_j = j_ids * hash_mults[None, None, :] + hash_adds[None, None, :]
    dv_u = dv_c.astype(jnp.uint32) * np.uint32(0x45D9F3B) + np.uint32(3)
    res_u = res_c.astype(jnp.uint32) * np.uint32(0x119DE1F3) + np.uint32(7)
    dv_mix, ver_mix = dv_u[:, :, None], (dv_u ^ res_u)[:, :, None]
    act_3d = act_c[:, :, None]
    hash_rad = hash_rad + jnp.sum(
        jnp.where(act_3d, mix_j * dv_mix, np.uint32(0)),
        axis=1,
        dtype=jnp.uint32,
    )
    hash_ver = hash_ver + jnp.sum(
        jnp.where(act_3d, mix_j * ver_mix, np.uint32(0)),
        axis=1,
        dtype=jnp.uint32,
    )

  num_slots = 2 * num_rows
  kind_all = jnp.concatenate([kind0, kind1], axis=0)
  center_res_all = jnp.concatenate([center_res0, center_res1], axis=0)
  hashes_4 = jnp.concatenate([hash_rad, hash_ver], axis=0)
  coeffs_all = jnp.concatenate([coeffs0, coeffs1], axis=0)
  den_zero_all = jnp.concatenate([den_zero0, den_zero1], axis=0)
  row_of_slot = jnp.concatenate([row_arange, row_arange], axis=0)

  # Every entry of `center_res_all` is non-negative (`0`, `row_arange`, or
  # `norm_center_res` in `[0, prime - 1]`), so casting directly to `uint32`
  # preserves sort order without signed overflow for primes up to `2**31 - 1`.
  _, _, _, _, _, _, perm_uint = jax.lax.sort(
      (
          kind_all.astype(jnp.uint32),
          center_res_all.astype(jnp.uint32),
          hashes_4[:, 0],
          hashes_4[:, 1],
          hashes_4[:, 2],
          hashes_4[:, 3],
          jnp.arange(num_slots, dtype=jnp.uint32),
      ),
      dimension=0,
      num_keys=7,
  )
  perm = perm_uint.astype(jnp.int32)
  sorted_kind = kind_all[perm]
  sorted_center_res = center_res_all[perm]
  sorted_row = row_of_slot[perm]

  row_prev, row_curr = sorted_row[:-1], sorted_row[1:]
  meta_eq = (
      (sorted_kind[1:] == sorted_kind[:-1])
      & (sorted_center_res[1:] == sorted_center_res[:-1])
      & ((sorted_kind[1:] == 1) | (sorted_kind[1:] == 2))
  )
  vec_eq = jnp.ones((num_slots - 1,), dtype=jnp.bool_)
  is_ver_pair = sorted_kind[1:] == 2
  pair_step = _chunk_step_limit(
      max(1, num_slots - 1), num_params, spec.max_entries
  )
  for start in range(0, num_params, pair_step):
    end = min(start + pair_step, num_params)
    act_sub = active[start:end]
    act_prev, act_curr = act_sub[:, row_prev], act_sub[:, row_curr]
    dv_prev, res_prev = _normalized_chunk_terms(
        act_prev,
        coeff_val[row_prev, start:end].T,
        coeff_unit[row_prev, start:end].T,
        pivot_val[None, row_prev],
        inv_pivot[None, row_prev],
        prime,
    )
    dv_curr, res_curr = _normalized_chunk_terms(
        act_curr,
        coeff_val[row_curr, start:end].T,
        coeff_unit[row_curr, start:end].T,
        pivot_val[None, row_curr],
        inv_pivot[None, row_curr],
        prime,
    )
    vec_eq = (
        vec_eq
        & jnp.all(act_prev == act_curr, axis=0)
        & jnp.all(~act_curr | (dv_prev == dv_curr), axis=0)
        & (~is_ver_pair | jnp.all(~act_curr | (res_prev == res_curr), axis=0))
    )
  same_prev = jnp.concatenate(
      [jnp.zeros((1,), dtype=jnp.bool_), meta_eq & vec_eq], axis=0
  )

  seg_sorted = jnp.cumsum((~same_prev).astype(jnp.int32)) - jnp.int32(1)
  pm_row = pm_vec[None, :]
  sorted_mod = jnp.remainder(coeffs_all[perm], pm_row)
  _, scan_mod = jax.lax.associative_scan(
      functools.partial(_seg_mod_op, pm_row), (seg_sorted, sorted_mod), axis=0
  )
  is_seg_end = jnp.concatenate(
      [seg_sorted[:-1] != seg_sorted[1:], jnp.ones((1,), dtype=jnp.bool_)],
      axis=0,
  )
  seg_mod = (
      jnp.zeros((num_slots, num_crt), dtype=jnp.int32)
      .at[seg_sorted]
      .add(jnp.where(is_seg_end[:, None], scan_mod, jnp.int32(0)))
  )
  seg_bad = (
      jnp.zeros((num_slots, num_crt), dtype=jnp.bool_)
      .at[seg_sorted]
      .max(den_zero_all[perm])
  )

  active_slot = (sorted_kind == 1) | (sorted_kind == 2)
  slot_exp = row_exp[sorted_row]
  seg_cnt = (
      jnp.zeros((num_slots,), dtype=jnp.int32)
      .at[seg_sorted]
      .add(active_slot.astype(jnp.int32))
  )
  if spec.is_direct_loss:
    min_val, max_val = jnp.int32(-2147483648), jnp.int32(2147483647)
    seg_max_exp = (
        jnp.full((num_slots,), min_val, dtype=jnp.int32)
        .at[seg_sorted]
        .max(jnp.where(active_slot, slot_exp, min_val))
    )
    seg_min_exp = (
        jnp.full((num_slots,), max_val, dtype=jnp.int32)
        .at[seg_sorted]
        .min(jnp.where(active_slot, slot_exp, max_val))
    )
    spread_exp = seg_max_exp.astype(jnp.float32) - seg_min_exp.astype(
        jnp.float32
    )
    extra_bits = jnp.float32(0.0)
  else:
    seg_max_exp = (
        jnp.zeros((num_slots,), dtype=jnp.int32)
        .at[seg_sorted]
        .max(jnp.where(active_slot, slot_exp, jnp.int32(0)))
    )
    spread_exp = seg_max_exp.astype(jnp.float32)
    extra_bits = jnp.float32(math.log2(max(1, num_classes)))
  spread_bits = (
      jnp.log2(jnp.maximum(seg_cnt, 1).astype(jnp.float32))
      + spread_exp * jnp.float32(math.log2(prime))
      + extra_bits
  )
  spread_exceeds = (seg_cnt > 0) & (spread_bits >= jnp.float32(123.0))

  # Require all eight CRT primes to be valid (no example denominator vanishing
  # mod any CRT prime) so the full M > 2**123 modulus bound holds.
  seg_zero = (
      jnp.all(~seg_bad, axis=1)
      & ~spread_exceeds
      & jnp.all(seg_mod == 0, axis=1)
  )

  slot_survives_sorted = (sorted_kind == 3) | (
      active_slot & ~seg_zero[seg_sorted]
  )
  slot_survives = (
      jnp.zeros((num_slots,), dtype=jnp.bool_)
      .at[perm]
      .set(slot_survives_sorted)
  )
  row_survives = slot_survives[:num_rows] | slot_survives[num_rows:]
  return groups_from_touch(active & row_survives[None, :])


@dataclasses.dataclass(frozen=True)
class SquareGroupSpec:
  """Static spec for `_square_groups_kernel` (hashable for `@jax.jit`)."""

  prime: int
  num_params: int
  width: int
  is_direct_loss: bool
  num_rows: int
  has_skip: bool
  max_entries: int = dataclasses.field(
      default_factory=lambda: _MAX_FULL_ENTRIES
  )


GroupSpec = TrivialGroupSpec | AffineGroupSpec | SquareGroupSpec


class SquareUnitArrays(NamedTuple):
  """Stacked `(width, num_rows, ...)` hidden tensors for square grouping."""

  h_center_unit: jax.Array
  h_center_val: jax.Array
  h_coeff_unit: jax.Array
  h_coeff_val: jax.Array
  v_center_unit: jax.Array
  v_center_val: jax.Array
  v_coord_id: jax.Array
  v_coeff_unit: jax.Array
  v_coeff_val: jax.Array


class SquareGroupArrays(NamedTuple):
  """Primal tensors for on-device two-layer square-network grouping."""

  center_unit: jax.Array
  center_val: jax.Array
  bias_unit: jax.Array
  bias_val: jax.Array
  units: SquareUnitArrays
  row_reduced: jax.Array
  skip_center_unit: jax.Array | None = None
  skip_center_val: jax.Array | None = None
  skip_coeff_unit: jax.Array | None = None
  skip_coeff_val: jax.Array | None = None


@functools.partial(jax.jit, static_argnums=(0,))
def _square_groups_kernel(
    spec: SquareGroupSpec,
    param_log_radii: jax.Array,
    arrays: SquareGroupArrays,
) -> jax.Array:
  """JIT-cached on-device two-layer square-network grouping kernel."""
  prime, num_params, width = spec.prime, spec.num_params, spec.width
  num_rows, is_direct, has_skip = (
      spec.num_rows,
      spec.is_direct_loss,
      spec.has_skip,
  )
  res_unit, res_val = arrays.center_unit, arrays.center_val
  res_nz = res_unit != 0
  res_val_fits = _fits_int32(res_val)
  res_val_clamped = jnp.where(res_val_fits, res_val, 0).astype(jnp.int32)
  delta_pair = _pair_neg_int32(res_val_clamped, res_nz & res_val_fits)
  row_bad = (res_nz & ~res_val_fits) | arrays.row_reduced

  bias_unit, bias_val = arrays.bias_unit, arrays.bias_val
  bias_nz = bias_unit != 0
  bias_val_fits = _fits_int32(bias_val)
  bias_val_clamped = jnp.where(bias_val_fits, bias_val, 0).astype(jnp.int32)
  bias_pair = _pair_neg_int32(bias_val_clamped, bias_nz & bias_val_fits)
  if not is_direct:
    row_bad = row_bad | (bias_nz & ~bias_val_fits)

  log_r = param_log_radii
  log_r_scaled, log_r_finite, log_r_neginf, log_r_bad = _scale_log_radius(log_r)
  is_vert = _movement.is_vertex(log_r)
  full_nonpoint_sup = jnp.zeros((num_params, num_rows), dtype=jnp.bool_)

  v_two = 1 if prime == 2 else 0
  neg_v_two_pair = _pair_from_float(
      jnp.full((num_rows,), -float(v_two), dtype=jnp.float32)
  )
  chunk_step = _chunk_step_limit(
      max(1, width * num_rows), num_params, spec.max_entries
  )
  param_arange = jnp.arange(num_params, dtype=jnp.int32)[:, None]

  def _eval_unit(
      hc_u, hc_v, hx_u, hx_v, vc_u, vc_v, v_cid, v_coeff_u, v_coeff_v
  ):
    hc_nz = hc_u != 0
    vc_nz = vc_u != 0
    hc_in = _in_int_range(hc_v, -_COEFF_SQ_LIMIT, _COEFF_SQ_LIMIT)
    vc_in = _in_int_range(vc_v, -_COEFF_SQ_LIMIT, _COEFF_SQ_LIMIT)
    u_row_bad = (hc_nz & ~hc_in) | (vc_nz & ~vc_in)
    qh_pair = _pair_neg_int32(jnp.where(hc_in, hc_v, 0), hc_nz & hc_in)
    q2h_pair = _pair_add(qh_pair, neg_v_two_pair) if v_two else qh_pair

    hx_nz = hx_u != 0
    h_rad_pair = _pair_neg_inf((num_rows,))
    nonpoint_h_chunks: list[jax.Array] = []
    for start in range(0, num_params, chunk_step):
      end = min(start + chunk_step, num_params)
      nz_c = hx_nz[:, start:end]
      hv_c = hx_v[:, start:end]
      c_in_c = _in_int_range(hv_c, -_COEFF_SQ_LIMIT, _COEFF_SQ_LIMIT)
      np_c = nz_c & ~log_r_neginf[None, start:end]
      u_row_bad = u_row_bad | jnp.any(
          np_c & (log_r_bad[None, start:end] | ~c_in_c), axis=1
      )
      nonpoint_h_chunks.append(np_c.T)
      m_c = nz_c & log_r_finite[None, start:end] & c_in_c
      c_pair = pair_sub_int32(
          log_r_scaled[None, start:end], jnp.where(c_in_c, hv_c, 0), m_c
      )
      h_rad_pair = _pair_max2(h_rad_pair, _pair_max_axis(c_pair, axis=1))
    u_nonpoint_sup = jnp.concatenate(nonpoint_h_chunks, axis=0)
    h_rad_fin = jnp.isfinite(h_rad_pair[0])
    h_rad_col = (h_rad_pair[0][:, None], h_rad_pair[1][:, None])
    act_h_chunks: list[jax.Array] = []
    for start in range(0, num_params, chunk_step):
      end = min(start + chunk_step, num_params)
      hv_c = hx_v[:, start:end]
      c_in_c = _in_int_range(hv_c, -_COEFF_SQ_LIMIT, _COEFF_SQ_LIMIT)
      m_c = hx_nz[:, start:end] & log_r_finite[None, start:end] & c_in_c
      c_pair = pair_sub_int32(
          log_r_scaled[None, start:end], jnp.where(c_in_c, hv_c, 0), m_c
      )
      act_h_chunks.append(
          (m_c & h_rad_fin[:, None] & _pair_eq(c_pair, h_rad_col)).T
      )
    act_h = jnp.concatenate(act_h_chunks, axis=0)
    cnt_h = jnp.sum(act_h, axis=0, dtype=jnp.int32)

    mh_pair = _pair_max2(qh_pair, h_rad_pair)
    t1_q = _pair_add(q2h_pair, h_rad_pair)
    t2_q = _two_sum_mul2(h_rad_pair)
    q_exp = _pair_max2(t1_q, t2_q)
    q_fin = jnp.isfinite(q_exp[0])
    has_d1 = q_fin & _pair_eq(t1_q, q_exp)
    has_d2 = q_fin & _pair_eq(t2_q, q_exp)

    qv_pair = _pair_neg_int32(jnp.where(vc_in, vc_v, 0), vc_nz & vc_in)
    v_c_in = _in_int_range(v_coeff_v, -_COEFF_SQ_LIMIT, _COEFF_SQ_LIMIT)
    v_nonpoint = (v_coeff_u != 0) & ~log_r_neginf[v_cid]
    u_row_bad = u_row_bad | (v_nonpoint & (log_r_bad[v_cid] | ~v_c_in))
    v_nz = (v_coeff_u != 0) & log_r_finite[v_cid] & v_c_in
    uv_pair = pair_sub_int32(
        log_r_scaled[v_cid], jnp.where(v_c_in, v_coeff_v, 0), v_nz
    )
    mv_pair = _pair_max2(qv_pair, uv_pair)

    t_dq = _pair_add(qv_pair, q_exp)
    t_c2 = _pair_add(_two_sum_mul2(qh_pair), uv_pair)
    t_rv, t_rv_inexact = two_sum_add_triple(uv_pair, q_exp)
    term_k = _pair_max2(_pair_max2(t_dq, t_c2), t_rv)

    mh_fin = jnp.isfinite(mh_pair[0])
    prod_norm, prod_inexact = two_sum_add_triple(
        mv_pair, _two_sum_mul2(mh_pair)
    )
    u_row_bad = u_row_bad | t_rv_inexact | prod_inexact
    # A factor norm max(center, log_r_j - c_j) is non-integral iff a parameter
    # term strictly attains it at a non-vertex log_r_j (c_j is integral). Exact
    # TwoSum equality keeps ties with the integral center integral while bitcast
    # is_vertex reads the stored log_r_j bits directly.
    h_attained_open = (cnt_h > 0) & ~jnp.any(act_h & is_vert[:, None], axis=0)
    interior_h = h_rad_fin & _pair_gt(h_rad_pair, qh_pair) & h_attained_open
    interior_v = (
        jnp.isfinite(uv_pair[0]) & _pair_gt(uv_pair, qv_pair) & ~is_vert[v_cid]
    )
    interior = mh_fin & (interior_h | interior_v)

    v_mask = param_arange == v_cid[None, :]
    u_nonpoint_sup = u_nonpoint_sup | (v_mask & v_nonpoint[None, :])
    return (
        u_row_bad,
        u_nonpoint_sup,
        act_h,
        cnt_h,
        has_d1,
        has_d2,
        t_dq,
        t_c2,
        t_rv,
        term_k,
        prod_norm,
        interior,
        v_mask,
    )

  (
      u_row_bads,
      u_nonpoint_sups,
      h_act_stack,
      h_cnt_stack,
      has_d1_stack,
      has_d2_stack,
      t_dq_stack,
      t_c2_stack,
      t_rv_stack,
      term_k_stack,
      prods_w_first,
      interior_w_first,
      v_mask_stack,
  ) = jax.vmap(_eval_unit)(*arrays.units)
  row_bad = row_bad | jnp.any(u_row_bads, axis=0)
  full_nonpoint_sup = full_nonpoint_sup | jnp.any(u_nonpoint_sups, axis=0)

  if has_skip:
    assert (
        arrays.skip_center_unit is not None
        and arrays.skip_center_val is not None
        and arrays.skip_coeff_unit is not None
        and arrays.skip_coeff_val is not None
    )
    lc_u, lc_v = arrays.skip_center_unit, arrays.skip_center_val
    lx_u, lx_v = arrays.skip_coeff_unit, arrays.skip_coeff_val
    lc_nz = lc_u != 0
    lc_in = _fits_int32(lc_v)
    row_bad = row_bad | (lc_nz & ~lc_in)
    ql_pair = _pair_neg_int32(jnp.where(lc_in, lc_v, 0), lc_nz & lc_in)
    lx_nz = lx_u != 0
    el_pair = _pair_neg_inf((num_rows,))
    nonpoint_l_chunks: list[jax.Array] = []
    for start in range(0, num_params, chunk_step):
      end = min(start + chunk_step, num_params)
      nz_c = lx_nz[:, start:end]
      lv_c = lx_v[:, start:end]
      c_in_c = _in_int_range(lv_c, -_COEFF_VAL_LIMIT, _COEFF_VAL_LIMIT)
      np_c = nz_c & ~log_r_neginf[None, start:end]
      row_bad = row_bad | jnp.any(
          np_c & (log_r_bad[None, start:end] | ~c_in_c), axis=1
      )
      nonpoint_l_chunks.append(np_c.T)
      m_c = nz_c & log_r_finite[None, start:end] & c_in_c
      c_pair = pair_sub_int32(
          log_r_scaled[None, start:end], jnp.where(c_in_c, lv_c, 0), m_c
      )
      el_pair = _pair_max2(el_pair, _pair_max_axis(c_pair, axis=1))
    full_nonpoint_sup = full_nonpoint_sup | jnp.concatenate(
        nonpoint_l_chunks, axis=0
    )
    el_fin = jnp.isfinite(el_pair[0])
    el_col = (el_pair[0][:, None], el_pair[1][:, None])
    act_l_chunks: list[jax.Array] = []
    for start in range(0, num_params, chunk_step):
      end = min(start + chunk_step, num_params)
      lv_c = lx_v[:, start:end]
      c_in_c = _in_int_range(lv_c, -_COEFF_VAL_LIMIT, _COEFF_VAL_LIMIT)
      m_c = lx_nz[:, start:end] & log_r_finite[None, start:end] & c_in_c
      c_pair = pair_sub_int32(
          log_r_scaled[None, start:end], jnp.where(c_in_c, lv_c, 0), m_c
      )
      act_l_chunks.append((m_c & el_fin[:, None] & _pair_eq(c_pair, el_col)).T)
    act_l = jnp.concatenate(act_l_chunks, axis=0)
    cnt_l = jnp.sum(act_l, axis=0, dtype=jnp.int32)
    ml_pair = _pair_max2(ql_pair, el_pair)
  else:
    el_pair = _pair_neg_inf((num_rows,))
    act_l = jnp.zeros((num_params, num_rows), dtype=jnp.bool_)
    cnt_l = jnp.zeros((num_rows,), dtype=jnp.int32)
    ml_pair = _pair_neg_inf((num_rows,))

  if not is_direct:
    ml_pair = _pair_max2(ml_pair, bias_pair)

  el_3 = _as_triple(el_pair)
  terms_w_first = (
      jnp.concatenate([term_k_stack[0], el_3[0][None, :]], axis=0),
      jnp.concatenate([term_k_stack[1], el_3[1][None, :]], axis=0),
      jnp.concatenate([term_k_stack[2], el_3[2][None, :]], axis=0),
  )
  r_exp = _pair_max_axis(terms_w_first, axis=0)
  germ_exp = r_exp if is_direct else _pair_max2(delta_pair, r_exp)
  germ_fin = jnp.isfinite(germ_exp[0])
  germ_row = (germ_exp[0][None, :], germ_exp[1][None, :], germ_exp[2][None, :])

  h_nonempty = h_cnt_stack > 0
  att_dq = germ_fin[None, :] & h_nonempty & _pair_eq(t_dq_stack, germ_row)
  att_c2 = germ_fin[None, :] & _pair_eq(t_c2_stack, germ_row)
  att_rv = germ_fin[None, :] & h_nonempty & _pair_eq(t_rv_stack, germ_row)
  unit_att = att_dq | att_c2 | att_rv

  att_l = germ_fin & (cnt_l > 0) & _pair_eq(el_pair, germ_exp)
  att_const = (not is_direct) & germ_fin & _pair_eq(delta_pair, germ_exp)

  num_unit_att = jnp.sum(unit_att.astype(jnp.int32), axis=0)
  non_unit_att = att_l | att_const

  other_att = non_unit_att[None, :] | (
      (num_unit_att[None, :] - unit_att.astype(jnp.int32)) > 0
  )
  v_act = v_mask_stack & (att_c2 | att_rv)[:, None, :]
  h_act = h_act_stack & (att_dq | att_rv)[:, None, :]
  active = jnp.any(v_act | h_act, axis=0)

  v_const = v_act & (~att_dq & ~other_att)[:, None, :]
  single_deg = has_d1_stack != has_d2_stack
  h_const = (
      h_act
      & (~att_c2 & ~other_att & (h_cnt_stack == 1) & single_deg)[:, None, :]
  )
  const_weight = jnp.any(v_const | h_const, axis=0)

  if has_skip:
    l_act = act_l & att_l[None, :]
    active = active | l_act
    l_const = l_act & ((num_unit_att == 0) & ~att_const & (cnt_l == 1))[None, :]
    const_weight = const_weight | l_const

  varying = active & ~const_weight

  at_cusp = (
      (germ_fin & _pair_eq(delta_pair, germ_exp))
      if is_direct
      else jnp.zeros((num_rows,), dtype=jnp.bool_)
  )

  prods_stack = (
      prods_w_first[0].T,
      prods_w_first[1].T,
      prods_w_first[2].T,
  )
  max_prod = _pair_max_axis(prods_stack, axis=1)
  max_prod_fin = jnp.isfinite(max_prod[0])
  max_prod_col = (
      max_prod[0][:, None],
      max_prod[1][:, None],
      max_prod[2][:, None],
  )
  prod_tied = max_prod_fin[:, None] & _pair_eq(prods_stack, max_prod_col)
  prod_wins_over_skip = max_prod_fin & _pair_gt(max_prod, ml_pair)
  unique_prod_winner = jnp.sum(prod_tied, axis=1, dtype=jnp.int32) == 1
  winner_k = jnp.argmax(prod_tied.astype(jnp.int32), axis=1)
  interior_stack = interior_w_first.T
  winner_interior = jnp.take_along_axis(
      interior_stack, winner_k[:, None], axis=1
  )[:, 0]

  can_prod_split = (
      ~row_bad
      & ~at_cusp
      & prod_wins_over_skip
      & unique_prod_winner
      & _pair_eq(max_prod, germ_exp)
      & ((not is_direct) | winner_interior)
  )

  win_idx = jnp.broadcast_to(winner_k[None, None, :], (1, num_params, num_rows))
  win_v_mask = jnp.take_along_axis(v_mask_stack, win_idx, axis=0)[0]

  if is_direct:
    all_open = ~jnp.any(active & is_vert[:, None], axis=0)
  else:
    all_open = jnp.broadcast_to(~jnp.any(is_vert), (num_rows,))
  can_open_split = ~row_bad & ~at_cusp & ~can_prod_split & all_open

  base_active = jnp.where(row_bad[None, :], full_nonpoint_sup, active)
  col0 = jnp.where(
      can_prod_split[None, :],
      base_active & ~win_v_mask,
      jnp.where(can_open_split[None, :], varying, base_active),
  )
  col1 = jnp.where(can_prod_split[None, :], base_active & win_v_mask, False)
  return groups_from_touch(jnp.concatenate([col0, col1], axis=1))


# ----------------------------------------------------------------------------
# Entry points for primal extraction inside `jax.linearize` and post-linearize
# JIT-cached grouping evaluation.


@functools.partial(
    jax.tree_util.register_dataclass,
    data_fields=('arrays', 'consts_ok'),
    meta_fields=('spec',),
)
@dataclasses.dataclass(frozen=True)
class ExtractedGroupInputs:
  """PyTree carrier for primal grouping tensors out of `jax.linearize`."""

  spec: GroupSpec
  arrays: AffineGroupArrays | SquareGroupArrays | None
  consts_ok: jax.Array | None = None


def extract_group_inputs(
    graph: CapturedGraph, record: _array.LossRecord
) -> ExtractedGroupInputs | None:
  """Extracts primal affine or square-network grouping tensors for a loss."""
  prime = int(record.prime)
  # Maximum prime supported by the int32 modular-arithmetic grouping kernel.
  if prime > jnp.iinfo(jnp.int32).max:
    return None
  if isinstance(record, _array.DirectLossRecord):
    is_direct_loss, target = True, record.residual
    num_rows = int(target.size)
    num_classes, batch_size = 1, num_rows
    labels = jnp.zeros((batch_size,), dtype=jnp.int32)
    temp_is_one = True
  elif isinstance(record, _array.SoftmaxCrossEntropyRecord):
    if isinstance(record.labels, jax.core.Tracer):
      tid = _tracer_trace_id(record.labels)
      if tid in graph.param_traces or tid not in graph.allowed_traces:
        return None
    is_direct_loss, target = False, record.outputs
    num_classes = int(target.shape[-1])
    batch_size = int(target.size) // num_classes
    num_rows = batch_size * num_classes
    labels = record.labels.reshape(batch_size)
    temp_is_one = fractions.Fraction(record.temperature) == 1
  else:
    return None

  expr = graph.nodes.get(_parray_key(target))
  if expr is None or expr is _UNKNOWN_EXPR:
    return None

  aff = _as_dense_affine(expr)
  if aff is not None:
    ok, consts_ok = _check_expr_consts_exact(aff)
    if not ok:
      return None
    num_params = int(aff.num_params)
    if num_rows == 0 or num_params == 0:
      return ExtractedGroupInputs(
          spec=TrivialGroupSpec(num_params=num_params),
          arrays=None,
          consts_ok=consts_ok,
      )
    row_reduced_raw = graph.reduced.get(_parray_key(target))
    row_reduced = (
        jnp.zeros((num_rows,), dtype=jnp.bool_)
        if row_reduced_raw is None
        else row_reduced_raw.reshape(num_rows)
    )
    return ExtractedGroupInputs(
        spec=AffineGroupSpec(
            prime=prime,
            num_params=num_params,
            is_direct_loss=is_direct_loss,
            num_rows=num_rows,
            num_classes=num_classes,
            batch_size=batch_size,
            temp_is_one=temp_is_one,
        ),
        arrays=AffineGroupArrays(
            center_unit=target.unit.reshape(num_rows),
            center_val=target.valuation.reshape(num_rows),
            labels=labels,
            coeff_unit=aff.coeff_unit.reshape(num_rows, num_params),
            coeff_val=aff.coeff_val.reshape(num_rows, num_params),
            bias_log_radius=aff.bias.log_radius.reshape(num_rows),
            target_log_radius=target.log_radius.reshape(num_rows),
            row_reduced=row_reduced,
        ),
        consts_ok=consts_ok,
    )

  if isinstance(expr, _StackedSingleSquare):
    target = expr.output
    expr = expr.square

  if isinstance(expr, _SquareExpr):
    ok, consts_ok = _check_expr_consts_exact(expr)
    if not ok:
      return None
    num_params = int(expr.num_params)
    width = len(expr.units)
    sq_rows = int(target.size)
    if sq_rows == 0 or num_params == 0:
      return ExtractedGroupInputs(
          spec=TrivialGroupSpec(num_params=num_params),
          arrays=None,
          consts_ok=consts_ok,
      )
    has_skip = bool(np.any(expr.linear.support))
    unit_fields = tuple(
        jnp.stack(col, axis=0)
        for col in zip(*(
            (
                h_val.unit.reshape(sq_rows),
                h_val.valuation.reshape(sq_rows),
                h_dn.coeff_unit.reshape(sq_rows, num_params),
                h_dn.coeff_val.reshape(sq_rows, num_params),
                v_val.unit.reshape(sq_rows),
                v_val.valuation.reshape(sq_rows),
                jnp.asarray(v_sp.coord_id.reshape(sq_rows), dtype=jnp.int32),
                v_sp.coeff_unit.reshape(sq_rows),
                v_sp.coeff_val.reshape(sq_rows),
            )
            for v_sp, h_dn, h_val, v_val in expr.units
        ))
    )
    skip_kwargs: dict[str, jax.Array | None] = {}
    if has_skip:
      skip_kwargs = dict(
          skip_center_unit=expr.linear_value.unit.reshape(sq_rows),
          skip_center_val=expr.linear_value.valuation.reshape(sq_rows),
          skip_coeff_unit=expr.linear.coeff_unit.reshape(sq_rows, num_params),
          skip_coeff_val=expr.linear.coeff_val.reshape(sq_rows, num_params),
      )
    row_reduced_raw = graph.reduced.get(_parray_key(target))
    row_reduced = (
        jnp.zeros((sq_rows,), dtype=jnp.bool_)
        if row_reduced_raw is None
        else row_reduced_raw.reshape(sq_rows)
    )
    return ExtractedGroupInputs(
        spec=SquareGroupSpec(
            prime=prime,
            num_params=num_params,
            width=width,
            is_direct_loss=is_direct_loss,
            num_rows=sq_rows,
            has_skip=has_skip,
        ),
        arrays=SquareGroupArrays(
            center_unit=target.unit.reshape(sq_rows),
            center_val=target.valuation.reshape(sq_rows),
            bias_unit=expr.linear.bias.unit.reshape(sq_rows),
            bias_val=expr.linear.bias.valuation.reshape(sq_rows),
            units=SquareUnitArrays(*unit_fields),
            row_reduced=row_reduced,
            **skip_kwargs,
        ),
        consts_ok=consts_ok,
    )

  return None


def extracted_consts_exact_ok(
    extracted: ExtractedGroupInputs | None,
    log_radii: Sequence[jax.Array] = (),
    *,
    two_sum: Callable[[jax.Array, jax.Array], _TwoSumPair] | None = None,
) -> jax.Array | None:
  """Returns dynamic flag checking `-inf`-radius constants and IEEE `TwoSum`."""
  if extracted is None:
    return None
  seed = next(
      (log_r.reshape(-1)[0] for log_r in log_radii if log_r.size > 0),
      jnp.asarray(1.0, dtype=_array.LOG_RADIUS_DTYPE),
  )
  ok = _twosum_canary(seed, two_sum_finite if two_sum is None else two_sum)
  if extracted.consts_ok is not None:
    ok = jax.lax.stop_gradient(extracted.consts_ok) & ok
  return ok


def coupled_groups_from_extracted(
    extracted: ExtractedGroupInputs | None,
    log_radii: Sequence[jax.Array],
) -> jax.Array | None:
  """Evaluates coupled groups on plain primals outside `jax.linearize`."""
  if extracted is None:
    return None
  if isinstance(extracted.spec, TrivialGroupSpec):
    return jnp.arange(extracted.spec.num_params, dtype=jnp.int32)
  assert extracted.arrays is not None
  param_log_radii = jax.lax.stop_gradient(
      jnp.concatenate([log_r.reshape(-1) for log_r in log_radii], axis=0)
  )
  arrays = jax.tree_util.tree_map(jax.lax.stop_gradient, extracted.arrays)
  if isinstance(extracted.spec, AffineGroupSpec):
    assert isinstance(arrays, AffineGroupArrays)
    return _affine_groups_kernel(extracted.spec, param_log_radii, arrays)
  if isinstance(extracted.spec, SquareGroupSpec):
    assert isinstance(arrays, SquareGroupArrays)
    return _square_groups_kernel(extracted.spec, param_log_radii, arrays)
  return None
