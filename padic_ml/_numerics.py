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

"""Finite-width array helpers for signed base-p integers and tie maxima.

PArray-free jax.Array primitives shared across padic_ml: overflow-safe base-p
integer arithmetic, and one-sided maxima for forward-mode differentiation
(Jacobian-vector products, or JVPs, which propagate a value and its
directional derivative).
"""

import functools

import jax
import jax.numpy as jnp


def mask_nan(mask: jax.Array, x: jax.Array) -> jax.Array:
  """Masks entries with NaN without tripping `jax.debug_nans(True)`.

  Args:
    mask: Boolean array selecting entries to replace with NaN.
    x: Float array of values to preserve where `mask` is False.

  Returns:
    Array with NaN where `mask` is True and `x` elsewhere.
  """
  shape = jnp.broadcast_shapes(mask.shape, x.shape)
  # jnp.where evaluates both branches before masking, so allocating the NaN
  # array under jax.debug_nans(False) avoids a false FloatingPointError when
  # mask is all False.
  with jax.debug_nans(False):
    nan_values = jnp.full(shape, jnp.nan, dtype=x.dtype)
  return jnp.where(mask, nan_values, x)


@functools.partial(jax.custom_jvp, nondiff_argnums=(1,))
def one_sided_max_reduce(
    x: jax.Array, axis: int | tuple[int, ...] | None = None
) -> jax.Array:
  """`jnp.max` over `axis`, taking the largest derivative across ties.

  At a tie, max(x) has a corner with different slopes in opposite directions:
  moving along dx for small t > 0 changes max(x + t * dx) at the one-sided rate
  max(dx) over the tied entries (whereas `jnp.max` averages them).

  Because max(dx) is not linear in dx, reverse-mode transforms (`jax.grad`,
  `jax.vjp`, `jax.jacrev`, and `jax.hessian` via `jax.jacrev`) raise
  `NotImplementedError`; forward-mode `jax.jacfwd` gives per-coordinate
  one-sided slopes.

  Non-finite inputs: any NaN gives NaN; all -inf gives -inf with tangent 0;
  +inf entries tie with each other.

  Args:
    x: Float array of candidates.
    axis: Axis or axes to reduce over, or None to reduce over all axes.

  Returns:
    `jnp.max(x, axis=axis)` with the one-sided tie derivative rule attached.
  """
  return jnp.max(x, axis=axis)


@one_sided_max_reduce.defjvp
def _one_sided_max_reduce_jvp(axis, primals, tangents):
  """Forward-mode JVP rule for `one_sided_max_reduce`."""
  (x,), (dx,) = primals, tangents
  top = jnp.max(x, axis=axis, keepdims=True)
  tied = x == top
  tangent = jnp.max(jnp.where(tied, dx, jnp.full_like(dx, -jnp.inf)), axis=axis)
  top = jnp.squeeze(top, axis=axis)
  tangent = jnp.where(jnp.isneginf(top), jnp.zeros_like(tangent), tangent)
  # Reuse top (already NaN where jnp.isnan(top)) rather than jnp.nan, which
  # jnp.where evaluates before masking and would trip jax.debug_nans(True).
  tangent = jnp.where(jnp.isnan(top), top, tangent)
  return top, tangent


def one_sided_max(*xs: jax.Array) -> jax.Array:
  """Elementwise maximum of `xs` with the one-sided tangent rule at ties.

  Stacks all operands into a single `one_sided_max_reduce` pass so every
  candidate is compared directly against the overall maximum.

  Args:
    *xs: One or more broadcast-compatible float arrays.

  Returns:
    The elementwise maximum of `xs`.

  Raises:
    ValueError: If no arguments are given.
  """
  if not xs:
    raise ValueError('one_sided_max requires at least one argument.')
  return one_sided_max_reduce(jnp.stack(jnp.broadcast_arrays(*xs), axis=0), 0)


@functools.cache
def max_digits(p: int, dtype: jnp.dtype) -> tuple[int, int]:
  """Returns `(digits, bound)` for base p in a signed integer dtype.

  Computes the largest integer K >= 0 with B = p**K - 1 <= iinfo(dtype).max.
  For signed integers, |iinfo(dtype).min| = iinfo(dtype).max + 1, so K also
  bounds the p-adic valuation of every nonzero value in `dtype`. Returns (0, 0)
  when p - 1 > iinfo(dtype).max.

  Args:
    p: Prime base >= 2.
    dtype: Resolved signed integer `jnp.dtype`.

  Returns:
    `(digits, bound)` with bound = p**digits - 1.
  """
  # Python int arithmetic avoids fixed-width overflow and float log rounding.
  limit = abs(int(jnp.iinfo(dtype).min))
  digits, modulus = 0, 1
  while modulus * p <= limit:
    digits += 1
    modulus *= p
  return digits, modulus - 1


def decompose_int(x: jax.Array, p: int) -> tuple[jax.Array, jax.Array]:
  """Factors signed integer array `x` into canonical `(unit, valuation)`.

  Divides out p**s for descending powers of two from the largest power of p
  fitting in `x.dtype` down to 1, reaching every representable valuation in
  at most log2(K) + 1 steps (where K is the maximum valuation in `x.dtype`)
  without leaving `x.dtype`.

  Args:
    x: Signed integer array to decompose.
    p: Prime base >= 2.

  Returns:
    Tuple `(unit, valuation)` in `x.dtype`, with `(0, 0)` where `x == 0`.
  """
  is_zero = x == 0
  # Zero is divisible by every power of p and would accumulate the full
  # valuation; replacing it by 1 keeps those entries inert until the final mask.
  # Divide signed values directly: abs(minimum signed integer) overflows.
  curr_x = jnp.where(is_zero, 1, x)
  val = jnp.zeros_like(x)

  max_v, _ = max_digits(p, x.dtype)
  step = 1 << (max_v.bit_length() - 1) if max_v else 0
  # For odd p, p**step <= p**max_v <= iinfo.max. For p = 2, max_v = bits - 1 is
  # never a power of two, so step <= bits // 2 and 2**step <= iinfo.max as well.
  assert p**step <= jnp.iinfo(x.dtype).max, (p, step, x.dtype)
  while step:
    p_step = p**step
    divisible = (curr_x % p_step) == 0
    curr_x = jnp.where(divisible, curr_x // p_step, curr_x)
    val = jnp.where(divisible, val + step, val)
    step >>= 1

  # Division preserves the sign; canonicalize zeros to (unit=0, valuation=0).
  unit = jnp.where(is_zero, 0, curr_x)
  valuation = jnp.where(is_zero, 0, val)
  return unit, valuation


def mod_reduce(x: jax.Array, p: int, bound: int) -> jax.Array:
  """Returns `x` modulo p**K in [0, bound], where bound = p**K - 1."""
  # p**K itself exceeds iinfo(dtype).max at p = 2, so reduce modulo p**(K - 1)
  # and recombine with n % p.
  p_to_k_minus_1 = bound // p + 1
  # -x overflows at iinfo.min; ~x = -1 - x >= 0 always fits.
  n = jnp.where(x >= 0, x, ~x)
  res = ((n // p) % p_to_k_minus_1) * p + n % p
  # x = -1 - ~x == -1 - res == bound - res (mod p**K).
  return jnp.where(x >= 0, res, bound - res)


def mod_add(a: jax.Array, b: jax.Array, bound: jax.Array) -> jax.Array:
  """Returns (a + b) mod (bound + 1) in `a.dtype` for `a`, `b` in [0, bound]."""
  # Compare against bound - b because a + b and bound + 1 can exceed
  # iinfo(dtype).max.
  room = bound - b
  return jnp.where(a > room, (a - room) - 1, a + b)


def mod_multiply(
    a: jax.Array, b: jax.Array, p: int, digits: int, bound: int
) -> jax.Array:
  """Returns (a * b) mod p**digits in `a.dtype` for `a`, `b` in [0, bound]."""
  bound_arr = jnp.asarray(bound, a.dtype)
  if digits == 1:
    # When K == 1, p**2 - 1 exceeds iinfo(dtype).max, so a one-digit product
    # a * b can overflow. Double-and-add stays in [0, bound].
    product = jnp.zeros_like(a)
    doubled, rest = a, b
    for _ in range(jnp.iinfo(a.dtype).bits - 1):
      product = jnp.where(
          (rest & 1) != 0, mod_add(product, doubled, bound_arr), product
      )
      doubled = mod_add(doubled, doubled, bound_arr)
      rest = rest >> 1
    return product

  # Split at p**m (m = K // 2) so each partial product fits in [0, bound].
  m = digits // 2
  p_to_m = p**m
  p_to_k_minus_m = p ** (digits - m)
  a0, a1 = a % p_to_m, a // p_to_m
  b0, b1 = b % p_to_m, b // p_to_m
  term0 = a0 * b0
  term1 = ((a0 * b1) % p_to_k_minus_m) * p_to_m
  term2 = ((a1 * b0) % p_to_k_minus_m) * p_to_m
  result = mod_add(mod_add(term0, term1, bound_arr), term2, bound_arr)
  if digits % 2 == 1:
    # For even K, 2m == K, so a1 * b1 * p**(2m) is 0 mod p**K. For odd K >= 3,
    # 2m == K - 1 and (a1 % p) * (b1 % p) < p**2 <= p**(K - 1) <= bound.
    term3 = (((a1 % p) * (b1 % p)) % p) * (p ** (digits - 1))
    result = mod_add(result, term3, bound_arr)
  return result


def multiply_units(
    u1: jax.Array, u2: jax.Array, p: int
) -> tuple[jax.Array, jax.Array]:
  """Multiplies units in [-B, B], reducing modulo p**K when |u1 * u2| > B."""
  u1, u2 = jnp.broadcast_arrays(u1, u2)
  digits, bound = max_digits(p, u1.dtype)
  if digits == 0:
    raise ValueError(f'No base-{p} digit fits in {u1.dtype}.')
  # Test |u1 * u2| <= bound via division so u1 * u2 cannot overflow the dtype.
  abs_u2 = jnp.where(u2 == 0, 1, jnp.abs(u2))
  within_bound = (u1 == 0) | (u2 == 0) | (jnp.abs(u1) <= bound // abs_u2)
  # Shift negative units into [0, bound] via u + p**K = (u + bound) + 1
  # because p**K = bound + 1 can exceed iinfo(dtype).max (e.g. p = 2).
  res1 = jnp.where(u1 < 0, (u1 + bound) + 1, u1)
  res2 = jnp.where(u2 < 0, (u2 + bound) + 1, u2)
  unit = jnp.where(
      within_bound, u1 * u2, mod_multiply(res1, res2, p, digits, bound)
  )
  return unit, ~within_bound
