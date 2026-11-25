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

"""Functional arithmetic operations for PArray (Berkovich disk algebra)."""

import math

import jax
import jax.numpy as jnp
import jaxtyping as jt
from padic_ml import _array
from padic_ml import _numerics

IntOperand = _array.IntOperand
PArray = _array.PArray
typed = _array.typed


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


@typed
def add(
    a: jt.Shaped[PArray, '*#N'],
    b: jt.Shaped[PArray, '*#N'] | IntOperand['*#N'],
) -> jt.Shaped[PArray, '*N']:
  """Translates the center of a Berkovich disk."""

  if isinstance(b, PArray):
    if a.p != b.p:
      raise ValueError(
          f'Addition between PArrays with different primes {a.p} and {b.p} is'
          ' not supported.'
      )
    if ispadic(b):
      return add(a, b.center)
    elif ispadic(a):
      return add(b, a.center)
    else:
      raise NotImplementedError(
          'Addition between two PArrays with positive radii is not supported'
          ' outside computation graphs.'
      )

  return _array.array(a.center + b, log_radius=a.log_radius, p=a.p)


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


@typed
def multiply(
    a: jt.Shaped[PArray, '*#N'],
    b: jt.Shaped[PArray, '*#N'] | IntOperand['*#N'],
) -> jt.Shaped[PArray, '*N']:
  """Multiplies two Berkovich disks on the affine line over Q_p.

  Computes D(c_1, r_1) * D(c_2, r_2) = D(c_1 c_2, max(|c_1|_p r_2, |c_2|_p r_1,
  r_1 r_2)). Unit products in [-B, B] (see `pinfo`) are exact; larger ones are
  reduced modulo p**K and `log_radius` widens to at least -(valuation + K) in a
  single `one_sided_max` pass so the disk still contains the exact product. If a
  nonzero product's valuation leaves the integer dtype, `log_radius` is NaN.

  A Python int `b` takes the dtype of `a`, as a weakly typed scalar does in JAX.

  Raises:
    OverflowError: If a Python int `b` does not fit in the dtype of `a`.
    ValueError: If `a` and `b` have different prime bases.
  """
  if isinstance(b, int):
    b = jnp.asarray(b, dtype=a.dtype)
  b = _array.asarray(b, p=a.p)
  dtype = jnp.result_type(a.unit, b.unit)
  float_dtype = a.log_radius.dtype
  u1, u2, v1, v2 = (
      x.astype(dtype) for x in (a.unit, b.unit, a.valuation, b.valuation)
  )
  info = _array.pinfo(a.p, dtype)
  iinfo = jnp.iinfo(dtype)

  unit, reduced = _numerics.multiply_units(u1, u2, a.p)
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
  return PArray(
      unit=unit,
      valuation=valuation,
      log_radius=log_radius,
      p=a.p,
  )


@typed
def negative(a: jt.Shaped[PArray, '*N']) -> jt.Shaped[PArray, '*N']:
  """Negation on Berkovich disk."""
  return multiply(a, -1)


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

  base = PArray(
      unit=a.unit,
      valuation=a.valuation,
      log_radius=jnp.full_like(a.log_radius, -jnp.inf),
      p=a.p,
  )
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

  return PArray(
      unit=center.unit,
      valuation=center.valuation,
      log_radius=log_radius,
      p=a.p,
  )


@typed
def subtract(
    a: jt.Shaped[PArray, '*#N'],
    b: jt.Shaped[PArray, '*#N'] | IntOperand['*#N'],
) -> jt.Shaped[PArray, '*N']:
  """Subtraction on Berkovich disk."""
  return add(a, -b)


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
