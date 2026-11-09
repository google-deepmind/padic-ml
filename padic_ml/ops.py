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

import functools
import math

import jax
import jax.numpy as jnp
import jaxtyping as jt
from padic_ml import _array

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
  p_float = jnp.asarray(x.p, dtype=float_dtype)
  center_norm = jnp.where(
      x.unit == 0,
      jnp.asarray(0.0, dtype=float_dtype),
      p_float ** (-x.valuation.astype(float_dtype)),
  )
  radius = jnp.where(
      jnp.isneginf(x.log_radius),
      jnp.asarray(0.0, dtype=float_dtype),
      p_float**x.log_radius,
  )
  return jnp.maximum(center_norm, radius)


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


@typed
def multiply(
    a: jt.Shaped[PArray, '*#N'],
    b: jt.Shaped[PArray, '*#N'] | IntOperand['*#N'],
) -> jt.Shaped[PArray, '*N']:
  """Multiplicativity of seminorms on the Berkovich line.

  A Python int `b` takes the dtype of `a`, as a weakly typed scalar does in
  JAX.

  Raises:
    OverflowError: If a Python int `b` does not fit in the dtype of `a`.
  """
  if isinstance(b, int):
    b = jnp.asarray(b, dtype=a.dtype)
  b = _array.asarray(b, p=a.p)
  new_unit = a.unit * b.unit
  new_valuation = jnp.where(new_unit == 0, 0, a.valuation + b.valuation)

  term_one = jnp.where(
      a.unit == 0,
      -jnp.inf,
      -a.valuation.astype(b.log_radius.dtype) + b.log_radius,
  )
  term_two = jnp.where(
      b.unit == 0,
      -jnp.inf,
      -b.valuation.astype(a.log_radius.dtype) + a.log_radius,
  )
  term_three = a.log_radius + b.log_radius

  new_log_radius = jnp.maximum(jnp.maximum(term_one, term_two), term_three)
  return PArray(
      unit=new_unit,
      valuation=new_valuation,
      log_radius=new_log_radius,
      p=a.p,
  )


@typed
def negative(a: jt.Shaped[PArray, '*N']) -> jt.Shaped[PArray, '*N']:
  """Negation on Berkovich disk."""
  return multiply(a, -1)


@typed
def power(a: jt.Shaped[PArray, '*N'], exponent: int) -> jt.Shaped[PArray, '*N']:
  """Integer power on the Berkovich line via binomial expansion."""

  new_unit = a.unit**exponent
  new_valuation = jnp.where(new_unit == 0, 0, a.valuation * exponent)

  terms_list = []
  for k in range(1, exponent + 1):
    comb, v_comb = math.comb(exponent, k), 0
    while comb % a.p == 0:
      comb //= a.p
      v_comb += 1
    is_zero_term = (a.unit == 0) & (k < exponent)
    v_term = v_comb + (exponent - k) * a.valuation
    term_log_radius = jnp.where(
        is_zero_term,
        -jnp.inf,
        -v_term.astype(a.log_radius.dtype) + k * a.log_radius,
    )
    terms_list.append(term_log_radius)

  terms_stacked = jnp.stack(terms_list, axis=0)
  new_log_radius = jnp.max(terms_stacked, axis=0)

  return PArray(
      unit=new_unit,
      valuation=new_valuation,
      log_radius=new_log_radius,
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


@functools.cache
def _max_valuation(p: int, dtype: jnp.dtype) -> int:
  """Maximum p-adic valuation representable by an integer dtype.

  The bound is set by the largest magnitude in range, which for a signed
  dtype is its minimum: -2**31 fits in int32 but 2**31 does not.

  Args:
    p: Prime base.
    dtype: Integer dtype whose range bounds the valuation.

  Returns:
    The largest v such that p**v or -p**v is representable in `dtype`.
  """
  limits = jnp.iinfo(dtype)
  v, n = 0, max(abs(limits.min), limits.max)
  # Integer division rather than math.log, which can round past a power of p.
  while n >= p:
    n //= p
    v += 1
  return v


@typed
def decompose(
    x: IntOperand['*N'],
    p: int,
) -> tuple[jt.Int[jt.Array, '*N'], jt.Int[jt.Array, '*N']]:
  """Decomposes an integer array into canonical (unit, valuation) pair.

  For each element, factors x = u * p^v such that p does not divide u
  (or u = 0, v = 0 if x = 0).

  Divides out p**s for s running over the powers of two from the largest one
  not above the maximum valuation max_v of the dtype down to 1, so every
  valuation in [0, max_v] is reached in at most log2(max_v) + 1 element-wise
  steps in the input dtype.

  Returns:
    (unit, valuation): unit tensor u in Z and int valuation tensor v in Z.
  """
  x_arr = jnp.asarray(x)
  is_zero = x_arr == 0
  # Zero is divisible by every power of p and would accumulate the full
  # valuation; replacing it by 1 keeps its lanes inert until the final mask.
  # Divide signed values directly: abs(minimum signed integer) overflows.
  curr_x = jnp.where(is_zero, 1, x_arr)
  val = jnp.zeros_like(x_arr)

  max_v = _max_valuation(p, x_arr.dtype)
  step = 1 << (max_v.bit_length() - 1) if max_v else 0
  # For odd p, p**step <= p**max_v fits by definition of max_v. For p = 2,
  # max_v = bits - 1 is never a power of two, so step <= bits / 2 and 2**step
  # fits as well.
  assert p**step <= jnp.iinfo(x_arr.dtype).max, (p, step, x_arr.dtype)
  while step:
    p_step = p**step
    divisible = (curr_x % p_step) == 0
    curr_x = jnp.where(divisible, curr_x // p_step, curr_x)
    val = jnp.where(divisible, val + step, val)
    step >>= 1

  # Division already preserves the sign; canonicalize zeros to (u=0, v=0).
  unit = jnp.where(is_zero, 0, curr_x)
  valuation = jnp.where(is_zero, 0, val)
  return unit, valuation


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
