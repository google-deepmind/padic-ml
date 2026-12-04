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

from collections.abc import Sequence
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
  p, (a, b) = _coerce_parrays((a, b), 'add')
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
  return PArray(
      unit=unit,
      valuation=valuation,
      log_radius=log_radius,
      p=p,
  )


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
  return PArray(
      unit=unit,
      valuation=valuation,
      log_radius=log_radius,
      p=p,
  )


@typed
def negative(a: jt.Shaped[PArray, '*N']) -> jt.Shaped[PArray, '*N']:
  """Negates the center of each disk; radii are unchanged."""
  return PArray(
      unit=-a.unit, valuation=a.valuation, log_radius=a.log_radius, p=a.p
  )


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
  return add(a, negative(b))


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
