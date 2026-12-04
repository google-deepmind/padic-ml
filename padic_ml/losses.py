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

"""Losses of p-adic outputs, as per-example JAX functions of their radii.

Each loss returns per-example losses; reduce them with `.mean()` or `.sum()`,
as with Optax:

  loss = pml.losses.direct_loss(model(params, x), y).mean()
"""

import jax
import jax.numpy as jnp
import jaxtyping as jt
from padic_ml import _array
from padic_ml import _numerics
from padic_ml import ops

__all__ = ['direct_loss']

IntOperand = _array.IntOperand
PArray = _array.PArray
typed = _array.typed


@typed
def direct_loss(
    outputs: jt.Shaped[PArray, '*#N'],
    targets: jt.Shaped[PArray, '*#N'] | IntOperand['*#N'],
) -> jt.Float[jax.Array, '*N']:
  """Per-example direct loss max(|y_hat - y|_p, r) - r / 2.

  For an exact target y, this is half the Berkovich tree distance from the
  output disk to y. Here r is the radius of the residual disk y_hat - y: the
  output radius r_hat for an integer target, and r = max(r_hat, r_y) when
  `targets` is a disk with radius r_y > 0. The loss is +inf where r is +inf or
  p**log_radius overflows, and NaN where the residual's valuation overflows its
  integer dtype.

  Args:
    outputs: Output disks y_hat with radius r_hat.
    targets: Targets y, broadcastable against `outputs`.

  Returns:
    The per-example losses, with the dtype of the log radii.

  Raises:
    OverflowError: If an eager Python int `targets` does not fit in the dtype of
      `outputs`.
    ValueError: If `targets` is a `PArray` with a different prime base.
  """
  residual = ops.subtract(outputs, targets)
  log_radius = residual.log_radius
  p = jnp.asarray(residual.p, dtype=log_radius.dtype)
  center_log_norm = jnp.where(
      residual.unit == 0,
      jnp.asarray(-jnp.inf, dtype=log_radius.dtype),
      -residual.valuation.astype(log_radius.dtype),
  )
  log_seminorm = _numerics.one_sided_max(center_log_norm, log_radius)
  radius = p**log_radius
  # Where p**log_radius is +inf (the whole line, or an overflowing radius), the
  # loss is +inf rather than inf - inf = NaN.
  safe_radius = jnp.where(jnp.isposinf(radius), jnp.zeros_like(radius), radius)
  return p**log_seminorm - safe_radius / 2
