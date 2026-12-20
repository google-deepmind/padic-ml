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

import math

import jax
import jax.numpy as jnp
import jaxtyping as jt
from padic_ml import _array
from padic_ml import _numerics
from padic_ml import ops

__all__ = ['direct_loss', 'softmax_cross_entropy']

IntOperand = _array.IntOperand
PArray = _array.PArray
typed = _array.typed


def _center_log_norm(x: PArray) -> jax.Array:
  """Computes log_p |c|_p of the centers of `x`, -inf where c = 0."""
  return jnp.where(
      x.unit == 0,
      jnp.asarray(-jnp.inf, dtype=x.log_radius.dtype),
      -x.valuation.astype(x.log_radius.dtype),
  )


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
  log_seminorm = _numerics.one_sided_max(_center_log_norm(residual), log_radius)
  radius = p**log_radius
  # Where p**log_radius is +inf (the whole line, or an overflowing radius), the
  # loss is +inf rather than inf - inf = NaN.
  safe_radius = jnp.where(jnp.isposinf(radius), jnp.zeros_like(radius), radius)
  loss = p**log_seminorm - safe_radius / 2
  _array.record_loss(
      _array.DirectLossRecord(prime=residual.p, residual=residual, losses=loss)
  )
  return loss


def _pow_p(x: jax.Array, p: int, temperature: float) -> jax.Array:
  """Computes p**(x / temperature) for `x` <= 0, -inf or NaN."""
  finite = jnp.isfinite(x)
  safe = jnp.where(finite, x, 0.0)
  out = jnp.exp2((math.log2(p) / temperature) * safe).astype(x.dtype)
  return jnp.where(finite, out, jnp.where(jnp.isneginf(x), 0.0, x))


@typed
def softmax_cross_entropy(
    outputs: jt.Shaped[PArray, '*N k'],
    labels: IntOperand['*#N'],
    *,
    temperature: int | float = 1.0,
) -> jt.Float[jax.Array, '*N']:
  """Per-example valuation cross-entropy -ln softmax((ln p) z / T)_y.

  The logit of class k is z_k = -log_p max(|c_k|_p, r_k) for the output disk
  D(c_k, r_k): the larger the disk around the class's center, or the larger
  |c_k|_p, the smaller the logit.

  An exact zero D(0, 0) has logit +inf: softmax spreads uniformly over the
  classes with logit +inf, so the loss is ln(count) when label y is one of
  them and +inf otherwise. When every logit is -inf (e.g. whole-line outputs),
  the loss is NaN, as it is for a label outside [0, k).

  Args:
    outputs: Output disks, classes on the last axis.
    labels: The class index y of each example, broadcastable against
      `outputs.shape[:-1]`.
    temperature: T > 0.

  Returns:
    The per-example losses, with the dtype of the log radii.

  Raises:
    TypeError: If `labels` is a `bool` or `temperature` is not a Python int or
      float.
    ValueError: If `temperature` is not finite and positive, if
      `log2(p) / temperature` overflows the log-radius dtype, or if `outputs`
      has no classes.
  """
  # Validate inputs.
  if isinstance(labels, bool):
    raise TypeError('labels must be integer class indices, got bool.')
  if type(temperature) not in (int, float):
    raise TypeError(
        'temperature must be a Python int or float, got'
        f' {type(temperature).__name__}.'
    )
  if not math.isfinite(temperature) or temperature <= 0:
    raise ValueError(
        f'temperature must be finite and positive, got {temperature}.'
    )
  p = outputs.p
  temperature = float(temperature)
  # Since log2(p) > ln(p) for p >= 2, this also bounds (ln p) / temperature.
  log2_scale = math.log2(p) / temperature
  if not log2_scale <= float(jnp.finfo(outputs.log_radius.dtype).max):
    raise ValueError(
        f'temperature is too small for p={p} in {outputs.log_radius.dtype}:'
        f' {temperature}.'
    )
  if outputs.shape[-1] == 0:
    raise ValueError('softmax_cross_entropy requires at least one class.')

  # Compute logits and label masks.
  log_radius = outputs.log_radius
  num_classes = log_radius.shape[-1]
  labels = jnp.broadcast_to(jnp.asarray(labels), outputs.shape[:-1])
  valid_label = (labels >= 0) & (labels < num_classes)
  safe_labels = jnp.where(valid_label, labels, 0).astype(jnp.int32)
  is_label = jnp.arange(num_classes, dtype=jnp.int32) == safe_labels[..., None]
  logits = -_numerics.one_sided_max(_center_log_norm(outputs), log_radius)
  posinf = jnp.isposinf(logits)
  safe_logits = jnp.where(posinf, 0.0, logits)

  # The loss is ln(1 + sum_{k != y} p**((z_k - z_y) / T)). Summing over k != y
  # keeps the loss and its JVP from cancelling 1 - softmax_y near 1. Shifting
  # the sum by max_other = max_{k != y} (z_k - z_y) gives other_sum, and the
  # loss is log1p(p**(max_other / T) * other_sum) if max_other <= 0, else
  # (ln p / T) * max_other + log(p**(-max_other / T) + other_sum).
  chosen_z = jnp.take_along_axis(safe_logits, safe_labels[..., None], axis=-1)[
      ..., 0
  ]
  chosen_neginf = jnp.isneginf(chosen_z)
  safe_chosen = jnp.where(chosen_neginf, 0.0, chosen_z)
  diff = safe_logits - safe_chosen[..., None]
  max_other = jax.lax.stop_gradient(
      jnp.max(jnp.where(is_label, -jnp.inf, diff), axis=-1)
  )
  safe_max_other = jnp.where(jnp.isfinite(max_other), max_other, 0.0)
  shifted = jnp.where(is_label, -jnp.inf, diff - safe_max_other[..., None])
  other_sum = jnp.sum(_pow_p(shifted, p, temperature), axis=-1)
  is_pos = max_other > 0
  pos_shift = jnp.maximum(safe_max_other, 0.0)
  loss_nonpos = jnp.log1p(
      _pow_p(jnp.minimum(max_other, 0.0), p, temperature) * other_sum
  )
  loss_pos = (math.log(p) / temperature) * pos_shift + jnp.log(
      jnp.where(is_pos, _pow_p(-pos_shift, p, temperature) + other_sum, 1.0)
  )
  finite_loss = jnp.where(is_pos, loss_pos, loss_nonpos)

  # Handle non-finite logits and invalid labels. A NaN logit gives NaN. Exact
  # zeros D(0, 0) have logit +inf and share softmax uniformly, so the loss is
  # ln(count) if y is one of them and +inf otherwise. A whole-line target has
  # logit -inf and loss +inf, or NaN when every logit is -inf.
  has_nan = jnp.any(jnp.isnan(logits), axis=-1)
  any_posinf = jnp.any(posinf, axis=-1)
  all_neginf = jnp.all(jnp.isneginf(logits), axis=-1)
  posinf_count = jnp.sum(posinf, axis=-1).astype(log_radius.dtype)
  chosen_posinf = jnp.any(posinf & is_label, axis=-1)
  posinf_loss = jnp.where(chosen_posinf, jnp.log(posinf_count), jnp.inf)
  loss = jnp.where(chosen_neginf, jnp.inf, finite_loss)
  loss = jnp.where(any_posinf, posinf_loss, loss)
  loss = _numerics.mask_nan(has_nan | ~valid_label | all_neginf, loss)
  _array.record_loss(
      _array.SoftmaxCrossEntropyRecord(
          prime=p,
          outputs=outputs,
          labels=labels,
          temperature=temperature,
          losses=loss,
      )
  )
  return loss
