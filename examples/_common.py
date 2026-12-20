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

"""Helpers shared by the modulo and Quillian example runners."""

from collections.abc import Callable
import fractions
import functools
import math
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import padic_ml as pml

DEFAULT_SEEDS = (0, 1, 2, 3, 4)
KAPPAS_ADAM = (0.01, 0.1, 1.0, 10.0, 100.0)


def nonzero_valuation(value: int, prime: int) -> int:
  """The `prime`-adic valuation of a nonzero integer `value`."""
  value = abs(int(value))
  if value == 0:
    raise ValueError('nonzero_valuation requires a nonzero integer.')
  v = 0
  while value % prime == 0:
    value //= prime
    v += 1
  return v


def padic_norm_fraction(frac: fractions.Fraction, prime: int) -> float:
  """The `prime`-adic absolute value of a rational number."""
  if frac == 0:
    return 0.0
  val = nonzero_valuation(frac.numerator, prime) - nonzero_valuation(
      frac.denominator, prime
  )
  return float(fractions.Fraction(prime) ** (-val))


def extract_parameter_points(w: pml.PArray) -> np.ndarray:
  """Extracts normalized maximal-norm rational points from a `PArray`.

  Each disk of radius p**-b (b = -floor(log_radius)) maps to its center
  truncated modulo p**b plus p**b; an exact point maps to its center.

  Args:
    w: Parameter disks.

  Returns:
    An object array of `fractions.Fraction` with the shape of `w`.
  """
  units = np.asarray(w.unit)
  valuations = np.asarray(w.valuation)
  log_radii = np.asarray(w.log_radius)
  prime = w.p
  out = np.empty(units.shape, dtype=object)
  for idx in np.ndindex(units.shape):
    u = int(units[idx])
    v = int(valuations[idx])
    lr = float(log_radii[idx])
    if math.isnan(lr) or lr == math.inf:
      raise ValueError(f'Invalid log_radius {lr} at index {idx}.')
    center = fractions.Fraction(u) * (fractions.Fraction(prime) ** v)
    if lr == -math.inf:
      out[idx] = center
      continue
    boundary = -math.floor(lr)
    offset = fractions.Fraction(prime) ** boundary
    if v < boundary:
      prefix = fractions.Fraction(u % (prime ** (boundary - v))) * (
          fractions.Fraction(prime) ** v
      )
    else:
      prefix = fractions.Fraction(0)
    out[idx] = prefix + offset
  return out


def make_optimizer(
    *,
    optimizer_name: str,
    learning_rate: Any,
    key: jax.Array,
    b1: float,
    b2: float,
    eps: float,
    vertex_capacity: int = 1,
    second_moment: str = 'scalar',
) -> pml.optimizers.GradientTransformation:
  """Builds the requested `padic_ml` optimizer transformation."""
  rules = pml.optimizers.MovementRules(
      domain=pml.Domain.Q_P,
      upward_vertex=pml.optimizers.Vertex.STOP,
  )
  if optimizer_name == 'adam':
    return pml.optimizers.adam(
        learning_rate=learning_rate,
        key=key,
        rules=rules,
        b1=b1,
        b2=b2,
        eps=eps,
        vertex_capacity=vertex_capacity,
        second_moment=second_moment,
    )
  if optimizer_name == 'momentum':
    return pml.optimizers.sgd(
        learning_rate=learning_rate,
        key=key,
        rules=rules,
        momentum=b1,
        vertex_capacity=vertex_capacity,
    )
  if optimizer_name == 'sgd':
    return pml.optimizers.sgd(
        learning_rate=learning_rate,
        key=key,
        rules=rules,
    )
  raise ValueError(f'Unknown optimizer_name {optimizer_name!r}.')


@functools.cache
def _shared_train_step(
    loss_fn: Callable[..., jax.Array],
    optimizer_name: str,
    b1: float,
    b2: float,
    eps: float,
    vertex_capacity: int,
    second_moment: str,
) -> Callable[..., tuple[Any, Any, jax.Array]]:
  """Builds and caches one jitted step taking a traced `learning_rate`."""

  @jax.jit
  def step(params, state, x_batch, y_batch, learning_rate):
    # Rebuild the optimizer inside the trace so `learning_rate` is a traced
    # argument of the compiled step; `update` reads the key from `state`.
    optimizer = make_optimizer(
        optimizer_name=optimizer_name,
        learning_rate=learning_rate,
        key=jax.random.key(0),
        b1=b1,
        b2=b2,
        eps=eps,
        vertex_capacity=vertex_capacity,
        second_moment=second_moment,
    )
    loss, slopes = pml.value_and_grad(loss_fn)(params, x_batch, y_batch)
    updates, next_state = optimizer.update(slopes, state, params)
    return pml.optimizers.apply_updates(params, updates), next_state, loss

  return step


def make_train_step(
    loss_fn: Callable[..., jax.Array],
    *,
    optimizer_name: str,
    learning_rate: float,
    b1: float,
    b2: float,
    eps: float,
    vertex_capacity: int = 1,
    second_moment: str = 'scalar',
) -> Callable[..., tuple[Any, Any, jax.Array]]:
  """A jitted `(params, state, x, y) -> (params, state, loss)` update.

  The returned loss is evaluated before the update is applied, as in Optax.
  The learning rate is passed as a traced `float32` scalar, so steps that
  differ only in `learning_rate` share one compiled step.

  Args:
    loss_fn: `loss_fn(params, x, y)` returning a scalar loss.
    optimizer_name: `'adam'`, `'momentum'`, or `'sgd'` (see `make_optimizer`).
    learning_rate: Requested time of each step.
    b1: First-moment decay (momentum for `'momentum'`).
    b2: Second-moment decay for Adam.
    eps: Adam's epsilon.
    vertex_capacity: Retained vertices per coordinate.
    second_moment: Adam second-moment law.

  Returns:
    The step function.
  """
  step = _shared_train_step(
      loss_fn, optimizer_name, b1, b2, eps, vertex_capacity, second_moment
  )
  rate = jnp.asarray(learning_rate, jnp.float32)
  return lambda params, state, x_batch, y_batch: step(
      params, state, x_batch, y_batch, rate
  )
