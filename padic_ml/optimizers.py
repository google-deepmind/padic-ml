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

"""Optax-style optimizers on parameter disks.

`OptState` is an opaque PyTree alias (matching `optax.OptState`) whose concrete
structure depends on the optimizer; `sgd(momentum=...)` and `adam` return states
exposing `eviction_count`.
"""

from typing import Any

from padic_ml import _descent
from padic_ml import _momentum
from padic_ml import _movement

GradientTransformation = _descent.GradientTransformation
MoveEvents = _movement.MoveEvents
MovementRules = _movement.MovementRules
OptState = _descent.OptState
SecondMoment = _momentum.SecondMoment
Update = _movement.Update
Vertex = _movement.Vertex
adam = _momentum.adam
apply_updates = _movement.apply_updates


def sgd(
    *,
    learning_rate: Any,
    key: Any,
    rules: MovementRules,
    momentum: float | None = None,
    vertex_capacity: int = 1,
) -> GradientTransformation:
  """Stochastic gradient descent on parameter disks, with optional momentum.

  Each update selects one coordinate per coupled group via cyclic queueing and
  moves along the steepest available direction for requested time
  `learning_rate`, clipped at the first vertex arrival.

  When `momentum is None`, steps directly along `Slopes` using an opaque
  `OptState` without moment history. When `momentum` is a float in `[0, 1)`,
  maintains exponential averages with `(1 - momentum)` weights (matching
  `adam`'s first-moment recurrence) and up to `vertex_capacity` recently visited
  vertices per coordinate under LRU eviction (counted in
  `state.eviction_count`). In both modes, a coordinate with a non-finite slope
  or margin on an allowed direction stays stationary on that update; with
  momentum, a non-finite allowed slope, margin, or `vertex_down` (where children
  are allowed), or a `float32` moment or estimate overflow, leaves that
  coordinate stationary with its prior finite history intact and evicts no
  stored vertex.

  Args:
    learning_rate: Requested time of each step: a positive `int`, float, or
      scalar floating `jax.Array`.
    key: Integer seed or typed `jax.random.key(...)` for turn selection and tie
      breaks. Legacy `jax.random.PRNGKey` arrays are not supported.
    rules: Movement choices (`MovementRules`).
    momentum: Optional exponential decay in `[0, 1)`. `None` disables momentum.
    vertex_capacity: Positive integer number of recently visited vertices
      retained per coordinate (default `1`). Applies only when `momentum` is
      set; passing a value other than `1` when `momentum is None` raises
      `ValueError`.

  Returns:
    A `GradientTransformation` whose `update(slopes, state, params)` takes
    `Slopes` from `pml.value_and_grad` and an `OptState` from `init(params)`.
  """
  _momentum.check_vertex_capacity(vertex_capacity)
  if momentum is None:
    if vertex_capacity != 1:
      raise ValueError(
          'vertex_capacity applies only when momentum is set; got'
          f' vertex_capacity={vertex_capacity} with momentum=None.'
      )
    return _descent.descent(
        learning_rate=learning_rate,
        key=key,
        rules=rules,
    )
  return _momentum.momentum(
      learning_rate=learning_rate,
      key=key,
      rules=rules,
      beta=momentum,
      vertex_capacity=vertex_capacity,
  )


__all__ = [
    'GradientTransformation',
    'MoveEvents',
    'MovementRules',
    'OptState',
    'SecondMoment',
    'Update',
    'Vertex',
    'adam',
    'apply_updates',
    'sgd',
]
