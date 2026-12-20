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

"""Three-class 3-adic classification via valuation cross-entropy."""

from collections.abc import Sequence

from absl import app
from absl import flags
import jax
import jax.numpy as jnp
import numpy as np
import padic_ml as pml


def model(params: dict[str, pml.PArray], x: jax.Array) -> pml.PArray:
  # Class k logit increases as |(x @ w) - k|_3 and output radius shrink.
  return (x @ params['w'])[:, None] - jnp.arange(3)


def loss_fn(
    params: dict[str, pml.PArray], x: jax.Array, labels: jax.Array
) -> jax.Array:
  return pml.losses.softmax_cross_entropy(model(params, x), labels).mean()


def accuracy(
    params: dict[str, pml.PArray], x: jax.Array, labels: jax.Array
) -> float:
  """Fraction of examples whose class of smallest `abs` output is the label."""
  preds = jnp.argmin(abs(model(params, x)), axis=-1)
  return float(jnp.mean(preds == labels))


def run(
    *, steps: int = 15
) -> tuple[dict[str, pml.PArray], list[int], list[int], float, float]:
  """Trains a 3-class 3-adic linear classifier.

  Args:
    steps: Number of optimization steps.

  Returns:
    `(params, recovered_mod_3, target_mod_3, final_loss, final_acc)`.
  """
  rng = np.random.default_rng(0)
  x = jnp.asarray(rng.integers(0, 3**2, size=(128, 3)))
  w_true = jnp.asarray([4, 7, 2])
  labels = (x @ w_true) % 3

  params = {'w': pml.array(jnp.zeros((3,), x.dtype), radius=1.0, p=3)}
  rules = pml.optimizers.MovementRules(
      domain=pml.Domain.Q_P,
      upward_vertex=pml.optimizers.Vertex.STOP,
  )
  opt = pml.optimizers.sgd(
      learning_rate=1.0,
      key=0,
      rules=rules,
  )
  opt_state = opt.init(params)

  @jax.jit
  def step(cur_params, cur_state, x_batch, y_batch):
    loss, slopes = pml.value_and_grad(loss_fn)(cur_params, x_batch, y_batch)
    updates, next_state = opt.update(slopes, cur_state, cur_params)
    return pml.optimizers.apply_updates(cur_params, updates), next_state, loss

  for step_idx in range(1, steps + 1):
    params, opt_state, loss_before = step(params, opt_state, x, labels)
    if step_idx in (1, 2, 3, 5, 10, steps):
      acc = accuracy(params, x, labels)
      radii = [round(float(r), 2) for r in np.asarray(params['w'].log_radius)]
      print(
          f'step={step_idx:2d} loss_before={float(loss_before):.4f} '
          f'acc={acc:.3f} w_mod_3={(params["w"].center % 3).tolist()} '
          f'log_radius={radii}'
      )

  final_loss = float(loss_fn(params, x, labels))
  final_acc = accuracy(params, x, labels)
  recovered_mod_3 = (params['w'].center % 3).tolist()
  target_mod_3 = (w_true % 3).tolist()
  return params, recovered_mod_3, target_mod_3, final_loss, final_acc


def main(argv: Sequence[str]) -> None:
  del argv
  _, recovered_mod_3, target_mod_3, final_loss, final_acc = run(
      steps=flags.FLAGS.steps
  )
  print(
      f'final_loss={final_loss:.4f} final_acc={final_acc:.3f} '
      f'recovered_mod_3={recovered_mod_3} '
      f'target_mod_3={target_mod_3}'
  )


if __name__ == '__main__':
  flags.DEFINE_integer('steps', 15, 'Number of optimization steps.')
  app.run(main)
