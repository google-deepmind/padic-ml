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

"""Linear regression with 3-adic weights via `value_and_grad` and `sgd`."""

from collections.abc import Sequence

from absl import app
from absl import flags
import jax
import jax.numpy as jnp
import numpy as np
import padic_ml as pml


def model(params: dict[str, pml.PArray], x: jax.Array) -> pml.PArray:
  return x @ params['w']


def loss_fn(
    params: dict[str, pml.PArray], x: jax.Array, y: jax.Array
) -> jax.Array:
  return pml.losses.direct_loss(model(params, x), y).mean()


_DEFAULT_W_TRUE = (19, 41, 73)


def run(
    *, steps: int = 24, w_true: Sequence[int] = _DEFAULT_W_TRUE
) -> tuple[dict[str, pml.PArray], float]:
  """Runs 3-adic linear regression on synthetic integer data.

  Args:
    steps: Number of optimization steps.
    w_true: Ground-truth integer weights.

  Returns:
    `(params, final_loss)`.
  """
  w_true_arr = jnp.asarray(w_true)
  rng = np.random.default_rng(0)
  x = jnp.asarray(rng.integers(0, 3**4, size=(256, w_true_arr.shape[0])))
  y = x @ w_true_arr

  params = {
      'w': pml.array(jnp.zeros(w_true_arr.shape, x.dtype), radius=1.0, p=3)
  }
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
    params, opt_state, loss_before = step(params, opt_state, x, y)
    if step_idx in (1, 5, 10, 15, 20, steps):
      radii = [round(float(r), 2) for r in np.asarray(params['w'].log_radius)]
      # step returns the loss before applying updates, matching Optax.
      print(
          f'step={step_idx:2d} loss_before={float(loss_before):.6f} '
          f'w={params["w"].center.tolist()} log_radius={radii}'
      )

  final_loss = float(loss_fn(params, x, y))
  return params, final_loss


def main(argv: Sequence[str]) -> None:
  del argv
  w_true = _DEFAULT_W_TRUE
  params, final_loss = run(steps=flags.FLAGS.steps, w_true=w_true)
  print(
      f'final_loss={final_loss:.6f} '
      f'recovered={params["w"].center.tolist()} '
      f'target={list(w_true)}'
  )


if __name__ == '__main__':
  flags.DEFINE_integer('steps', 24, 'Number of optimization steps.')
  app.run(main)
