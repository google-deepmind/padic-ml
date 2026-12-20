# padic-ml

A JAX library for continuous optimization of *p*-adic models on Berkovich space,
implementing the methods of *Continuous Optimization for p-adic Models*
(NeurIPS 2026; [arXiv:2609.25501](https://arxiv.org/abs/2609.25501)).

Install with `pip install padic-ml` (requires Python 3.12+).

**Disclaimer:** This is not an officially supported Google product.

## Quickstart

`PArray` represents arrays of closed *p*-adic disks
*D*(*u* · *p*<sup>*v*</sup>, *r*) (points in the Berkovich tree), storing
`unit`, `valuation`, and `log_radius` = log<sub>*p*</sub> *r*. With no radius
argument (`radius=0`), each disk collapses to a point in the dense subring
ℤ[1/*p*] ⊂ ℚ<sub>*p*</sub>.

```python
import jax
import jax.numpy as jnp
import padic_ml as pml

# 3-adic linear regression: recover w_true = [19, 41, 73].
x = jnp.asarray([[1, 3, 6], [3, 2, 9], [6, 3, 1], [4, 5, 7]])
w_true = jnp.asarray([19, 41, 73])
y = x @ w_true

params = {'w': pml.array(jnp.zeros((3,), x.dtype), radius=1.0, p=3)}


def loss_fn(params, x_batch, y_batch):
  return pml.losses.direct_loss(x_batch @ params['w'], y_batch).mean()


rules = pml.optimizers.MovementRules(
    domain=pml.Domain.Q_P,
    upward_vertex=pml.optimizers.Vertex.STOP,
)
optimizer = pml.optimizers.adam(
    learning_rate=1.0,
    key=0,
    rules=rules,
)
state = optimizer.init(params)


@jax.jit
def step(params, state, x_batch, y_batch):
  loss, slopes = pml.value_and_grad(loss_fn)(params, x_batch, y_batch)
  updates, next_state = optimizer.update(slopes, state, params)
  return pml.optimizers.apply_updates(params, updates), next_state, loss


for _ in range(24):
  params, state, loss = step(params, state, x, y)
```

### Optimizers and paper settings

`pml.optimizers` provides Optax-style `sgd` (with optional `momentum`) and
`adam`. By default, `sgd(momentum=...)` and `adam` use compact bounded vertex
memory (`vertex_capacity=1`, least-recently-used (LRU) eviction) and `adam` uses
`second_moment=pml.optimizers.SecondMoment.SCALAR` (`'scalar'`, one scalar
second moment per coordinate).

To reproduce the published paper's unbounded paired Adam settings, pass
`vertex_capacity=64, second_moment=pml.optimizers.SecondMoment.PAIRED` (or
`'paired'`) and verify that `state.eviction_count == 0`.

### Global JAX settings

- Enable 64-bit integer units (`int64`):
  `jax.config.update('jax_enable_x64', True)`
- Disable runtime `jaxtyping` checks:
  `jaxtyping.config.update('jaxtyping_disable', True)`

## Examples

From a repository checkout, install with `pip install -e ".[test]"` (`absl-py`
is required for example CLI flags) and run:

- `python -m examples.regression` — 3-adic linear regression with `sgd`.
- `python -m examples.classification` — 3-class 3-adic linear classification
  with `losses.softmax_cross_entropy`.
- `python -m examples.modulo` — modular arithmetic classification (mod 4 and
  mod 9); pass `--full --vertex_capacity=64 --second_moment=paired` for the
  paper's unbounded paired Adam table.
- `python -m examples.quillian` — 28-head 2-adic Quillian semantic memory
  classification over `examples/data/quillian_1680.csv`; pass
  `--full --vertex_capacity=64 --second_moment=paired` for the paper settings.

## Citation

```
@inproceedings{salazar2026padic,
  title={Continuous Optimization for $p$-adic Models},
  author={Julian Salazar and Dimitri Kanevsky and Matt Harvey and Pascal Getreuer and Lucas Dixon},
  booktitle={Advances in Neural Information Processing Systems (NeurIPS)},
  year={2026},
  url={https://arxiv.org/abs/2609.25501},
}
```
