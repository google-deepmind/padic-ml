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

"""Modular arithmetic classification (mod 4 and mod 9) using padic_ml.

Implements the stratified [0, 3600) residue-split benchmark from the paper:
- Matched prime pairs: (mod 4, p=2) and (mod 9, p=3).
- Mismatched prime controls: (mod 4, p in {3, 5}) and (mod 9, p in {2, 5}).
- Input-permutation control (fixed seed 42 over [0, 3600)).
- Euclidean linear baselines (raw scalar and depth-8 base-p one-hot digits).

Defaults use the compact optimizer settings (`--vertex_capacity=1`,
`--second_moment=scalar`). To reproduce one row of the published paper's
unbounded paired Adam table, pass:

  python -m examples.modulo --full --vertex_capacity=64 --second_moment=paired

choosing the row with `--num_classes`, `--model_prime`, and `--permuted`, and
verify that `evictions=0` in the logged output. The Euclidean linear baselines
are exposed from Python via `train_euclidean_modulo_fit`.
"""

from collections.abc import Sequence
import dataclasses
import hashlib
import math
from typing import Any

from absl import app
from absl import flags
import jax
import jax.numpy as jnp
import numpy as np
import padic_ml as pml
from examples import _common

DOMAIN_BOUND = 3600
STRATIFICATION_MODULUS = 36
PERMUTATION_SEED = 42
KAPPAS_FIRST_ORDER = (0.1, 1.0, 10.0, 100.0, 1000.0)
EUCLIDEAN_RATES = (0.003, 0.01, 0.03, 0.1, 0.3)

# Reported paper/reference test accuracies (mean +/- std over 5 seeds) for
# checking reproductions (Table 1 and Appendix implementation details).
PAPER_MODULO_METRICS: dict[str, tuple[float, float]] = {
    'mod4_p2_matched': (1.000, 0.000),
    'mod9_p3_matched': (1.000, 0.000),
    'mod4_p3_mismatched': (0.250, 0.000),
    'mod9_p2_mismatched': (0.111, 0.000),
    'mod4_p5_mismatched': (0.250, 0.000),
    'mod9_p5_mismatched': (0.112, 0.005),
    'mod4_p2_permuted': (0.250, 0.000),
    'mod9_p3_permuted': (0.112, 0.002),
    'mod4_euclidean_raw_scalar': (0.245, 0.010),
    'mod9_euclidean_raw_scalar': (0.110, 0.002),
    'mod4_euclidean_onehot': (1.000, 0.000),
    'mod9_euclidean_onehot': (1.000, 0.000),
}


@dataclasses.dataclass(frozen=True)
class ModuloDataset:
  """Stratified 60/20/20 train/val/test partition of integers in [0, 3600)."""

  num_classes: int
  task_prime: int
  model_prime: int
  permuted: bool
  seed: int
  x_train: np.ndarray
  y_train: np.ndarray
  x_val: np.ndarray
  y_val: np.ndarray
  x_test: np.ndarray
  y_test: np.ndarray
  train_sha256: str
  val_sha256: str
  test_sha256: str


@dataclasses.dataclass(frozen=True)
class StructureInitialization:
  """Training-only disk-separation receipt for one weight column."""

  main: int
  scale: int
  in_disk_negatives: int
  eligible: bool
  status: str


def _is_prime(n: int) -> bool:
  if n < 2:
    return False
  return all(n % d != 0 for d in range(2, math.isqrt(n) + 1))


def reference_scale(num_classes: int, prime: int) -> tuple[int, int]:
  """`(s, prime**s)` for the smallest power prime**s >= num_classes."""
  if num_classes < 2:
    raise ValueError(f'num_classes must be >= 2, got {num_classes}.')
  if not _is_prime(prime):
    raise ValueError(f'prime must be prime, got {prime}.')
  exponent = 0
  scale = 1
  while scale < num_classes:
    exponent += 1
    scale *= prime
  return exponent, scale


def _hash_pair(x: np.ndarray, y: np.ndarray) -> str:
  h = hashlib.sha256()
  h.update(np.asarray(x, dtype=np.int64).tobytes())
  h.update(np.asarray(y, dtype=np.int64).tobytes())
  return h.hexdigest()


def generate_stratified_modulo_dataset(
    *,
    num_classes: int = 4,
    model_prime: int = 2,
    seed: int = 0,
    permuted: bool = False,
    permutation_seed: int = PERMUTATION_SEED,
    domain_bound: int = DOMAIN_BOUND,
) -> ModuloDataset:
  """Generates a stratified 60/20/20 partition of `[0, domain_bound)`.

  Partitions each residue class modulo 36 independently in a 60/20/20 ratio
  (2160 train, 720 validation, 720 test when `domain_bound=3600`), then
  shuffles each split. When `permuted=True`, replaces each integer with a fixed
  bijective permutation of `[0, domain_bound)` while retaining original labels.

  Args:
    num_classes: Modulus defining the target residue classes.
    model_prime: Prime base `p` for the model parameters.
    seed: Random seed for within-stratum shuffling.
    permuted: Whether to apply a fixed bijective permutation to inputs.
    permutation_seed: Random seed defining the fixed input permutation.
    domain_bound: Exclusive upper bound of the integer domain.

  Returns:
    A `ModuloDataset` with stratified train, validation, and test splits.
  """
  if not _is_prime(model_prime):
    raise ValueError(f'model_prime must be prime, got {model_prime}.')
  if domain_bound % STRATIFICATION_MODULUS != 0:
    raise ValueError(
        f'domain_bound must be a multiple of {STRATIFICATION_MODULUS}, '
        f'got {domain_bound}.'
    )
  task_prime = 2 if num_classes == 4 else (3 if num_classes == 9 else 0)
  count_per_class = domain_bound // STRATIFICATION_MODULUS
  n_train_c = int(round(count_per_class * 0.6))
  n_val_c = int(round(count_per_class * 0.2))

  rng = np.random.default_rng(seed)
  train_parts: list[np.ndarray] = []
  val_parts: list[np.ndarray] = []
  test_parts: list[np.ndarray] = []
  for residue in range(STRATIFICATION_MODULUS):
    vals = np.array(
        [q * STRATIFICATION_MODULUS + residue for q in range(count_per_class)],
        dtype=np.int64,
    )
    rng.shuffle(vals)
    train_parts.append(vals[:n_train_c])
    val_parts.append(vals[n_train_c : n_train_c + n_val_c])
    test_parts.append(vals[n_train_c + n_val_c :])

  raw_train = np.concatenate(train_parts)
  raw_val = np.concatenate(val_parts)
  raw_test = np.concatenate(test_parts)

  raw_train = raw_train[rng.permutation(len(raw_train))]
  raw_val = raw_val[rng.permutation(len(raw_val))]
  raw_test = raw_test[rng.permutation(len(raw_test))]

  y_train = (raw_train % num_classes).astype(np.int64)
  y_val = (raw_val % num_classes).astype(np.int64)
  y_test = (raw_test % num_classes).astype(np.int64)

  if permuted:
    perm = np.random.default_rng(permutation_seed).permutation(domain_bound)
    eff_train = perm[raw_train].astype(np.int64)
    eff_val = perm[raw_val].astype(np.int64)
    eff_test = perm[raw_test].astype(np.int64)
  else:
    eff_train = raw_train
    eff_val = raw_val
    eff_test = raw_test

  def _with_bias(col: np.ndarray) -> np.ndarray:
    return np.stack([col, np.ones_like(col)], axis=1)

  x_train = _with_bias(eff_train)
  x_val = _with_bias(eff_val)
  x_test = _with_bias(eff_test)

  return ModuloDataset(
      num_classes=num_classes,
      task_prime=task_prime,
      model_prime=model_prime,
      permuted=permuted,
      seed=seed,
      x_train=x_train,
      y_train=y_train,
      x_val=x_val,
      y_val=y_val,
      x_test=x_test,
      y_test=y_test,
      train_sha256=_hash_pair(x_train, y_train),
      val_sha256=_hash_pair(x_val, y_val),
      test_sha256=_hash_pair(x_test, y_test),
  )


def select_structure_initialization(
    x: np.ndarray,
    binary_labels: np.ndarray,
    *,
    prime: int,
    maximum_scale: int,
    feature_coordinates: Sequence[int] = (0,),
) -> StructureInitialization:
  """Feature and scale whose ball holds all positives and the fewest negatives.

  Ties go to the coarsest scale.

  Args:
    x: Integer feature matrix of shape `(num_examples, num_features)`.
    binary_labels: Binary target labels (0 or 1) per example.
    prime: Prime base `p`.
    maximum_scale: Largest exponent `k` to search (ball radius `p**-k`).
    feature_coordinates: Feature column indices to evaluate.

  Returns:
    The best `StructureInitialization` across `feature_coordinates` and scales.
  """
  values = np.asarray(x)
  targets = np.asarray(binary_labels)
  pos_idx = np.flatnonzero(targets == 1)
  neg_idx = np.flatnonzero(targets == 0)
  if len(pos_idx) == 0:
    return StructureInitialization(
        main=int(feature_coordinates[0]),
        scale=maximum_scale,
        in_disk_negatives=0,
        eligible=False,
        status='no_positive_support',
    )

  best: StructureInitialization | None = None
  for feat in feature_coordinates:
    col = [int(v) for v in values[:, feat]]
    modulus = 1
    for scale in range(maximum_scale + 1):
      pos_res = {col[i] % modulus for i in pos_idx}
      if len(pos_res) == 1:
        neg_hits = sum(col[i] % modulus in pos_res for i in neg_idx)
        cand = StructureInitialization(
            main=int(feat),
            scale=scale,
            in_disk_negatives=int(neg_hits),
            eligible=True,
            status=(
                'separating_training_balls'
                if neg_hits == 0
                else 'training_ball_conflicts'
            ),
        )
        if best is None or (cand.in_disk_negatives, cand.scale) < (
            best.in_disk_negatives,
            best.scale,
        ):
          best = cand
      modulus *= prime

  assert best is not None  # scale=0 (modulus=1) is always compatible.
  return best


def initialize_modulo_weights(
    dataset: ModuloDataset,
    *,
    dtype: Any,
    init_mode: str = 'structure',
) -> dict[str, pml.PArray]:
  """Initial `(2, num_classes)` `PArray` weights for modulo classification."""
  max_scale, _ = reference_scale(dataset.num_classes, dataset.model_prime)
  num_classes = dataset.num_classes
  if init_mode == 'structure':
    scales = [
        select_structure_initialization(
            dataset.x_train,
            (dataset.y_train == c).astype(np.int64),
            prime=dataset.model_prime,
            maximum_scale=max_scale,
            feature_coordinates=(0,),
        ).scale
        for c in range(num_classes)
    ]
  elif init_mode == 'reference_anchor':
    scales = [max_scale] * num_classes
  else:
    raise ValueError(f'Unknown init_mode {init_mode!r}.')

  units = np.zeros((2, num_classes), dtype=np.int64)
  valuations = np.zeros((2, num_classes), dtype=np.int64)
  log_radii = np.zeros((2, num_classes), dtype=np.float32)

  units[0, :] = 1
  valuations[0, :] = -np.asarray(scales, dtype=np.int64)
  log_radii[0, :] = 0.0
  log_radii[1, :] = np.asarray(scales, dtype=np.float32)

  w = pml.array(
      unit=jnp.asarray(units, dtype=dtype),
      valuation=jnp.asarray(valuations, dtype=dtype),
      log_radius=jnp.asarray(log_radii, dtype=jnp.float32),
      p=dataset.model_prime,
  )
  return {'w': w}


def model(params: dict[str, pml.PArray], x: jax.Array) -> pml.PArray:
  """Linear affine head returning shape `(batch, num_classes)` `PArray`."""
  return x @ params['w']


def loss_fn(
    params: dict[str, pml.PArray], x: jax.Array, labels: jax.Array
) -> jax.Array:
  """Mean multiclass p-adic valuation cross-entropy over the batch."""
  return pml.losses.softmax_cross_entropy(model(params, x), labels).mean()


def evaluate_modulo(
    params: dict[str, pml.PArray],
    x_np: np.ndarray,
    y_np: np.ndarray,
) -> dict[str, Any]:
  """Normalized point accuracy, disk argmin accuracy and cross-entropy loss."""
  w = params['w']
  w_pt = _common.extract_parameter_points(w)
  x_obj = np.asarray(x_np, dtype=object)
  centers = x_obj @ w_pt
  prime = w.p
  num_samples, num_classes = centers.shape
  norms = np.empty((num_samples, num_classes), dtype=np.float64)
  for i in range(num_samples):
    for c in range(num_classes):
      norms[i, c] = _common.padic_norm_fraction(centers[i, c], prime)
  point_preds = np.argmin(norms, axis=1)
  point_acc = float(np.mean(point_preds == y_np))

  f1s: list[float] = []
  for c in range(num_classes):
    tp = int(np.sum((point_preds == c) & (y_np == c)))
    denom = int(np.sum(point_preds == c) + np.sum(y_np == c))
    f1s.append(2.0 * tp / denom if denom else 0.0)

  x_jax = jnp.asarray(x_np)
  y_jax = jnp.asarray(y_np)
  disk_norms = abs(model(params, x_jax))
  disk_preds = np.asarray(jnp.argmin(disk_norms, axis=-1))
  disk_acc = float(np.mean(disk_preds == y_np))
  ce_loss = float(loss_fn(params, x_jax, y_jax))
  return {
      'n': int(num_samples),
      'point_accuracy': point_acc,
      'point_correct': int(np.sum(point_preds == y_np)),
      'point_macro_f1': float(np.mean(f1s)),
      'disk_accuracy': disk_acc,
      'loss': ce_loss,
  }


def train_modulo_fit(
    dataset: ModuloDataset,
    *,
    optimizer_name: str = 'adam',
    kappa: float = 1.0,
    steps: int = 1000,
    batch_size: int | None = 32,
    init_mode: str = 'structure',
    b1: float = 0.9,
    b2: float = 0.999,
    eps: float = 1e-8,
    vertex_capacity: int = 1,
    second_moment: str = 'scalar',
) -> dict[str, Any]:
  """Trains one `(seed, kappa)` modulo model and returns val/test metrics."""
  _, r_ref = reference_scale(dataset.num_classes, dataset.model_prime)
  learning_rate = (
      float(kappa) * float(r_ref) * (1.0 - 1.0 / dataset.model_prime)
  )

  x_train_jax = jnp.asarray(dataset.x_train)
  y_train_jax = jnp.asarray(dataset.y_train)
  params = initialize_modulo_weights(
      dataset, dtype=x_train_jax.dtype, init_mode=init_mode
  )

  opt = _common.make_optimizer(
      optimizer_name=optimizer_name,
      learning_rate=learning_rate,
      key=jax.random.key(dataset.seed),
      b1=b1,
      b2=b2,
      eps=eps,
      vertex_capacity=vertex_capacity,
      second_moment=second_moment,
  )
  opt_state = opt.init(params)
  step_fn = _common.make_train_step(
      loss_fn,
      optimizer_name=optimizer_name,
      learning_rate=learning_rate,
      b1=b1,
      b2=b2,
      eps=eps,
      vertex_capacity=vertex_capacity,
      second_moment=second_moment,
  )

  n_train = len(dataset.x_train)
  use_full_batch = (
      batch_size is None or batch_size <= 0 or batch_size >= n_train
  )
  rng = np.random.default_rng(dataset.seed + 1000)

  any_failed = False
  for _ in range(steps):
    if use_full_batch:
      xb, yb = x_train_jax, y_train_jax
    else:
      idx = rng.choice(n_train, size=batch_size, replace=False)
      xb = x_train_jax[idx]
      yb = y_train_jax[idx]
    params, opt_state, loss = step_fn(params, opt_state, xb, yb)
    if not bool(jnp.isfinite(loss)):
      any_failed = True

  val_metrics = evaluate_modulo(params, dataset.x_val, dataset.y_val)
  test_metrics = evaluate_modulo(params, dataset.x_test, dataset.y_test)
  return {
      'seed': dataset.seed,
      'num_classes': dataset.num_classes,
      'model_prime': dataset.model_prime,
      'permuted': dataset.permuted,
      'optimizer': optimizer_name,
      'vertex_capacity': vertex_capacity,
      'second_moment': second_moment,
      'kappa': kappa,
      'learning_rate': float(learning_rate),
      'steps': steps,
      'batch_size': n_train if use_full_batch else batch_size,
      'init_mode': init_mode,
      'failed': any_failed,
      'evictions': int(getattr(opt_state, 'eviction_count', 0)),
      'val': val_metrics,
      'test': test_metrics,
      'params': params,
  }


def encode_euclidean_scalar(x_with_bias: np.ndarray) -> np.ndarray:
  """Extracts raw integer column as shape `(N, 1)` float64."""
  return np.asarray(x_with_bias[:, :1], dtype=np.float64)


def encode_euclidean_onehot(
    x_with_bias: np.ndarray, *, base: int, depth: int = 8
) -> np.ndarray:
  """One-hot encoding of the lowest `depth` base-`base` digits of `x[:, 0]`."""
  cur = np.asarray(x_with_bias[:, 0], dtype=np.int64)
  n = len(cur)
  columns: list[np.ndarray] = []
  for _ in range(depth):
    digit = cur % base
    oh = np.zeros((n, base), dtype=np.float64)
    oh[np.arange(n), digit] = 1.0
    columns.append(oh)
    cur = cur // base
  return np.concatenate(columns, axis=1)


def train_euclidean_modulo_fit(
    dataset: ModuloDataset,
    *,
    representation: str = 'one_hot_digits',
    learning_rate: float = 0.1,
    epochs: int = 100,
    digit_depth: int = 8,
) -> dict[str, Any]:
  """Trains linear softmax regression with full-batch Adam in pure JAX."""
  if representation == 'raw_scalar':
    x_tr = encode_euclidean_scalar(dataset.x_train)
    x_va = encode_euclidean_scalar(dataset.x_val)
    x_te = encode_euclidean_scalar(dataset.x_test)
  elif representation == 'one_hot_digits':
    base = dataset.task_prime or dataset.model_prime
    x_tr = encode_euclidean_onehot(
        dataset.x_train, base=base, depth=digit_depth
    )
    x_va = encode_euclidean_onehot(dataset.x_val, base=base, depth=digit_depth)
    x_te = encode_euclidean_onehot(dataset.x_test, base=base, depth=digit_depth)
  else:
    raise ValueError(f'Unknown representation {representation!r}.')

  dim = x_tr.shape[1]
  num_classes = dataset.num_classes
  rng = np.random.default_rng(dataset.seed)
  # Match Flax lecun_normal variance (1 / in_features) and zero bias.
  w_init = rng.standard_normal((dim, num_classes)) / math.sqrt(dim)
  params = (
      jnp.asarray(w_init, dtype=jnp.float32),
      jnp.zeros((num_classes,), dtype=jnp.float32),
  )
  m = jax.tree.map(jnp.zeros_like, params)
  v = jax.tree.map(jnp.zeros_like, params)
  x_tr_j = jnp.asarray(x_tr, dtype=jnp.float32)
  y_tr_j = jnp.asarray(dataset.y_train)
  x_va_j = jnp.asarray(x_va, dtype=jnp.float32)
  x_te_j = jnp.asarray(x_te, dtype=jnp.float32)

  def ce_loss(p_tuple, x_in, y_in):
    w_arr, b_arr = p_tuple
    logits = x_in @ w_arr + b_arr
    log_probs = jax.nn.log_softmax(logits, axis=-1)
    return -jnp.mean(log_probs[jnp.arange(len(y_in)), y_in])

  @jax.jit
  def adam_step(p_tuple, m_t, v_t, step_idx):
    loss, grads = jax.value_and_grad(ce_loss)(p_tuple, x_tr_j, y_tr_j)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    new_m = jax.tree.map(
        lambda mi, gi: beta1 * mi + (1.0 - beta1) * gi, m_t, grads
    )
    new_v = jax.tree.map(
        lambda vi, gi: beta2 * vi + (1.0 - beta2) * (gi * gi), v_t, grads
    )
    bc1 = 1.0 - beta1**step_idx
    bc2 = 1.0 - beta2**step_idx
    new_p = jax.tree.map(
        lambda pi, mi, vi: pi
        - learning_rate * (mi / bc1) / (jnp.sqrt(vi / bc2) + eps),
        p_tuple,
        new_m,
        new_v,
    )
    return new_p, new_m, new_v, loss

  for t in range(1, epochs + 1):
    params, m, v, _ = adam_step(params, m, v, t)

  w_arr, b_arr = params
  val_acc = float(
      jnp.mean(jnp.argmax(x_va_j @ w_arr + b_arr, axis=-1) == dataset.y_val)
  )
  test_acc = float(
      jnp.mean(jnp.argmax(x_te_j @ w_arr + b_arr, axis=-1) == dataset.y_test)
  )
  return {
      'seed': dataset.seed,
      'representation': representation,
      'learning_rate': learning_rate,
      'epochs': epochs,
      'val': {'point_accuracy': val_acc},
      'test': {'point_accuracy': test_acc},
  }


def run(
    *,
    num_classes: int = 4,
    model_prime: int = 2,
    permuted: bool = False,
    optimizer_name: str = 'adam',
    vertex_capacity: int = 1,
    second_moment: str = 'scalar',
    seeds: Sequence[int] = (0,),
    kappas: Sequence[float] | None = None,
    steps: int = 200,
    batch_size: int | None = 32,
    init_mode: str = 'structure',
    domain_bound: int = DOMAIN_BOUND,
) -> dict[str, Any]:
  """Selects kappa per seed and summarizes validation and test accuracy."""
  if kappas is None:
    kappas = (
        _common.KAPPAS_ADAM if optimizer_name == 'adam' else KAPPAS_FIRST_ORDER
    )

  selected_runs: list[dict[str, Any]] = []
  for seed in seeds:
    dataset = generate_stratified_modulo_dataset(
        num_classes=num_classes,
        model_prime=model_prime,
        seed=seed,
        permuted=permuted,
        domain_bound=domain_bound,
    )
    candidates = [
        train_modulo_fit(
            dataset,
            optimizer_name=optimizer_name,
            kappa=float(kappa),
            steps=steps,
            batch_size=batch_size,
            init_mode=init_mode,
            vertex_capacity=vertex_capacity,
            second_moment=second_moment,
        )
        for kappa in kappas
    ]
    # Prefer non-failed runs; ties break toward smaller kappa.
    candidates.sort(key=lambda r: float(r['kappa']))
    best = max(
        candidates,
        key=lambda r: (not r['failed'], float(r['val']['point_accuracy'])),
    )
    selected_runs.append(best)
    print(
        f'mod{num_classes}_p{model_prime} seed={seed} '
        f'selected_kappa={best["kappa"]} '
        f'val_acc={best["val"]["point_accuracy"]:.4f} '
        f'test_acc={best["test"]["point_accuracy"]:.4f} '
        f'disk_acc={best["test"]["disk_accuracy"]:.4f} '
        f'loss={best["test"]["loss"]:.4f} '
        f'failed={best["failed"]} evictions={best["evictions"]}'
    )

  test_accs = [r['test']['point_accuracy'] for r in selected_runs]
  mean_test = float(np.mean(test_accs))
  std_test = float(np.std(test_accs))
  print(
      f'summary mod{num_classes} p={model_prime} permuted={permuted} '
      f'opt={optimizer_name} cap={vertex_capacity} sm={second_moment} '
      f'test_point_acc={mean_test:.4f}+/-{std_test:.4f}'
  )
  return {
      'num_classes': num_classes,
      'model_prime': model_prime,
      'permuted': permuted,
      'optimizer': optimizer_name,
      'vertex_capacity': vertex_capacity,
      'second_moment': second_moment,
      'selected_runs': selected_runs,
      'mean_test_point_accuracy': mean_test,
      'std_test_point_accuracy': std_test,
  }


def main(argv: Sequence[str]) -> None:
  del argv
  if flags.FLAGS.full:
    seeds = _common.DEFAULT_SEEDS
    kappas = None
    steps = 1000
    batch_size = 32
    domain_bound = DOMAIN_BOUND
  else:
    seeds = tuple(int(s) for s in flags.FLAGS.seeds.split(',') if s.strip())
    kappas = (
        tuple(float(k) for k in flags.FLAGS.kappas.split(',') if k.strip())
        if flags.FLAGS.kappas
        else None
    )
    steps = flags.FLAGS.steps
    batch_size = flags.FLAGS.batch_size
    domain_bound = flags.FLAGS.domain_bound
  run(
      num_classes=flags.FLAGS.num_classes,
      model_prime=flags.FLAGS.model_prime,
      permuted=flags.FLAGS.permuted,
      optimizer_name=flags.FLAGS.optimizer,
      vertex_capacity=flags.FLAGS.vertex_capacity,
      second_moment=flags.FLAGS.second_moment,
      seeds=seeds,
      kappas=kappas,
      steps=steps,
      batch_size=batch_size,
      init_mode=flags.FLAGS.init_mode,
      domain_bound=domain_bound,
  )


if __name__ == '__main__':
  flags.DEFINE_integer('num_classes', 4, 'Modulus classes (4 or 9).')
  flags.DEFINE_integer('model_prime', 2, 'Prime base p for PArray weights.')
  flags.DEFINE_boolean('permuted', False, 'Permute inputs over [0, 3600).')
  flags.DEFINE_enum(
      'optimizer', 'adam', ['adam', 'momentum', 'sgd'], 'Optimizer.'
  )
  flags.DEFINE_integer(
      'vertex_capacity',
      1,
      'Retained vertices per coordinate (use 64 with paired for paper'
      ' settings).',
  )
  flags.DEFINE_enum(
      'second_moment',
      'scalar',
      ['scalar', 'paired'],
      'Adam second-moment law (scalar default, paired for paper settings).',
  )
  flags.DEFINE_string('seeds', '0', 'Comma-separated split seeds.')
  flags.DEFINE_string(
      'kappas', '10.0', 'Comma-separated kappas (empty uses full grid).'
  )
  flags.DEFINE_integer('steps', 100, 'Optimization steps per fit.')
  flags.DEFINE_integer('batch_size', 32, 'Minibatch size (<=0 for full batch).')
  flags.DEFINE_enum(
      'init_mode', 'structure', ['structure', 'reference_anchor'], 'Init mode.'
  )
  flags.DEFINE_integer(
      'domain_bound',
      DOMAIN_BOUND,
      'Integer domain upper bound (multiple of 36).',
  )
  flags.DEFINE_boolean(
      'full', False, 'Run full 5-seed x 5-kappa 1000-step paper sweep.'
  )
  app.run(main)
