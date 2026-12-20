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

"""Quillian semantic memory classification (1,680 propositions) using padic_ml.

Ports the 28-head 2-adic affine classification benchmark over Martins (2025)
taxonomy coordinates (x, x', x'') and 4 relation indicators (ISA, IS, CAN, HAS):
- Proposition-level 80/20 outer split (1,344 train, 336 test) and 80/20 inner
  validation split (1,076 inner train, 268 validation).
- Per-head relation-grouped congruence initialization at scale <= 6 (R_ref=64).
- Binary 2-adic cross-entropy via `pml.stack([1, h], axis=-1)` and
  `pml.losses.softmax_cross_entropy`, one head at a time.
- Normalized maximal-norm rational point extraction and pooled AP / F1 / Acc.
- Whole-entity coordinate permutation control and 703-param Euclidean MLP.

Defaults use the compact optimizer settings (`--vertex_capacity=1`,
`--second_moment=scalar`). To reproduce one row of the published paper's
unbounded paired Adam table, pass:

  python -m examples.quillian --full --vertex_capacity=64 --second_moment=paired

with `--permuted` for the entity-permutation control, and verify that
`evictions=0` in the logged output. The Euclidean MLP baseline is exposed from
Python via `run_euclidean_quillian_mlp`.
"""

from collections.abc import Sequence
import csv
import dataclasses
import fractions
import hashlib
import math
import pathlib
from typing import Any

from absl import app
from absl import flags
import jax
import jax.numpy as jnp
import numpy as np
import padic_ml as pml
from examples import _common

QUILLIAN_CSV_SHA256 = (
    'f073197b633b3e3f4cbfc97290dfd726e17a1412d16cc9ced61af12c8a8ceb90'
)

PRIME = 2
MAX_SCALE = 6
REFERENCE_SCALE = PRIME**MAX_SCALE  # 64
NUM_ENTITIES = 15
NUM_RELATIONS = 4
NUM_PROPERTIES = 28
NUM_PROPOSITIONS = NUM_ENTITIES * NUM_RELATIONS * NUM_PROPERTIES  # 1680

# Entity coordinates (x, x', x'') from Martins (2025), Table 1:
#   x  = ISA taxonomy path (binary hierarchy code)
#   x' = color hierarchy (IS:green, IS:red, IS:yellow)
#   x''= HAS:leaves exception (plant, tree, pine)
MARTINS_ENTITY_COORDINATES: dict[str, tuple[int, int, int]] = {
    'living thing': (1, 0, 0),
    'plant': (4, 0, 1),
    'animal': (6, 0, 0),
    'tree': (16, 0, 1),
    'flower': (24, 0, 0),
    'bird': (18, 0, 0),
    'fish': (26, 0, 0),
    'pine': (64, 1, 1),
    'oak': (96, 0, 0),
    'rose': (72, 2, 0),
    'daisy': (104, 4, 0),
    'robin': (66, 2, 0),
    'canary': (98, 4, 0),
    'sunfish': (74, 4, 0),
    'salmon': (106, 2, 0),
}

ENTITIES = tuple(MARTINS_ENTITY_COORDINATES)
RELATIONS = ('ISA', 'IS', 'CAN', 'HAS')
ATTRIBUTES = (
    'living_thing',
    'plant',
    'animal',
    'tree',
    'flower',
    'bird',
    'fish',
    'pretty',
    'big',
    'living',
    'green',
    'red',
    'yellow',
    'tall',
    'grow',
    'move',
    'swim',
    'fly',
    'sing',
    'bark',
    'petals',
    'wings',
    'feathers',
    'scales',
    'gills',
    'roots',
    'skin',
    'leaves',
)
PROPERTIES = tuple(
    f'{rel}:{attr}'
    for rel, attr in (
        ('ISA', 'living_thing'),
        ('ISA', 'plant'),
        ('ISA', 'animal'),
        ('ISA', 'tree'),
        ('ISA', 'flower'),
        ('ISA', 'bird'),
        ('ISA', 'fish'),
        ('IS', 'pretty'),
        ('IS', 'big'),
        ('IS', 'living'),
        ('IS', 'green'),
        ('IS', 'red'),
        ('IS', 'yellow'),
        ('IS', 'tall'),
        ('CAN', 'grow'),
        ('CAN', 'move'),
        ('CAN', 'swim'),
        ('CAN', 'fly'),
        ('CAN', 'sing'),
        ('HAS', 'bark'),
        ('HAS', 'petals'),
        ('HAS', 'wings'),
        ('HAS', 'feathers'),
        ('HAS', 'scales'),
        ('HAS', 'gills'),
        ('HAS', 'roots'),
        ('HAS', 'skin'),
        ('HAS', 'leaves'),
    )
)

# Frozen head weights from Martins (2025), Table 2, keyed by (rel, attr):
# (entity_coord_index, weight, compatible_relation_bias).
MARTINS_TABLE_2: dict[
    tuple[str, str], tuple[int, fractions.Fraction, fractions.Fraction]
] = {
    ('ISA', 'living_thing'): (0, fractions.Fraction(1), fractions.Fraction(0)),
    ('ISA', 'plant'): (0, fractions.Fraction(1, 4), fractions.Fraction(0)),
    ('ISA', 'animal'): (0, fractions.Fraction(1, 4), fractions.Fraction(-1, 2)),
    ('ISA', 'tree'): (0, fractions.Fraction(1, 16), fractions.Fraction(0)),
    ('ISA', 'flower'): (
        0,
        fractions.Fraction(1, 16),
        fractions.Fraction(-1, 2),
    ),
    ('ISA', 'bird'): (0, fractions.Fraction(1, 16), fractions.Fraction(-1, 8)),
    ('ISA', 'fish'): (0, fractions.Fraction(1, 16), fractions.Fraction(-5, 8)),
    ('IS', 'pretty'): (0, fractions.Fraction(1, 16), fractions.Fraction(-1, 2)),
    ('IS', 'big'): (0, fractions.Fraction(1, 16), fractions.Fraction(0)),
    ('IS', 'living'): (0, fractions.Fraction(1), fractions.Fraction(0)),
    ('IS', 'green'): (1, fractions.Fraction(1, 2), fractions.Fraction(-1, 2)),
    ('IS', 'red'): (1, fractions.Fraction(1, 4), fractions.Fraction(-1, 2)),
    ('IS', 'yellow'): (1, fractions.Fraction(1, 8), fractions.Fraction(-1, 2)),
    ('IS', 'tall'): (0, fractions.Fraction(1, 64), fractions.Fraction(-1, 2)),
    ('CAN', 'grow'): (0, fractions.Fraction(1), fractions.Fraction(0)),
    ('CAN', 'move'): (0, fractions.Fraction(1, 4), fractions.Fraction(-1, 2)),
    ('CAN', 'swim'): (0, fractions.Fraction(1, 16), fractions.Fraction(-5, 8)),
    ('CAN', 'fly'): (0, fractions.Fraction(1, 16), fractions.Fraction(-1, 8)),
    ('CAN', 'sing'): (
        0,
        fractions.Fraction(1, 64),
        fractions.Fraction(-17, 32),
    ),
    ('HAS', 'bark'): (0, fractions.Fraction(1, 16), fractions.Fraction(0)),
    ('HAS', 'petals'): (
        0,
        fractions.Fraction(1, 16),
        fractions.Fraction(-1, 2),
    ),
    ('HAS', 'wings'): (0, fractions.Fraction(1, 16), fractions.Fraction(-1, 8)),
    ('HAS', 'feathers'): (
        0,
        fractions.Fraction(1, 16),
        fractions.Fraction(-1, 8),
    ),
    ('HAS', 'scales'): (
        0,
        fractions.Fraction(1, 16),
        fractions.Fraction(-5, 8),
    ),
    ('HAS', 'gills'): (0, fractions.Fraction(1, 16), fractions.Fraction(-5, 8)),
    ('HAS', 'roots'): (0, fractions.Fraction(1, 4), fractions.Fraction(0)),
    ('HAS', 'skin'): (0, fractions.Fraction(1, 4), fractions.Fraction(-1, 2)),
}
_TABLE_2_RELATION = {attr: rel for rel, attr in MARTINS_TABLE_2}
_TABLE_2_RELATION['leaves'] = 'HAS'

# Paper reported metrics (mean +/- std over 5 seeds, Table 2) for checks.
PAPER_QUILLIAN_METRICS: dict[str, dict[str, tuple[float, float]]] = {
    '2adic_linear_adam': {
        'f1': (0.804, 0.034),
        'average_precision': (0.816, 0.037),
        'accuracy': (0.973, 0.004),
    },
    'permuted_2adic_linear_adam': {
        'f1': (0.470, 0.092),
        'average_precision': (0.551, 0.077),
        'accuracy': (0.915, 0.014),
    },
    'euclidean_mlp_adam': {
        'f1': (0.844, 0.053),
        'average_precision': (0.879, 0.042),
        'accuracy': (0.976, 0.008),
    },
    'always_negative': {
        'f1': (0.000, 0.000),
        'average_precision': (0.080, 0.004),
        'accuracy': (0.920, 0.004),
    },
}


@dataclasses.dataclass(frozen=True)
class QuillianDataset:
  """All 1,680 Quillian propositions in canonical Martins order."""

  x_3coord: (
      np.ndarray
  )  # (1680, 7): [x, x', x'', rel_ISA, rel_IS, rel_CAN, rel_HAS]
  x_onehot: np.ndarray  # (1680, 19): [15 entities, 4 relations]
  entity_indices: np.ndarray
  relation_indices: np.ndarray
  property_indices: np.ndarray
  labels: np.ndarray
  entities: tuple[str, ...]
  relations: tuple[str, ...]
  properties: tuple[str, ...]
  csv_sha256: str


@dataclasses.dataclass(frozen=True)
class StructureInitialization:
  """Training-only relation-grouped congruence initialization for one head."""

  main: int
  scale: int
  in_disk_negatives: int
  positive_groups: int
  eligible: bool
  status: str


def martins_paper_weights(attribute: str) -> tuple[fractions.Fraction, ...]:
  """Returns the exact 7-element rational weight vector from Martins Table 2."""
  relation = _TABLE_2_RELATION[attribute]
  if attribute == 'leaves':
    active_weight = fractions.Fraction(1, 4)
    entity_weights = [
        active_weight,
        fractions.Fraction(0),
        fractions.Fraction(1, 2),
    ]
    compatible_bias = fractions.Fraction(0)
  else:
    coord, active_weight, compatible_bias = MARTINS_TABLE_2[
        (relation, attribute)
    ]
    entity_weights = [fractions.Fraction(0)] * 3
    entity_weights[coord] = active_weight
  biases = {rel: -active_weight / 2 for rel in RELATIONS}
  biases[relation] = compatible_bias
  return tuple(entity_weights + [biases[rel] for rel in RELATIONS])


def find_csv_path(csv_path: str | pathlib.Path | None = None) -> pathlib.Path:
  """Locates `quillian_1680.csv` next to this module or under `examples/`."""
  if csv_path is not None:
    return pathlib.Path(csv_path)
  candidates = [
      pathlib.Path(__file__).parent / 'data' / 'quillian_1680.csv',
      pathlib.Path(__file__).resolve().parent / 'data' / 'quillian_1680.csv',
      pathlib.Path('examples/data/quillian_1680.csv'),
  ]
  for cand in candidates:
    if cand.exists():
      return cand
  raise FileNotFoundError(
      'Cannot locate quillian_1680.csv; tried: '
      + ', '.join(str(c) for c in candidates)
  )


def load_quillian_dataset(
    csv_path: str | pathlib.Path | None = None,
    *,
    verify_hash: bool = True,
) -> QuillianDataset:
  """Loads and validates the 1,680 Quillian propositions from CSV."""
  resolved = find_csv_path(csv_path)
  sha256 = hashlib.sha256(resolved.read_bytes()).hexdigest()
  if verify_hash and sha256 != QUILLIAN_CSV_SHA256:
    raise ValueError(
        f'quillian_1680.csv SHA256 mismatch: expected {QUILLIAN_CSV_SHA256}, '
        f'got {sha256}.'
    )

  with open(resolved, encoding='utf-8', newline='') as stream:
    reader = csv.DictReader(stream)
    expected_fields = ['entity', 'x', 'x_str', 'property', 'label']
    if reader.fieldnames != expected_fields:
      raise ValueError(
          f'Expected CSV fields {expected_fields}, got {reader.fieldnames}.'
      )
    rows = list(reader)

  if len(rows) != NUM_PROPOSITIONS:
    raise ValueError(f'Expected {NUM_PROPOSITIONS} rows, got {len(rows)}.')

  entity_to_idx = {e: i for i, e in enumerate(ENTITIES)}
  rel_to_idx = {r: i for i, r in enumerate(RELATIONS)}
  attr_to_idx = {a: i for i, a in enumerate(ATTRIBUTES)}

  ent_indices = np.zeros(NUM_PROPOSITIONS, dtype=np.int64)
  rel_indices = np.zeros(NUM_PROPOSITIONS, dtype=np.int64)
  prop_indices = np.zeros(NUM_PROPOSITIONS, dtype=np.int64)
  labels = np.zeros(NUM_PROPOSITIONS, dtype=np.int64)
  x_3coord = np.zeros((NUM_PROPOSITIONS, 7), dtype=np.int64)
  x_onehot = np.zeros((NUM_PROPOSITIONS, 19), dtype=np.float64)

  seen: set[tuple[str, str, str]] = set()
  for idx, row in enumerate(rows):
    entity = row['entity']
    if entity not in entity_to_idx:
      raise ValueError(f'Unknown entity {entity!r} at row {idx + 2}.')
    relation, attribute = row['property'].split(':', 1)
    if relation not in rel_to_idx or attribute not in attr_to_idx:
      raise ValueError(
          f'Unknown property {row["property"]!r} at row {idx + 2}.'
      )
    key = (entity, relation, attribute)
    if key in seen:
      raise ValueError(f'Duplicate proposition {key!r} at row {idx + 2}.')
    seen.add(key)

    expected_x = MARTINS_ENTITY_COORDINATES[entity][0]
    csv_x = int(row['x'])
    label = int(row['label'])
    if csv_x != expected_x or row['x_str'] != format(expected_x, 'b'):
      raise ValueError(f'Coordinate mismatch for {entity!r} at row {idx + 2}.')
    if label not in (0, 1):
      raise ValueError(f'Non-binary label {label} at row {idx + 2}.')

    e_idx = entity_to_idx[entity]
    r_idx = rel_to_idx[relation]
    a_idx = attr_to_idx[attribute]
    ent_indices[idx] = e_idx
    rel_indices[idx] = r_idx
    prop_indices[idx] = a_idx
    labels[idx] = label
    x_3coord[idx, :3] = MARTINS_ENTITY_COORDINATES[entity]
    x_3coord[idx, 3 + r_idx] = 1
    x_onehot[idx, e_idx] = 1.0
    x_onehot[idx, NUM_ENTITIES + r_idx] = 1.0

  return QuillianDataset(
      x_3coord=x_3coord,
      x_onehot=x_onehot,
      entity_indices=ent_indices,
      relation_indices=rel_indices,
      property_indices=prop_indices,
      labels=labels,
      entities=ENTITIES,
      relations=RELATIONS,
      properties=PROPERTIES,
      csv_sha256=sha256,
  )


def permute_entity_coordinates(
    dataset: QuillianDataset, seed: int
) -> QuillianDataset:
  """Reassigns `(x, x', x'')` across the 15 entities per `seed`."""
  perm = np.random.default_rng(seed).permutation(NUM_ENTITIES)
  coord_table = np.array(
      [MARTINS_ENTITY_COORDINATES[ENTITIES[p_i]] for p_i in perm],
      dtype=np.int64,
  )
  new_x_3coord = dataset.x_3coord.copy()
  new_x_3coord[:, :3] = coord_table[dataset.entity_indices]
  return dataclasses.replace(dataset, x_3coord=new_x_3coord)


def make_proposition_splits(
    seed: int,
    *,
    n_propositions: int = NUM_PROPOSITIONS,
    train_fraction: float = 0.8,
    validation_fraction: float = 0.2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
  """Returns `(inner_train_idx, val_idx, outer_train_idx, test_idx)`."""
  perm = np.random.default_rng(seed).permutation(n_propositions)
  n_outer_train = int(n_propositions * train_fraction)
  outer_train = perm[:n_outer_train]
  test = perm[n_outer_train:]
  n_val = int(len(outer_train) * validation_fraction)
  if n_val == 0:
    raise ValueError('Validation split would be empty.')
  inner_train = outer_train[:-n_val]
  val = outer_train[-n_val:]
  return inner_train, val, outer_train, test


def select_structure_initialization(
    x: np.ndarray,
    labels: np.ndarray,
    *,
    prime: int = PRIME,
    maximum_scale: int = MAX_SCALE,
    feature_coordinates: Sequence[int] = (0, 1, 2),
    group_coordinates: Sequence[int] = (3, 4, 5, 6),
) -> StructureInitialization:
  """Selects feature coordinate and scale via positive-disk separation."""
  values = np.asarray(x)
  targets = np.asarray(labels)
  groups: dict[tuple[int, ...], list[int]] = {}
  for idx, row in enumerate(values):
    key = tuple(int(row[c]) for c in group_coordinates)
    groups.setdefault(key, []).append(idx)

  positive_groups: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
  for indices in groups.values():
    pos = tuple(i for i in indices if targets[i] == 1)
    neg = tuple(i for i in indices if targets[i] == 0)
    if pos:
      positive_groups.append((pos, neg))

  if not positive_groups:
    return StructureInitialization(
        main=int(feature_coordinates[0]),
        scale=maximum_scale,
        in_disk_negatives=0,
        positive_groups=0,
        eligible=False,
        status='no_positive_support',
    )

  best: StructureInitialization | None = None
  for feat in feature_coordinates:
    col = [int(v) for v in values[:, feat]]
    modulus = 1
    for scale in range(maximum_scale + 1):
      compatible = True
      neg_hits = 0
      for pos, neg in positive_groups:
        residues = {col[i] % modulus for i in pos}
        if len(residues) != 1:
          compatible = False
          break
        neg_hits += sum(col[i] % modulus in residues for i in neg)
      if compatible:
        cand = StructureInitialization(
            main=int(feat),
            scale=scale,
            in_disk_negatives=int(neg_hits),
            positive_groups=len(positive_groups),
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

  assert best is not None
  return best


def initialize_head_weights(
    x_train_h: np.ndarray,
    y_train_h: np.ndarray,
    *,
    dtype: Any,
    prime: int = PRIME,
    maximum_scale: int = MAX_SCALE,
) -> tuple[dict[str, pml.PArray], StructureInitialization]:
  """Initializes 7-dimensional `PArray` weights for one Quillian binary head."""
  init_receipt = select_structure_initialization(
      x_train_h,
      y_train_h,
      prime=prime,
      maximum_scale=maximum_scale,
      feature_coordinates=(0, 1, 2),
      group_coordinates=(3, 4, 5, 6),
  )
  units = np.zeros(7, dtype=np.int64)
  valuations = np.zeros(7, dtype=np.int64)
  log_radii = np.full(7, float(init_receipt.scale), dtype=np.float32)

  units[init_receipt.main] = 1
  valuations[init_receipt.main] = -init_receipt.scale
  log_radii[init_receipt.main] = 0.0

  w = pml.array(
      unit=jnp.asarray(units, dtype=dtype),
      valuation=jnp.asarray(valuations, dtype=dtype),
      log_radius=jnp.asarray(log_radii, dtype=jnp.float32),
      p=prime,
  )
  return {'w': w}, init_receipt


def binary_logits_disks(
    params: dict[str, pml.PArray], x: jax.Array
) -> pml.PArray:
  """Stacks exact point `1` (class 0 logit 0) with scalar output `x @ w`."""
  h = x @ params['w']
  anchor = pml.array(
      jnp.ones(h.unit.shape, dtype=h.unit.dtype), p=params['w'].p
  )
  return pml.stack([anchor, h], axis=-1)


def head_loss_fn(
    params: dict[str, pml.PArray], x: jax.Array, labels: jax.Array
) -> jax.Array:
  """Mean binary cross-entropy of one head over a batch."""
  return pml.losses.softmax_cross_entropy(
      binary_logits_disks(params, x), labels
  ).mean()


def joint_multihead_loss(
    params: dict[str, pml.PArray], x: jax.Array, labels_2d: jax.Array
) -> jax.Array:
  """Binary cross-entropy of all heads at once, losses of shape `(batch, H)`.

  Column h of `params['w']` is head h. `pml.value_and_grad` treats each
  (example, head) loss entry separately, so heads that share no coordinate
  fall in separate coupled groups.

  Args:
    params: `{'w': PArray}` with one column of weights per head.
    x: `(batch, features)` integer inputs.
    labels_2d: `(batch, H)` binary labels, one column per head.

  Returns:
    The mean binary cross-entropy over all examples and heads.
  """
  return pml.losses.softmax_cross_entropy(
      binary_logits_disks(params, x), labels_2d
  ).mean()


def extract_parameter_points(w: pml.PArray) -> tuple[fractions.Fraction, ...]:
  """Extracts normalized maximal-norm rational weights from a 1D `PArray`."""
  return tuple(_common.extract_parameter_points(w).ravel())


def average_precision_step(
    labels: Sequence[int], scores: Sequence[float]
) -> float:
  """Step average precision grouping equal-score rows together."""
  pairs = [(int(y), float(s)) for y, s in zip(labels, scores, strict=True)]
  if any(y not in (0, 1) or math.isnan(s) for y, s in pairs):
    raise ValueError('Binary labels and finite-or-infinite scores required.')
  positives = sum(y for y, _ in pairs)
  if positives == 0:
    return 0.0
  pairs.sort(key=lambda pair: -pair[1])
  tp = 0
  numerator = 0.0
  start = 0
  while start < len(pairs):
    end = start + 1
    while end < len(pairs) and pairs[end][1] == pairs[start][1]:
      end += 1
    added = sum(y for y, _ in pairs[start:end])
    tp += added
    numerator += added * tp / end
    start = end
  return numerator / positives


def binary_classification_metrics(
    labels: Sequence[int] | np.ndarray,
    predictions: Sequence[int] | np.ndarray,
    scores: Sequence[float] | np.ndarray,
) -> dict[str, Any]:
  """Computes accuracy, F1, step AP, balanced accuracy, and positive rate."""
  y_arr = [int(y) for y in labels]
  p_arr = [int(p) for p in predictions]
  s_arr = [float(s) for s in scores]
  n = len(y_arr)
  if n == 0:
    return {'n': 0}
  tp = sum(y == 1 and p == 1 for y, p in zip(y_arr, p_arr, strict=True))
  fp = sum(y == 0 and p == 1 for y, p in zip(y_arr, p_arr, strict=True))
  fn = sum(y == 1 and p == 0 for y, p in zip(y_arr, p_arr, strict=True))
  tn = sum(y == 0 and p == 0 for y, p in zip(y_arr, p_arr, strict=True))
  correct = tp + tn
  pos_total = tp + fn
  neg_total = tn + fp
  tpr = tp / pos_total if pos_total else 0.0
  tnr = tn / neg_total if neg_total else 0.0
  f1_denom = 2 * tp + fp + fn
  return {
      'n': n,
      'correct': correct,
      'accuracy': correct / n,
      'f1': 2.0 * tp / f1_denom if f1_denom else 0.0,
      'average_precision': average_precision_step(y_arr, s_arr),
      'balanced_accuracy': 0.5 * (tpr + tnr),
      'positive_prediction_rate': (tp + fp) / n,
      'true_positives': tp,
      'false_positives': fp,
      'false_negatives': fn,
      'positive_labels': pos_total,
      'positive_predictions': tp + fp,
  }


def evaluate_point_heads(
    head_points: dict[int, tuple[fractions.Fraction, ...]],
    x_eval: np.ndarray,
    prop_eval: np.ndarray,
    y_eval: np.ndarray,
    *,
    prime: int = PRIME,
) -> dict[str, Any]:
  """Evaluates rational point readouts across any head-matched propositions."""
  preds: list[int] = []
  scores: list[float] = []
  labels: list[int] = []
  for row_i in range(len(y_eval)):
    h = int(prop_eval[row_i])
    if h not in head_points:
      continue
    weights = head_points[h]
    row = x_eval[row_i]
    center = sum(
        (fractions.Fraction(int(row[j])) * weights[j] for j in range(7)),
        fractions.Fraction(0),
    )
    norm = _common.padic_norm_fraction(center, prime)
    preds.append(1 if norm <= 1.0 else 0)
    scores.append(1.0 / (1.0 + norm))
    labels.append(int(y_eval[row_i]))
  return binary_classification_metrics(labels, preds, scores)


def evaluate_disk_heads(
    head_params: dict[int, dict[str, pml.PArray]],
    x_eval: np.ndarray,
    prop_eval: np.ndarray,
    y_eval: np.ndarray,
) -> dict[str, Any]:
  """Evaluates hard disk predictions `|x @ w|_p <= 1` for trained heads."""
  preds: list[int] = []
  scores: list[float] = []
  labels: list[int] = []
  for h, params in sorted(head_params.items()):
    mask = prop_eval == h
    if not np.any(mask):
      continue
    xh = jnp.asarray(x_eval[mask])
    yh = y_eval[mask]
    norms = np.asarray(abs(xh @ params['w']), dtype=np.float64)
    for norm, y_val in zip(norms, yh, strict=True):
      preds.append(1 if norm <= 1.0 else 0)
      scores.append(1.0 / (1.0 + float(norm)))
      labels.append(int(y_val))
  return binary_classification_metrics(labels, preds, scores)


def train_quillian_heads(
    dataset: QuillianDataset,
    train_idx: np.ndarray,
    *,
    heads: Sequence[int] = tuple(range(NUM_PROPERTIES)),
    optimizer_name: str = 'adam',
    kappa: float = 1.0,
    steps: int = 2000,
    batch_size: int = 32,
    seed: int = 0,
    b1: float = 0.9,
    b2: float = 0.999,
    eps: float = 1e-8,
    vertex_capacity: int = 1,
    second_moment: str = 'scalar',
) -> tuple[
    dict[int, dict[str, pml.PArray]],
    dict[int, tuple[fractions.Fraction, ...]],
    int,
    int,
]:
  """Trains selected Quillian binary heads independently under one `kappa`.

  Reuses a single jitted update function across heads sharing a batch shape to
  avoid per-head XLA recompilation while folding the head index into each
  head's PRNG key and tie-breaking seed.

  Args:
    dataset: Loaded `QuillianDataset` instance.
    train_idx: Proposition row indices included in the training split.
    heads: Property indices (`0..27`) to train.
    optimizer_name: Optimizer name (`'adam'`, `'momentum'`, or `'sgd'`).
    kappa: Step-size multiplier applied to the reference scale.
    steps: Number of training updates per head.
    batch_size: Maximum minibatch size per head.
    seed: Base PRNG seed.
    b1: First-moment decay parameter.
    b2: Second-moment decay parameter for Adam.
    eps: Denominator floor for Adam speed scaling.
    vertex_capacity: Retained vertices per coordinate under LRU eviction.
    second_moment: Adam second-moment law (`'scalar'` or `'paired'`).

  Returns:
    Tuple `(head_params, head_points, failed_count, total_evictions)`.
  """
  learning_rate = float(kappa) * float(REFERENCE_SCALE) * (1.0 - 1.0 / PRIME)
  base_key = jax.random.key(seed)
  step_fn = _common.make_train_step(
      head_loss_fn,
      optimizer_name=optimizer_name,
      learning_rate=learning_rate,
      b1=b1,
      b2=b2,
      eps=eps,
      vertex_capacity=vertex_capacity,
      second_moment=second_moment,
  )

  x_tr_all = dataset.x_3coord[train_idx]
  p_tr_all = dataset.property_indices[train_idx]
  y_tr_all = dataset.labels[train_idx]
  target_dtype = jnp.asarray(x_tr_all[:1]).dtype

  head_params: dict[int, dict[str, pml.PArray]] = {}
  head_points: dict[int, tuple[fractions.Fraction, ...]] = {}
  failed_count = 0
  total_evictions = 0

  for h in heads:
    mask = p_tr_all == h
    xh_np = x_tr_all[mask]
    yh_np = y_tr_all[mask]
    params, _ = initialize_head_weights(
        xh_np, yh_np, dtype=target_dtype, prime=PRIME, maximum_scale=MAX_SCALE
    )
    head_key = jax.random.fold_in(base_key, int(h))
    head_opt = _common.make_optimizer(
        optimizer_name=optimizer_name,
        learning_rate=learning_rate,
        key=head_key,
        b1=b1,
        b2=b2,
        eps=eps,
        vertex_capacity=vertex_capacity,
        second_moment=second_moment,
    )
    opt_state = head_opt.init(params)
    n_h = len(yh_np)
    head_failed = False
    if n_h > 0 and steps > 0:
      xh_jax = jnp.asarray(xh_np)
      yh_jax = jnp.asarray(yh_np)
      eff_bs = min(batch_size, n_h) if batch_size > 0 else n_h
      rng = np.random.default_rng(seed * 100 + h)
      for _ in range(steps):
        if eff_bs >= n_h:
          xb, yb = xh_jax, yh_jax
        else:
          b_idx = rng.choice(n_h, size=eff_bs, replace=False)
          xb = xh_jax[b_idx]
          yb = yh_jax[b_idx]
        params, opt_state, loss = step_fn(params, opt_state, xb, yb)
        if not bool(jnp.isfinite(loss)):
          head_failed = True
    if head_failed:
      failed_count += 1
    total_evictions += int(getattr(opt_state, 'eviction_count', 0))
    head_params[h] = params
    head_points[h] = extract_parameter_points(params['w'])

  return head_params, head_points, failed_count, total_evictions


def run_euclidean_quillian_mlp(
    dataset: QuillianDataset,
    train_idx: np.ndarray,
    eval_idx: np.ndarray,
    *,
    learning_rate: float = 0.1,
    epochs: int = 1000,
    seed: int = 0,
) -> dict[str, Any]:
  """Trains the 703-parameter Rumelhart-style Euclidean MLP baseline."""
  e_tr = dataset.x_onehot[train_idx, :15]
  r_tr = dataset.x_onehot[train_idx, 15:19]
  p_tr = dataset.property_indices[train_idx]
  y_tr = dataset.labels[train_idx].astype(np.float64)

  e_ev = dataset.x_onehot[eval_idx, :15]
  r_ev = dataset.x_onehot[eval_idx, 15:19]
  p_ev = dataset.property_indices[eval_idx]
  y_ev = dataset.labels[eval_idx]

  n_tr = len(train_idx)
  param_count = 15 * 6 + 11 * 15 + 15 * 28 + 28  # 703
  rng = np.random.default_rng(seed)
  w_rep = rng.standard_normal((15, 6)) * 0.1
  w_hid = rng.standard_normal((11, 15)) * 0.1
  w_out = rng.standard_normal((15, 28)) * 0.1
  b_out = np.zeros((28,), dtype=np.float64)

  moments = [
      (np.zeros_like(w_rep), np.zeros_like(w_rep)),
      (np.zeros_like(w_hid), np.zeros_like(w_hid)),
      (np.zeros_like(w_out), np.zeros_like(w_out)),
      (np.zeros_like(b_out), np.zeros_like(b_out)),
  ]
  beta1, beta2, eps = 0.9, 0.999, 1e-8
  rows_tr = np.arange(n_tr)

  for epoch in range(1, epochs + 1):
    rep = e_tr @ w_rep
    hid_in = np.concatenate([rep, r_tr, np.ones((n_tr, 1))], axis=1)
    hid = 1.0 / (1.0 + np.exp(-np.clip(hid_in @ w_hid, -50.0, 50.0)))
    logits = hid @ w_out + b_out
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -50.0, 50.0)))

    dlogits = np.zeros((n_tr, 28), dtype=np.float64)
    dlogits[rows_tr, p_tr] = (probs[rows_tr, p_tr] - y_tr) / float(n_tr)

    dw_out = hid.T @ dlogits
    db_out = np.sum(dlogits, axis=0)
    dhid = (dlogits @ w_out.T) * hid * (1.0 - hid)
    dw_hid = hid_in.T @ dhid
    drep = (dhid @ w_hid.T)[:, :6]
    dw_rep = e_tr.T @ drep

    for (w, dw), (mw, vw) in zip(
        [(w_rep, dw_rep), (w_hid, dw_hid), (w_out, dw_out), (b_out, db_out)],
        moments,
        strict=True,
    ):
      mw[:] = beta1 * mw + (1.0 - beta1) * dw
      vw[:] = beta2 * vw + (1.0 - beta2) * (dw * dw)
      m_hat = mw / (1.0 - beta1**epoch)
      v_hat = vw / (1.0 - beta2**epoch)
      w -= learning_rate * m_hat / (np.sqrt(v_hat) + eps)

  rep_ev = e_ev @ w_rep
  hid_in_ev = np.concatenate(
      [rep_ev, r_ev, np.ones((len(eval_idx), 1))], axis=1
  )
  hid_ev = 1.0 / (1.0 + np.exp(-np.clip(hid_in_ev @ w_hid, -50.0, 50.0)))
  logits_ev = hid_ev @ w_out + b_out
  scores_ev = logits_ev[np.arange(len(eval_idx)), p_ev]
  probs_ev = 1.0 / (1.0 + np.exp(-np.clip(scores_ev, -50.0, 50.0)))
  preds_ev = (scores_ev >= 0.0).astype(np.int64)
  metrics = binary_classification_metrics(y_ev, preds_ev, probs_ev)
  metrics['param_count'] = param_count
  return metrics


def run(
    *,
    permuted: bool = False,
    optimizer_name: str = 'adam',
    vertex_capacity: int = 1,
    second_moment: str = 'scalar',
    seeds: Sequence[int] = (0,),
    kappas: Sequence[float] = (1.0,),
    heads: Sequence[int] = (0, 1, 2, 3),
    steps: int = 200,
    batch_size: int = 32,
    outer_refit: bool = True,
) -> dict[str, Any]:
  """Runs per-seed kappa selection by pooled validation AP and outer test."""
  base_dataset = load_quillian_dataset()
  sorted_kappas = sorted(float(k) for k in kappas)
  head_tuple = tuple(int(h) for h in heads)
  comparable = set(head_tuple) == set(range(NUM_PROPERTIES))

  seed_results: list[dict[str, Any]] = []
  for seed in seeds:
    dataset = (
        permute_entity_coordinates(base_dataset, seed)
        if permuted
        else base_dataset
    )
    inner_train, val_idx, outer_train, test_idx = make_proposition_splits(seed)

    val_candidates: list[tuple[float, dict[str, Any]]] = []
    for kappa in sorted_kappas:
      _, val_points, failed, evictions = train_quillian_heads(
          dataset,
          inner_train,
          heads=head_tuple,
          optimizer_name=optimizer_name,
          kappa=kappa,
          steps=steps,
          batch_size=batch_size,
          seed=seed,
          vertex_capacity=vertex_capacity,
          second_moment=second_moment,
      )
      val_m = evaluate_point_heads(
          val_points,
          dataset.x_3coord[val_idx],
          dataset.property_indices[val_idx],
          dataset.labels[val_idx],
      )
      val_m['kappa'] = kappa
      val_m['failed_heads'] = failed
      val_m['evictions'] = evictions
      val_candidates.append((kappa, val_m))

    best_kappa, best_val = max(
        val_candidates,
        key=lambda item: (
            item[1]['failed_heads'] == 0,
            float(item[1].get('average_precision', 0.0)),
            -item[0],
        ),
    )

    if outer_refit:
      test_params, test_points, test_failed, test_evictions = (
          train_quillian_heads(
              dataset,
              outer_train,
              heads=head_tuple,
              optimizer_name=optimizer_name,
              kappa=best_kappa,
              steps=steps,
              batch_size=batch_size,
              seed=seed,
              vertex_capacity=vertex_capacity,
              second_moment=second_moment,
          )
      )
      test_m = evaluate_point_heads(
          test_points,
          dataset.x_3coord[test_idx],
          dataset.property_indices[test_idx],
          dataset.labels[test_idx],
      )
      test_m['disk_accuracy'] = evaluate_disk_heads(
          test_params,
          dataset.x_3coord[test_idx],
          dataset.property_indices[test_idx],
          dataset.labels[test_idx],
      ).get('accuracy')
      test_m['failed_heads'] = test_failed
      test_m['evictions'] = test_evictions
    else:
      test_m = {'n': 0}

    seed_results.append({
        'seed': seed,
        'selected_kappa': best_kappa,
        'val': best_val,
        'test': test_m,
    })
    print(
        f'quillian permuted={permuted} seed={seed} heads={len(head_tuple)}'
        f' selected_kappa={best_kappa}'
        f' val_ap={best_val.get("average_precision", 0.0):.4f}'
        f' test_f1={test_m.get("f1", 0.0):.4f}'
        f' test_ap={test_m.get("average_precision", 0.0):.4f}'
        f' test_acc={test_m.get("accuracy", 0.0):.4f}'
        f' failed_heads={test_m.get("failed_heads", 0)}'
        f' evictions={test_m.get("evictions", 0)}'
    )

  return {
      'permuted': permuted,
      'optimizer': optimizer_name,
      'vertex_capacity': vertex_capacity,
      'second_moment': second_moment,
      'heads': head_tuple,
      'comparable_to_full_quillian': comparable,
      'steps': steps,
      'seed_results': seed_results,
  }


def main(argv: Sequence[str]) -> None:
  del argv
  if flags.FLAGS.full:
    seeds = _common.DEFAULT_SEEDS
    kappas = _common.KAPPAS_ADAM
    heads = tuple(range(NUM_PROPERTIES))
    steps = 2000
    batch_size = 32
    outer_refit = True
  else:
    seeds = tuple(int(s) for s in flags.FLAGS.seeds.split(',') if s.strip())
    kappas = tuple(float(k) for k in flags.FLAGS.kappas.split(',') if k.strip())
    if flags.FLAGS.heads == 'all':
      heads = tuple(range(NUM_PROPERTIES))
    else:
      heads = tuple(int(h) for h in flags.FLAGS.heads.split(',') if h.strip())
    steps = flags.FLAGS.steps
    batch_size = flags.FLAGS.batch_size
    outer_refit = flags.FLAGS.outer_refit
  run(
      permuted=flags.FLAGS.permuted,
      optimizer_name=flags.FLAGS.optimizer,
      vertex_capacity=flags.FLAGS.vertex_capacity,
      second_moment=flags.FLAGS.second_moment,
      seeds=seeds,
      kappas=kappas,
      heads=heads,
      steps=steps,
      batch_size=batch_size,
      outer_refit=outer_refit,
  )


if __name__ == '__main__':
  flags.DEFINE_boolean('permuted', False, 'Permute entity coordinate triples.')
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
  flags.DEFINE_string('kappas', '1.0', 'Comma-separated kappa values.')
  flags.DEFINE_string(
      'heads', '0,1,2,3', 'Comma-separated head indices or "all".'
  )
  flags.DEFINE_integer('steps', 100, 'Optimization steps per head.')
  flags.DEFINE_integer('batch_size', 32, 'Minibatch size per head.')
  flags.DEFINE_boolean(
      'outer_refit', True, 'Refit selected kappa on full outer train split.'
  )
  flags.DEFINE_boolean(
      'full',
      False,
      'Run full 5-seed x 5-kappa x 28-head 2000-step paper sweep.',
  )
  app.run(main)
