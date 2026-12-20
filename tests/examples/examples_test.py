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

"""Tests for the padic_ml examples and the modulo and Quillian runners."""

import fractions
import math
from unittest import mock

from absl.testing import absltest
import jax
import jax.numpy as jnp
import numpy as np
import padic_ml as pml
from examples import _common
from examples import classification
from examples import modulo
from examples import quillian
from examples import regression


class ExamplesTest(absltest.TestCase):

  def test_nonzero_valuation_rejects_zero(self):
    with self.assertRaises(ValueError):
      _common.nonzero_valuation(0, 2)

  def test_nonzero_valuation_counts_prime_factors(self):
    self.assertEqual(_common.nonzero_valuation(12, 2), 2)

  def test_classification_example_recovers_accuracy(self):
    _, recovered_mod_3, target_mod_3, final_loss, final_acc = (
        classification.run(steps=6)
    )
    self.assertEqual(final_acc, 1.0)
    self.assertLess(final_loss, 0.7)
    self.assertEqual(recovered_mod_3, [1, 1, 2])
    self.assertEqual(target_mod_3, [1, 1, 2])

  def test_regression_example_recovers_weights(self):
    w_true = (19, 41, 73)
    params, final_loss = regression.run(steps=20, w_true=w_true)
    self.assertLess(final_loss, 0.02)
    np.testing.assert_array_equal(params['w'].center, w_true)

  def test_readme_quickstart_recovers_weights(self):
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
    optimizer = pml.optimizers.adam(learning_rate=1.0, key=0, rules=rules)
    state = optimizer.init(params)

    @jax.jit
    def step(params, state, x_batch, y_batch):
      loss, slopes = pml.value_and_grad(loss_fn)(params, x_batch, y_batch)
      updates, next_state = optimizer.update(slopes, state, params)
      return pml.optimizers.apply_updates(params, updates), next_state, loss

    for _ in range(24):
      params, state, _ = step(params, state, x, y)
    np.testing.assert_array_equal(params['w'].center, w_true)
    self.assertLess(float(loss_fn(params, x, y)), 0.01)


class ModuloOracleTest(absltest.TestCase):

  def test_stratified_split_counts_and_disjointness(self):
    ds = modulo.generate_stratified_modulo_dataset(
        num_classes=4, model_prime=2, seed=0
    )
    self.assertEqual(ds.x_train.shape, (2160, 2))
    self.assertEqual(ds.x_val.shape, (720, 2))
    self.assertEqual(ds.x_test.shape, (720, 2))
    self.assertTrue(np.all(ds.x_train[:, 1] == 1))
    self.assertTrue(np.all(ds.x_val[:, 1] == 1))
    self.assertTrue(np.all(ds.x_test[:, 1] == 1))

    tr_set = set(ds.x_train[:, 0].tolist())
    va_set = set(ds.x_val[:, 0].tolist())
    te_set = set(ds.x_test[:, 0].tolist())
    self.assertLen(tr_set, 2160)
    self.assertLen(va_set, 720)
    self.assertLen(te_set, 720)
    self.assertTrue(tr_set.isdisjoint(va_set))
    self.assertTrue(tr_set.isdisjoint(te_set))
    self.assertTrue(va_set.isdisjoint(te_set))
    self.assertEqual(tr_set | va_set | te_set, set(range(3600)))

    # Exact residue stratification modulo 36.
    self.assertTrue(
        np.all(np.bincount(ds.x_train[:, 0] % 36, minlength=36) == 60)
    )
    self.assertTrue(
        np.all(np.bincount(ds.x_val[:, 0] % 36, minlength=36) == 20)
    )
    self.assertTrue(
        np.all(np.bincount(ds.x_test[:, 0] % 36, minlength=36) == 20)
    )
    self.assertTrue(np.all(np.bincount(ds.y_train, minlength=4) == 540))

  def test_permutation_control_preserves_labels(self):
    raw = modulo.generate_stratified_modulo_dataset(
        num_classes=4, model_prime=2, seed=1, permuted=False
    )
    perm = modulo.generate_stratified_modulo_dataset(
        num_classes=4, model_prime=2, seed=1, permuted=True
    )
    np.testing.assert_array_equal(raw.y_train, perm.y_train)
    np.testing.assert_array_equal(raw.y_test, perm.y_test)
    self.assertFalse(np.array_equal(raw.x_train[:, 0], perm.x_train[:, 0]))
    # Negative control: labels do not equal permuted inputs modulo 4.
    self.assertFalse(np.array_equal(perm.x_test[:, 0] % 4, perm.y_test))

  def test_reference_scale_exact_literals(self):
    cases = (
        (4, 2, 2, 4),
        (4, 3, 2, 9),
        (4, 5, 1, 5),
        (9, 2, 4, 16),
        (9, 3, 2, 9),
        (9, 5, 2, 25),
    )
    for num_classes, prime, expected_s, expected_scale in cases:
      with self.subTest(num_classes=num_classes, prime=prime):
        s, scale = modulo.reference_scale(num_classes, prime)
        self.assertEqual((s, scale), (expected_s, expected_scale))
        self.assertEqual(scale, prime**s)
        self.assertLess(prime ** (s - 1), num_classes)
        self.assertLessEqual(num_classes, scale)

  def test_reference_scale_rejects_composite_base(self):
    with self.assertRaises(ValueError):
      modulo.reference_scale(4, 4)

  def test_structure_initialization_exact_oracle(self):
    ds_match = modulo.generate_stratified_modulo_dataset(
        num_classes=4, model_prime=2, seed=0, domain_bound=360
    )
    dtype = jnp.asarray(ds_match.x_train[:1]).dtype
    params_match = modulo.initialize_modulo_weights(
        ds_match, dtype=dtype, init_mode='structure'
    )
    w = params_match['w']
    self.assertEqual(w.unit.dtype, dtype)
    self.assertEqual(w.log_radius.dtype, jnp.float32)
    np.testing.assert_array_equal(
        np.asarray(w.unit), [[1, 1, 1, 1], [0, 0, 0, 0]]
    )
    np.testing.assert_array_equal(
        np.asarray(w.valuation), [[-2, -2, -2, -2], [0, 0, 0, 0]]
    )
    np.testing.assert_array_equal(
        np.asarray(w.log_radius), [[0.0, 0.0, 0.0, 0.0], [2.0, 2.0, 2.0, 2.0]]
    )

    ds_mismatch = modulo.generate_stratified_modulo_dataset(
        num_classes=4, model_prime=3, seed=0, domain_bound=360
    )
    params_struct = modulo.initialize_modulo_weights(
        ds_mismatch, dtype=dtype, init_mode='structure'
    )
    params_anchor = modulo.initialize_modulo_weights(
        ds_mismatch, dtype=dtype, init_mode='reference_anchor'
    )
    np.testing.assert_array_equal(
        np.asarray(params_struct['w'].valuation[0]), [0, 0, 0, 0]
    )
    np.testing.assert_array_equal(
        np.asarray(params_anchor['w'].valuation[0]), [-2, -2, -2, -2]
    )

  def test_normalized_point_extraction_exact_rationals(self):
    dtype = jnp.asarray(np.zeros((4,), dtype=np.int64)).dtype
    arr = pml.array(
        unit=jnp.asarray([1, 3, 5, 7], dtype=dtype),
        valuation=jnp.asarray([-2, -1, 2, -1], dtype=dtype),
        log_radius=jnp.asarray([0.0, -1.0, 0.0, -math.inf], dtype=jnp.float32),
        p=2,
    )
    pts = _common.extract_parameter_points(arr)
    expected = (
        fractions.Fraction(5, 4),  # 1/4 + 2^0
        fractions.Fraction(7, 2),  # 3/2 + 2^1
        fractions.Fraction(1, 1),  # 0 + 2^0 (v >= 0)
        fractions.Fraction(7, 2),  # exact point (-inf radius)
    )
    self.assertEqual(tuple(pts.tolist()), expected)
    self.assertNotEqual(pts[0], fractions.Fraction(1, 4))


class QuillianOracleTest(absltest.TestCase):

  def test_csv_integrity_and_schema(self):
    ds = quillian.load_quillian_dataset()
    self.assertEqual(ds.csv_sha256, quillian.QUILLIAN_CSV_SHA256)
    self.assertEqual(ds.x_3coord.shape, (1680, 7))
    self.assertEqual(ds.x_onehot.shape, (1680, 19))
    self.assertEqual(int(np.sum(ds.labels)), 135)
    self.assertLen(ds.entities, 15)
    self.assertLen(ds.relations, 4)
    self.assertLen(ds.properties, 28)

  def test_martins_table_2_oracle_accuracy_and_negative_control(self):
    ds = quillian.load_quillian_dataset()
    table_heads = {
        idx: quillian.martins_paper_weights(attr)
        for idx, attr in enumerate(quillian.ATTRIBUTES)
    }
    metrics = quillian.evaluate_point_heads(
        table_heads, ds.x_3coord, ds.property_indices, ds.labels
    )
    self.assertEqual(metrics['n'], 1680)
    self.assertEqual(metrics['accuracy'], 1.0)
    self.assertEqual(metrics['f1'], 1.0)
    self.assertEqual(metrics['average_precision'], 1.0)

    broken = dict(table_heads)
    leaves_idx = quillian.ATTRIBUTES.index('leaves')
    orig = list(broken[leaves_idx])
    orig[2] = fractions.Fraction(0)
    broken[leaves_idx] = tuple(orig)
    broken_metrics = quillian.evaluate_point_heads(
        broken, ds.x_3coord, ds.property_indices, ds.labels
    )
    self.assertLess(broken_metrics['f1'], 1.0)

  def test_proposition_splits_and_permutation_control(self):
    inner_tr, val, outer_tr, test = quillian.make_proposition_splits(0)
    self.assertLen(inner_tr, 1076)
    self.assertLen(val, 268)
    self.assertLen(outer_tr, 1344)
    self.assertLen(test, 336)
    np.testing.assert_array_equal(outer_tr, np.concatenate([inner_tr, val]))
    all_idx = set(inner_tr.tolist()) | set(val.tolist()) | set(test.tolist())
    self.assertEqual(all_idx, set(range(1680)))

    ds = quillian.load_quillian_dataset()
    ds_perm = quillian.permute_entity_coordinates(ds, seed=0)
    np.testing.assert_array_equal(ds.labels, ds_perm.labels)
    np.testing.assert_array_equal(ds.x_3coord[:, 3:], ds_perm.x_3coord[:, 3:])
    self.assertFalse(
        np.array_equal(ds.x_3coord[:, :3], ds_perm.x_3coord[:, :3])
    )

    table_heads = {
        idx: quillian.martins_paper_weights(attr)
        for idx, attr in enumerate(quillian.ATTRIBUTES)
    }
    perm_metrics = quillian.evaluate_point_heads(
        table_heads, ds_perm.x_3coord, ds_perm.property_indices, ds_perm.labels
    )
    self.assertLess(perm_metrics['f1'], 0.8)

  def test_structure_initialization_hand_oracle(self):
    x = np.array(
        [
            [64, 2, 0, 0, 1, 0, 0],
            [72, 2, 0, 0, 1, 0, 0],
            [80, 4, 0, 0, 1, 0, 0],
        ],
        dtype=np.int64,
    )
    y = np.array([1, 1, 0], dtype=np.int64)
    init = quillian.select_structure_initialization(
        x, y, prime=2, maximum_scale=6
    )
    self.assertEqual(init.main, 1)
    self.assertEqual(init.scale, 2)
    self.assertEqual(init.in_disk_negatives, 0)
    self.assertEqual(init.status, 'separating_training_balls')

    no_pos = quillian.select_structure_initialization(
        x, np.zeros(3, dtype=np.int64), prime=2, maximum_scale=6
    )
    self.assertEqual(no_pos.main, 0)
    self.assertEqual(no_pos.scale, 6)
    self.assertEqual(no_pos.status, 'no_positive_support')

  def test_average_precision_tie_grouping_oracle(self):
    ap = quillian.average_precision_step([1, 0, 1, 0], [0.5, 0.5, 0.25, 0.25])
    self.assertAlmostEqual(ap, 0.5, places=12)
    ap_strict = quillian.average_precision_step(
        [1, 0, 1, 0], [0.9, 0.7, 0.5, 0.1]
    )
    self.assertGreater(ap_strict, 0.8)


class PadicRunnersIntegrationTest(absltest.TestCase):

  def test_modulo_matched_smoke_and_dtype_policy(self):
    ds = modulo.generate_stratified_modulo_dataset(
        num_classes=4, model_prime=2, seed=0, domain_bound=360
    )
    res = modulo.train_modulo_fit(
        ds,
        optimizer_name='adam',
        kappa=10.0,
        steps=30,
        batch_size=32,
        init_mode='structure',
    )
    self.assertFalse(res['failed'])
    self.assertEqual(res['vertex_capacity'], 1)
    self.assertEqual(res['second_moment'], 'scalar')
    self.assertIsInstance(res['evictions'], int)
    expected_dtype = jnp.asarray(ds.x_train[:1]).dtype
    self.assertEqual(res['params']['w'].unit.dtype, expected_dtype)
    self.assertEqual(res['params']['w'].log_radius.dtype, jnp.float32)
    self.assertGreaterEqual(res['test']['point_accuracy'], 0.9)
    self.assertGreaterEqual(res['test']['disk_accuracy'], 0.9)

  def test_modulo_paper_settings_smoke(self):
    ds = modulo.generate_stratified_modulo_dataset(
        num_classes=4, model_prime=2, seed=0, domain_bound=360
    )
    res_paper = modulo.train_modulo_fit(
        ds,
        optimizer_name='adam',
        kappa=10.0,
        steps=10,
        batch_size=32,
        init_mode='structure',
        vertex_capacity=64,
        second_moment='paired',
    )
    self.assertFalse(res_paper['failed'])
    self.assertEqual(res_paper['evictions'], 0)

  def test_modulo_and_quillian_plain_sgd_smoke(self):
    ds_m = modulo.generate_stratified_modulo_dataset(
        num_classes=4, model_prime=2, seed=0, domain_bound=360
    )
    res_m = modulo.train_modulo_fit(
        ds_m,
        optimizer_name='sgd',
        kappa=1.0,
        steps=2,
        batch_size=32,
        init_mode='structure',
    )
    self.assertFalse(res_m['failed'])
    self.assertEqual(res_m['evictions'], 0)

    ds_q = quillian.load_quillian_dataset()
    inner_tr, _, _, _ = quillian.make_proposition_splits(0)
    _, _, failed, evictions = quillian.train_quillian_heads(
        ds_q,
        inner_tr,
        heads=(0,),
        optimizer_name='sgd',
        kappa=1.0,
        steps=2,
        batch_size=16,
        seed=0,
    )
    self.assertEqual(failed, 0)
    self.assertEqual(evictions, 0)

  def test_quillian_per_head_smoke(self):
    ds = quillian.load_quillian_dataset()
    inner_tr, val_idx, _, _ = quillian.make_proposition_splits(0)
    _, head_points, failed, evictions = quillian.train_quillian_heads(
        ds,
        inner_tr,
        heads=(0, 10),
        optimizer_name='adam',
        kappa=1.0,
        steps=10,
        batch_size=16,
        seed=0,
    )
    self.assertEqual(failed, 0)
    self.assertGreaterEqual(evictions, 0)
    self.assertEqual(set(head_points), {0, 10})
    metrics = quillian.evaluate_point_heads(
        head_points,
        ds.x_3coord[val_idx],
        ds.property_indices[val_idx],
        ds.labels[val_idx],
    )
    self.assertGreater(metrics['n'], 0)
    self.assertBetween(metrics['average_precision'], 0.0, 1.0)

  def test_joint_multihead_heads_are_separate_groups(self):
    x = jnp.asarray([[1, 0, 0, 1, 0, 0, 0], [4, 0, 1, 1, 0, 0, 0]])
    labels_2d = jnp.asarray([[1, 0], [0, 1]])
    w_2d = pml.array(
        unit=jnp.ones((7, 2), dtype=x.dtype),
        valuation=jnp.zeros((7, 2), dtype=x.dtype),
        log_radius=jnp.zeros((7, 2), dtype=jnp.float32),
        p=2,
    )
    _, slopes_joint = pml.value_and_grad(quillian.joint_multihead_loss)(
        {'w': w_2d}, x, labels_2d
    )
    np.testing.assert_array_equal(
        np.asarray(slopes_joint.groups).reshape(7, 2),
        [[0, 1], [2, 3], [0, 1], [0, 1], [8, 9], [10, 11], [12, 13]],
    )

    # Negative control: one head reading both columns' sum couples them.
    def summed_heads(params, x, labels):
      h = x @ params['w']
      one = pml.array(jnp.ones(h.shape[:1], h.unit.dtype), p=2)
      logits = pml.stack([one, h[:, 0] + h[:, 1]], axis=-1)
      return pml.losses.softmax_cross_entropy(logits, labels[:, 0]).mean()

    _, slopes_summed = pml.value_and_grad(summed_heads)(
        {'w': w_2d}, x, labels_2d
    )
    groups = np.asarray(slopes_summed.groups).reshape(7, 2)
    self.assertEqual(int(groups[0, 0]), int(groups[0, 1]))

  def test_euclidean_baselines_smoke(self):
    ds_m = modulo.generate_stratified_modulo_dataset(
        num_classes=4, model_prime=2, seed=0, domain_bound=360
    )
    eu_m = modulo.train_euclidean_modulo_fit(
        ds_m, representation='one_hot_digits', learning_rate=0.1, epochs=5
    )
    self.assertGreaterEqual(eu_m['test']['point_accuracy'], 0.2)

    ds_q = quillian.load_quillian_dataset()
    inner_tr, val_idx, _, _ = quillian.make_proposition_splits(0)
    eu_q = quillian.run_euclidean_quillian_mlp(
        ds_q, inner_tr, val_idx, learning_rate=0.1, epochs=5, seed=0
    )
    self.assertEqual(eu_q['param_count'], 703)
    self.assertGreater(eu_q['n'], 0)

  def test_modulo_run_selects_kappa_and_summarizes(self):
    summary = modulo.run(
        num_classes=4,
        model_prime=2,
        seeds=(0,),
        kappas=(0.5, 1.0),
        steps=3,
        batch_size=32,
        domain_bound=360,
    )
    self.assertLen(summary['selected_runs'], 1)
    best = summary['selected_runs'][0]
    self.assertIn(best['kappa'], (0.5, 1.0))
    self.assertFalse(best['failed'])
    self.assertBetween(summary['mean_test_point_accuracy'], 0.0, 1.0)
    self.assertEqual(summary['std_test_point_accuracy'], 0.0)

  def test_modulo_run_shares_compiled_step_across_kappas(self):
    # Wrap modulo.loss_fn so _shared_train_step gets a fresh cache key
    # independent of earlier tests, and count traced vs concrete make_optimizer
    # calls across 3 kappas.
    orig_loss_fn = modulo.loss_fn
    orig_make_opt = _common.make_optimizer
    traced_opt_calls = 0
    concrete_opt_calls = 0

    def wrapped_loss(params, x_batch, y_batch):
      return orig_loss_fn(params, x_batch, y_batch)

    def counting_make_opt(*args, **kwargs):
      nonlocal traced_opt_calls, concrete_opt_calls
      if isinstance(kwargs.get('learning_rate'), jax.core.Tracer):
        traced_opt_calls += 1
      else:
        concrete_opt_calls += 1
      return orig_make_opt(*args, **kwargs)

    ds = modulo.generate_stratified_modulo_dataset(
        num_classes=4, model_prime=2, seed=0, domain_bound=360
    )
    with (
        mock.patch.object(
            modulo, 'loss_fn', autospec=True, side_effect=wrapped_loss
        ),
        mock.patch.object(
            _common,
            'make_optimizer',
            autospec=True,
            side_effect=counting_make_opt,
        ),
    ):
      summary = modulo.run(
          num_classes=4,
          model_prime=2,
          seeds=(0,),
          kappas=(0.5, 1.0, 2.0),
          steps=3,
          batch_size=32,
          domain_bound=360,
      )
      self.assertEqual(traced_opt_calls, 1)
      self.assertEqual(concrete_opt_calls, 3)
      self.assertLen(summary['selected_runs'], 1)
      # Reuse the same cached step for two distinct kappas (still 1 trace).
      got_05 = modulo.train_modulo_fit(
          ds,
          optimizer_name='adam',
          kappa=0.5,
          steps=3,
          batch_size=32,
          init_mode='structure',
      )
      got_20 = modulo.train_modulo_fit(
          ds,
          optimizer_name='adam',
          kappa=2.0,
          steps=3,
          batch_size=32,
          init_mode='structure',
      )
      self.assertEqual(traced_opt_calls, 1)

    # Negative control: distinct kappas produce distinct parameters (the traced
    # learning rate is not frozen to the first kappa's value).
    self.assertFalse(
        np.array_equal(
            np.asarray(got_05['params']['w'].log_radius),
            np.asarray(got_20['params']['w'].log_radius),
        )
    )

    # Bit-exact parity of the non-first kappa (2.0) against an independent
    # jitted step closing over a static Python-float learning rate.
    _, r_ref = modulo.reference_scale(ds.num_classes, ds.model_prime)
    x_train_jax = jnp.asarray(ds.x_train)
    y_train_jax = jnp.asarray(ds.y_train)
    lr = 2.0 * float(r_ref) * (1.0 - 1.0 / ds.model_prime)
    ref_params = modulo.initialize_modulo_weights(
        ds, dtype=x_train_jax.dtype, init_mode='structure'
    )
    ref_opt = _common.make_optimizer(
        optimizer_name='adam',
        learning_rate=lr,
        key=jax.random.key(ds.seed),
        b1=0.9,
        b2=0.999,
        eps=1e-8,
        vertex_capacity=1,
        second_moment='scalar',
    )
    ref_state = ref_opt.init(ref_params)
    rng = np.random.default_rng(ds.seed + 1000)

    @jax.jit
    def ref_step(params, state, xb, yb):
      loss, slopes = pml.value_and_grad(modulo.loss_fn)(params, xb, yb)
      updates, next_state = ref_opt.update(slopes, state, params)
      return pml.optimizers.apply_updates(params, updates), next_state, loss

    for _ in range(3):
      idx = rng.choice(len(ds.x_train), size=32, replace=False)
      ref_params, ref_state, _ = ref_step(
          ref_params, ref_state, x_train_jax[idx], y_train_jax[idx]
      )
    np.testing.assert_array_equal(
        got_20['params']['w'].unit, ref_params['w'].unit
    )
    np.testing.assert_array_equal(
        got_20['params']['w'].valuation, ref_params['w'].valuation
    )
    np.testing.assert_array_equal(
        got_20['params']['w'].log_radius, ref_params['w'].log_radius
    )

  def test_quillian_run_selects_kappa_and_outer_refits(self):
    summary = quillian.run(
        seeds=(0,),
        kappas=(0.5, 1.0),
        heads=(0, 10),
        steps=3,
        batch_size=16,
        outer_refit=True,
    )
    self.assertFalse(summary['comparable_to_full_quillian'])
    self.assertLen(summary['seed_results'], 1)
    result = summary['seed_results'][0]
    self.assertIn(result['selected_kappa'], (0.5, 1.0))
    self.assertEqual(result['test']['failed_heads'], 0)
    self.assertGreater(result['test']['n'], 0)
    self.assertBetween(result['test']['disk_accuracy'], 0.0, 1.0)


if __name__ == '__main__':
  absltest.main()
