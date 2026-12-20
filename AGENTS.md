Precision Convention:

- Precision should follow inputs (as in JAX). The user should be able to
  specify `jax_enable_x64` and get 64-bit values unless their input type
  specifies a width (e.g. `jnp.int32`). Hence, use dtypes from operands
  (`x.dtype`, `jnp.result_type`) and write constants as Python literals (not
  NumPy scalars). Never hardcode a dtype, including `float`, `int`,
  `jnp.float_`, and `jnp.int_` declarations, which may resolve to 64-bit
  internally and override an explicit 32-bit input.
  - Exception: `log_radius`, and so `absolute`, is float32 for every unit
    dtype, even under `jax_enable_x64`. The reason is at `LOG_RADIUS_DTYPE`
    in `_array.py`.
- Derive numeric margins, exact-integer limits, and underflow floors from
  `jnp.finfo(log_radius.dtype)` or `_array.LOG_RADIUS_DTYPE` rather than
  hardcoding `float32` literals, except in bit-level `float32` code such as
  `_grouping.py`'s `TwoSum`.
- Eager Python `int` operands outside the target integer dtype raise
  `OverflowError`. Under `jax.jit`, a weakly typed integer tracer wider than
  the target dtype is reduced modulo `p**K` and widens `log_radius` instead of
  wrapping.
- Tests run twice, by default and with `JAX_ENABLE_X64=1` (see
  `CONTRIBUTING.md`). Parameterize precision-sensitive tests over explicit
  dtypes rather than toggling `jax.enable_x64` inside a test. Enter
  `jax.enable_x64(True)` explicitly only in a test about 64-bit availability,
  where the default mode would make the assertion vacuous.

Instantiation:

- Build PArrays with `pml.array` and `pml.asarray` (`_array.array` and
  `_array.asarray` inside core modules), as with `jnp.array` and `jnp.asarray`.
  Pass Python scalars or sequences directly unless an explicit `dtype` or
  `jax.Array` input is needed. Call `PArray(...)` directly only with fields that
  are already canonical: JAX calls the constructor on every pytree rebuild, so
  it does no validation.

Modules:

- Array and p-adic ops live in `ops` (omitted from `__all__`, pending rename
  to `_ops`) and are re-exported at the top level (`padic_ml.*`), matching
  `jax.numpy`; `PArray`'s operators delegate to them. These functions return a
  base `PArray`, even when given a subclass. To return a subclass instead,
  override the operator and build the subclass from the `ops` result.
- Internal modules import sibling modules (`from padic_ml import _array`), never
  top-level `padic_ml`. Each `<module>_test.py` imports `from padic_ml import
  <module>` for the module under test and `import padic_ml as pml` for public
  helpers, without module-level function aliases (`array = pml.array`).
- Introduce internal helpers in the CL that first calls them, with public
  names in an internal module (`_numerics`, `_movement`, etc.) rather than
  private names imported across modules with `protected-access` disables.
- Decorate every public `PArray`-returning op in `ops` (and
  `PArray.__getitem__`) with `@_array.record_op` alongside matching handlers in
  `_grouping` (enforced by `test_all_parray_ops_are_recorded_and_handled`);
  unrecorded external ops safely fall back to probe grouping.

Type Checking:

- Decorate functions with `_array.typed` to check their jaxtyping annotations at
  runtime. Annotate operands that broadcast with `*#N` and results with `*N`.
- Do not add `from __future__ import annotations` to modules that use
  `_array.typed`. Elsewhere, quote a single forward reference and use the future
  import only when a class's own methods repeatedly name the class (until Python
  3.14 / PEP 649).

Testing:

- Name each test after the single behavior it checks rather than combining
  unrelated checks (e.g. values, JVP ties, and jaxpr structure) in one method.
- Compute expected values independently of the code under test (using literals
  or a brief math expression, not the implementation's own formula or `pinfo`),
  and omit tests that only check constants such as `__all__`.

Compiled Loops:

- Define `jax.lax.scan` and `fori_loop` bodies in module-level `@jax.jit`
  helpers rather than nested closures; eager calls otherwise recompile a fresh
  XLA program on every invocation.

Differentiation and Optimizers:

- Differentiate JAX models through forward-mode `pml.value_and_grad` or
  `pml.grad` (`jax.jvp`). One-sided tie derivatives in
  `_numerics.one_sided_max` are nonlinear in tangents and have no linear
  transpose, so reverse-mode transforms (`jax.grad`, `jax.vjp`) raise
  `NotImplementedError`.
- Export `Domain` once at top-level `pml.Domain` rather than duplicating it in
  `pml.optimizers`.
- `pml.optimizers` exposes Optax-style `GradientTransformation(init, update)`
  optimizers via `sgd` (with optional `momentum`) and `adam` with an opaque
  `OptState` PyTree alias (matching Optax; internally `_descent.DescentState`
  for plain `sgd` and `_momentum.MomentumState` for `sgd(momentum=...)` and
  `adam`). Each `update(slopes, state, params)` takes `Slopes` and returns
  `(Update, next_state)` for `apply_updates(params, updates)`. Momentum and Adam
  default to bounded least-recently-used (LRU) `vertex_capacity=1` and return
  states exposing `eviction_count`, and `adam` defaults to
  `second_moment=SecondMoment.SCALAR` (`'scalar'`, vs `SecondMoment.PAIRED` /
  `'paired'`).
