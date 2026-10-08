Precision Convention:

- Precision should follow inputs (as in JAX). The user should be able to
  specify `jax_enable_x64` and get 64-bit values unless their input type
  specifies a width (e.g. `jnp.int32`). Hence, use dtypes from operands
  (`x.dtype`, `jnp.result_type`) and write constants as Python literals (not
  NumPy scalars). Never hardcode a dtype, including `float`, `int`,
  `jnp.float_`, and `jnp.int_` declarations, which may resolve to 64-bit
  internally and override an explicit 32-bit input.

Instantiation:

- Build PArrays with `array` and `asarray`, as with `jnp.array` and
  `jnp.asarray`. Call `PArray(...)` directly only with fields that are already
  canonical: JAX calls the constructor on every pytree rebuild, so it does no
  validation.

Modules:

- Arithmetic lives in `ops` as functions, and `PArray`'s operators delegate to
  them. These functions return a base `PArray`, even when given a subclass. To
  return a subclass instead, override the operator and build the subclass from
  the `ops` result.

Type Checking:

- Decorate functions with `_array.typed` to check their jaxtyping annotations at
  runtime. Annotate operands that broadcast with `*#N` and results with `*N`.
