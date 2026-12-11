"""Problem 3: A Gaussian as a pytree."""

import dataclasses

import jax
import jax.numpy as jnp

Array = jax.Array


# Part 1: register this class as a pytree, with both fields as leaves.
@dataclasses.dataclass
class Gaussian:
    mean: Array  # shape (d,), or (B, d) when batched
    cov: Array  # shape (d, d), or (B, d, d) when batched


def kl_divergence(p: Gaussian, q: Gaussian) -> Array:
    """Part 2: KL(p || q) for unbatched Gaussians, a scalar.

    Use jnp.linalg.solve and jnp.linalg.slogdet, or a Cholesky factor;
    never jnp.linalg.inv.
    """
    raise NotImplementedError


def batched_kl(ps: Gaussian, q: Gaussian) -> Array:
    """Part 3: KL(p_b || q) for each b, shape (B,). ps carries a leading batch axis.

    Use jax.vmap, not a loop.
    """
    raise NotImplementedError
