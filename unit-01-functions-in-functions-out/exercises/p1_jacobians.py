"""Problem 1: Jacobians from JVPs and VJPs.

For f : R^n -> R^m taking and returning 1-D arrays, build the Jacobian,
an array of shape (m, n), from JVPs or from VJPs, batched with vmap.
"""

from collections.abc import Callable

import jax
import jax.numpy as jnp

Array = jax.Array


def my_jacfwd(f: Callable[[Array], Array]) -> Callable[[Array], Array]:
    """Return x -> J_f(x), shape (m, n), using only jax.jvp, jax.vmap and jnp.eye."""
    raise NotImplementedError


def my_jacrev(f: Callable[[Array], Array]) -> Callable[[Array], Array]:
    """Return x -> J_f(x), shape (m, n), using only jax.vjp, jax.vmap and jnp.eye."""
    raise NotImplementedError
