"""Problem 2: Hessian-vector products three ways.

f : R^n -> R is a scalar function of a 1-D array. Each HVP returns H_f(x) v,
an array of shape (n,), without forming the Hessian.
"""

from collections.abc import Callable

import jax
import jax.numpy as jnp

Array = jax.Array


def rosenbrock(x: Array) -> Array:
    """The n-dimensional Rosenbrock function, used in the tests."""
    return jnp.sum(100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (1.0 - x[:-1]) ** 2)


def hvp_fwd_over_rev(f: Callable[[Array], Array], x: Array, v: Array) -> Array:
    """The JVP of grad(f) at x in the direction v."""
    raise NotImplementedError


def hvp_rev_over_rev(f: Callable[[Array], Array], x: Array, v: Array) -> Array:
    """The gradient of x -> grad(f)(x) . v."""
    raise NotImplementedError


def hvp_rev_over_fwd(f: Callable[[Array], Array], x: Array, v: Array) -> Array:
    """The gradient of x -> (directional derivative of f at x along v), via jax.jvp."""
    raise NotImplementedError


def hessian_from_hvp(f: Callable[[Array], Array], x: Array) -> Array:
    """The full Hessian, shape (n, n), from hvp_fwd_over_rev and jax.vmap."""
    raise NotImplementedError
