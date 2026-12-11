"""A finished helper for counting the size of a jaxpr. Nothing to fill in here."""

from collections.abc import Callable

import jax
import jax.numpy as jnp  # noqa: F401  (used in the docstring example)


def jaxpr_size(fn: Callable, *args) -> int:
    """Count the equations in the jaxpr of fn(*args), nested jaxprs included.

    Example, for Problem 4:
        from p4_kalman import example_ssm, kalman_log_likelihood
        jaxpr_size(kalman_log_likelihood, example_ssm(), jnp.zeros((10, 1)))
    """
    return _count(jax.make_jaxpr(fn)(*args))


def _eqns(obj):
    # Duck-typed, because the jaxpr classes have changed across JAX versions:
    # an open jaxpr has .eqns, a closed one wraps an open one in .jaxpr.
    if hasattr(obj, "eqns"):
        return obj.eqns
    if hasattr(obj, "jaxpr") and hasattr(obj.jaxpr, "eqns"):
        return obj.jaxpr.eqns
    return None


def _count(jaxpr) -> int:
    total = 0
    for eqn in _eqns(jaxpr):
        total += 1
        for param in eqn.params.values():
            for sub in param if isinstance(param, (list, tuple)) else [param]:
                if _eqns(sub) is not None:
                    total += _count(sub)
    return total
