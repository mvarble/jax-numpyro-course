"""Problem 4: The Kalman filter as a scan.

The model, for t = 0, ..., T-1:

    x_0 ~ N(m0, P0),    y_t = H x_t + v_t,    x_{t+1} = A x_t + w_t,

with v_t ~ N(0, R) and w_t ~ N(0, Q) independent. At each step, condition on
y_t first, then predict x_{t+1}.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp

Array = jax.Array


class LinearGaussianSSM(NamedTuple):
    A: Array  # (n, n) transition
    H: Array  # (p, n) observation
    Q: Array  # (n, n) process noise covariance
    R: Array  # (p, p) measurement noise covariance
    m0: Array  # (n,) prior mean of x_0
    P0: Array  # (n, n) prior covariance of x_0


def example_ssm() -> LinearGaussianSSM:
    """A constant-velocity model in one dimension with position measurements,
    the model for part 3."""
    dt = 0.1
    return LinearGaussianSSM(
        A=jnp.array([[1.0, dt], [0.0, 1.0]]),
        H=jnp.array([[1.0, 0.0]]),
        Q=0.01 * jnp.array([[dt**3 / 3, dt**2 / 2], [dt**2 / 2, dt]]),
        R=jnp.array([[0.25]]),
        m0=jnp.zeros(2),
        P0=jnp.eye(2),
    )


def kalman_log_likelihood(ssm: LinearGaussianSSM, ys: Array) -> Array:
    """Part 1: log p(y_0, ..., y_{T-1}) for ys of shape (T, p), a scalar.

    Use jax.lax.scan, with no Python loop over time.
    """
    raise NotImplementedError


def kalman_log_likelihood_loop(ssm: LinearGaussianSSM, ys: Array) -> Array:
    """Part 2: the same computation, with a Python for loop over time."""
    raise NotImplementedError
