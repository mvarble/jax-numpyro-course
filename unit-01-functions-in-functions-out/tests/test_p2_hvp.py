import jax
import jax.numpy as jnp
import numpy as np
import pytest

from p2_hvp import (
    hessian_from_hvp,
    hvp_fwd_over_rev,
    hvp_rev_over_fwd,
    hvp_rev_over_rev,
    rosenbrock,
)

HVPS = [hvp_fwd_over_rev, hvp_rev_over_rev, hvp_rev_over_fwd]


def log_partition(x):
    return jax.nn.logsumexp(x) + 0.1 * jnp.sum(x**4)


def quadratic_form(x):
    A = jnp.array([[4.0, 1.0, 0.0], [1.0, 3.0, -1.0], [0.0, -1.0, 2.0]])
    return 0.5 * x @ A @ x


@pytest.mark.parametrize("hvp", HVPS)
@pytest.mark.parametrize("f, n", [(rosenbrock, 6), (log_partition, 5)])
def test_matches_dense_hessian(hvp, f, n):
    key_x, key_v = jax.random.split(jax.random.key(0))
    x = jax.random.normal(key_x, (n,))
    v = jax.random.normal(key_v, (n,))
    want = jax.hessian(f)(x) @ v
    got = hvp(f, x, v)
    assert got.shape == (n,)
    np.testing.assert_allclose(got, want, rtol=1e-10, atol=1e-10)


@pytest.mark.parametrize("hvp", HVPS)
def test_quadratic_gives_its_matrix(hvp):
    # For f(x) = x^T A x / 2 the Hessian is A everywhere.
    A = jnp.array([[4.0, 1.0, 0.0], [1.0, 3.0, -1.0], [0.0, -1.0, 2.0]])
    v = jnp.array([1.0, -2.0, 0.5])
    np.testing.assert_allclose(hvp(quadratic_form, jnp.array([7.0, -3.0, 1.0]), v), A @ v)


@pytest.mark.parametrize("hvp", HVPS)
def test_vmaps_over_directions(hvp):
    # Batching over directions gives Hessian columns: H e_i for each i.
    x = jnp.linspace(-1.0, 1.0, 4)
    cols = jax.vmap(lambda v: hvp(rosenbrock, x, v))(jnp.eye(4))
    np.testing.assert_allclose(cols, jax.hessian(rosenbrock)(x).T, rtol=1e-10)


@pytest.mark.parametrize("f, n", [(rosenbrock, 6), (log_partition, 5)])
def test_hessian_from_hvp(f, n):
    x = jax.random.normal(jax.random.key(4), (n,))
    got = hessian_from_hvp(f, x)
    assert got.shape == (n, n)
    np.testing.assert_allclose(got, jax.hessian(f)(x), rtol=1e-10, atol=1e-10)
