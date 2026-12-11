import jax
import jax.numpy as jnp
import numpy as np
import pytest

from p3_gaussians import Gaussian, batched_kl, kl_divergence


def random_spd(key, d):
    M = jax.random.normal(key, (d, d))
    return M @ M.T + d * jnp.eye(d)


def random_gaussian(key, d):
    k1, k2 = jax.random.split(key)
    return Gaussian(jax.random.normal(k1, (d,)), random_spd(k2, d))


@pytest.fixture
def pq():
    kp, kq = jax.random.split(jax.random.key(1))
    return random_gaussian(kp, 3), random_gaussian(kq, 3)


def test_registered_as_pytree(pq):
    p, _ = pq
    leaves, treedef = jax.tree.flatten(p)
    assert len(leaves) == 2
    rebuilt = jax.tree.unflatten(treedef, leaves)
    assert isinstance(rebuilt, Gaussian)
    doubled = jax.tree.map(lambda a: 2 * a, p)
    assert isinstance(doubled, Gaussian)
    np.testing.assert_allclose(doubled.cov, 2 * p.cov)


def test_kl_of_identical_is_zero(pq):
    p, _ = pq
    np.testing.assert_allclose(kl_divergence(p, p), 0.0, atol=1e-12)


def test_kl_univariate_closed_form():
    # KL(N(m1, s1^2) || N(m2, s2^2)) = log(s2/s1) + (s1^2 + (m1-m2)^2) / (2 s2^2) - 1/2
    m1, s1, m2, s2 = 0.3, 0.7, -1.1, 1.9
    p = Gaussian(jnp.array([m1]), jnp.array([[s1**2]]))
    q = Gaussian(jnp.array([m2]), jnp.array([[s2**2]]))
    want = np.log(s2 / s1) + (s1**2 + (m1 - m2) ** 2) / (2 * s2**2) - 0.5
    np.testing.assert_allclose(kl_divergence(p, q), want, rtol=1e-12)


def test_kl_matches_monte_carlo(pq):
    p, q = pq
    x = jax.random.multivariate_normal(jax.random.key(2), p.mean, p.cov, (400_000,))
    logp = jax.scipy.stats.multivariate_normal.logpdf(x, p.mean, p.cov)
    logq = jax.scipy.stats.multivariate_normal.logpdf(x, q.mean, q.cov)
    np.testing.assert_allclose(kl_divergence(p, q), jnp.mean(logp - logq), rtol=2e-2)


def test_grad_is_a_gaussian_with_the_analytic_value(pq):
    p, q = pq
    g = jax.grad(kl_divergence)(p, q)
    assert isinstance(g, Gaussian)
    Sq_inv = jnp.linalg.inv(q.cov)  # fine in a test
    Sp_inv = jnp.linalg.inv(p.cov)
    np.testing.assert_allclose(g.mean, Sq_inv @ (p.mean - q.mean), rtol=1e-10)
    np.testing.assert_allclose(g.cov, 0.5 * (Sq_inv - Sp_inv), rtol=1e-10, atol=1e-12)


def test_batched_kl_matches_loop(pq):
    _, q = pq
    ps_list = [random_gaussian(k, 3) for k in jax.random.split(jax.random.key(3), 5)]
    ps = jax.tree.map(lambda *xs: jnp.stack(xs), *ps_list)
    assert ps.mean.shape == (5, 3) and ps.cov.shape == (5, 3, 3)
    got = batched_kl(ps, q)
    want = jnp.array([kl_divergence(p, q) for p in ps_list])
    assert got.shape == (5,)
    np.testing.assert_allclose(got, want, rtol=1e-12)


def test_batched_kl_jits(pq):
    p, q = pq
    ps = jax.tree.map(lambda a: jnp.stack([a, a]), p)
    np.testing.assert_allclose(jax.jit(batched_kl)(ps, q), batched_kl(ps, q), rtol=1e-12)
