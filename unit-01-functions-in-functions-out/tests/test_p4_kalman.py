import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxpr_tools import jaxpr_size
from p4_kalman import (
    LinearGaussianSSM,
    example_ssm,
    kalman_log_likelihood,
    kalman_log_likelihood_loop,
)


# ---------------------------------------------------------------------------
# The brute-force reference: the stacked observations (y_0, ..., y_{T-1}) are
# jointly Gaussian. Build their mean and full (Tp x Tp) covariance directly.


def dense_log_likelihood(ssm: LinearGaussianSSM, ys):
    T, p = ys.shape
    A, H, Q, R, m0, P0 = ssm
    means, covs = [m0], [P0]  # E[x_t] and Cov(x_t)
    for _ in range(T - 1):
        means.append(A @ means[-1])
        covs.append(A @ covs[-1] @ A.T + Q)
    powers = [jnp.eye(A.shape[0])]  # A^k
    for _ in range(T - 1):
        powers.append(A @ powers[-1])
    blocks = []
    for s in range(T):
        row = []
        for t in range(T):
            # Cov(x_s, x_t) = A^{s-t} Cov(x_t) for s >= t, and its transpose otherwise.
            cxx = powers[s - t] @ covs[t] if s >= t else (powers[t - s] @ covs[s]).T
            row.append(H @ cxx @ H.T + (R if s == t else jnp.zeros_like(R)))
        blocks.append(row)
    mean = jnp.concatenate([H @ m for m in means])
    cov = jnp.block(blocks)
    return jax.scipy.stats.multivariate_normal.logpdf(ys.reshape(-1), mean, cov)


def random_ssm(key, n, p):
    ks = jax.random.split(key, 6)

    def spd(k, d, scale):
        M = jax.random.normal(k, (d, d))
        return scale * (M @ M.T / d + jnp.eye(d))

    A = 0.9 * jnp.linalg.qr(jax.random.normal(ks[0], (n, n)))[0]  # stable
    return LinearGaussianSSM(
        A=A,
        H=jax.random.normal(ks[1], (p, n)),
        Q=spd(ks[2], n, 0.1),
        R=spd(ks[3], p, 0.5),
        m0=jax.random.normal(ks[4], (n,)),
        P0=spd(ks[5], n, 1.0),
    )


def simulate(key, ssm, T):
    n, p = ssm.A.shape[0], ssm.H.shape[0]
    k0, kw, kv = jax.random.split(key, 3)
    x = jax.random.multivariate_normal(k0, ssm.m0, ssm.P0)
    ws = jax.random.multivariate_normal(kw, jnp.zeros(n), ssm.Q, (T,))
    vs = jax.random.multivariate_normal(kv, jnp.zeros(p), ssm.R, (T,))
    ys = []
    for t in range(T):
        ys.append(ssm.H @ x + vs[t])
        x = ssm.A @ x + ws[t]
    return jnp.stack(ys)


CASES = [
    ("example", example_ssm, 12),
    ("random n=3 p=2", lambda: random_ssm(jax.random.key(10), 3, 2), 9),
    ("random n=2 p=3", lambda: random_ssm(jax.random.key(11), 2, 3), 7),
]


@pytest.fixture(params=CASES, ids=[c[0] for c in CASES])
def model_and_data(request):
    _, make, T = request.param
    ssm = make()
    return ssm, simulate(jax.random.key(42), ssm, T)


@pytest.mark.parametrize("fn", [kalman_log_likelihood, kalman_log_likelihood_loop])
def test_matches_dense_reference(fn, model_and_data):
    ssm, ys = model_and_data
    np.testing.assert_allclose(fn(ssm, ys), dense_log_likelihood(ssm, ys), rtol=1e-10)


def test_single_observation(model_and_data):
    # With T = 1 the answer is one Gaussian density: y_0 ~ N(H m0, H P0 H^T + R).
    ssm, ys = model_and_data
    want = jax.scipy.stats.multivariate_normal.logpdf(
        ys[0], ssm.H @ ssm.m0, ssm.H @ ssm.P0 @ ssm.H.T + ssm.R
    )
    np.testing.assert_allclose(kalman_log_likelihood(ssm, ys[:1]), want, rtol=1e-12)


def test_jit(model_and_data):
    ssm, ys = model_and_data
    np.testing.assert_allclose(
        jax.jit(kalman_log_likelihood)(ssm, ys), kalman_log_likelihood(ssm, ys), rtol=1e-12
    )


def test_vmap_over_sequences(model_and_data):
    ssm, ys = model_and_data
    batch = jnp.stack([ys, 0.5 * ys, ys[::-1]])
    got = jax.vmap(kalman_log_likelihood, in_axes=(None, 0))(ssm, batch)
    want = jnp.array([dense_log_likelihood(ssm, y) for y in batch])
    np.testing.assert_allclose(got, want, rtol=1e-10)


def test_grad_wrt_the_whole_model(model_and_data):
    ssm, ys = model_and_data
    got = jax.grad(kalman_log_likelihood)(ssm, ys)
    assert isinstance(got, LinearGaussianSSM)
    want = jax.grad(dense_log_likelihood)(ssm, ys)
    for name, g, w in zip(LinearGaussianSSM._fields, got, want):
        if name in ("Q", "R", "P0"):
            # Two formulas that agree on symmetric matrices can extend differently
            # to non-symmetric ones, so only the symmetric part of a covariance's
            # gradient is meaningful.
            g, w = 0.5 * (g + g.T), 0.5 * (w + w.T)
        np.testing.assert_allclose(g, w, rtol=1e-7, atol=1e-9, err_msg=name)


def test_scan_jaxpr_does_not_grow_with_T():
    ssm = example_ssm()
    small = jaxpr_size(kalman_log_likelihood, ssm, jnp.zeros((10, 1)))
    large = jaxpr_size(kalman_log_likelihood, ssm, jnp.zeros((100, 1)))
    assert small == large
