import jax
import jax.numpy as jnp
import numpy as np
import pytest

from p1_jacobians import my_jacfwd, my_jacrev


def wide(x):  # R^5 -> R^2
    return jnp.array([jnp.sum(jnp.sin(x) * x), jnp.prod(1.0 + x**2) ** 0.25])


def tall(x):  # R^2 -> R^4
    a, b = x
    return jnp.array([a * b, jnp.exp(a) - b, jnp.tanh(a + 2 * b), a**3])


def square(x):  # R^3 -> R^3, a nonlinear map with a dense Jacobian
    M = jnp.array([[1.0, 2.0, -1.0], [0.5, -0.3, 2.0], [1.5, 0.0, 0.7]])
    return jnp.tanh(M @ x) + x * jnp.roll(x, 1)


CASES = [
    (wide, np.array([0.3, -1.2, 0.8, 2.0, -0.5])),
    (tall, np.array([0.4, -0.7])),
    (square, np.array([0.1, 0.9, -1.3])),
]


@pytest.mark.parametrize("f, x", CASES)
@pytest.mark.parametrize("mine, theirs", [(my_jacfwd, jax.jacfwd), (my_jacrev, jax.jacrev)])
def test_matches_jax(f, x, mine, theirs):
    x = jnp.asarray(x)
    got = mine(f)(x)
    want = theirs(f)(x)
    assert got.shape == want.shape == (f(x).shape[0], x.shape[0])
    np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("mine", [my_jacfwd, my_jacrev])
def test_linear_map_gives_its_matrix(mine):
    M = jnp.arange(12.0).reshape(3, 4) - 5.0
    got = mine(lambda x: M @ x)(jnp.ones(4))
    np.testing.assert_allclose(got, M)


@pytest.mark.parametrize("mine", [my_jacfwd, my_jacrev])
def test_composes_with_jit(mine):
    x = jnp.asarray(CASES[0][1])
    np.testing.assert_allclose(jax.jit(mine(wide))(x), jax.jacfwd(wide)(x), rtol=1e-12)
