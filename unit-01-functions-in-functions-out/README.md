# Unit 1: Functions in, functions out

## The question

NumPy runs your function. JAX takes your function and hands you back a *different* function: its gradient, its batched version, its compiled version. What does JAX need to know about your function to do that, and how does it find out?

The short answer is that JAX runs your function once on stand-in values called *tracers*, records every primitive operation they pass through, and transforms the recording. This unit is about using that machinery fluently and noticing its consequences. The machinery itself, built from scratch, is a later unit.

Expect about six hours, spread however you like.

## The reading

Read in this order. The JAX docs were reorganized into numbered tiers (101, 201, 301), so older links you find elsewhere may point to pages that have moved.

1. **JAX 101, pages 1–4**: [Arrays and `jax.numpy`](https://docs.jax.dev/en/latest/101/arrays.html), [Transformations: `grad` and `vmap`](https://docs.jax.dev/en/latest/101/transformations.html), [Pytrees](https://docs.jax.dev/en/latest/101/pytrees.html), [Pseudorandom numbers](https://docs.jax.dev/en/latest/101/random.html). The second page is the important one. Read its section "How transformations work: tracing" twice.
2. **[The autodiff cookbook](https://docs.jax.dev/en/latest/301/cookbook.html)**, sections 1 to 5. Skip the complex-number section. This is the reading for Problems 1 and 2.
3. **[Control flow and logical operators with `jit`](https://docs.jax.dev/en/latest/201/control-flow.html)**. This is the reading for Problem 4.
4. **[JAX: The Sharp Bits](https://docs.jax.dev/en/latest/notebooks/Common_Gotchas_in_JAX.html)**. Skim it. Stop on pure functions, in-place updates and out-of-bounds indexing.
5. **The design reading**: Frostig, Johnson and Leary, ["Compiling machine learning programs via high-level tracing"](https://research.google/pubs/compiling-machine-learning-programs-via-high-level-tracing/) (SysML 2018). It's four pages. Read it last, with one question in mind: what assumption about machine-learning programs makes tracing enough? The paper's name for it is "pure-and-statically-composed" subroutines.

Optional: [The jaxpr language](https://docs.jax.dev/en/latest/601/jaxpr.html), if `jax.make_jaxpr` output starts to interest you while you work.

## The problems

Each problem lives in a file in `exercises/` with stubs that raise `NotImplementedError`, and is decided by the matching file in [`tests/`](tests/). Run a single problem's tests with, for example, `pytest unit-01-functions-in-functions-out/tests/test_p1_jacobians.py`.

The tests run in 64-bit floats. JAX defaults to 32-bit, and `conftest.py` switches the default for this unit.

### Problem 1: Jacobians from JVPs and VJPs

File: [`exercises/p1_jacobians.py`](exercises/p1_jacobians.py).

A JVP computes one column-combination of the Jacobian, $J v$. A VJP computes one row-combination, $u^\top J$. Feeding each the standard basis gives the whole Jacobian, and `vmap` lets you feed the whole basis at once.

Let $f : \mathbb{R}^n \to \mathbb{R}^m$ take and return 1-D arrays.

1. Implement `my_jacfwd(f)`, which returns a function $x \mapsto J_f(x)$ of shape `(m, n)`. Use only `jax.jvp`, `jax.vmap` and `jnp.eye`.
2. Implement `my_jacrev(f)` the same way, with `jax.vjp` in place of `jax.jvp`.

Mind the orientation. One of the two comes out of `vmap` transposed unless you ask for a different `out_axes`.

### Problem 2: Hessian-vector products three ways

File: [`exercises/p2_hvp.py`](exercises/p2_hvp.py).

For a scalar function $f : \mathbb{R}^n \to \mathbb{R}$, the Hessian-vector product $H_f(x)\,v$ can be computed without ever forming $H_f(x)$. There are three natural compositions:

- **forward-over-reverse**: the JVP of $\nabla f$ in the direction $v$;
- **reverse-over-reverse**: the gradient of $x \mapsto \nabla f(x) \cdot v$;
- **reverse-over-forward**: the gradient of $x \mapsto \partial_v f(x)$, where $\partial_v f$ is computed by a JVP.

1. Implement `hvp_fwd_over_rev(f, x, v)`, `hvp_rev_over_rev(f, x, v)` and `hvp_rev_over_fwd(f, x, v)`. Each returns an array of shape `(n,)`.
2. Implement `hessian_from_hvp(f, x)`, the full $n \times n$ Hessian, by batching `hvp_fwd_over_rev` over the standard basis with `vmap`.
3. In your report, answer two things. First, `jax.hessian(f)` is defined as a composition of `jacfwd` and `jacrev`: which one, and why is it the same computation as your `hessian_from_hvp`? Second, the cookbook's HVP section calls forward-over-reverse the usual choice. Say why, in a sentence or two, in terms of what each composition has to store.

### Problem 3: A Gaussian as a pytree

File: [`exercises/p3_gaussians.py`](exercises/p3_gaussians.py).

Pytrees are JAX's data model: anything JAX can flatten into a list of arrays and rebuild. Once a type is registered, every transformation accepts it, and `grad` returns a gradient *of the same type*.

The file defines a dataclass `Gaussian` with fields `mean`, of shape `(d,)`, and `cov`, of shape `(d, d)`.

1. Register `Gaussian` as a pytree, with both fields as leaves. One decorator does it.
2. Implement `kl_divergence(p, q)`, the divergence $\mathrm{KL}(p \,\|\, q)$ between two Gaussians:

   $$
   \begin{aligned}
   \mathrm{KL}(p \,\|\, q) = \tfrac12 \Big[ & \operatorname{tr}(\Sigma_q^{-1} \Sigma_p) + (\mu_q - \mu_p)^\top \Sigma_q^{-1} (\mu_q - \mu_p) \\
   & - d + \log\det \Sigma_q - \log\det \Sigma_p \Big].
   \end{aligned}
   $$

   Use `jnp.linalg.solve` and `jnp.linalg.slogdet`, or a Cholesky factor, never `jnp.linalg.inv`.
3. Implement `batched_kl(ps, q)`. Here `ps` is a single `Gaussian` whose leaves carry a leading batch axis, so `ps.mean` has shape `(B, d)` and `ps.cov` has shape `(B, d, d)`. Return the `B` divergences. Use `jax.vmap`, not a loop.

The tests also check `jax.grad(kl_divergence)(p, q)` against the analytic gradient,

$$
\nabla_{\mu_p} \mathrm{KL} = \Sigma_q^{-1}(\mu_p - \mu_q), \qquad \nabla_{\Sigma_p} \mathrm{KL} = \tfrac12 \big( \Sigma_q^{-1} - \Sigma_p^{-1} \big).
$$

You don't write that test's code. If your divergence is right, it passes, and the gradient comes back as a `Gaussian`.

### Problem 4: The Kalman filter as a scan

File: [`exercises/p4_kalman.py`](exercises/p4_kalman.py).

A Python `for` loop inside a traced function is unrolled: the trace records every iteration, so the jaxpr grows with the number of steps. `jax.lax.scan` records the loop body once. A filter is the textbook case of a scan, with the filter's belief as the carry.

The model is the linear-Gaussian state-space model, given as the `NamedTuple` `LinearGaussianSSM` in the file:

$$
x_0 \sim \mathcal{N}(m_0, P_0), \qquad y_t = H x_t + v_t, \qquad x_{t+1} = A x_t + w_t,
$$

with $v_t \sim \mathcal{N}(0, R)$ and $w_t \sim \mathcal{N}(0, Q)$ independent, for $t = 0, \dots, T-1$. At each step the filter conditions on $y_t$ first, then predicts $x_{t+1}$.

1. Implement `kalman_log_likelihood(ssm, ys)`, which returns the log marginal likelihood $\log p(y_0, \dots, y_{T-1})$ for `ys` of shape `(T, p)`. Use `jax.lax.scan` and no Python loop over time. The log likelihood is the sum over $t$ of the log density of the innovation $y_t - H m_{t|t-1}$ under $\mathcal{N}(0, S_t)$, with $S_t = H P_{t|t-1} H^\top + R$.
2. Implement `kalman_log_likelihood_loop(ssm, ys)`, the same computation with a Python `for` loop.
3. The finished helper `jaxpr_size(fn, *args)` in [`exercises/jaxpr_tools.py`](exercises/jaxpr_tools.py) counts the equations in the jaxpr of `fn`, nested jaxprs included. Record in your report the size of both versions for $T = 10$ and $T = 100$, for the model `example_ssm()`, and say what grows and what doesn't. Then look at the jaxpr itself with `jax.make_jaxpr(kalman_log_likelihood)(example_ssm(), ys)` and find the loop body inside the `scan` equation.

The tests compare your answer with a brute-force reference that builds the full $Tp \times Tp$ covariance of the stacked observations and evaluates one multivariate normal density. They also check that your function survives `jax.jit`, `jax.vmap` over a batch of sequences, and `jax.grad` with respect to the whole `ssm`. Notice that `grad` returns a `LinearGaussianSSM`: a `NamedTuple` is already a pytree.

## Open questions

Two to mull over and bring to the discussion. There's no single answer to either.

**Open question 1: a graph by tracing, or a graph by construction.** Skoro builds an explicit DAG out of type-gated nodes. JAX gets its graph by running ordinary Python on tracers and recording what happens. What does each approach make easy, and what does each make impossible? Where does Python control flow that depends on a *value* land in each, and is that a bug or a feature?

**Open question 2: how many rules per primitive.** Skoro's autodiff supports JVPs, VJPs and HVPs. A library author could write, for every primitive, a JVP rule and a separate VJP rule. JAX doesn't: it writes a JVP rule for every primitive, and a *transpose* rule only for the primitives that are linear, then gets every VJP by linearizing and transposing. Before reading how that works, ask why an author would prefer it. What does it cost, and what does it buy? Which of your three HVPs from Problem 2 would a Skoro user get, and could Skoro offer the other two for free?

## Report back

Fill in [`work/unit-01/report.md`](../work/unit-01/report.md) and push it, along with anything in `work/unit-01/notes/`. Then we talk.

## Where this could go next

These are the forks I see from here. Your report picks one, or something else.

- **Inside JAX.** Autodidax, parts 1 and 2: build a small JAX from scratch, with tracers, an interpreter stack, `jvp`, `vmap` and jaxprs. This answers Open question 2 directly.
- **A model is a program.** NumPyro's effect handlers: write a handful from scratch, in the style of Pyro's `minipyro`, and use them to turn a model function into a log density. This is the closest reading to Skoro.
- **HMC from Hamilton.** Write leapfrog and HMC in plain JAX, check volume preservation and detailed balance numerically, then read how NumPyro implements NUTS without recursion.
- **Gradients through solvers.** `custom_vjp` and implicit differentiation: differentiate through a Gauss–Newton solve without differentiating its iterations. Closest to the estimation work.

One pointer if Problem 4 grabs you: the filter's step composes associatively in a suitable algebra, which is what `jax.lax.associative_scan` exploits to run a Kalman filter or smoother in logarithmic depth (Särkkä and García-Fernández, "Temporal parallelization of Bayesian smoothers", 2021).
