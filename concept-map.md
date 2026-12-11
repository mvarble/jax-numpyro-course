# Concept map

This is what the course should touch eventually, in no fixed order. Units pick from it as the discussion goes. When a unit covers a concept, the unit's number goes in the last column.

Each concept is tagged **use** (a skill with the library) or **design** (an idea in how the library is built), or both.

## JAX

### Transformations and the data model

| Concept | Kind | Unit |
|---|---|---|
| Pure functions, immutable arrays, `.at[].set()` | use | 1 |
| `grad`, `value_and_grad`, `has_aux`, `argnums` | use | 1 |
| `jvp`, `vjp`, `linearize`; forward vs reverse mode and their costs | use, design | 1 |
| `jacfwd` and `jacrev` as `vmap` of `jvp` and `vjp` | design | 1 |
| Hessian-vector products, and why forward-over-reverse wins | use, design | 1 |
| `vmap`, `in_axes` and `out_axes`; per-example gradients | use | 1 |
| Pytrees: flatten, unflatten, registering your own types | use, design | 1 |
| PRNG keys: splittable, counter-based, keys as values | use, design | |
| `jit`: tracing, caching, static arguments, retracing | use | |
| Structured control flow: `lax.scan`, `while_loop`, `cond`, `fori_loop` | use | 1 |
| Why Python control flow unrolls, and what scan buys | design | 1 |
| `stop_gradient`, `custom_jvp`, `custom_vjp` | use | |
| Numerically stable derivatives (logsumexp, softplus) with `custom_jvp` | use | |
| Implicit differentiation: gradients through a fixed point or a solver | use, design | |
| `checkpoint` (remat): trading compute for memory | use | |

### Inside JAX

| Concept | Kind | Unit |
|---|---|---|
| Tracing as the way to get a graph from Python (Frostig, Johnson & Leary 2018) | design | 1 |
| The jaxpr language: a typed, first-order IR | design | |
| Primitives, tracers, and interpreters (Autodidax) | design | |
| The trace stack and how transformations nest | design | |
| Batching rules: what `vmap` does to each primitive | design | |
| JVP rules plus transposition gives VJP: "linearize, then transpose" | design | |
| Partial evaluation: splitting known from unknown | design | |
| Lowering to StableHLO and compiling with XLA | design | |
| Sharding and `shard_map` | use | |

### The ecosystem, read for its designs

| Concept | Kind | Unit |
|---|---|---|
| Optax: an optimizer as a pair of pure functions, gradient transformations that compose | use, design | |
| Equinox: modules as pytrees, filtered transformations | use, design | |
| Diffrax, Lineax, Optimistix: solvers as differentiable functions | use, design | |
| BlackJAX: samplers as pure state-transition kernels | design | |

## NumPyro

### Models

| Concept | Kind | Unit |
|---|---|---|
| A model is a Python function; `sample`, `param`, `deterministic`, `factor` | use | |
| Distributions: `batch_shape` vs `event_shape`, `to_event`, `expand` | use, design | |
| Plates as conditional independence and as broadcasting | use, design | |
| Constraints and `biject_to`; the Jacobian term | use, design | |
| `TransformedDistribution` and normalizing flows | use | |

### Effect handlers

| Concept | Kind | Unit |
|---|---|---|
| The messenger stack: `seed`, `trace`, `substitute`, `condition`, `replay`, `block` | use, design | |
| `scale`, `mask`, and plates as handlers | design | |
| Writing your own handler | design | |
| From a model to a log density: `log_density`, `potential_energy`, `initialize_model` | design | |
| Program-as-model (NumPyro) vs explicit graph (Skoro) | design | |

### Inference

| Concept | Kind | Unit |
|---|---|---|
| HMC from Hamilton's equations: leapfrog, volume preservation, detailed balance | use, design | |
| NUTS, and NumPyro's iterative (non-recursive) implementation | design | |
| Step-size and mass-matrix adaptation | use | |
| Diagnostics: $\hat R$ and effective sample size | use | |
| SVI: the ELBO, guides, the reparameterization trick, autoguides | use, design | |
| Reparameterization handlers: non-centering, neural transport | use | |
| Enumerating discrete latents: `config_enumerate`, `TraceEnum_ELBO`, `infer_discrete` | use, design | |
| Using NumPyro models with other samplers through `potential_fn` | use | |

## Threads to other work

These are where the course meets things I already care about. A unit that touches one should say so.

- **Skoro.** Its explicit DAG with type-gated nodes and its own JVP, VJP and HVP over batches, set against JAX's tracing and NumPyro's effect handlers.
- **Classical mechanics.** Hamilton's equations, Liouville's theorem and symplectic integration are the mathematics underneath HMC.
- **Estimation at work.** The Kalman filter as a `scan`; factor graphs and Gauss–Newton as differentiable solvers; measurement association as an enumerated discrete latent.
- **Diffusion and flow matching.** Score functions, SDE samplers and flows, written in JAX, once the core is solid.
