# JAX and NumPyro

A self-study course I'm running with Claude, on two libraries read at two levels:

1. **As tools.** Writing JAX and NumPyro fluently from Python: transformations, pytrees, PRNG keys, control flow, models, inference.
2. **As designs.** Reading them as answers to questions about software structure and inference algorithms. Why is `vmap` a function transformation and not a loop? Why is a NumPyro model a plain Python function with no graph? What does a library gain by having one rule per primitive?

The second level is the point. The first comes along with it.

## How the course works

The course is exploratory rather than planned in advance. Each unit follows from the last, in a loop:

1. Claude writes a unit: a question, readings, problems with tests, and one or two open questions.
2. I work it, at my own pace, and fill in the unit's report in `work/`.
3. We talk it through. My questions and what caught my interest decide the next unit.

The [concept map](concept-map.md) lists what the course should eventually touch, so that the exploring doesn't leave holes. It's a reference, not a schedule.

## What the exercises look like

I don't have applications for these libraries, and when I do, I hand the data wrangling to an LLM. So the exercises avoid real data. Each one is either:

- a **problem**: a function with a precise signature and a test suite that decides whether it's right, often against an analytic answer or a brute-force reference; or
- an **open question**: a design question to mull over and bring to the discussion, with no single answer.

Nothing in between. If an exercise reads as a vague short question, it gets rewritten as one or the other.

Reference solutions are not in this repository. Ask Claude for one after you've passed the tests, or when you're stuck.

## Setup

The code needs Python 3.12 or newer, which current JAX requires.

```sh
uv sync                                              # or, in any venv: pip install jax numpyro pytest
uv run pytest unit-01-functions-in-functions-out    # every test fails until you fill in the stubs
```

Run one unit at a time: each unit's `conftest.py` puts that unit's `exercises/` on the import path.

The tests turn on 64-bit floats (see the unit's `conftest.py`), because JAX defaults to 32-bit and the analytic checks need the precision.

## The website

The course reads best as a website, where the math is typeset with KaTeX: [mvarble.github.io/jax-numpyro-course](https://mvarble.github.io/jax-numpyro-course/). It's built from the Markdown files in this repository, which stay the source of truth: every page on the site is one of these files, and its address mirrors the file's path. Links to code and to `work/` go to the files on GitHub. GitHub builds and deploys the site on every push to `main`.

The site lives in `site/` and is built with SvelteKit and the `mesearch` packages. To read it locally, run these from `site/`:

```sh
pnpm install
pnpm dev        # a live preview at http://localhost:5173, which updates as files change
pnpm build      # the finished site, written to site/build
pnpm preview    # serves the finished site locally
```

Math is written in LaTeX, `$...$` inline and `$$...$$` for a display, with the display's dollar signs on their own lines and a blank line above and below. That way it renders on GitHub too. A display can be numbered with `@tag(name)` inside it and cited elsewhere as `[](eq:name)`; those two work on the site only.

## Layout

```
README.md                  this file
concept-map.md             what the course should eventually cover, with what's been covered
pyproject.toml
site/                      the website's code
unit-NN-<topic>/
  README.md                the unit: question, readings, problems, open questions, what's next
  exercises/               stubs I fill in
  tests/                   the tests that decide the problems
work/unit-NN/
  report.md                my report back: what I did, what surprised me, questions, where to go next
  notes/                   anything else I write while working the unit
```
