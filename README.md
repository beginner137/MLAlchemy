# MLAlchemy

MLAlchemy is a personal, first-principles machine learning research playground
built on PyTorch. Its long-term scope spans language and diffusion models,
alternative architectures, reinforcement learning and world models, optimizers,
scaling laws, compute efficiency, and training and inference systems.

## Design philosophy

- Build independent, reusable primitives with compatible interfaces.
- Favor composition over inheritance and explicit, readable implementations.
- Introduce abstractions only when concrete implementations justify them.
- Keep experiments separate from reusable library code.
- Design experiments for reproducibility and controlled comparisons: record
  seeds, configurations, data versions, dependency versions, and compute budgets.

The intended hierarchy is:

**Tensor operations → Neural network primitives → Composable blocks → Models → Experiments**

Attention, normalization, positional encodings, and feed-forward networks will
eventually be independently implementable and interchangeable. This initial
scaffold intentionally contains no algorithms or component frameworks.

## Layout

```text
ml_alchemy/             # Reusable library; each subdirectory is a Python package
├── __init__.py
├── tokenizers/
├── nn/                 # Neural network primitives
├── blocks/             # Compositions of primitives
├── models/
├── objectives/
├── optimizers/
├── schedulers/
├── data/
├── training/
├── inference/
└── evaluation/
experiments/            # Research scripts and experiment-specific code
configs/                # Experiment configurations as needed
tests/                  # Independently maintained library tests
pyproject.toml          # Package, dependency, testing, and lint configuration
uv.lock                 # Reproducible dependency resolution
```

## Development

Install [uv](https://docs.astral.sh/uv/) and use Python 3.12 or newer. Development
defaults to Python 3.12 via `.python-version`. From the project root:

```sh
uv sync --locked
uv run python -c "import ml_alchemy; print(ml_alchemy.__file__)"
uv run pytest
uv run ruff check .
uv run ruff format --check .
```

`uv sync` installs the package in editable mode and includes the development
dependencies (pytest and Ruff). Runtime dependencies are PyTorch, NumPy, einops,
and regex. After intentionally changing dependencies, run `uv lock` and
`uv sync` and retain the updated lockfile alongside the configuration.

Use `uv run ruff format .` to format code and `uv build` to produce installable
distributions. External correctness tests can import the installed `ml_alchemy`
package and run with `uv run pytest /path/to/external/tests`; no custom test
hooks or import-path modifications are required.

Keep generated datasets and outputs under the ignored `artifacts/`,
`checkpoints/`, or `runs/` directories. Keep reusable components in `ml_alchemy/`
and experiment-specific code in `experiments/`.
