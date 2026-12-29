# AGENTS.md

This file provides guidance to AI agents when working with code in this repository.

## Project

Quantax is a research-oriented JAX package for neural quantum states (NQS) and variational Monte Carlo (VMC) in quantum many-body physics. It also supports exact diagonalization (via QuSpin) and fermionic mean-field wavefunctions. Requires Python 3.11–3.13 and JAX 0.8.0+.

Install for development: `pip install -e .[full]` from the repo root. The `[full]` extra pulls optional dependencies.

## Tutorials and Examples

Tutorials live in [tutorials/](tutorials/) and more advanced reproductions of NQS papers live in [examples/](examples/).

Delete machine-specific settings, e.g. `CUDA_VISIBLE_DEVICES`, from a notebook before committing it. They would otherwise be rendered on the docs site.

Read [sharp_bits](tutorials/sharp_bits.ipynb) carefully before editing related code. It explains the caveats of Quantax: the global system, randomness, data precision, wavefunction overflow, sharding, chunk size, etc.

## Documentation

- **Build**: `cd docs && make html`, after `pip install -e .[docs]`.
- **Notebooks**: the notebooks in [tutorials/](tutorials/) and [examples/](examples/) are part of the docs. They are not re-executed at build time, so the saved outputs are published as they are.

## Test

- **Run**: on CPU with 4 emulated devices for the sharding tests, in parallel with [pytest-xdist](https://pytest-xdist.readthedocs.io/) as in [CI](.github/workflows/tests.yml):

  ```bash
  JAX_PLATFORMS=cpu XLA_FLAGS="--xla_force_host_platform_device_count=4 --xla_cpu_multi_thread_eigen=false --xla_backend_optimization_level=0 --xla_llvm_disable_expensive_passes=true" pytest tests/ -q -n auto
  ```

  The suite also passes on a GPU, in a single process and with `XLA_PYTHON_CLIENT_PREALLOCATE=false` on a shared machine. [tests/conftest.py](tests/conftest.py) requests the full matmul precision for it, because the references assume the float32 accuracy of CPU instead of the TF32 default of GPU. Don't assert results that depend on the rounding of one backend, e.g. an exact zero in float32, or on the order of a scatter with repeated indices.
- **Global state**: an autouse fixture in [tests/conftest.py](tests/conftest.py) resets quantax's global state (random seed, default dtype, `Sites._SITES`, and the memoized symmetry singletons) before and after each test, so each test can define its own lattice despite the one-`Sites`-per-process rule.
- **Writing tests**: keep them cheap to compile. Use tiny systems and exact references (dense matrices, QuSpin, brute-force enumeration), share shapes and compiled functions between cases, and trace a group of operations in one `jax.jit` instead of running them eagerly op by op. Every batch distributed over the devices, i.e. the sample counts and full-basis batches, must be a multiple of `jax.device_count()` for any device count: round sample counts up, and pad or tile a basis. Statistical tests should state their margin (e.g. 5 sigma or a chi-square threshold at p = 1e-6) and pass for several seeds.

## Format

Run `black quantax/` and `pyright` from the repo root before committing.

## Architecture

The package follows a layered pipeline. A typical VMC workflow composes objects from the modules below in this order (see [quick start](tutorials/quick_start.ipynb)):

```
sites (global) → operator → model → state → sampler → optimizer → loop
```

### Global state (important gotcha)

[quantax/global_defs.py](quantax/global_defs.py) holds three globals that other modules read:

- `Sites._SITES` — the single quantum system geometry/Hilbert space. **Define only one `Sites` (or `Lattice`) per Python process.** A second one only emits a warning and overwrites the first, which leads to hard-to-debug behavior, so restart the interpreter to switch systems. Retrieved via `qtx.get_sites()` / `qtx.get_lattice()`.
- `DTYPE` — default float/complex dtype (default `float32`). `set_default_dtype` changes it and `get_default_dtype` reads it, but **the neural networks in [quantax/model/](quantax/model/) deliberately ignore this** and pick their own dtype (often float32) for efficiency. The mean-field models (`GeneralDet`, `GeneralPf`, ...) use it unless `dtype` is given.
- `KEY` — replicated JAX PRNG key. Use `get_subkeys(n)` to draw subkeys; this is not jittable because it mutates the global.

## Conventions

- Spin configurations are represented as ±1 arrays internally; basis conversion to QuSpin's 0/1 convention happens in [quantax/utils/basis.py](quantax/utils/basis.py).
- A `sublattice` argument is a sequence of the sublattice sizes along each axis, e.g. `(2, 2)` for a 2x2 sublattice. It only shares parameters between translated sites, so it is not a `Translation` and has no symmetry sector.
- Boundary conditions of a `Lattice` are one integer per axis: 0 (open), 1 (periodic) or -1 (anti-periodic, fermions only). Twisted boundary conditions are not a property of the lattice: they are the phases of complex couplings of the Hamiltonians in [quantax/operator/common_operators.py](quantax/operator/common_operators.py) along the directions of a periodic lattice.
- To use double precision by default, call `quantax.set_default_dtype(jnp.float64)`, which also enables `jax_enable_x64`.
- Keep temporary scripts and outputs out of the repository.
- Keep docstrings brief. Don't include implementation details.
