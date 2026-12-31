from types import SimpleNamespace
import pytest
import jax
import quantax as qtx
import quantax.symmetry.common_symmetries as common_symmetries
from quantax.sites import Sites

# The tests compare single-precision results with exact references to the accuracy
# of float32, as computed on CPU. GPU computes the matmuls and convolutions of float32
# in TF32 by default, so the full precision is requested for it as well.
jax.config.update("jax_default_matmul_precision", "highest")


def _reset_globals():
    qtx.set_random_seed(42)
    qtx.set_default_dtype(jax.numpy.float32)
    Sites._SITES = None
    # The Identity / Z2Inversion symmetries are memoized module-level singletons
    # whose cached QuSpin basis would otherwise outlive the lattice and lock its
    # dimension across tests (see common_symmetries._Identity / _Z2Inverse).
    common_symmetries._Identity = None
    common_symmetries._Z2Inverse = dict()


@pytest.fixture(autouse=True)
def reset_quantax_globals():
    """
    Reset global state in quantax before/after each test to ensure isolation.
    Quantax stores global state in:
    - qtx.global_defs.KEY (random seed)
    - qtx.sites.Sites._SITES (global lattice definition)
    - the memoized symmetry singletons in quantax.symmetry.common_symmetries
    """
    # Setup: Reset to default state before each test
    _reset_globals()

    yield

    # Teardown: Clean up again
    _reset_globals()


@pytest.fixture
def new_system():
    """
    Function that forgets the defined system and resets the global state of quantax,
    as it is done between the tests, for a test that compares two systems.
    """
    return _reset_globals


@pytest.fixture
def x64():
    """Enable 64-bit precision for the scope of a test.

    Pair with ``use_dtype`` (see ``tests/_dtype.py``) to set the matching
    Quantax default dtype. Using this fixture instead of
    ``qtx.set_default_dtype(jnp.float64)`` keeps ``jax_enable_x64`` scoped to
    the test so it never leaks into single-precision tests.
    """
    with jax.enable_x64():
        yield


@pytest.fixture
def set_memory_limit(monkeypatch):
    """
    Function that sets the memory limit in bytes reported by the local devices, None
    for an unknown limit as on CPU. It decides how `to_columns` reshards a matrix.
    """

    def set_limit(limit):
        stats = None if limit is None else {"bytes_limit": limit}
        device = SimpleNamespace(memory_stats=lambda: stats)
        monkeypatch.setattr(jax, "local_devices", lambda: [device])

    return set_limit


@pytest.fixture
def gpu_precision(monkeypatch):
    """Emulate the precision rules of GPU in the states and samplers.

    CPU computes single-precision matmuls in full precision regardless of
    ``jax_default_matmul_precision``, so `is_low_precision` is False for float32 on
    CPU. This fixture evaluates it as on GPU instead, where float32 is low precision
    unless the matmul precision is set to full precision, e.g. "highest". Only
    `is_low_precision` sees the GPU backend, not the rest of jax.
    """
    from quantax.utils import precision

    def is_low_precision(dtype):
        with monkeypatch.context() as m:
            m.setattr(jax, "default_backend", lambda: "gpu")
            return precision.is_low_precision(dtype)

    monkeypatch.setattr("quantax.state.variational.is_low_precision", is_low_precision)
    monkeypatch.setattr("quantax.sampler.metropolis.is_low_precision", is_low_precision)
