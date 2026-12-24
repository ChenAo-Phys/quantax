"""
Tests for ``quantax.model.backflow``: the backflow models whose orbitals or pairing
matrix are the output of a neural network ``net``.

These pin the pieces that are easy to break silently:

- with a constant network output, every backflow model is the fermionic mean-field
  model of the same matrix (``GeneralDet``, ``RestrictedDet``, ``UnrestrictedDet``,
  ``GeneralPf``, ``BCS``) on all configurations of spinless, spinful and spin systems.
  This pins the slicing of rows and columns and the reordering signs;
- network outputs that are not plain ``jax.Array`` (e.g. ``LogArray``) being accepted;
- the models being plain modules, not ``RefModel``, with their class docstrings
  attached (they are discarded if placed after the equinox field annotations);
- the optional ``dtype`` casting the network output;
- unsupported systems and network outputs of the wrong shape being rejected.

The checks run in double precision (``x64`` fixture), where the models agree with the
mean-field references to rounding. Each lattice is tiny and every comparison is one
jitted function of fresh closures, because the models read the global lattice while
tracing.
"""

from itertools import combinations, product
from typing import Any

import numpy as np
import jax
import jax.numpy as jnp
import equinox as eqx
import pytest

from quantax.sites import Chain
from quantax.global_defs import PARTICLE_TYPE, get_sites
from quantax.nn import RefModel
from quantax.model import (
    GeneralDet,
    RestrictedDet,
    UnrestrictedDet,
    GeneralPf,
    BCS,
    GeneralDetBackflow,
    RestrictedDetBackflow,
    UnrestrictedDetBackflow,
    GeneralPfBackflow,
    BCS_Backflow,
)
from quantax.utils import LogArray

# --------------------------------------------------------------------------- #
# helpers (one lattice per test; conftest resets Sites._SITES between tests)
# --------------------------------------------------------------------------- #
_LATTICES = {
    "spinless": lambda: Chain(
        8, boundary=1, particle_type=PARTICLE_TYPE.spinless_fermion, Nparticles=4
    ),
    "spinful": lambda: Chain(
        4, boundary=1, particle_type=PARTICLE_TYPE.spinful_fermion, Nparticles=(2, 2)
    ),
    "polarized": lambda: Chain(
        4, boundary=1, particle_type=PARTICLE_TYPE.spinful_fermion, Nparticles=(3, 1)
    ),
    "spin": lambda: Chain(4, boundary=1, Nparticles=(2, 2)),
    "unconserved": lambda: Chain(
        4, boundary=1, particle_type=PARTICLE_TYPE.spinful_fermion
    ),
}


class _ConstNet(eqx.Module):
    """Configuration-independent output, so the backflow matrix is fixed."""

    x: Any

    def __call__(self, s):
        return self.x


class _LogArrayNet(eqx.Module):
    """Wraps a net so it returns ``LogArray`` instead of plain ``jax.Array``."""

    inner: _ConstNet

    def __call__(self, s):
        x = self.inner(s)
        if isinstance(x, tuple):
            return tuple(LogArray.from_value(y) for y in x)
        return LogArray.from_value(x)


def _configs():
    """All configurations of the current lattice, as +-1 arrays."""
    sites = get_sites()
    N = sites.Nsites
    if not sites.is_fermion:
        Nup = sites.Nparticles[0]
        occs = [(up, ()) for up in combinations(range(N), Nup)]
    elif not sites.is_spinful:
        occs = [(occ, ()) for occ in combinations(range(N), sites.Ntotal)]
    else:
        Nup, Ndn = sites.Nparticles
        occs = list(product(combinations(range(N), Nup), combinations(range(N), Ndn)))
    configs = np.full((len(occs), sites.Nmodes), -1)
    for s, (up, dn) in zip(configs, occs):
        s[list(up)] = 1
        s[[N + i for i in dn]] = 1
    return jnp.asarray(configs, dtype=jnp.float32)


def _models(kind):
    """A backflow model with a constant net and the mean-field model it equals."""
    sites = get_sites()
    N, M = sites.Nsites, sites.Nfmodes
    rng = np.random.default_rng(0)

    def normal(*shape):
        # numpy init: an eager jax.random draw compiles anew for every shape
        return jnp.asarray(rng.normal(size=shape))

    if kind == "general-det":
        U = normal(M, sites.Ntotal)
        return GeneralDetBackflow(_ConstNet(U)), GeneralDet(U=U)
    if kind == "restricted":
        U = normal(N, sites.Nparticles[0])
        return RestrictedDetBackflow(_ConstNet(U)), RestrictedDet(U=U)
    if kind == "unrestricted":
        Uup, Udn = normal(N, sites.Nparticles[0]), normal(N, sites.Nparticles[1])
        model = UnrestrictedDetBackflow(_ConstNet((Uup, Udn)))
        return model, UnrestrictedDet(U=(Uup, Udn))
    if kind == "general-pf":
        # not antisymmetric: both models take its antisymmetric part
        F = normal(M, M)
        return GeneralPfBackflow(_ConstNet(F)), GeneralPf(F=F)
    if kind == "bcs":
        F = normal(N, N)
        return BCS_Backflow(_ConstNet(F)), BCS(F=F)
    raise ValueError(kind)


def _assert_close(a, b, rtol=1e-10):
    a, b = np.atleast_1d(np.asarray(a)), np.atleast_1d(np.asarray(b))
    np.testing.assert_array_less(np.abs(a - b), rtol * np.abs(b) + 1e-30)


# --------------------------------------------------------------------------- #
# plain modules with attached docstrings
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "cls",
    [
        GeneralDetBackflow,
        RestrictedDetBackflow,
        UnrestrictedDetBackflow,
        GeneralPfBackflow,
        BCS_Backflow,
    ],
)
def test_plain_module_with_docstring(cls):
    assert issubclass(cls, eqx.Module) and not issubclass(cls, RefModel)
    assert cls.__doc__ is not None and r"\psi(n)" in cls.__doc__


# --------------------------------------------------------------------------- #
# a constant net gives the mean-field model of the same matrix
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "kind, lattice",
    [
        ("general-det", "spinless"),
        ("general-det", "spinful"),
        ("general-det", "spin"),
        ("restricted", "spinful"),
        ("restricted", "spin"),
        ("unrestricted", "polarized"),
        ("unrestricted", "spin"),
        ("general-pf", "spinless"),
        ("general-pf", "spinful"),
        ("general-pf", "spin"),
        ("bcs", "spinful"),
        ("bcs", "spin"),
    ],
)
def test_constant_net_matches_mean_field(x64, kind, lattice):
    _LATTICES[lattice]()
    backflow, mean_field = _models(kind)
    wrapped = eqx.tree_at(lambda m: m.net, backflow, _LogArrayNet(backflow.net))
    configs = _configs()

    @eqx.filter_jit
    def values(backflow, wrapped, mean_field):
        return tuple(
            jax.vmap(m)(configs).value() for m in (backflow, wrapped, mean_field)
        )

    psi, psi_wrapped, expected = values(backflow, wrapped, mean_field)
    assert np.all(np.abs(expected) > 1e-8)
    _assert_close(psi, expected)
    _assert_close(psi_wrapped, expected)


# --------------------------------------------------------------------------- #
# rejected systems and network outputs
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "lattice, cls, match",
    [
        ("unconserved", GeneralDetBackflow, "fixed amount"),
        ("unconserved", GeneralPfBackflow, "fixed amount"),
        ("spinless", RestrictedDetBackflow, "spinful systems"),
        ("unconserved", RestrictedDetBackflow, "spinful systems"),
        ("polarized", RestrictedDetBackflow, "equal numbers"),
        ("spinless", UnrestrictedDetBackflow, "spinful systems"),
        ("spinless", BCS_Backflow, "spinful systems"),
        ("polarized", BCS_Backflow, "equal numbers"),
    ],
)
def test_unsupported_systems(lattice, cls, match):
    _LATTICES[lattice]()
    with pytest.raises(ValueError, match=match):
        cls(_ConstNet(None))


def test_wrong_net_output_shape():
    # the transpose of U has the right size but not the shape (Nfmodes, Ntotal)
    _LATTICES["spinful"]()
    model = GeneralDetBackflow(_ConstNet(jnp.zeros((4, 8))))
    with pytest.raises(ValueError, match=r"shape \(8, 4\)"):
        eqx.filter_eval_shape(model, _configs()[0])


@pytest.mark.parametrize("lattice", ["spinful", "spin"])
@pytest.mark.parametrize("dtype", [None, jnp.float32, jnp.complex128])
def test_dtype_casts_net_output(x64, dtype, lattice):
    _LATTICES[lattice]()
    model = GeneralDetBackflow(_ConstNet(jnp.ones((8, 4), jnp.float64)), dtype=dtype)
    psi = eqx.filter_eval_shape(model, _configs()[0])
    assert psi.sign.dtype == (jnp.float64 if dtype is None else dtype)
    # not promoted by the ordering signs
    assert psi.logabs.dtype == (jnp.float32 if dtype == jnp.float32 else jnp.float64)
