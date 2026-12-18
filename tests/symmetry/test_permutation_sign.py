import numpy as np
import jax
import jax.numpy as jnp
import pytest
import quantax as qtx
from quantax.sites import Grid
from quantax.symmetry import TransND, Rotation, Flip, SpinInverse
from quantax.symmetry.symmetry import _inversion_parity, _permutation_sign
from _dtype import use_dtype


def _bruteforce_inversion_parity(a: np.ndarray) -> int:
    """Parity of #{(i, j): i < j, a[i] > a[j]} (strict; ties are not inversions)."""
    n = len(a)
    inv = 0
    for i in range(n):
        for j in range(i + 1, n):
            if a[i] > a[j]:
                inv += 1
    return inv % 2


# --- unit test: the O(N) cycle-decomposition parity matches the definition ---


@pytest.mark.parametrize("n", [1, 2, 5, 17])
def test_inversion_parity_matches_bruteforce(n):
    rng = np.random.default_rng(n)
    cases = [rng.permutation(n) for _ in range(20)]
    # The Ntotal=None branch feeds arrays padded with a repeated dummy value, so
    # ties must be broken by position (stable) exactly like the brute-force count.
    cases += [rng.integers(0, max(2, n // 3), size=n) for _ in range(20)]
    # A single n-cycle is the worst case of the log2(n) pointer-doubling depth:
    # in 0 -> 1 -> ... -> n-1 -> 0 the minimum is n-1 steps ahead of site 1.
    cycles = [np.roll(np.arange(n), -1), np.roll(np.arange(n), 1)]
    cases += cycles + [np.arange(n)[::-1]]
    a = np.stack(cases).astype(np.int64)
    got = np.asarray(jax.jit(jax.vmap(_inversion_parity))(jnp.asarray(a)))
    assert np.array_equal(got, [_bruteforce_inversion_parity(x) for x in a])


# --- reference for the full _permutation_sign, used in integration tests ---


def _ref_permutation_sign(spins, perm, perm_sign, Ntotal):
    p = np.argsort(perm)
    if Ntotal is None:
        Nmodes = int(p.max()) + 1
        pp = np.where(spins > 0, p, Nmodes)
        arg = np.argsort(pp == Nmodes, kind="stable")
        q = pp[arg]
    else:
        q = p[np.flatnonzero(spins > 0)[:Ntotal]]
    sign = -1 if _bruteforce_inversion_parity(q) else 1
    additional = np.sum((spins > 0) & (perm_sign < 0))
    psign = 1 if additional % 2 == 0 else -1
    return sign * psign


def _check_against_reference(syms, configs):
    # all group elements in one batch, so _permutation_sign compiles only once
    perm = jnp.concatenate([s._perm for s in syms])
    perm_sign = jnp.concatenate([s._perm_sign for s in syms])
    # the anti-periodic boundary must give non-trivial signs to exercise them
    assert np.any(np.asarray(perm_sign) < 0)
    batched = jax.jit(jax.vmap(_permutation_sign, in_axes=(0, None, None)))
    got = np.asarray(batched(jnp.asarray(configs), perm, perm_sign))
    Ntotal = qtx.get_sites().Ntotal
    perm, perm_sign = np.asarray(perm), np.asarray(perm_sign)
    ref = [
        [_ref_permutation_sign(s, p, ps, Ntotal) for p, ps in zip(perm, perm_sign)]
        for s in configs
    ]
    assert np.array_equal(got, ref)


def _fermion_configs(Nmodes, Nsites, nup, ndn, nconf, seed):
    rng = np.random.default_rng(seed)
    configs = np.full((nconf, Nmodes), -1, dtype=np.int8)
    for b in range(nconf):
        up = rng.choice(Nsites, nup, replace=False)
        dn = rng.choice(Nsites, ndn, replace=False) + Nsites
        configs[b, up] = 1
        configs[b, dn] = 1
    return configs


# --- integration: _permutation_sign on real lattice-symmetry perms ---


def test_permutation_sign_fixed_Nparticles():
    # Ntotal-known branch, exercised by anti-periodic translations, rotations,
    # flips and spin inversion on a doped spinful-fermion lattice. The odd number of
    # fermions gives complex sectors of the anti-periodic translations.
    use_dtype(jnp.complex64)
    Grid([4, 2], boundary=-1, particle_type="spinful_fermion", Nparticles=(3, 2))
    syms = [TransND(0), Rotation(np.pi, sector=0), Flip(sector=0), SpinInverse()]
    configs = _fermion_configs(16, 8, 3, 2, 12, seed=0)
    _check_against_reference(syms, configs)


def test_permutation_sign_Ntotal_none():
    # Ntotal=None branch (Nparticles unspecified): the slow padded path that ranks
    # an array containing repeated dummy values.
    Grid([16], boundary=-1, particle_type="spinless_fermion")
    assert qtx.get_sites().Ntotal is None
    syms = [TransND(0), Flip(sector=0)]
    # T^a moves a sites across the anti-periodic boundary. An odd a flips an odd
    # number of modes, where counting the holes on them instead of the particles
    # gives the opposite sign; spinful fermions or even 2D extents never do this.
    nflip = np.sum(np.asarray(syms[0]._perm_sign) < 0, axis=1)
    assert np.any(nflip % 2 == 1)
    rng = np.random.default_rng(3)
    configs = (rng.integers(0, 2, size=(16, 16)) * 2 - 1).astype(np.int8)
    _check_against_reference(syms, configs)
