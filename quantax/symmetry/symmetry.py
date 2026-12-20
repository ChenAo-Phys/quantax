from __future__ import annotations
from functools import partial
from typing import Sequence
from numpy.typing import NDArray
import numpy as np
import jax
import jax.numpy as jnp
from ..global_defs import PARTICLE_TYPE, get_sites, get_default_dtype, is_default_cpl
from ..utils import PsiArray, array_set, where


def _closure_sign(g: NDArray, gs: NDArray, nperms: int) -> int:
    """
    Sign of g^n on the Fock states, for a generator g of order n = nperms with signs
    gs: -1, e.g. for an odd number of fermions translated around an anti-periodic
    boundary, and 1 otherwise. The eigenvalues of g are the n-th roots of this sign.
    """
    sites = get_sites()
    if not sites.is_fermion:
        return 1  # signs are unused for spins

    # g^n = (-1)^Ntotal if Ntotal is fixed and every mode has the sign -1 (`closing`
    # below), and is taken as 1 otherwise.
    if sites.Ntotal is None or sites.Ntotal % 2 == 0 or np.all(gs == 1):
        return 1

    # sign of g^n on each mode: the product of the signs along its orbit
    closing = np.ones_like(gs)
    orbit = np.arange(gs.size)
    for _ in range(nperms):
        closing = closing * gs[orbit]
        orbit = g[orbit]
    return -1 if np.all(closing == -1) else 1


def _get_perm(
    generator: NDArray[np.uint16],
    sector: list[int],
    generator_sign: NDArray[np.int8],
    generator_conj: list[bool],
) -> tuple[jax.Array, jax.Array, jax.Array, NDArray[np.bool_]]:
    """
    Permutations, characters and signs of the group elements, and whether each of
    them is followed by the complex conjugation.
    """
    Nmodes = generator.shape[1]
    s0 = jnp.arange(Nmodes, dtype=jnp.uint16)
    sign0 = jnp.ones((Nmodes,), dtype=jnp.int8)
    perm = s0.reshape(1, -1)
    character = jnp.array([1], dtype=get_default_dtype())
    perm_sign = sign0.reshape(1, -1)
    perm_conj = np.zeros(1, dtype=np.bool_)

    generators = zip(generator, sector, generator_sign, generator_conj)
    for g_np, sec, gs_np, g_conj in generators:
        g = jnp.asarray(g_np, dtype=jnp.uint16)
        gs = jnp.asarray(gs_np, dtype=jnp.int8)
        new_perm = [s0]
        new_sign = [sign0]
        s_perm = g
        while not jnp.array_equal(s0, s_perm):
            new_perm.append(s_perm)
            new_sign.append(new_sign[-1][g] * gs)
            s_perm = s_perm[g]
        new_perm = jnp.stack(new_perm, axis=0)
        new_sign = jnp.stack(new_sign, axis=0)
        nperms = new_perm.shape[0]

        if not 0 <= sec < nperms:
            raise ValueError(f"Sector {sec} out of range.")
        if g_conj and nperms % 2 == 1:
            # (g K)^n = K for an odd n, so the group isn't closed in n elements
            raise ValueError(
                "A generator followed by the complex conjugation should have an "
                f"even order, got the order {nperms}."
            )
        # The character of g is exp(-i pi m / n) with m = 2 sec, shifted to
        # m = 2 sec + 1 by g^n = -1, e.g. for an odd number of fermions with
        # anti-periodic boundaries.
        sign = _closure_sign(g_np, gs_np, nperms)
        m = 2 * sec if sign == 1 else 2 * sec + 1
        if g_conj and m % nperms != 0:
            # an eigenstate of g K has the eigenvalue 1 of (g K)^2
            raise ValueError(
                "A generator followed by the complex conjugation should have a real "
                f"character, i.e. the sector 0 or {nperms // 2}, got the sector {sec}."
            )
        if m % nperms == 0:
            # real sector, exact also in a complex dtype
            chi = -1 if m else 1
        elif not is_default_cpl():
            raise ValueError(
                "Default dtype is real, but got complex characters. Call "
                "`quantax.set_default_dtype` with a complex data type, e.g. "
                "`jnp.complex64`."
            )
        else:
            chi = np.exp(-1j * np.pi * m / nperms)
        # powers in double precision, more accurate than in the default dtype
        new_character = np.power(chi, np.arange(nperms))
        new_character = jnp.asarray(new_character, dtype=get_default_dtype())

        # scatter each generator's signs before combining (re-scattering the
        # accumulated signs would reorder earlier generators twice)
        new_perm_sign = jax.vmap(array_set)(new_sign, new_perm, new_sign)
        perm_sign = _combine_perm_sign(perm, perm_sign, new_perm_sign)

        perm = perm[:, new_perm].reshape(-1, Nmodes)
        character = _combine_character(character, perm_conj, new_character)
        # the power k of a generator with the complex conjugation has it for odd k
        new_conj = g_conj & (np.arange(nperms) % 2 == 1)
        perm_conj = (perm_conj[:, None] ^ new_conj[None, :]).flatten()

    return perm, character, perm_sign, perm_conj


def _combine_character(
    character: jax.Array, perm_conj: NDArray[np.bool_], new_character: jax.Array
) -> jax.Array:
    """
    Characters of the products of the group elements with ``character`` and
    ``perm_conj``, followed by the ones with ``new_character``. The product of two
    projectors has the coefficients ``chi_i K chi_j = chi_i conj(chi_j) K``, where
    the element i is followed by the complex conjugation K.
    """
    if np.any(perm_conj):
        new_character = jnp.where(
            perm_conj[:, None], new_character.conj(), new_character
        )
    return (character[:, None] * new_character).flatten()


def _combine_perm_sign(
    perm: jax.Array, perm_sign: jax.Array, new_perm_sign: jax.Array
) -> jax.Array:
    """
    Signs of the permutations ``perm[:, new_perm]``, which apply ``new_perm`` followed
    by ``perm``. The signs of a permutation are stored on the final sites of the
    modes, so a mode moved by ``perm`` to the site ``i`` has received its sign of
    ``new_perm`` on the site ``argsort(perm)[i]``.
    """
    new_perm_sign = new_perm_sign[:, jnp.argsort(perm, axis=1)]
    perm_sign = perm_sign[:, None, :] * jnp.swapaxes(new_perm_sign, 0, 1)
    return perm_sign.reshape(-1, perm.shape[1])


def _inversion_parity(perm: jax.Array) -> jax.Array:
    """Parity (0/1) of the inversions in ``perm``, via cycle decomposition.

    Uses O(N) memory instead of an O(N^2) comparison matrix. Equal to the
    parity of the permutation, computed as ``(n - #cycles) % 2``.
    """
    n = perm.shape[0]
    if n < 2:
        return jnp.zeros((), dtype=jnp.int32)
    # Order-isomorphic permutation of range(n); ties broken by position via the
    # (stable-by-default) argsort. Inversion parity is preserved.
    ranks = jnp.argsort(jnp.argsort(perm))
    # Pointer doubling: cmin[i] -> minimum element reachable from i along ranks.
    idx = jnp.arange(n)
    cmin, nxt = idx, ranks
    for _ in range(int(np.ceil(np.log2(n)))):
        cmin = jnp.minimum(cmin, cmin[nxt])
        nxt = nxt[nxt]
    num_cycles = jnp.sum(idx == cmin)  # one self-min fixed point per cycle
    return (n - num_cycles) % 2


@jax.jit
@partial(jax.vmap, in_axes=(None, 0, 0))
def _permutation_sign(
    spins: jax.Array, perm: jax.Array, perm_sign: jax.Array
) -> jax.Array:
    """Compute the permutation sign. This function will be slow if Nparticles is None"""
    perm = jnp.argsort(perm)  # invert permutation

    Ntotal = get_sites().Ntotal
    if Ntotal is None:
        Nmodes = jnp.max(perm) + 1
        perm = jnp.where(spins > 0, perm, Nmodes)
        arg = jnp.argsort(perm == Nmodes, stable=True)
        perm = perm[arg]
    else:
        indices = jnp.flatnonzero(spins > 0, size=Ntotal)
        perm = perm[indices]

    sign = jnp.where(_inversion_parity(perm), -1, 1)

    additional_sign = jnp.sum((spins > 0) & (perm_sign < 0))
    perm_sign = jnp.where(additional_sign % 2 == 0, 1, -1).astype(perm_sign.dtype)
    return sign * perm_sign


class Symmetry:
    """
    Symmetry of the system.
    """

    def __init__(
        self,
        perm: jax.Array | NDArray[np.integer] | None = None,
        character: jax.Array | NDArray | None = None,
        perm_sign: jax.Array | NDArray[np.integer] | None = None,
        Z2_inversion: int = 0,
        perm_conj: NDArray[np.bool_] | Sequence[bool] | None = None,
        Z2_conj: bool = False,
    ):
        r"""
        The symmetry given by all of its group elements. Use
        `~quantax.symmetry.Symmetry.from_generator` to generate them from a few
        generators, which are also needed by the
        `~quantax.symmetry.Symmetry.basis`.

        :param perm:
            The permutations of all group elements, a 2D array with each row a
            group element :math:`g`, for which
            `~quantax.symmetry.Symmetry.get_symm_spins` gives ``s[g]`` of a
            configuration ``s``. The identity should be one of them, once and in
            any row, and is the only group element by default.

        :param character:
            The characters :math:`\chi` of all group elements, default to 1.
            They are not limited to a one-dimensional group representation, whose
            dimension is the character of the identity.

        :param perm_sign:
            The additional signs of the permutations, in the shape of ``perm`` and
            default to 1. They are usually caused by the anti-periodic boundary
            condition. The group element :math:`g` maps the creation operator
            :math:`c_i^\dagger` to ``perm_sign[g(i)]`` :math:`c_{g(i)}^\dagger`.

        :param Z2_inversion:
            The Z2 inversion symmetry. It represents the spin flip in spin-1/2 systems,
            and the flip of the occupations of all modes in fermionic systems, see
            `~quantax.symmetry.Z2Inversion`.
            The meaning of each number is

            - 1: Eigenvalue 1 after Z2 inversion
            - 0: No Z2 inversion symmetry
            - -1: Eigenvalue -1 after Z2 inversion

        :param perm_conj:
            Whether each of the permutations is followed by the complex conjugation
            :math:`K` of the wave function in the computational basis, default to
            False.

        :param Z2_conj:
            Whether the Z2 inversion is followed by the complex conjugation, which
            makes it anti-unitary, default to False.

        .. note::

            The anti-unitary group elements are listed in
            `~quantax.symmetry.Symmetry.antiunitary`. An anti-unitary element
            :math:`a` needs complex-conjugate characters of :math:`g` and
            :math:`a g a^{-1}` for every unitary element :math:`g`, i.e. real
            characters of the elements commuting with it: :math:`K` alone maps a
            momentum :math:`k` to :math:`-k`, while an inversion followed by
            :math:`K` keeps it. A wave function symmetrized by them is not
            holomorphic in the parameters, and the
            `~quantax.symmetry.Symmetry.basis` is not available with them.
        """
        sites = get_sites()
        self._Nmodes = sites.Nmodes
        self._Nparticles = sites.Nparticles
        self._particle_type = sites.particle_type
        self._double_occ = sites.double_occ

        # Generators and sectors of the QuSpin basis, stored by `from_generator`.
        # They are only known here without permutations.
        self._blocks: list[tuple[NDArray, int]] | None = [] if perm is None else None
        if perm is None:
            perm = np.arange(self._Nmodes)
        self._perm = jnp.atleast_2d(jnp.asarray(perm, dtype=jnp.uint16))
        nperms = self._perm.shape[0]
        if self._perm.shape[1] != self._Nmodes:
            raise ValueError(
                f"Got permutations with size {self._perm.shape[1]}, incompatible with "
                f"the system size {self._Nmodes}."
            )

        if character is None:
            character = jnp.ones(nperms)
        if perm_sign is None:
            perm_sign = jnp.ones_like(self._perm)
        if perm_conj is None:
            perm_conj = np.zeros(nperms, dtype=np.bool_)
        self._character = jnp.asarray(character, dtype=get_default_dtype())
        self._perm_sign = jnp.asarray(perm_sign, dtype=jnp.int8)
        self._perm_conj = np.asarray(perm_conj, dtype=np.bool_)
        if (
            self._character.shape != (nperms,)
            or self._perm_sign.shape != self._perm.shape
            or self._perm_conj.shape != (nperms,)
        ):
            raise ValueError(
                "'character', 'perm_sign' and 'perm_conj' should match the "
                f"{nperms} permutations of 'perm'."
            )
        # the identity, whose character is the dimension of the representation
        is_identity = np.all(np.asarray(self._perm) == np.arange(self._Nmodes), axis=1)
        identity = np.flatnonzero(is_identity & ~self._perm_conj)
        if identity.size == 0:
            raise ValueError(
                "'perm' should contain the identity permutation, as it lists all "
                "group elements. Use `Symmetry.from_generator` to generate them "
                "from the generators of the group."
            )
        if identity.size > 1:
            raise ValueError(
                f"The identity permutation is listed {identity.size} times, while a "
                "group has one identity. Generators, translation vectors and the "
                "two symmetries of a product `@` should be independent, i.e. their "
                "groups should only share the identity."
            )
        self._identity = int(identity[0])
        # real-valued characters, also when stored in a complex dtype
        self._real_character = bool(jnp.all(jnp.imag(self._character) == 0))

        self._Z2_inversion = Z2_inversion
        if Z2_conj and Z2_inversion == 0:
            raise ValueError("'Z2_conj' needs a Z2 inversion.")
        self._Z2_conj = bool(Z2_conj)

        self._has_conj = bool(np.any(self._perm_conj)) or self._Z2_conj
        if self._has_conj and not self._real_character:
            self._check_conj_sector()
        self._basis = None
        self._is_basis_made = False

    def _check_conj_sector(self) -> None:
        """
        An eigenstate of an anti-unitary group element a has complex-conjugate
        eigenvalues of g and a g a^-1 for every unitary group element g. As the
        characters of the unitary elements are a group representation, it is enough
        to check one a.
        """
        error = ValueError(
            "The sector is incompatible with the complex conjugation: an anti-unitary "
            "group element a needs complex-conjugate characters of g and a g a^-1 "
            "for every unitary group element g, i.e. real characters of the elements "
            "commuting with a. E.g. the complex conjugation alone maps a momentum k "
            "to -k."
        )
        if self._Z2_conj:
            # commutes with all the permutations
            raise error

        perm = np.asarray(self._perm)
        character = np.asarray(self._character)
        unitary = np.flatnonzero(~self._perm_conj)
        a = perm[np.flatnonzero(self._perm_conj)[0]]
        conjugated = a[perm[unitary][:, np.argsort(a)]]  # a g a^-1
        index = {perm[i].tobytes(): i for i in unitary[::-1]}
        for i, g in zip(unitary, conjugated):
            j = index.get(g.tobytes())
            # a g a^-1 is missing if the elements don't form a group
            if j is not None and abs(character[j] - character[i].conj()) > 1e-4:
                raise error

    @staticmethod
    def from_generator(
        generator: Sequence[int] | NDArray[np.integer],
        sector: int | Sequence[int] = 0,
        generator_sign: NDArray[np.integer] | None = None,
        Z2_inversion: int = 0,
        generator_conj: bool | Sequence[bool] = False,
        Z2_conj: bool = False,
    ) -> Symmetry:
        r"""
        The symmetry generated by a few group elements.

        :param generator:
            The permutation of the group generator(s).
            The input can be a 1D generator array, or a 2D array with each row a
            different generator. The group is generated as
            :math:`G = \{ g_1^m g_2^n ... | m,n \in \mathbb{Z} \}`.
            The generators should be independent, i.e. the groups of their powers
            should only share the identity, so that every group element is listed
            once.

        :param sector:
            The symmetry sector :math:`q` of each generator.
            Assume the periodicities of generators :math:`g_1, g_2` are :math:`M, N`,
            then the characters of the group element :math:`g = g_1^m g_2^n`
            is given by :math:`\chi = \exp[-2 \pi i (m q_1 / M + n q_2 / N)]`.
            The sector is 0 by default, giving :math:`\chi = 1`.
            Complex characters require a complex default data type.

            For fermions, ``generator_sign`` can give :math:`g^n = -1` for a generator
            :math:`g` of periodicity :math:`n`, e.g. for an odd number of fermions
            translated around an anti-periodic boundary, which shifts :math:`q` to
            :math:`q + 1/2` in :math:`\chi`. This needs a fixed ``Nparticles`` and the
            same sign of :math:`g^n` on all modes, and :math:`g^n = 1` is assumed
            otherwise.

        :param generator_sign:
            The additional sign associated with the generator, usually caused by the
            anti-periodic boundary condition. The generator :math:`g` maps the
            creation operator :math:`c_i^\dagger` to ``generator_sign[i]``
            :math:`c_{g(i)}^\dagger`.
            In most other cases, this can be left as None by default.

        :param Z2_inversion:
            The Z2 inversion symmetry, see `~quantax.symmetry.Symmetry.Z2_inversion`.

        :param generator_conj:
            Whether each generator is followed by the complex conjugation :math:`K`
            of the wave function in the computational basis, default to False. Such
            a generator :math:`g K` is anti-unitary, and so are its odd powers. It
            should have an even periodicity and a real character, as an eigenstate
            of :math:`g K` has the eigenvalue 1 of :math:`(g K)^2`.

        :param Z2_conj:
            Whether the Z2 inversion is followed by the complex conjugation, which
            makes it anti-unitary, default to False.
        """
        g = np.atleast_2d(generator).astype(np.uint16)
        # one sector, sign array and conjugation for each generator
        q: list[int] = np.broadcast_to(sector, g.shape[0]).tolist()
        g_sign = np.ones_like(g) if generator_sign is None else generator_sign
        g_sign = np.broadcast_to(g_sign, g.shape).astype(np.int8)
        g_conj: list[bool] = np.broadcast_to(generator_conj, g.shape[0]).tolist()

        perm, character, perm_sign, perm_conj = _get_perm(g, q, g_sign, g_conj)
        symm = Symmetry(perm, character, perm_sign, Z2_inversion, perm_conj, Z2_conj)
        symm._blocks = list(zip(g, q))
        return symm

    @property
    def Nsites(self) -> int:
        """The number of sites."""
        M = self.Nmodes
        return M // 2 if self.particle_type == PARTICLE_TYPE.spinful_fermion else M

    @property
    def Nmodes(self) -> int:
        """
        The length of a configuration array, i.e. the number of local modes per
        sample. This is ``Nsites`` for spins or spinless fermions and
        ``2 * Nsites`` for spinful fermions.
        """
        return self._Nmodes

    @property
    def Nparticles(self) -> int | tuple[int, int] | None:
        """
        The number of particles.

        - `None`: No particle conservation.

        - `int`: Conservation of total particle number.

        - ``Tuple[int, int]``: Conservation of spin-up and spin-down particle numbers.
        """
        return self._Nparticles

    @property
    def particle_type(self) -> PARTICLE_TYPE:
        """The type of particle in the system. See `~quantax.PARTICLE_TYPE`."""
        return self._particle_type

    @property
    def double_occ(self) -> bool:
        """Whether the system allows double occupancy."""
        return self._double_occ

    @property
    def is_fermion(self) -> bool:
        """Whether the system is made of fermions."""
        return self._particle_type in (
            PARTICLE_TYPE.spinful_fermion,
            PARTICLE_TYPE.spinless_fermion,
        )

    @property
    def is_spinful(self) -> bool:
        """Whether the system is spinful."""
        return self._particle_type in (
            PARTICLE_TYPE.spin,
            PARTICLE_TYPE.spinful_fermion,
        )

    @property
    def character(self) -> jax.Array:
        r"""Characters :math:`\chi` of all group elements."""
        return self._character

    @property
    def nsymm(self) -> int:
        """Number of elements in the symmetry group."""
        nsymm = self._character.size
        return nsymm if self.Z2_inversion == 0 else 2 * nsymm

    @property
    def Z2_inversion(self) -> int:
        """
        The Z2 inversion symmetry. It represents the spin flip in spin-1/2 systems,
        and the flip of the occupations of all modes in fermionic systems, see
        `~quantax.symmetry.Z2Inversion`.
        The meaning of each number is

        - 1: Eigenvalue 1 after Z2 inversion
        - 0: No Z2 inversion symmetry
        - -1: Eigenvalue -1 after Z2 inversion
        """
        return self._Z2_inversion

    @property
    def Z2_conj(self) -> bool:
        """Whether the Z2 inversion is followed by the complex conjugation."""
        return self._Z2_conj

    @property
    def antiunitary(self) -> NDArray[np.bool_]:
        """
        Whether each group element is anti-unitary, i.e. followed by the complex
        conjugation of the wave function, in the order of
        `~quantax.symmetry.Symmetry.get_symm_spins`.
        """
        conj = self._perm_conj
        if self.Z2_inversion != 0:
            conj = np.concatenate([conj, conj ^ self._Z2_conj])
        return conj

    @property
    def basis(self):
        """
        The `QuSpin basis <https://quspin.github.io/QuSpin/basis.html>`_
        corresponding to the symmetry.

        The basis needs the generators of the symmetry, and QuSpin has no
        anti-unitary symmetries. It is available for a symmetry made by
        `~quantax.symmetry.Symmetry.from_generator` without the complex
        conjugation, including the common symmetries and their products, but not
        for a symmetry given by its group elements.
        """
        if self._basis is not None:
            return self._basis

        if not np.all(self._perm_sign == 1):
            raise RuntimeError(
                "QuSpin doesn't support non-trivial permutation sign. This happens "
                "when anti-periodic boundary is used for translation symmetry."
            )

        if not jnp.allclose(jnp.abs(self.character), 1.0):
            raise RuntimeError(
                "QuSpin doesn't support eigenvalues with absolute values not equal to 1. "
                "This happens when a high-dimensional group representation is utilized."
            )
        if self._blocks is None or self._has_conj:
            raise NotImplementedError(
                "The basis needs a symmetry made by `Symmetry.from_generator` without "
                "the complex conjugation."
            )
        from quspin.basis import (
            spin_basis_general,
            spinful_fermion_basis_general,
            spinless_fermion_basis_general,
        )

        blocks = dict()
        for i, (g, s) in enumerate(self._blocks):
            if not np.array_equal(g, np.arange(g.size)):
                blocks[f"block{i}"] = (g, s)

        if self.Z2_inversion != 0:
            sector = 0 if self.Z2_inversion == 1 else 1
            blocks["inversion"] = (-np.arange(self.Nsites) - 1, sector)

        if self.particle_type == PARTICLE_TYPE.spin:
            Nup = self.Nparticles[0] if isinstance(self.Nparticles, tuple) else None
            basis = spin_basis_general(
                self.Nsites, Nup, pauli=0, make_basis=False, **blocks
            )
        elif self.particle_type == PARTICLE_TYPE.spinful_fermion:
            if self.Nparticles is None or isinstance(self.Nparticles, tuple):
                Nparticles = self.Nparticles
            else:
                Ntotal = self.Nparticles
                Nparticles = [(Nup, Ntotal - Nup) for Nup in range(Ntotal + 1)]
            basis = spinful_fermion_basis_general(
                self.Nsites,
                Nparticles,
                simple_symm=False,
                make_basis=False,
                double_occupancy=self.double_occ,
                **blocks,
            )
        elif self.particle_type == PARTICLE_TYPE.spinless_fermion:
            basis = spinless_fermion_basis_general(
                self.Nsites, self.Nparticles, make_basis=False, **blocks
            )
        else:
            raise NotImplementedError

        self._basis = basis
        return self._basis

    def basis_make(self) -> None:
        """
        `Make <https://quspin.github.io/QuSpin/generated/quspin.basis.spin_basis_general.html#quspin.basis.spin_basis_general.make>`_
        the QuSpin basis stored in the symmetry.
        """
        if not self._is_basis_made:
            self.basis.make()
        self._is_basis_made = True

    @partial(jax.jit, static_argnums=0)
    def get_symm_spins(self, spins: jax.Array) -> jax.Array:
        r"""
        Get all symmetrized bases :math:`s'=Ts` generated by the symmetry permutations.

        :param spins:
            Input spin or fermion configuration :math:`s`.

        .. note::

            This function is jittable.
        """
        if spins.ndim > 1:
            raise ValueError(f"Input spins should be 1D, got dimension {spins.ndim}")
        spins = spins[self._perm]
        if self.Z2_inversion != 0:
            spins = jnp.concatenate([spins, -spins], axis=-2)
        return spins

    @partial(jax.jit, static_argnums=0)
    def symmetrize(self, psi: PsiArray, spins: jax.Array | None = None) -> PsiArray:
        r"""
        Symmetrize the wavefunction as

        .. math::

            \psi^{\mathrm{symm}}(s) = \frac{d}{|G|} \sum_g \mathrm{sign}(s, g) \chi_g \psi(T_g s),

        where :math:`d` is the dimension of the group representation,
        :math:`|G|` is the number of elements in the symmetry group, and
        :math:`\mathrm{sign}(s, g)` is the additional sign generated by the symmetry
        depending on the input Fock state (only for fermionic systems).
        For an anti-unitary group element, see
        `~quantax.symmetry.Symmetry.antiunitary`, :math:`\psi(T_g s)` is replaced
        by its complex conjugate.

        :param psi:
            Wavefunctions :math:`\psi(T_i s)`.

        :param spins:
            Input spin or fermion configuration :math:`s`.
            This is only necessary in fermionic systems, where additional
            minus signs :math:`\mathrm{sign}(s, g)` can be generated by the symmetry.

        :return:
            The symmetrized wave function

        .. note::

            This function is jittable.
        """
        if psi.ndim > 1:
            raise ValueError(
                f"Input wavefunction should be 1D, got dimension {psi.ndim}"
            )
        if spins is not None and spins.ndim > 1:
            raise ValueError(f"Input spins should be 1D, got dimension {spins.ndim}")

        if self.is_fermion:
            if spins is None:
                raise RuntimeError(
                    "`symmetrize` can't be performed without input fermion states."
                )
            sign = _permutation_sign(spins, self._perm, self._perm_sign)
            character = sign * self._character
        else:
            character = self._character

        if self.Z2_inversion != 0:
            character = jnp.concatenate([character, self.Z2_inversion * character])
        dim = self._character[self._identity]
        character = character * dim / character.size
        if self._has_conj and jnp.issubdtype(psi.dtype, jnp.complexfloating):
            psi = where(self.antiunitary, psi.conj(), psi)
        # keep the precision of psi: a real sector keeps a real psi real, but a complex
        # sector must not be cast to a real psi.dtype, which drops the imaginary part
        if self._real_character:
            character = character.real.astype(psi.dtype)
        else:
            character = character.astype(jnp.promote_types(psi.dtype, jnp.complex64))
        return (psi * character).sum()

    def __matmul__(self, other: Symmetry) -> Symmetry:
        r"""
        Generate superposition of two symmetries.

        .. code-block:: python

            from quantax.sites import Square
            from quantax.symmetry import Translation

            lattice = Square(4)
            trans1 = Translation((1, 0))  # translation symmetry in x axis
            trans2 = Translation((0, 1))  # translation symmetry in y axis
            trans2D = trans1 @ trans2  # 2D translation symmetry

        .. warning::
            Users are responsible to ensure the compatibility of different symmetries,
            especially if their generators don't commute. The two symmetries should
            only share the identity.
        """
        perm = self._perm[:, other._perm].reshape(-1, self.Nmodes)
        character = _combine_character(
            self._character, self._perm_conj, other._character
        )
        perm_sign = _combine_perm_sign(self._perm, self._perm_sign, other._perm_sign)
        perm_conj = (self._perm_conj[:, None] ^ other._perm_conj[None, :]).flatten()

        if self.Z2_inversion == 0:
            Z2_inversion, Z2_conj = other.Z2_inversion, other.Z2_conj
        elif other.Z2_inversion == 0:
            Z2_inversion, Z2_conj = self.Z2_inversion, self.Z2_conj
        elif (self.Z2_inversion, self.Z2_conj) == (other.Z2_inversion, other.Z2_conj):
            Z2_inversion, Z2_conj = self.Z2_inversion, self.Z2_conj
        else:
            raise ValueError("Symmetry with different Z2_inversion can't be added")

        symm = Symmetry(perm, character, perm_sign, Z2_inversion, perm_conj, Z2_conj)
        if self._blocks is not None and other._blocks is not None:
            symm._blocks = self._blocks + other._blocks
        return symm
