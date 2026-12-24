operator
========

.. currentmodule:: quantax.operator

Main classes
------------

.. autosummary::
    :nosignatures:
    :toctree:

    Operator
    OpTerm
    OpTermJAX


Site operators
-----------------

The customized operators are supported by simple operations of site operators.
See the definition of transverse-field Ising Hamiltonian below as an example.

.. code-block:: python

   from quantax.sites import Square
   from quantax.operator import sigma_x, sigma_z

   lattice = Square(4)

   TFIsing = -sum(sigma_x(i) for i in range(lattice.Nsites))
   TFIsing += -sum(sigma_z(i) @ sigma_z(j) for i, j in lattice.get_neighbor())


The index of site operators can be a site index or a site coordinate.
In the latter case, the boundary condition is taken into account automatically.
For example,

.. code-block:: python

    from quantax import PARTICLE_TYPE
    from quantax.sites import Square
    from quantax.operator import create

    # Anti-periodic boundary
    lattice = Square(4, boundary=-1, particle_type=PARTICLE_TYPE.spinless_fermion)
    
    # The two following definitions are equivalent
    op1 = -create(0, 0)
    op2 = create(0, 4)

The number operators are products :math:`c^† c`, so they carry no sign:
``number(0, 4)`` is ``number(0, 0)``.


.. autosummary::
    :toctree:

    sigma_x
    sigma_y
    sigma_z
    sigma_p
    sigma_m
    S_x
    S_y
    S_z
    S_p
    S_m
    create
    create_u
    create_d
    annihilate
    annihilate_u
    annihilate_d
    number
    number_u
    number_d


Hamiltonians
---------------

The bonds of the Hamiltonians are given by their ``neighbor`` arguments,
either as neighbor shells or as directions. An int ``n`` is the n'th-nearest
neighbors of `~quantax.sites.Sites.get_neighbor`, whose bonds have no direction,
so their couplings must be real. A list of lattice vectors ``d``, e.g. ``[[1, 0]]``
for a single one, is the bonds from each site to the site ``d`` cells away, which
need a `~quantax.sites.Lattice` and allow complex hoppings: ``t`` on
:math:`c_i^† c_j` from the site i to the site j, and its conjugate in the opposite
direction.

Twisted boundary conditions are such phases of the hoppings along the directions.
A fermion taken once around an axis of :math:`L` cells picks up
:math:`e^{i \theta}` if a hopping over one cell along the axis has the phase
:math:`e^{i \theta / L}`, and the lattice keeps its translation symmetry. This
needs a complex default data type.

In `Hubbard` and `tJ`, spin-down fermions hop with the conjugate amplitudes by
default, so they have the opposite twist :math:`-\theta`, which is a twist of the
spin. The spin inversion and an inversion of the twisted axes then remain symmetries
when followed by the complex conjugation, see the ``conj`` of
`~quantax.symmetry.SpinInverse` and `~quantax.symmetry.Flip`. With
``twist_charge=True``, spin-down fermions hop with the same amplitudes and have the
same twist :math:`\theta`, which is a twist of the charge. The spin inversion is then
a symmetry without the complex conjugation, and the inversion of the twisted axes
still needs it.

.. code-block:: python

    import numpy as np
    import jax.numpy as jnp
    import quantax as qtx
    from quantax.sites import Square
    from quantax.operator import Hubbard

    qtx.set_default_dtype(jnp.complex64)
    lattice = Square(4, particle_type=qtx.PARTICLE_TYPE.spinful_fermion)

    # the twists 0.5 and -0.2 of the two axes
    theta = np.array([0.5, -0.2])
    t = np.exp(1j * theta / 4)
    H = Hubbard(U=8.0, t=t, neighbor=[[1, 0], [0, 1]])

    # the same twists for both spins
    H_charge = Hubbard(U=8.0, t=t, neighbor=[[1, 0], [0, 1]], twist_charge=True)

    # with real hoppings the directions are the same bonds as the neighbor shell
    H1 = Hubbard(U=8.0, t=1.0, neighbor=1)
    H2 = Hubbard(U=8.0, t=1.0, neighbor=[[1, 0], [0, 1]])


.. autosummary::
    :toctree:

    Heisenberg
    Ising
    Hubbard
    tJ
    tV


Update mode filters
-------------------

When an operator is applied to a batch of configurations, its terms are grouped
according to an *update mode*, a dictionary of static integers attached to each group.
Models supporting low-rank reference updates (`~quantax.nn.RefModel`) declare the keys
they need in ``required_update_modes``, and `~Operator.apply_update_mode_filter`
regroups the operator terms accordingly. The filters below cover the common choices,
and a custom filter is any callable ``(opstr, indices) -> dict[str, int]``.

.. autosummary::
    :toctree:

    none_filter
    nflips_filter
    nflips_up_dn_filter
