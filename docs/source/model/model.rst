model
========

.. currentmodule:: quantax.model


Neural quantum states
---------------------
It's recommended to use `~ResConv` when one needs a deep NQS.

.. autosummary::
    :toctree:

    SingleDense
    RBM_Dense
    SingleConv
    RBM_Conv
    ResConv


Fermionic Mean-field
--------------------

.. autosummary::
    :toctree:

    GeneralDet
    RestrictedDet
    UnrestrictedDet
    GeneralPf
    BCS


Backflow
--------

The backflow models take the matrices of the fermionic mean-field models from the
output of a neural network ``net``, which makes them configuration-dependent.

.. autosummary::
    :toctree:

    GeneralDetBackflow
    RestrictedDetBackflow
    UnrestrictedDetBackflow
    GeneralPfBackflow
    BCS_Backflow


Jastrow factors
---------------

.. autosummary::
    :toctree:

    Jastrow
    GeneralJastrowMF
