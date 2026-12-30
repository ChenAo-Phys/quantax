optimizer
=========

.. currentmodule:: quantax.optimizer

Quantum natural gradient descent
--------------------------------

.. autosummary::
    :nosignatures:
    :toctree:

    QNGD
    StochasticQNGD
    ExactQNGD
    SR
    SPRING
    MARCH
    AdamSR
    ER
    TimeEvol

Supervised learning
--------------------------------

.. autosummary::
    :nosignatures:
    :toctree:

    Supervised
    SupervisedAdam
    SupervisedExact

Gradient sources
--------------------------------

.. autosummary::
    :nosignatures:
    :toctree:

    EnergyGrad
    OverlapGrad

Update strategies
--------------------------------

.. autosummary::
    :nosignatures:
    :toctree:

    Updater
    PlainUpdater
    SpringUpdater
    MarchUpdater
    AdamUpdater

Solvers
--------------------------------

.. autosummary::
    :nosignatures:
    :toctree:

    Solver
    SOLVER_TYPE

Iterative solvers
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. autosummary::
    :nosignatures:
    :toctree:

    lsqr
    lsmr
    block_lsqr
    block_lsmr

Non-iterative solvers
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. autosummary::
    :nosignatures:
    :toctree:

    minnorm_shift_eig
    lstsq_shift_eig
    auto_shift_eig
    pinvh_solve
    minnorm_pinv_eig
    lstsq_pinv_eig
    auto_pinv_eig
    block_pinv_eig
    sgd_solver
