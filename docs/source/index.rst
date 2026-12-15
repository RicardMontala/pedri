Welcome to PEDRI's documentation
================================


.. toctree::
   :maxdepth: 1
   :hidden:

   API reference <api/modules>
   Examples <examples>
   Installation <install>


**Version**: |version|

**Useful links**:
`Source Repository <https://github.com/RicardMontala/pedri>`_ |
`Issue Tracker <https://github.com/RicardMontala/pedri/issues>`_

**PEDRI** (Parameter Exploration through Distributed Runs and Iterative optimization) is a Python tool to optimize the parameters of costly evaluations such as CFD simulations. An experiment ties together an optimizer, which suggests new candidates, and a solver, which evaluates them, and iterates until convergence. PEDRI includes Bayesian optimization with BoTorch, the single-objective algorithms of pymoo (genetic algorithms, differential evolution, particle swarm, CMA-ES, ...), Bezier, NACA 4-digit, CST and B-spline airfoil parametrizations, and solvers for analytical functions, NeuralFoil and SOD2D simulations run through SmartSim.


.. grid:: 1 1 2 2
    :gutter: 2 3 4 4

    .. grid-item-card::
        :img-top: ../source/_static/index-images/getting_started.svg
        :text-align: center

        Getting started
        ^^^

        See some examples of how to use PEDRI: analytical benchmarks, airfoil shape optimization and active flow control with CFD.

        +++

        .. button-ref:: examples
            :expand:
            :color: secondary
            :click-parent:

            To the examples

    .. grid-item-card::
        :img-top: ../source/_static/index-images/install.svg
        :text-align: center

        Installation guide
        ^^^

        PEDRI can be installed from source with the provided Makefile or with pip, including the optional dependencies for each solver.

        +++

        .. button-ref:: install
            :expand:
            :color: secondary
            :click-parent:

            To the installation guide

    .. grid-item-card::
        :img-top: ../source/_static/index-images/api.svg
        :text-align: center

        API reference
        ^^^

        The reference guide contains a detailed description of the functions,
        modules, and objects included in PEDRI. The reference describes how the
        methods work and which parameters can be used. It assumes that you have an
        understanding of the key concepts.

        +++

        .. button-ref:: api/modules
            :expand:
            :color: secondary
            :click-parent:

            To the reference guide

    .. grid-item-card::
        :img-top: ../source/_static/index-images/contributor.svg
        :text-align: center

        Contributor's guide
        ^^^

        Want to add to the codebase? Report issues or propose changes through the
        GitHub repository.

        +++

        .. button-link:: https://github.com/RicardMontala/pedri/issues
            :expand:
            :color: secondary
            :click-parent:

            To the issue tracker
