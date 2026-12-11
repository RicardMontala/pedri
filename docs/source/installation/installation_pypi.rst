Installation from PyPI
======================

PEDRI requires Python 3.11 or newer. Install it with pip:

.. code-block:: bash

    pip install pedri

The optional dependencies of each solver are installed with the extras:

.. code-block:: bash

    pip install pedri[smartsim]    # SOD2D solver through SmartSim (Python < 3.12)
    pip install pedri[neuralfoil]  # NeuralFoil solver
    pip install pedri[full]        # all the optional dependencies
