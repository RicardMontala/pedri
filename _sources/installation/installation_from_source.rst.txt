Installation from source
========================

PEDRI requires Python 3.11 or newer. A ``Makefile`` is provided within the tool to automate the installation for ease of use. To install the tool, simply create a virtual environment as stated below or use the system Python:

.. code-block:: bash

    python3 -m venv pedri-env
    source pedri-env/bin/activate

Once this is done, clone the repository and run:

.. code-block:: bash

    git clone https://github.com/RicardMontala/pedri.git
    cd pedri
    make

This will install all the requirements and install the package to your active Python environment. To uninstall, use:

.. code-block:: bash

    make uninstall

The previous operations can be done one step at a time using:

.. code-block:: bash

    make requirements

to install the requirements; and

.. code-block:: bash

    make install

to install the tool.

For development or GitHub integration purposes, it is recommended to install under development mode using:

.. code-block:: bash

    make install_dev

The Python interpreter and pip used by the ``Makefile`` are set in ``options.cfg`` and can be changed from the command line, e.g., ``make PYTHON=python3.12 PIP=pip3.12``.

Optional dependencies
---------------------

Some solvers need extra packages, each with its own requirements file:

- ``make requirements_smartsim``: `SmartSim <https://github.com/CrayLabs/SmartSim>`_, needed by the SOD2D solver. SmartSim currently supports Python versions below 3.12.
- ``make requirements_neuralfoil``: `NeuralFoil <https://github.com/peterdsharpe/NeuralFoil>`_, needed by the NeuralFoil solver.
- ``make requirements_full``: all the requirements above.

Building the package
--------------------

To build the source distribution and the wheel for PyPI, install `build <https://pypi.org/project/build/>`_ and run:

.. code-block:: bash

    make package-build
