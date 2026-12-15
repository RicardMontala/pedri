Examples
========

This is the examples section, here you can find the scripts in the ``examples`` folder of the repository, which show the basic usage of PEDRI. Each example comes with a ``submit_job.sh`` script to run it on a SLURM cluster. The figures are the results obtained when running them.


Analytical optimization
-----------------------

Minimization of the Branin-Hoo benchmark function, solved with the ``AnalyticalSolver``.

Branin with Bayesian optimization
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Uses the ``BayesianOptimizer``.

.. image:: ../../examples/analytical_optimization/Branin_BO/Optimization_branin_test.png
   :width: 45%
.. image:: ../../examples/analytical_optimization/Branin_BO/convergence.png
   :width: 45%

.. dropdown:: Script

   .. literalinclude:: ../../examples/analytical_optimization/Branin_BO/run_pedri_BraninBO.py
      :language: python

Branin with a genetic algorithm
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Uses the ``PymooOptimizer`` with the genetic algorithm of pymoo.

.. image:: ../../examples/analytical_optimization/Branin_pymoo/Optimization_branin_test.png
   :width: 45%
.. image:: ../../examples/analytical_optimization/Branin_pymoo/convergence.png
   :width: 45%

.. dropdown:: Script

   .. literalinclude:: ../../examples/analytical_optimization/Branin_pymoo/run_pedri_BraninGA.py
      :language: python


Shape optimization
------------------

Airfoil shape optimization starting from the NACA 0012, with the aerodynamic coefficients predicted by the ``NeuralFoilSolver``. These examples need the ``neuralfoil`` optional dependency.

Bezier parametrization with Bayesian optimization
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Uses the ``BezierParametrization`` and the ``BayesianOptimizer``.

.. image:: ../../examples/shape_optimization/Bezier_BO/Initial_geometry.png
   :width: 30%
.. image:: ../../examples/shape_optimization/Bezier_BO/Final_geometry.png
   :width: 30%
.. image:: ../../examples/shape_optimization/Bezier_BO/convergence.png
   :width: 30%

.. dropdown:: Script

   .. literalinclude:: ../../examples/shape_optimization/Bezier_BO/run_pedri_BezierBO.py
      :language: python

Bezier parametrization with a genetic algorithm
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Uses the ``BezierParametrization`` and the ``PymooOptimizer``.

.. image:: ../../examples/shape_optimization/Bezier_pymoo/Initial_geometry.png
   :width: 30%
.. image:: ../../examples/shape_optimization/Bezier_pymoo/Final_geometry.png
   :width: 30%
.. image:: ../../examples/shape_optimization/Bezier_pymoo/convergence.png
   :width: 30%

.. dropdown:: Script

   .. literalinclude:: ../../examples/shape_optimization/Bezier_pymoo/run_pedri_BezierGA.py
      :language: python

NACA 4-digit parametrization with Bayesian optimization
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Uses the ``NACA4Parametrization`` and the ``BayesianOptimizer``.

.. image:: ../../examples/shape_optimization/NACA_BO/Initial_geometry.png
   :width: 30%
.. image:: ../../examples/shape_optimization/NACA_BO/Final_geometry.png
   :width: 30%
.. image:: ../../examples/shape_optimization/NACA_BO/convergence.png
   :width: 30%

.. dropdown:: Script

   .. literalinclude:: ../../examples/shape_optimization/NACA_BO/run_pedri_NacaBO.py
      :language: python

NACA 4-digit parametrization with a genetic algorithm
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Uses the ``NACA4Parametrization`` and the ``PymooOptimizer``.

.. image:: ../../examples/shape_optimization/NACA_pymoo/Initial_geometry.png
   :width: 30%
.. image:: ../../examples/shape_optimization/NACA_pymoo/Final_geometry.png
   :width: 30%
.. image:: ../../examples/shape_optimization/NACA_pymoo/convergence.png
   :width: 30%

.. dropdown:: Script

   .. literalinclude:: ../../examples/shape_optimization/NACA_pymoo/run_pedri_NacaGA.py
      :language: python


CST parametrization with Bayesian optimization
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Uses the ``CSTParametrization`` and the ``BayesianOptimizer``. The design space is the box that contains the NACA 4-digit family (see ``get_design_bounds()``), and the invalid or wavy airfoils are skipped by the solver.

.. image:: ../../examples/shape_optimization/CST_BO/Initial_geometry.png
   :width: 30%
.. image:: ../../examples/shape_optimization/CST_BO/Final_geometry.png
   :width: 30%
.. image:: ../../examples/shape_optimization/CST_BO/convergence.png
   :width: 30%

.. dropdown:: Script

   .. literalinclude:: ../../examples/shape_optimization/CST_BO/run_pedri_CstBO.py
      :language: python

B-spline parametrization with Bayesian optimization
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Uses the ``BSplineParametrization`` and the ``BayesianOptimizer``. The design space is the box that contains the NACA 4-digit family (see ``get_design_bounds()``), and the invalid or wavy airfoils are skipped by the solver.

.. image:: ../../examples/shape_optimization/BSpline_BO/Initial_geometry.png
   :width: 30%
.. image:: ../../examples/shape_optimization/BSpline_BO/Final_geometry.png
   :width: 30%
.. image:: ../../examples/shape_optimization/BSpline_BO/convergence.png
   :width: 30%

.. dropdown:: Script

   .. literalinclude:: ../../examples/shape_optimization/BSpline_BO/run_pedri_BSplineBO.py
      :language: python


Active flow control
-------------------

Bayesian optimization of the actuation parameters (``A_DC``, ``A`` and ``f``) of an active flow control case, with the flow solved by SOD2D through the ``SOD2DSolver``. This example needs SOD2D and the ``smartsim`` optional dependency, and runs 10 simulations at a time on a SLURM cluster. The figures show the convergence and the Gaussian process prediction along each parameter.

.. image:: ../../examples/afc_optimization/sod2d_BO/convergence.png
   :width: 45%
.. image:: ../../examples/afc_optimization/sod2d_BO/A_DC_slice.png
   :width: 45%
.. image:: ../../examples/afc_optimization/sod2d_BO/A_slice.png
   :width: 45%
.. image:: ../../examples/afc_optimization/sod2d_BO/f_slice.png
   :width: 45%

.. dropdown:: Script

   .. literalinclude:: ../../examples/afc_optimization/sod2d_BO/run_pedri_AFCsod2d.py
      :language: python
