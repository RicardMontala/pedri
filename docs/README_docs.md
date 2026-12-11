# PEDRI documentation

The following python dependencies are required to generate the documentation:

```
sphinx
pydata-sphinx-theme
sphinx-copybutton
sphinx_design
```
which are gathered on `requirements_docs.txt` and can be installed in a python environment with:

```bash
pip install -r requirements_docs.txt
```

Moreover, the needed dependencies to import PEDRI must be installed too. From the repository root:

```bash
make requirements install
```

The optional dependencies (`smartsim` and `neuralfoil`) are not needed: they are mocked when building the documentation.

Then, to build the .rst files of the API reference run, from the repository root:

```bash
sphinx-apidoc -f --implicit-namespaces -o docs/source/api src/pedri -t docs/source/_templates
```

This will use the templates specified under `docs/source/_templates`, those are slightly changed from [here](https://github.com/sphinx-doc/sphinx/tree/master/sphinx/templates/apidoc).

The last step to create the html files is:

```bash
cd docs/source
make clean
make html
```

This will create a _build folder containing the documentation.

The documentation is built and deployed to GitHub Pages (`gh-pages` branch) on every push to `main` by the `.github/workflows/deploy_documentation.yml` workflow.

# How to document the code

The format followed on this project is the one specified [here](https://sphinxcontrib-napoleon.readthedocs.io/en/latest/example_google.html).

# How to add a new example

Add the example folder under `examples/` and add a section for it in `docs/source/examples.rst` as the other examples, with its figures and a `literalinclude` of its script.
