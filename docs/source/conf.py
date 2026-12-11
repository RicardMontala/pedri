# Configuration file for the Sphinx documentation builder.
import os
import sys
sys.path.insert(0, os.path.abspath('../../src'))
import pedri
# -- Project information -----------------------------------------------------
project = 'PEDRI'
copyright = '2026'
author = 'PEDRI developers'
version = pedri.__version__

# -- General configuration ---------------------------------------------------
extensions = [
    'sphinx.ext.duration',
    'sphinx.ext.doctest',
    'sphinx.ext.autodoc',
    'sphinx.ext.autosummary',
    'sphinx.ext.napoleon',
    'sphinx.ext.viewcode',
    'sphinx.ext.intersphinx',
    'sphinx_copybutton',
    'sphinx.ext.mathjax',
    'sphinx_design',
]

# Set the default syntax highlighter
highlight_language = 'python'

templates_path = ['_templates']
exclude_patterns = ['_build']

# -- Options for autodoc ----------------------------------------------------
autodoc_default_options = {
    'members': True,
    'member-order': 'bysource',
    'show-inheritance': True,
    # 'imported-members' is not set: each object is documented once, in its own module (Submodules section of the package pages)
    'ignore-module-all': True,  # If True, ignore __all__ variable defined in the package's __init__.py
    'undoc-members': False, # If True, include members without docstrings
    'exclude-members': '__weakref__'
}
autodoc_member_order = 'bysource'
autodoc_preserve_defaults = True
# Optional dependencies (SOD2D and NeuralFoil solvers) are not needed to build the docs
autodoc_mock_imports = ['smartsim', 'neuralfoil']


# -- Options for Napoleon --------------------------------------------------
napoleon_google_docstring = True
napoleon_numpy_docstring = True
napoleon_include_init_with_doc = True
napoleon_include_private_with_doc = False # don't document private methods (the ones that start with _)
napoleon_include_special_with_doc = True
napoleon_use_admonition_for_examples = True
napoleon_use_admonition_for_notes = True
napoleon_use_admonition_for_references = True
napoleon_use_ivar = True
napoleon_use_param = True
napoleon_use_rtype = True
napoleon_type_aliases = None

# -- Intersphinx configuration --------------------------------------------
intersphinx_mapping = {
    'python': ('https://docs.python.org/3', None),
    'numpy': ('https://numpy.org/doc/stable/', None),
    'scipy': ('https://docs.scipy.org/doc/scipy/', None),
    'torch': ('https://pytorch.org/docs/stable/', None),
}

# -- Options for HTML output ----------------------------------------------
html_theme = 'pydata_sphinx_theme'
html_theme_options = {
    "github_url": "https://github.com/RicardMontala/pedri",
    "use_edit_page_button": True,
    "show_nav_level": 2,
    "show_toc_level": 2,
    "navigation_depth": 4,
    "collapse_navigation": False,
    "logo": {
        "text": "PEDRI",
    },
}

# These folders are copied to the documentation's HTML output
html_static_path = ['_static']
html_css_files = [
    'custom.css',
]
# -- Options for HTML theme -----------------------------------------------
html_context = {
    "github_user": "RicardMontala",
    "github_repo": "pedri",
    "github_version": "main",
    "doc_path": "docs/source",
}
