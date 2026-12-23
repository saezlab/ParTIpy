# Configuration file for the Sphinx documentation builder.

import sys
from datetime import datetime
from importlib.metadata import metadata
from pathlib import Path

# -- Path setup --------------------------------------------------------------
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE / "extensions"))

# -- Project information -----------------------------------------------------
info = metadata("partipy")
project_name = info["Name"]
project = "ParTIpy"
version = info["Version"]
release = info["Version"]
urls = dict(pu.split(", ") for pu in info.get_all("Project-URL"))  # type: ignore[union-attr]
repository_url = urls["Source"]
author = "Philipp S.L. Schaefer, Leoni Zimmermann"
copyright = f"{datetime.now():%Y}, Saezlab"

bibtex_bibfiles = ["references.bib"]
templates_path = ["_templates"]
nitpicky = True  # Warn about broken links
needs_sphinx = "4.0"

html_context = {
    "display_github": True,  # Integrate GitHub
    "github_user": "saezlab",  # Username
    "github_repo": "ParTIpy",  # Repo name
    "github_version": "main",  # Version
    "conf_py_path": "/docs/",  # Path in the checkout to the docs root
}

# -- General configuration ---------------------------------------------------

# Add any Sphinx extension module names here, as strings.
# They can be extensions coming with Sphinx (named 'sphinx.ext.*') or your custom ones.
extensions = [
    "myst_nb",
    "sphinx_copybutton",
    "sphinx.ext.autodoc",
    "sphinx.ext.intersphinx",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinxcontrib.bibtex",
    "sphinx_autodoc_typehints",
    "sphinx_tabs.tabs",
    "sphinx.ext.mathjax",
    "IPython.sphinxext.ipython_console_highlighting",
    "sphinxext.opengraph",
    *[p.stem for p in (HERE / "extensions").glob("*.py")],
]

autosummary_generate = True
autodoc_member_order = "groupwise"
default_role = "literal"
napoleon_google_docstring = False
autodoc_typehints = "description"  # Show type hints in the description
napoleon_numpy_docstring = True
napoleon_include_init_with_doc = False
napoleon_use_rtype = True  # having a separate entry generally helps readability
napoleon_use_param = True
myst_heading_anchors = 6  # create anchors for h1-h6
myst_enable_extensions = [
    "amsmath",
    "colon_fence",
    "deflist",
    "dollarmath",
    "html_image",
    "html_admonition",
]
myst_url_schemes = ("http", "https", "mailto")
nb_output_stderr = "remove"
nb_execution_mode = "off"
nb_merge_streams = True
typehints_defaults = "braces"

source_suffix = {
    ".rst": "restructuredtext",
    ".ipynb": "myst-nb",
    ".myst": "myst-nb",
}

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "anndata": ("https://anndata.scverse.org/en/stable/", None),
    "scanpy": ("https://scanpy.scverse.org/en/stable/", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "matplotlib": ("https://matplotlib.org/stable/", None),
    "pandas": ("https://pandas.pydata.org/pandas-docs/stable/", None),
    "plotly": ("https://plotly.com/python-api-reference/", None),
}

# List of patterns, relative to source directory, that match files and
# directories to ignore when looking for source files.
# This pattern also affects html_static_path and html_extra_path.
exclude_patterns = [
    "_build",
    "Thumbs.db",
    ".DS_Store",
    "**.ipynb_checkpoints",
    "notebooks/cross_condition_lupus.ipynb",  # for now we do not want to include this in the doucmentation
    "notebooks/scheme.ipynb",  # figure-generation notebook, not part of the published tutorials
]


# -- Options for HTML output -------------------------------------------------

# The theme to use for HTML and HTML Help pages.  See the documentation for
# a list of builtin themes.
#
html_theme = "sphinx_book_theme"
html_static_path = ["_static"]
html_css_files = ["css/custom.css"]
html_title = project_name
# Search engines should index `latest` only, not every published version
html_baseurl = "https://partipy.readthedocs.io/en/latest/"
html_logo = "_static/images/logo_blue.png"
html_favicon = "_static/images/logo_blue.png"

html_theme_options = {
    "repository_url": repository_url,
    "use_repository_button": True,
    "path_to_docs": "docs/",
    "navigation_with_keys": False,
}

pygments_style = "default"

nitpick_ignore = [
    ("py:class", "type"),
    ("py:class", "plotnine.ggplot.ggplot"),
    ("py:class", "plotly.graph_objs._figure.Figure"),
    ("py:class", "pandas.core.frame.DataFrame"),
    ("py:class", "anndata._core.anndata.AnnData"),
    ("py:data", "partipy.schema.INIT_ALGS"),
    ("py:data", "partipy.schema.OPTIM_ALGS"),
    ("py:data", "partipy.schema.WEIGHT_ALGS"),
    ("py:class", "optional"),
    ("py:class", "Optional"),
]
