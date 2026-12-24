# ParTIpy: Archetypal Analysis and Pareto Task Inference in Python <img src="https://raw.githubusercontent.com/saezlab/ParTIpy/main/docs/_static/images/logo_blue.png?raw=true" align="right" height="125">
<!-- badges: start -->
[![PyPI version](https://img.shields.io/pypi/v/partipy.svg)](https://pypi.org/project/partipy/)
[![Documentation Status](https://readthedocs.org/projects/partipy/badge/?version=latest)](https://partipy.readthedocs.io/en/latest/?badge=latest)
[![codecov](https://codecov.io/gh/saezlab/ParTIpy/branch/main/graph/badge.svg)](https://codecov.io/gh/saezlab/ParTIpy)
[![pre-commit.ci status](https://results.pre-commit.ci/badge/github/saezlab/ParTIpy/main.svg)](https://results.pre-commit.ci/latest/github/saezlab/ParTIpy/main)
[![GitHub issues](https://img.shields.io/github/issues/saezlab/ParTIpy.svg)](https://github.com/saezlab/ParTIpy/issues/)
[![Paper](https://img.shields.io/badge/MSB-10.1038%2Fs44320--026--00209--6-blue)](https://doi.org/10.1038/s44320-026-00209-6)
<!-- badges: end -->

`partipy` (**Par**eto **T**ask **I**nference in **Py**thon) is a scalable, `scverse`-compatible framework for archetypal analysis and [Pareto Task Inference (ParTI)](https://www.weizmann.ac.il/mcb/alon/download/pareto-task-inference-parti-method) ([1](https://doi.org/10.1126/science.1217405), [2](https://doi.org/10.1038/nmeth.3254), [3](https://doi.org/10.1371/journal.pcbi.1004224), [4](https://doi.org/10.1016/j.cels.2018.12.008)), designed to analyze functional trade-offs and continuous state variation in single-cell and spatial omics data. The archetypal analysis implementation works on any data matrix.

[Archetypal analysis](https://doi.org/10.1080/00401706.1994.10485840) ([survey](https://doi.org/10.48550/arXiv.2504.12392)) represents each observation as a convex combination of archetypes constrained to lie within (or near) the convex hull of the data. Unlike hard clustering, archetypal analysis preserves continuous variation without imposing artificial cluster boundaries.

## Installation

`partipy` requires Python 3.10 or newer.

1. Install the latest stable release from [PyPI](https://pypi.org/project/partipy/) with core dependencies:

```bash
pip install partipy
```

2. Install with optional tutorial dependencies (e.g., `liana`, `squidpy`, `harmonypy`):

```bash
pip install "partipy[extra]"
```

3. Install the latest development version from GitHub:

```bash
pip install "git+https://github.com/saezlab/ParTIpy.git"
```

## Quick Examples

Archetypal analysis of a data matrix:

```python
import partipy as pt

# X can be any NumPy array with shape (n_samples, n_features)
X, _, _ = pt.simulate_archetypes(n_samples=1_000, n_archetypes=3, n_dimensions=2, noise_std=0.1)

model = pt.AA(n_archetypes=3).fit(X)
model.Z  # archetypes, shape (n_archetypes, n_features)
model.A  # archetype weights per sample, shape (n_samples, n_archetypes)
```

Archetypal analysis of single-cell data:

```python
import scanpy as sc
import partipy as pt

adata = sc.datasets.pbmc68k_reduced()
adata = adata[adata.obs["bulk_labels"] == "Dendritic"].copy()  # focus on variation within one cell type
sc.pp.pca(adata)

pt.set_obsm(adata, obsm_key="X_pca", n_dimensions=10)
pt.compute_archetypes(adata, n_archetypes=4)
pt.plot_archetypes_2D(adata)
```

The [Quickstart Tutorial](https://partipy.readthedocs.io/en/latest/notebooks/quickstart.html) explains how to choose the number of dimensions and archetypes, and how to characterize the archetypes.

## Key Features

- **Scalable Archetypal Analysis**: Multiple initializers (`plus_plus`, `furthest_sum`, `uniform`), solvers (`PCHA`, `FW`, `active_set`, `regularized_nnls`; chosen automatically by default), hull-relaxation (`delta`), M-estimator outlier robustness (`huber`, `bisquare`), and [coreset acceleration](https://papers.nips.cc/paper_files/paper/2019/file/7f278ad602c7f47aa76d1bfc90f20263-Paper.pdf) scaling to millions of samples (cells).
- **Fast**: The fastest of the Python packages for archetypal analysis we [benchmarked](https://partipy.readthedocs.io/en/latest/notebooks/benchmark.html) on a CPU, e.g. 3 to 10 times faster than `py_pcha` on 100,000 samples, with practically identical archetypes.
- **Principled Model Selection**: Shuffled-PCA dimensionality selection, variance explained (R²), information-theoretic criteria, bootstrap archetype stability, and t-ratio polytope significance testing.
- **Biological Characterization & `scverse` Interoperability**: Native `AnnData` support, inference of characteristic gene expression profiles and enriched conditions for each archetype, pathway/TF activity inference via [`decoupler`](https://decoupler-py.readthedocs.io/), spatial mapping, and ligand–receptor crosstalk networks via [`LIANA+`](https://liana-py.readthedocs.io/).

## Background

ParTI models phenotypic and transcriptional variability within a cell population through multi-objective optimality: when improving performance in one biological task compromises another, optimal phenotypes populate a low-dimensional polytope whose vertices (**archetypes**) correspond to task specialists and whose interior represents generalists balancing multiple functions. ParTI infers this geometry with archetypal analysis.

## Documentation

Full API documentation and tutorials are available at **[partipy.readthedocs.io](https://partipy.readthedocs.io)**:

- [Quickstart Tutorial](https://partipy.readthedocs.io/en/latest/notebooks/quickstart.html)
- [Archetypal Analysis in Python](https://partipy.readthedocs.io/en/latest/notebooks/archetypal_analysis.html)
- [Cross-Condition Analysis](https://partipy.readthedocs.io/en/latest/notebooks/cross_condition_fibroblast.html)
- [Spatial Transcriptomics](https://partipy.readthedocs.io/en/latest/notebooks/spatial.html)
- [Archetype Crosstalk Networks](https://partipy.readthedocs.io/en/latest/notebooks/crosstalk.html)
- [Caching & Data Access](https://partipy.readthedocs.io/en/latest/notebooks/data_access.html)
- [Benchmark Against Other Python Packages](https://partipy.readthedocs.io/en/latest/notebooks/benchmark.html)

For a detailed derivation of the objective properties, initialization schemes, optimization updates, coreset guarantees, and characterization methods, see the [Mathematical Methods PDF](https://github.com/saezlab/ParTIpy/blob/main/docs/methods/methods.pdf).

## Release Notes & Support

- Release history: [Changelog](https://partipy.readthedocs.io/en/latest/changelog.html)
- Questions, bug reports, and feature requests: [GitHub Issues](https://github.com/saezlab/ParTIpy/issues)

## Citation

If you use `partipy` in your research, please cite:

> Schäfer PSL, Zimmermann L, Burmedi PL, Walfisch A, Goldenberg N, Yonassi S, Shaer Tamar E, Adler M, Tanevski J, Ramirez Flores RO, Saez-Rodriguez J (2026). **ParTIpy: a scalable framework for archetypal analysis and Pareto task inference.** *Molecular Systems Biology*, 22(8), 1252–1269. https://doi.org/10.1038/s44320-026-00209-6

```bibtex
@article{schafer2026partipy,
  title   = {ParTIpy: a scalable framework for archetypal analysis and Pareto task inference},
  author  = {Sch{\"a}fer, Philipp Sven Lars and Zimmermann, Leoni and Burmedi, Paul L. and Walfisch, Avia and Goldenberg, Noa and Yonassi, Shira and Shaer Tamar, Einat and Adler, Miri and Tanevski, Jovan and Ramirez Flores, Ricardo O. and Saez-Rodriguez, Julio},
  journal = {Molecular Systems Biology},
  volume  = {22},
  number  = {8},
  pages   = {1252--1269},
  year    = {2026},
  doi     = {10.1038/s44320-026-00209-6}
}
```
