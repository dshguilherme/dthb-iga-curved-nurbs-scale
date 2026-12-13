# Certified Curved 3D NURBS Trimming and Automatic Scale-Separated Diversified THB-Spline Complexes

> **Verified v2.0.0 Archive:** Zenodo DOI [`10.5281/zenodo.25169136`](https://doi.org/10.5281/zenodo.25169136) (Concept DOI [`10.5281/zenodo.25136171`](https://doi.org/10.5281/zenodo.25136171), updated 2026-12-13).


Standalone reproducibility archive accompanying the manuscript by Guilherme Henrique da Silva and Arcanjo Lenzi (Universidade Federal de Santa Catarina, Florianopolis, Brazil). All solver modules are vendored directly under `scripts/` and `sim/` with zero external repository dependencies.

## Quick Verification

```bash
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 CUDA_VISIBLE_DEVICES="" python -m unittest discover -s tests -v
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 CUDA_VISIBLE_DEVICES="" python tests/verify_manuscript_sympy.py
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 CUDA_VISIBLE_DEVICES="" python3 scripts/generate_p13_figs.py
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 CUDA_VISIBLE_DEVICES="" python3 scripts/make_graphical_abstract.py
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 CUDA_VISIBLE_DEVICES="" python scripts/run_p13_benchmarks.py
```
