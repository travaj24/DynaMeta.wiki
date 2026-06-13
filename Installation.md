# Installation

DynaMeta's **data model and bridge** (`import dynameta`) are pure NumPy/SciPy and
install in seconds. The **heavy solvers** — DEVSIM for carriers, NGSolve + gmsh
for the optical FEM — are an opt-in extra, because they are large and
platform-specific. The optical RCWA/PMM backends come from the
[Lumenairy](https://github.com/travaj24/LumenAiry) library, which is a *core*
dependency (pulled in automatically).

## Requirements

- **Python ≥ 3.10** (declared in `pyproject.toml`). The `io` extra's Zarr 3.x
  backend additionally needs Python ≥ 3.11.
- A working **NumPy / SciPy** stack.
- For the full pipeline: **DEVSIM ≥ 2.10**, **NGSolve ≥ 6.2**, **gmsh ≥ 4.11**.
  These ship as binary wheels on Linux/Windows; on other platforms consult each
  project's install docs.

## From source

DynaMeta is distributed via its GitHub repository:

```bash
git clone https://github.com/travaj24/DynaMeta.git
cd DynaMeta
python -m venv .venv
. .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -e .                # data model + bridge + lumenairy (RCWA/PMM)
```

That bare install gives you the full declarative API, the bridge, the FDTD
engine, the TMM oracle, and the RCWA/PMM optical backends. To run the **DEVSIM +
NGSolve pipeline** (Stages 1 and 3 of `run_pipeline`'s default path), add the
`solvers` extra:

```bash
pip install -e ".[solvers]"     # adds devsim, ngsolve, gmsh
```

## Picking the right extras

| Extra | Pulls in | When you need it |
|---|---|---|
| (none) | numpy, scipy, **lumenairy** | Data model, bridge, FDTD, TMM, RCWA/PMM backends |
| `[solvers]` | devsim, ngsolve, gmsh | The default `run_pipeline` path (Stage-1 DEVSIM carriers + Stage-3 NGSolve FEM) |
| `[io]` | h5py, zarr | `CarrierField` / `SweepResults` save & load (Zarr needs py ≥ 3.11) |
| `[plot]` | matplotlib | The `dynameta.viz` spectra / contrast / map helpers |
| `[materials-db]` | jarvis-tools, mp-api, refractiveindex | `DielectricDB` static-permittivity lookup + refractiveindex.info dispersion |
| `[reference]` | tmm | The coherent-TMM oracle (`optics.tmm_reference`) used for validation |
| `[dev]` | pytest, pytest-cov, ruff, tmm | The fast CI unit suite + linting |

A common full install for development:

```bash
pip install -e ".[solvers,io,plot,materials-db,dev]"
```

## Optional acceleration backends (FDTD)

The [[Physics VII The FDTD Engine|FDTD engine]] dispatches across four backends.
None are required; the NumPy path always works. Install only what your hardware
supports:

| Backend | Install | Notes |
|---|---|---|
| `numpy` | (always present) | Reference; byte-exact oracle for the others |
| `numba` | `pip install numba` | JIT CPU kernels, ~500–1900 Mcell/s |
| `cupy` | `pip install cupy-cuda12x` (match your CUDA) | NVIDIA GPU, wins on large 3-D volumes |
| `jax` | `pip install jax` | XLA + **autodiff** — required for [[Physics XIII Inverse Design and Topology Optimization|inverse design]] |
| `numba-cuda` | numba + CUDA toolkit | Fused cooperative GPU kernel |

Check what is live at runtime:

```python
from dynameta.optics.fdtd_nd.backends import available_backends
print(available_backends())     # e.g. ['numpy', 'numba', 'jax']
```

> **JAX float64.** DynaMeta forces `jax_enable_x64=True` on first JAX use, but
> arrays created before that may stay 32-bit. For inverse design, the safe
> pattern is to set `JAX_ENABLE_X64=1` as an environment variable before
> importing anything.

## Optional: HYPRE / AMS preconditioner

The optical FEM defaults to a BDDC + GMRes solver, which is robust in the
epsilon-near-zero regime. The auxiliary-space Maxwell (AMS) preconditioner from
HYPRE is faster for large 3-D problems but requires NGSolve built **with HYPRE**
— the standard pip wheel lacks it and attempting `linear_solver="ams"` on a
non-HYPRE build segfaults. The library therefore gates AMS behind an explicit
opt-in (`DYNAMETA_AMG_OK=1`) and falls back to BDDC otherwise. Building NGSolve
with HYPRE on Windows is documented in `docs/installing_hypre_windows.md`. See
[[Physics VI Optical Finite-Element Maxwell]].

## Verifying the install

```bash
python -c "import dynameta; print(dynameta.__version__)"
```

The fast CI gate (numpy/scipy only — the data model, dielectric DB,
Schrödinger-Poisson, and the solver-free bridge spine) is:

```bash
python -m pytest tests/
```

The heavier, solver-backed physics lives in `validation/*.py`. Each script ends
with `raise SystemExit(0 if ok else 1)`, so the whole suite runs and gates by
exit code via:

```bash
python -m validation.run_all      # needs the [solvers] extra; budget tens of minutes
```

See [[Validation and Accuracy]] for what each validation file proves.

## Common snags

- **`import dynameta` works but `run_pipeline` raises `ImportError: devsim`** —
  you installed the bare package; add `pip install -e ".[solvers]"`.
- **NGSolve `linear_solver="ams"` segfaults** — your NGSolve was not built with
  HYPRE. Use the default `"bddc_gmres"` or set `DYNAMETA_AMG_OK=1` only on a
  HYPRE build.
- **`DielectricDB(backend="jarvis")` hangs on first call** — it is downloading
  the ~1.6 GB JARVIS-DFT dataset once; it caches to `~/.dynameta/`. Provide
  measured values via `DielectricRecord.measured(...)` to skip it.
- **Zarr import error on Python 3.10** — Zarr 3.x needs Python ≥ 3.11; use the
  HDF5 backend (`.h5`) instead, or upgrade Python.
