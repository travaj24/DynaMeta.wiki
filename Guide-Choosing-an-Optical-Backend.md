# Guide — Choosing an Optical Backend

> Practical decision guide for Stage 3 of `run_pipeline`.
> This page is companion reading to [[Physics VI Optical Finite-Element Maxwell]],
> [[Physics VII The FDTD Engine]], and [[Physics VIII RCWA PMM and TMM Backends]].

Stage 3 of `run_pipeline` is the optical solve: it takes the bias-dependent
permittivity map produced by the Drude bridge and returns complex reflection,
transmission, and absorption coefficients. Five backends are available. Choosing
the right one is not a matter of accuracy preference — each backend is exact or
arbitrarily convergeable for the problems it was designed for, and the wrong
backend can either silently give incorrect results or waste orders of magnitude in
compute time.

The single most important axis is **lateral structure**. A device whose permittivity
varies only in *z* (layer thicknesses, carrier profiles) is a 1-D problem and TMM
is exact. A device with *x-y* patterning (inclusions, gratings) needs RCWA, PMM,
FEM, or FDTD. The second most important axis is the **physics** — broadband sweep,
nonlinear media, or JAX differentiability are exclusive to FDTD. Everything else
follows from those two choices.

> See [[Theory and Conventions]] for the sign conventions and the energy-conservation
> diagnostic that all backends report.

---

## Decision table

| Backend | Best for | Exact? | Key limits |
|---|---|---|---|
| **TMM** | Laterally uniform / graded stacks; transient optics | Yes (1-D) | No lateral patterning; no patterned tensor ε |
| **RCWA** | 2-D patterned periodic cells, broadband sweeps via Drude fit | As *N* → ∞ | Fourier factorization floor for TM-polarized metals |
| **PMM** | 1-D lamellar cells, TM metals, out-of-plane tensor ε | No Fourier floor | 1-D analytic segments only; no gridded `EpsField`; requires `lumenairy >= 5.14.2` |
| **FEM** | Arbitrary 3-D geometry, conductive sheets (graphene), tensor ε | — | Single λ per run; PML degrades above ~45° oblique |
| **FDTD** | Broadband single run, nonlinear / magneto-optic / gain media, JAX autodiff | — | Explicit time-step (CFL); dispersive metals need resolved skin depth |

---

## TMM — laterally-uniform stacks and the transient engine

### What it solves

TMM propagates the tangential fields through a stack of uniform slabs using a
product of 2×2 characteristic matrices, one per layer. For a laterally-uniform
stack it is **exact at every wavelength** — not an approximation that improves with
resolution. A graded film (e.g. the carrier-accumulation ε(z) profile from the
Drude bridge) is handled by slicing the profile into thin sublabs with `slice_profile`
(trapezoidal averaging) and applying TMM to the resulting staircase.

### When to pick it

- The device has no lateral inclusions or gratings.
- You need the fastest possible broadband sweep.
- You are running the transient-optics or small-signal path of
  [[Physics XIV Transient and Small-Signal Dynamics]] — TMM is its internal engine.
- You need the ground-truth validation oracle (see the Validation note below).

### Wiring into `run_pipeline`

```python
from dynameta.optics.lumenairy_bridge.tmm_backend import make_layered_tmm_solver

solver = make_layered_tmm_solver(wavelengths_nm=[900, 1000, 1100])
result = run_pipeline(design, bias, optical_solver=solver)
```

`TmmLayeredSolver` is also the default when `optical_solver` is omitted and the
`Design` contains no inclusion layers.

---

## RCWA — 2-D patterned periodic cells

### What it solves

RCWA (Rigorous Coupled-Wave Analysis, also called the Fourier Modal Method) expands
the periodic permittivity and fields in plane-wave harmonics of the reciprocal
lattice. Maxwell's equations within each slab become an eigenvalue problem for the
modal propagation constants; adjacent slabs are coupled by an S-matrix cascade
(numerically stable for evanescent orders). RCWA is spectrally exact as the number
of retained orders *N* → ∞ and converges rapidly for dielectric gratings. Its one
well-known weakness is the **Fourier-factorization accuracy floor** for TM-polarized
metallic gratings — slow convergence that Li's factorization rules partially address
and PMM removes entirely.

The DynaMeta bridge (`design_to_rcwa_stack`) rasterises inclusion layers onto an
*S_x* × *S_y* grid satisfying the Nyquist requirement *S_x* ≥ 4*N_x* + 1, and
supports gridded (carrier-modulated) ε and in-plane anisotropic tensor ε. The
`"laurent"` and `"fff"` Fourier formulations are selectable.

`make_fdtd_sweep_optical_solver` is a separate factory (see FDTD section) that uses
FDTD rather than RCWA for the sweep, but RCWA is the default periodic-cell workhorse
for single-λ solves.

### When to pick it

- The device has 2-D lateral patterning (rectangular inclusions, crossed gratings).
- The permittivity is isotropic or needs only the in-plane tensor components.
- You need a gridded `EpsField` (carrier-modulated ε) — PMM cannot handle this.
- TM-metal convergence is acceptable at your order count (or you will cross-check
  with PMM as referee).

### Wiring into `run_pipeline`

```python
from dynameta.optics.lumenairy_bridge.rcwa_backend import make_lumenairy_rcwa_solver

solver = make_lumenairy_rcwa_solver(
    n_orders=(5, 5),          # (Nx, Ny) Fourier orders retained
    formulation="fff",        # "laurent" or "fff" (Li factorization)
    wavelengths_nm=[900, 950, 1000],
)
result = run_pipeline(design, bias, optical_solver=solver)
```

Increase `n_orders` until R and T are stable to your target tolerance. For TM
polarization with metallic inclusions, cross-check the converged value against PMM
(see below).

---

## PMM — TM metals, out-of-plane tensor ε, and the convergence referee

### What it solves

PMM (the Polynomial Modal Method) is a subsectional spectral-element modal method:
each layer is divided into sections and the field within each section is expanded in
high-degree **Legendre polynomials** rather than a global Fourier series. This
removes the Fourier-factorization accuracy floor entirely for 1-D lamellar
metallic gratings under TM polarization — the exact problem where RCWA converges
most slowly. PMM also carries the **full 3×3 tensor** ε including out-of-plane
couplings, which lets it represent gyrotropic and slanted-LC cells that RCWA's
in-plane tensor path cannot.

PMM operates on *analytic segments* `[(width_fraction, ε)]`, not a rasterised grid.
A laterally-structured gridded `EpsField` **raises** — use the RCWA bridge for that
case.

> **Version requirement.** The bridge requires `lumenairy >= 5.14.2`, which carries
> the all-uniform PMM fix and the full-tensor `PMMStack`. Earlier versions are
> silently wrong for all-uniform stacks. `_require_lumenairy` raises with an install
> hint if the requirement is not met.

> **No transmission Jones matrix.** `OpticalResult.t` is `None` for PMM; T is
> reported as order-summed efficiencies only.

### When to pick it

- You have a 1-D lamellar grating with metallic inclusions under TM polarization and
  need to verify that your RCWA order count has converged.
- The device has out-of-plane tensor ε components (gyrotropic, slanted LC) that
  RCWA cannot represent.
- The ε geometry is expressible as analytic rectangular segments — no gridded carrier
  profile.

### Wiring into `run_pipeline`

```python
from dynameta.optics.lumenairy_bridge.pmm_backend import make_lumenairy_pmm_solver

solver = make_lumenairy_pmm_solver(
    degree=12,                # Legendre polynomial degree per section
    wavelengths_nm=[1000],
)
result = run_pipeline(design, bias, optical_solver=solver)
```

Raise `degree` (typically 8–20) until R and T are stable. Compare the converged PMM
result against your RCWA result to confirm RCWA convergence. See
[[Physics VIII RCWA PMM and TMM Backends]] §3 for the convergence-referee workflow.

---

## FEM — arbitrary 3-D geometry and conductive sheets

### What it solves

FEM (the Finite-Element Maxwell solver, built on NGSolve) is the **default Stage-3
backend** when `optical_solver` is not specified and the design contains inclusion
layers. It solves the full vector Maxwell equations in the 3-D periodic unit cell
using HCurl (Nédélec) elements, which enforce tangential-field continuity across
material interfaces exactly and admit no spurious modes. It handles arbitrary 3-D
patterning, anisotropic (full tensor) permittivities, conductive sheets (graphene
enters as a surface-current BC via `sheet_bcs={boundary: σ_S}`), and
oblique/conical incidence up to ~45°.

For **tensor ε**, the FEM solver automatically switches to an explicit UPML (rather
than NGSolve's built-in HalfSpace PML), which is required to avoid a
resolution-independent ~3 % error from PML-coordinate mis-transformation of the
off-diagonal components. For **oblique incidence**, the constant-stretch PML
degrades with angle: ~1 % at 30°, ~3 % at 45°, ~17 % at 60° (where it visibly
creates energy). The solver emits a warning and the energy-budget diagnostic fires
above 45°. See [[Guide Oblique and Conical Incidence]].

### When to pick it

- The device has 3-D lateral inclusions or a geometry that cannot be expressed as a
  1-D or 2-D periodic grating.
- The device contains conductive sheets (graphene, 2-D materials).
- The ε tensor has off-diagonal components that RCWA cannot represent.
- You need the most general physics, and a single-λ cost is acceptable.
- You do not need broadband spectra from one run (use FDTD for that).

### Wiring into `run_pipeline`

```python
# FEM is the default — no factory call needed for the standard case:
result = run_pipeline(design, bias)

# Explicit construction (e.g. to pass sheet_bcs or mesh refinement options):
from dynameta.optics.solver import FEMOpticalSolver

solver = FEMOpticalSolver(
    wavelength_nm=1000,
    mesh_maxh=0.05,           # max element size in µm
    sheet_bcs={"graphene_top": 6.08e-5},  # S/□ surface conductance
)
result = run_pipeline(design, bias, optical_solver=solver)
```

The code is `dynameta/optics/solver.py`, `ngsolve_layered.py`, `eps_assembler.py`.
See [[Physics VI Optical Finite-Element Maxwell]] for the full solver API.

---

## FDTD — broadband spectra, nonlinear physics, and JAX autodiff

### What it solves

FDTD (Finite-Difference Time-Domain) marches Maxwell's equations forward in time
with a broadband pulse and yields the entire spectrum from a **single run** —
10–100× fewer settling tails than solving each wavelength separately. It is
DynaMeta's exclusive backend for:

- **Broadband response** in one run via the two-run reference method.
- **Dispersive media** — Drude (free carriers), Lorentz (interband resonances).
- **Nonlinear media** — Kerr (χ³, intensity-dependent index), second-harmonic
  generation (χ²), Raman.
- **Magneto-optic Faraday rotation** — the magnetised-plasma ADE in `fdtd_mo.py`
  couples *J_x* ↔ *J_y* via the cyclotron frequency.
- **Optical gain** — the clamped-inversion gain line driven by four-level rate
  equations (see [[Physics XII Optical Gain and Lasing]]).
- **JAX autodiff** — the JAX backend (XLA) provides a fully differentiable forward
  model for inverse design (see [[Physics XIII Inverse Design and Topology
  Optimization]] and [[Guide GPU and JAX Acceleration]]).

Four interchangeable backends are dispatched automatically: `numpy` (reference),
`numba` (fast CPU, ~500–1900 Mcell/s), `cupy` (NVIDIA GPU), `jax` (XLA +
autodiff). `'auto'` selects the fastest CPU backend; GPU is opt-in. All three
accelerated backends are validated byte-exact (≤ 10⁻¹²) against NumPy.

Oblique incidence uses the **complex-envelope Bloch** method: a constant-*k*∥ run
gives a broadband angular sweep because the physical angle θ(f) = arcsin(*k*∥*c*/2π*f*)
is frequency-dependent. Validated against s- and p-pol Fresnel/TMM.

> **Sweep seam.** `make_fdtd_sweep_optical_solver` plugs FDTD into `run_pipeline`
> and exposes a `solve_sweep` method: it samples the per-layer ε at a few
> wavelengths, fits one Drude pole per layer, and serves the *entire* requested
> wavelength band from a **single** broadband run.

### When to pick it

- You need a broadband spectrum and want a single run.
- The device contains nonlinear, magneto-optic, or gain media.
- You need a JAX-differentiable forward model for inverse design or gradient-based
  optimization.
- GPU acceleration is available and the 3-D volume is large.

### Wiring into `run_pipeline`

```python
from dynameta.optics.fdtd_seam import (
    make_fdtd_optical_solver,
    make_fdtd_sweep_optical_solver,
)

# Single-wavelength FDTD (e.g. for a nonlinear medium at one λ):
solver = make_fdtd_optical_solver(
    wavelength_nm=1000,
    backend="numba",          # "numpy" | "numba" | "cupy" | "jax"
    n_periods=500,
)
result = run_pipeline(design, bias, optical_solver=solver)

# Broadband sweep (one FDTD run, entire wavelength band):
solver = make_fdtd_sweep_optical_solver(
    wavelengths_nm=list(range(850, 1151, 10)),
    backend="numba",
    courant=0.5,
)
result = run_pipeline(design, bias, optical_solver=solver)
```

For JAX autodiff, pass `backend="jax"` and use `jax.grad` through the solver call.
See [[Guide GPU and JAX Acceleration]] for GPU and JAX setup.

---

## Validation note

**TMM is the universal oracle.** Every other backend — FEM, FDTD, RCWA, and PMM —
is validated on laterally-uniform stacks against `tmm_reference.stack_rta` /
`layered_rta`, which is exact for 1-D stacks and deliberately strict (it raises
`ValueError` if a passive stack produces R < 0, T < 0, or A < 0). This means:

- To check a new FEM or FDTD setup, disable inclusions and compare to TMM.
- To check RCWA convergence for TM-metal gratings, compare to PMM at increasing
  degree.
- To check PMM on a uniform stack, compare to TMM (requires `lumenairy >= 5.14.2`
  for the all-uniform PMM fix).

The `OpticalResult` from every backend reports both the fit-based R/T and, for FEM
and FDTD, a fit-independent Poynting-flux pair (R_flux/T_flux) and the volumetric
absorption integral `A_independent`. The gap `|A − A_independent|` is a genuine
numerical diagnostic — a non-negligible gap signals a solver error or a
PML/boundary problem, not a physics effect.

> See [[Theory and Conventions]] §9 for the full energy-conservation diagnostic
> specification and interpretation.

---

## See also

- [[Physics VI Optical Finite-Element Maxwell]] — HCurl elements, Bloch BCs, UPML,
  BDDC solver, conductive-sheet BC.
- [[Physics VII The FDTD Engine]] — Yee grid, CFL, CFS-CPML, ADE nonlinear physics,
  two-run spectrum, backend dispatch.
- [[Physics VIII RCWA PMM and TMM Backends]] — Fourier modal method, polynomial
  modal method, TMM oracle, the shared layered spine.
- [[Guide Oblique and Conical Incidence]] — angle limits per backend, Bloch phase
  detection, complex-envelope FDTD.
- [[Guide GPU and JAX Acceleration]] — cupy and jax backend setup, FDTD GPU sizing,
  JAX autodiff through the optical solver.
- [[Theory and Conventions]] — sign conventions, energy diagnostics, passive-stack
  guards.
