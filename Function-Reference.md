# Function Reference

Complete index of the public API of `dynameta`. Modules with deep API surfaces
have their own detail pages, linked below and grouped by the stage of the workflow
they belong to. For the *physics* behind each module, follow the
[[Physics I The Tunable Metasurface Modulator|Physics chapters]]; this reference is
the "what are the arguments" companion.

> **Conventions in one line:** `exp(-i ω t)` (so **Im(ε) > 0 = loss**, Im(ε) < 0 =
> gain); SI units everywhere with **carrier densities in m⁻³**; the only nanometre
> exception is `wavelengths_nm` / `lambda_nm` in the sweep API. See
> [[Theory and Conventions]] for the full rules, including the three effective
> masses and the DC-vs-optical permittivity split.

## By stage — what to read first

The library mirrors the three-stage pipeline of [[Architecture Overview]]:

| Stage / role | Pages | When |
|---|---|---|
| **Declare** | [[Function Reference Materials]] · [[Function Reference Geometry]] | Define the device: materials (optical + transport models), the unit cell, stack, electrodes, and mesh/optical specs. |
| **Stage 1 — Carriers** | [[Function Reference Carriers DC and Transport]] · [[Function Reference Carriers Quantum Thermal and Dynamics]] | Solve the gated device: equilibrium / drift-diffusion / bipolar, Schrödinger-Poisson, thermal, LC/LLG, transient/AC. |
| **Stage 2 — Bridge** | [[Function Reference Core Bridge and Backend]] · [[Function Reference Modulation Effects]] | Turn carriers (and fields/states) into permittivity: the Drude map, the EffectModel family, the lift, the bridge. |
| **Stage 3 — Optics** | [[Function Reference Optical FEM and Layered Solvers]] · [[Function Reference FDTD]] · [[Function Reference RCWA PMM and TMM]] | Solve Maxwell: finite-element, FDTD, or the modal/transfer-matrix backends. |
| **Orchestrate** | [[Function Reference Pipeline Sweep and Results]] | `run_pipeline`, `Sweep`, `SweepResults`, and the pluggable protocols. |
| **Analyze & persist** | [[Function Reference Analysis Viz and IO]] | Resonance metrics, the modulator figure of merit, plotting, HDF5/Zarr, the solver cache. |
| **Design & engineer** | [[Function Reference Inverse Design and Optimization]] · [[Function Reference Reliability]] | Differentiable inverse design, topology optimization, gain/lasing, and the ten reliability post-processors. |

## Detail pages

- **[[Function Reference Materials]]** — `Material`, `MaterialRegistry`,
  `OpticalModel` (`ConstantOptical` / `TabulatedOptical` /
  `RefractiveIndexInfoOptical` / `DrudeOptical`), `TransportModel`,
  `ScatteringModel` (`KaneOpticalMass`, `MatthiessenGamma`), `MechanicalProps`,
  `DielectricDB`, the CODATA constants.
- **[[Function Reference Geometry]]** — `UnitCell`, the `CrossSection` family,
  `Layer` / `Inclusion` / `Feature` / `Stack`, `Electrode`, `Mesh2DSpec` /
  `Mesh3DSpec` / `OpticalSpec`, `Design`.
- **[[Function Reference Carriers DC and Transport]]** —
  `LayeredDevsimBuilder`, `Devsim3DEquilibrium` / `Stacked3DSpec`, the
  equilibrium / drift-diffusion / bipolar physics setups, mobility models, the
  generalized-Einstein factor, impact ionization, contact currents.
- **[[Function Reference Carriers Quantum Thermal and Dynamics]]** —
  `SchrodingerPoisson1D` / `SchrodingerPoissonCarrier`, density-gradient,
  the thermal FEM family (steady / transient / two-temperature / Kirchhoff),
  electro-thermal, carrier heating, transient & AC, switching kinetics, the LC
  director statics+dynamics, and `LLGMacrospin`.
- **[[Function Reference Modulation Effects]]** — the `EffectModel` protocol,
  `ComposedEffect` / `DeltaEffect`, Pockels / Kerr / Franz-Keldysh, QCSE /
  Burstein-Moss / intersubband, thermo-optic, magneto-optic, PCM / liquid-crystal,
  graphene, and `kramers_kronig_dn`.
- **[[Function Reference Optical FEM and Layered Solvers]]** — `solve_fem`,
  `OpticalResult`, `OpticalGeometry` / `LayeredOpticalBuilder`, `assemble_eps_cf`,
  and the shared `LayeredSlab` / `LayeredStack` spine with its slicers.
- **[[Function Reference FDTD]]** — `FDTDLayer` / `MOLayer`, the 1-D/2-D/3-D
  solvers (incl. oblique and magneto-optic), the result objects, the backend
  dispatch, and the pipeline sweep seam.
- **[[Function Reference RCWA PMM and TMM]]** — the TMM oracle (`stack_rta`,
  `layered_rta`, `make_layered_tmm_solver`), the RCWA bridge
  (`design_to_rcwa_stack`, `make_lumenairy_rcwa_solver`), the PMM bridge, and the
  translation utilities.
- **[[Function Reference Inverse Design and Optimization]]** —
  `Fdtd2dDesignProblem`, `optimize_fdtd`, `weighted_objective`, the topology-opt
  filter/project/interpolate pipeline, and the optical-gain / lasing formulas
  (`FourLevelSystem`, `threshold_inversion_m3`, …).
- **[[Function Reference Reliability]]** — the ten lifetime post-processors
  (TDDB, BTI, EM, HCI, de-doping, LIDT, fatigue, stress migration, corrosion,
  leakage, MTTF aggregation) and the `reliability_glue` driver seam.
- **[[Function Reference Pipeline Sweep and Results]]** — `run_pipeline`,
  `Sweep` / `BiasPoint`, `SweepRow`, `OpticalResult`, `SweepResults`, the four
  pluggable protocols, and the state-driver glue.
- **[[Function Reference Analysis Viz and IO]]** — `resonance_dip` /
  `resonance_shift`, `gate_cv`, `modulator_figure_of_merit`, the plotting helpers,
  the HDF5/Zarr store, and `OpticalSolverCache`.
- **[[Function Reference Core Bridge and Backend]]** — `CarrierField`,
  `EpsField`, the n→ε maps, `assemble_eps`, the lifts, `GeometryAlignment`, the
  backend dispatch, and `UnitScale`.

## Top-level imports

The lightweight data model imports directly from `dynameta`:

```python
from dynameta import (
    Design, UnitCell, Stack, Layer, Inclusion, Electrode, centered_square,
    Material, MaterialRegistry, DrudeOptical, ConstantOptical, TransportModel,
    Sweep, BiasPoint, OpticalSpec, Mesh2DSpec, Mesh3DSpec,
    # the EffectModel family + the bridge core are also re-exported here
    PockelsEffect, ThermoOpticModel, MagnetoOpticModel, ComposedEffect, DeltaEffect,
    assemble_eps, choose_lift, EpsField, CarrierField,
    resonance_shift, modulator_figure_of_merit,
)
from dynameta.pipeline import run_pipeline      # pulls in devsim + ngsolve lazily
```

The heavy solver entry points (`run_pipeline`, the FDTD solvers, the TMM/RCWA/PMM
bridges) are imported explicitly from their submodules so that `import dynameta`
stays light. See [[Installation]].

## See also

- [[Architecture Overview]] — how the API maps onto the three stages.
- [[The Declarative Data Model]] — the geometry/material vocabulary.
- [[Pluggable Seams]] — replacing the default solvers behind these APIs.
- [[Glossary]] — the vocabulary index.
