# Architecture Overview

DynaMeta is a **bridge**. Its core insight is that a tunable metasurface
modulator is three loosely-coupled physics problems stacked on top of each
other, and that the hard, error-prone part is not any one of the three solvers
but the *coupling between them*. The library therefore puts a thin,
solver-agnostic spine in the middle and lets either end be replaced.

This page is the map. Each box links to the chapter or reference that covers it
in depth.

---

## 1. The three stages

```mermaid
graph TD
  subgraph Declare
    DSG[Design: UnitCell + Stack + Electrodes + MaterialRegistry]
    SWP[Sweep: BiasPoints x wavelengths_nm]
  end
  DSG --> RP[run_pipeline]
  SWP --> RP
  RP --> ST1
  subgraph ST1[Stage 1 — CarrierSolver]
    direction LR
    DEV[LayeredDevsimBuilder<br/>Poisson / DD / bipolar] --> CFD[CarrierField<br/>n&#40;x,z&#41;, phi&#40;x,z&#41;]
  end
  ST1 --> BR
  subgraph BR[Stage 2 — the bridge spine]
    direction LR
    NE[NToEpsMap / EffectEpsMap<br/>n,E,T,state to eps] --> LIFT[carrier-field lift<br/>2D to 3D]
    LIFT --> EPS[EpsField per region]
  end
  BR --> ST3
  subgraph ST3[Stage 3 — OpticalSolver]
    direction LR
    GEO[LayeredOpticalBuilder<br/>periodic 3D mesh] --> SOLV[solve_fem / FDTD / RCWA / PMM / TMM]
    SOLV --> OR[OpticalResult: r, R, T, A]
  end
  ST3 --> ROWS[List of SweepRow]
```

The entry point is one function:

```python
from dynameta.pipeline import run_pipeline
rows = run_pipeline(design, sweep)   # -> List[SweepRow]
```

Internally it runs:

1. **Stage 1 — carriers.** For every `BiasPoint`, call
   `carrier_solver.solve(bias)` and collect a `CarrierField` (the spatial map of
   electron density and electrostatic potential). Default solver:
   `LayeredDevsimBuilder` (a 2-D `(x, z)` DEVSIM device). Covered in
   [[Physics II Semiconductor Electrostatics]],
   [[Physics III Drift-Diffusion Transport]],
   [[Physics IV Quantum Carrier Models]].

2. **Stage 2 — bridge.** Build the optical geometry once
   (`optical_builder.build()`), validate that every mesh region is accounted
   for, and choose a lift. Then, for each `(bias, wavelength)`, call
   `assemble_eps` to turn the carrier field into a per-region `EpsField` map via
   the `NToEpsMap` (Drude) or `EffectEpsMap` (field/state effects), lifting the
   2-D carrier field into the 3-D cell. Covered in
   [[Physics V The Drude Bridge]] and [[Physics IX Modulation Mechanisms]].

3. **Stage 3 — optics.** For each `(bias, wavelength)`, call the
   `optical_solver` with the assembled permittivity to get an `OpticalResult`.
   Default solver: NGSolve finite-element Maxwell (`_fem_optical_solver`).
   Covered in [[Physics VI Optical Finite-Element Maxwell]] through
   [[Physics VIII RCWA PMM and TMM Backends]].

The flat result is `List[SweepRow]`, each carrying `bias_label`, `lambda_nm`,
and an `OpticalResult`. The helper `SweepResults.from_rows(rows)` pivots that
list into bias × wavelength arrays for analysis and plotting (see
[[Function Reference Pipeline Sweep and Results]]).

*Intuition — the three stages are an assembly line, and each station's output is the raw stock the next one bolts onto.* You feed in a voltage; the carrier solver turns it into *where the charge sits*; the bridge turns that into *what the light sees*; the optical solver turns that into a reflection number. Nothing flows backward within a single operating point — the light never reaches back to rearrange the charge mid-calculation — so the coupling is strictly one-directional. That one-way flow is exactly why a plain linear pipeline is the right shape: there is no feedback loop to close, just a hand-off down the line.

---

## 2. The package layout

```
dynameta/
├── geometry/     declarative device: UnitCell, Stack(Layer = bg + Inclusions),
│                 CrossSection, Electrode, Design, the Mesh/Optical Specs
├── materials/    OpticalModel (Drude/Constant/Tabulated), TransportModel,
│                 ScatteringModel, MechanicalProps, the DielectricDB
├── core/         the solver-agnostic SPINE — CarrierField, EpsField,
│                 alignment, the n->eps + EffectModel response maps, the lift,
│                 the bridge, backend dispatch.  Pure numpy; no devsim/ngsolve.
│   └── effects/  the modulation-mechanism family (Pockels/Kerr/FK/thermo/
│                 magneto/PCM/LC/QCSE/intersubband/Burstein-Moss)
├── carriers/     Stage-1 solvers: DEVSIM builders, equilibrium/DD/bipolar
│                 physics, Schrodinger-Poisson, density-gradient, thermal FEM,
│                 LC director, LLG, transient/AC, switching kinetics
├── optics/       Stage-3 solvers: NGSolve FEM, FDTD (1D/2D/3D + GPU/JAX),
│                 TMM oracle, the Lumenairy RCWA/PMM bridge, gain, inverse
│                 design, topology optimization
├── reliability/  ten degradation post-processors (TDDB/BTI/EM/HCI/...)
├── drivers/      glue that wires material-state solvers (LLG/PCM/LC) and
│                 reliability models into the pipeline as extra_fields
├── io/, cache.py, viz.py, analysis.py, results.py, sweep.py, pipeline.py
```

`import dynameta` is intentionally **light** — it pulls in only the data model
(numpy/scipy). The heavy solver stack (DEVSIM, NGSolve, gmsh) is imported lazily
the moment you call `run_pipeline` or a solver directly. See [[Installation]]
for the dependency extras.

---

## 3. The spine: four protocols

The middle of the library is defined by four `runtime_checkable` protocols in
`core/interfaces.py`. Everything downstream of "declare a device" is one of
these four, and each has a default implementation you can replace:

| Protocol | Contract | Default implementation |
|---|---|---|
| `CarrierSolver` | `regions() -> [RegionInfo]`, `solve(bias) -> CarrierField` | `LayeredDevsimBuilder` |
| `OpticalGeometryBuilder` | `build()`, `mesh_regions() -> [str]`, `alignment() -> GeometryAlignment` | `LayeredOpticalBuilder` |
| `OpticalSolver` | a **callable** `(design, geometry, eps_by_region, lambda_m, n_super, n_sub) -> OpticalResult` | `_fem_optical_solver` |
| `NToEpsMap` | `eps_grid(material, fields, lambda_m)`, `scalar_eps(material, lambda_m)` | `MaterialEpsMap`, `EffectEpsMap` |

Because the bridge depends only on these contracts — never on a concrete mesh
object or TCAD device — you can supply an analytic carrier profile, an ML
surrogate, a different mesher, or a different optical method, and reuse
everything else. This is the subject of [[Pluggable Seams]].

*Intuition — the spine is a universal adapter that only ever sees four thin plugs, never the machines behind them.* It knows how to ask a carrier source for densities, ask a geometry builder for regions, ask an ε-map for permittivity, and hand the result to a solver — and nothing more. Because it speaks only to those four contracts and never reaches into a concrete DEVSIM device or a particular mesh, you can unplug either end and snap in a replacement — an analytic carrier model in place of the TCAD solve, a different mesher in place of NGSolve — and the whole middle keeps running untouched. It is swapping the engine without ever opening up the transmission.

---

## 4. What the bridge actually guarantees

The bridge (`core/bridge.assemble_eps` + `core/alignment` + `core/lift`) is the
component that makes the multi-physics coupling *correct*, and it earns that by
being strict:

- **Coverage.** `alignment.validate_coverage(mesh_regions)` insists every
  optical mesh region is mapped exactly once — either to a carrier-driven
  region or to a fixed-permittivity material. A typo'd region name raises rather
  than silently defaulting to vacuum.
- **Lift the density, not the permittivity.** The 2-D → 3-D lift operates on the
  *carrier density* and only then maps to ε, so the background `n_bg` reaches
  the correct ε through the same `NToEpsMap` — avoiding a class of
  grid-corner background bugs. See [[Physics V The Drude Bridge]] §carrier lift.
- **Time-convention lock.** It checks `exp(-iwt)` and raises on mismatch (§7 of
  [[Theory and Conventions]]).
- **Extra-fields seam.** Beyond carrier density, the bridge merges an
  `extra_fields` bundle (`E`, `T`, `director_angle_rad`, `crystalline_fraction`,
  `m_vector`, …) into the per-point field passed to the `EffectModel`, so the
  same bridge drives Pockels, thermo-optic, QCSE, PCM, LC, and magneto-optic
  modulation without a separate code path. The `drivers/` module provides
  ready-made closures (`llg_extra_fields`, `pcm_extra_fields`,
  `lc_extra_fields`). See [[Physics IX Modulation Mechanisms]].

---

## 5. Where to go next

- New to the library? [[Quickstart]] → [[Guide Building a Custom Modulator]].
- Want the rules? [[Theory and Conventions]].
- Want the vocabulary? [[The Declarative Data Model]] and [[Glossary]].
- Replacing a stage? [[Pluggable Seams]].
- Choosing a solver? [[Guide Choosing a Carrier Solver]] and
  [[Guide Choosing an Optical Backend]].
