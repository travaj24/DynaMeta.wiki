# Pluggable Seams: bring your own carrier solver or optical mesh

DynaMeta is a *bridge*: the solver-agnostic `core/` spine (units, `CarrierField`,
the n→ε map, the `GeometryAlignment` keystone) connects a carrier solver to an
optical solver. **Either end is replaceable.** You can supply your own Stage-1
carrier model or your own Stage-3 geometry and still reuse the Drude bridge and
the sweep orchestration. The defaults are the layered DEVSIM and NGSolve
builders; nothing forces you to use them.

This is the practical face of the architecture described in
[[Architecture Overview]].

---

## 1. The four protocols

The spine is defined by four `runtime_checkable` protocols in
`core/interfaces.py`:

| Protocol | Methods | Default implementation |
|---|---|---|
| `CarrierSolver` | `regions() -> [RegionInfo]`, `solve(bias) -> CarrierField` | `LayeredDevsimBuilder` |
| `OpticalGeometryBuilder` | `build()`, `mesh_regions() -> [str]`, `alignment() -> GeometryAlignment` | `LayeredOpticalBuilder` |
| `OpticalSolver` | a **callable** `(design, geometry, eps_by_region, lambda_m, n_super, n_sub) -> OpticalResult` | `_fem_optical_solver` |
| `NToEpsMap` | `eps_grid(...)` / `scalar_eps(...)` per region | `MaterialEpsMap`, `EffectEpsMap` |

`run_pipeline` accepts overrides for each:

```python
run_pipeline(design, sweep,
             carrier_solver=MyCarrierSolver(...),      # replaces Stage 1
             optical_builder=MyOpticalBuilder(...),     # replaces Stage 3 geometry
             optical_solver=my_solver_callable,         # replaces Stage 3 solver
             n_to_eps=MyEpsMap(...))                     # replaces the n->eps map
```

Because the protocols are `runtime_checkable`, `isinstance(obj, CarrierSolver)`
is a quick conformance smoke test.

---

## 2. Bring your own `CarrierSolver`

Replace *all* of Stage 1 — DEVSIM, drift-diffusion, everything — with any model
that can emit carrier densities: an analytic profile, an ML surrogate, another
TCAD tool, or measured C–V-derived profiles. The contract:

- `solve(bias)` returns a `CarrierField` whose **region name(s) match the
  optical mesh's carrier-driven subdomains** (e.g. `"ito"`).
- Each semiconductor region provides a **gridded** `electron_density_m3` field
  on `grid_axes_m = {"x": ..., "y": ...}`, where **`"y"` is the through-stack
  axis** (the bridge affinely remaps the optical z onto this axis).
- Set `n_bg_by_region` and `unit_cell_m`, and keep
  `time_convention = "exp(-iwt)"`.

The worked example `examples/byo_carrier_solver.py` injects a closed-form
Thomas-Fermi accumulation layer and shows it drives the Drude ε through ENZ —
with no DEVSIM imported. The built-in `SchrodingerPoissonCarrier` is itself a
`CarrierSolver`, so swapping the equilibrium Poisson for quantum confinement is
the same one-line override (see [[Physics IV Quantum Carrier Models]]).

---

## 3. Bring your own `OpticalGeometryBuilder`

Supply your own NGSolve mesh plus the bridge contract — three methods:

1. `build()` → an `OpticalGeometry` (mesh + z-bookkeeping).
2. `mesh_regions()` → every subdomain material name (for the coverage check).
3. `alignment()` → a `GeometryAlignment`: a `RegionAlignment(mesh_region,
   source_region, bbox_m)` for each carrier-driven subdomain, plus
   `fixed_eps_regions` (every other material → material name). **The bridge uses
   only this contract — it never touches your mesh object.**

### The one non-obvious rule: periodicity is a pre-mesh OCC operation

Bloch periodicity comes from **face identifications on the OCC shape, applied
before meshing**:

```python
f0.Identify(fP, "px_0", IdentificationType.PERIODIC, translation)   # on the OCC face
mesh = ng.Mesh(occ.OCCGeometry(glued).GenerateMesh(...))            # then mesh
```

You **cannot** retrofit periodicity onto a bare `ng.Mesh` after the fact —
without the identifications, `ng.Periodic(fes)` silently returns a non-periodic
space and the unit cell is not Bloch-periodic (a silent physics error). Note
that `ng.Periodic(HCurl).ndof` is **not** smaller than `HCurl.ndof` in current
NGSolve — HCurl periodicity is enforced by dof *coupling*, not by dropping dofs —
so the identification count (`n_px`, `n_py` > 0), not the ndof, is the honest
signal that the `Identify` worked. The worked example is
`examples/byo_optical_geometry.py`.

---

## 4. Bring your own `OpticalSolver`

An optical solver is just a **callable** with the signature

```python
def my_solver(design, geometry, eps_by_region, lambda_m, n_super, n_sub) -> OpticalResult:
    ...
```

Note this is **not** `solve_fem`'s own argument order (that takes an
already-assembled coefficient function). The library ships several ready-made
factories that return such callables — the TMM oracle
(`make_layered_tmm_solver`), the RCWA bridge (`make_lumenairy_rcwa_solver`), the
PMM bridge (`make_lumenairy_pmm_solver`), and the FDTD seam
(`make_fdtd_optical_solver` / `make_fdtd_sweep_optical_solver`). Passing one of
these to `run_pipeline(optical_solver=...)` swaps the entire Stage-3 method while
reusing Stages 1 and 2. See [[Guide Choosing an Optical Backend]].

A solver may also expose a `.solve_sweep(...)` method; `run_pipeline` detects it
and runs **one broadband solve per bias** instead of per-wavelength — the FDTD
sweep adapter uses this to amortise the settling tail across the whole band.

---

## 5. Bring your own `NToEpsMap` (and the EffectModel seam)

The `NToEpsMap` turns a per-point field bundle into a permittivity grid. Two
defaults ship: `MaterialEpsMap` (the carrier-density Drude path) and
`EffectEpsMap` (routes each material to an arbitrary `EffectModel` — Pockels,
thermo-optic, PCM, LC, magneto-optic — while falling back to the Drude path for
unregistered materials). Because the bridge merges an `extra_fields` bundle
(`E`, `T`, `director_angle_rad`, `crystalline_fraction`, `m_vector`) into the
per-point fields, you drive any modulation mechanism through the same seam. The
`drivers/` module gives you ready closures (`llg_extra_fields`,
`pcm_extra_fields`, `lc_extra_fields`). See [[Physics IX Modulation Mechanisms]].

---

## 6. Validation hooks (the house style is no silent failure)

- `alignment.validate_coverage(mesh_regions)` — every mesh material is either
  carrier-driven or fixed-ε, exactly once. Fails loudly on a typo'd region name.
- The OCC `Identify` count — confirms periodicity took effect (see §3).
- Energy conservation `R + T + A ≈ 1` on a lossless stack — confirms the optical
  solve and the ε placement.

---

## What does *not* need replacing

The bridge (`core.bridge.assemble_eps`), the n→ε map, the lift, and the sweep
orchestration are geometry- and solver-agnostic. Replacing a builder does not
touch them — that decoupling is the entire point. See `docs/pluggable.md` in the
repository for the canonical version of this contract.
