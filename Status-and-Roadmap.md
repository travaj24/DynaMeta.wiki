# Status and Roadmap

**Current version: v0.4.0.** The library has a stable clean-break API: the
`OpticalModel` / `TransportModel` materials split, the declarative `UnitCell` +
`Stack` (`Layer` = background + `Inclusion`s) + `Electrode` geometry, and
`run_pipeline`. The [Park 2021 reference design](https://github.com/travaj24/DynaMeta/blob/main/examples/park_2021.py)
is the validated end-to-end run. The library continues to evolve; this page is the
running status and the forward plan.

## What is shipped

- **The three-stage pipeline** — DEVSIM carriers → Drude/EffectModel bridge →
  NGSolve FEM optics — with the solver-agnostic spine and the four pluggable
  protocols ([[Architecture Overview]], [[Pluggable Seams]]).
- **Stage 1 carriers** — equilibrium Fermi-Dirac Poisson (default),
  drift-diffusion and bipolar drift-diffusion (Scharfetter-Gummel with degenerate
  enhancement), Schrödinger-Poisson and density-gradient quantum corrections, in
  2-D and native 3-D ([[Physics II Semiconductor Electrostatics]] –
  [[Physics IV Quantum Carrier Models]]).
- **Stage 2 effects** — the full modulation-mechanism family: Pockels / Kerr /
  Franz-Keldysh, QCSE / Burstein-Moss / intersubband, thermo-optic, magneto-optic,
  PCM / liquid-crystal / graphene, composable through the EffectModel algebra
  ([[Physics IX Modulation Mechanisms]]).
- **Stage 3 optics** — five backends: 3-D FEM (incl. anisotropic UPML, conductive
  sheets, oblique/conical), the FDTD engine (1-D/2-D/3-D, GPU + nonlinear +
  magneto-optic + the differentiable JAX path), and the required-core Lumenairy
  RCWA / PMM backends plus the coherent-TMM oracle
  ([[Physics VI Optical Finite-Element Maxwell]] –
  [[Physics VIII RCWA PMM and TMM Backends]]).
- **Thermal and dynamics** — thermal FEM (steady / transient / two-temperature /
  Kirchhoff), the electro-thermal Picard loop, carrier heating, LC director
  statics+dynamics, LLG magnetization, transient optics, small-signal AC
  ([[Physics X Thermal and Electro-Thermal Physics]],
  [[Physics XI Liquid-Crystal and Magnetization Dynamics]],
  [[Physics XIV Transient and Small-Signal Dynamics]]).
- **Design and reliability** — differentiable inverse design + topology
  optimization, the optical-gain / lasing family, and the ten-mechanism
  reliability axis with its driver seam
  ([[Physics XIII Inverse Design and Topology Optimization]],
  [[Physics XII Optical Gain and Lasing]], [[Physics XV Reliability Physics]]).

## Known limitations

These are the documented modelling caveats — surfaced loudly rather than hidden
(the no-silent-failure house rule):

- **The 2-D → 3-D carrier lift** uses an xy-product `SeparableXYLift` for a centred
  c4v square device and an extrusion otherwise; it captures square symmetry but not
  full 3-D patch-corner accumulation. For that, use a native 3-D carrier solve with
  `lift="identity"`. See [[Physics V The Drude Bridge]].
- **Peripheral ITO ground contacts** at the unit-cell edges over-pin the ITO
  potential (physically the ground pads are mm-scale away).
- **Oblique incidence** is validated against the `tmm` library for s- and p-pol and
  conical, but the fixed-α z-PML is not angle-aware: it is gated to ~30° (p-pol /
  conical / lossy) to ~45° (s-pol) and *creates* energy at 60° (report-only
  warning). It requires a vacuum superstrate. An angle-aware PML is open. See
  [[Guide Oblique and Conical Incidence]].
- **The optical linear solver** defaults to BDDC + GMRes; AMS/HYPRE is opt-in on a
  HYPRE-built NGSolve and falls back otherwise (the sign-changing ENZ system is
  hard for AMS). See [[Physics VI Optical Finite-Element Maxwell]] and
  [[Installation]].
- **DC permittivities** of high-k oxides carry DFPT model uncertainty; measured
  film values are preferred. See [[Physics II Semiconductor Electrostatics]].
- **Some advanced features are forward-looking** in the default builders (e.g.
  multi-layer-crossing `Feature`s, bipolar multi-semiconductor heterostacks, the
  in-Newton density-gradient hard wall).

## Roadmap

The active forward plan is **silicon-photonics integration (B1–B3)**:
[`docs/roadmap_v0.5_integration_photonics.md`](https://github.com/travaj24/DynaMeta/blob/main/docs/roadmap_v0.5_integration_photonics.md).

Completed phases, kept as records:

- [`docs/roadmap_v0.3_modulation.md`](https://github.com/travaj24/DynaMeta/blob/main/docs/roadmap_v0.3_modulation.md)
  — the modulation-mechanism family.
- [`docs/physics_depth_roadmap.md`](https://github.com/travaj24/DynaMeta/blob/main/docs/physics_depth_roadmap.md)
  — the deep-physics extensions.
- [`docs/reliability_roadmap.md`](https://github.com/travaj24/DynaMeta/blob/main/docs/reliability_roadmap.md)
  — the reliability axis.
- [`docs/roadmap_phase5_stretch.md`](https://github.com/travaj24/DynaMeta/blob/main/docs/roadmap_phase5_stretch.md)
  — the stretch goals.
- The independent audits: [`docs/audit/`](https://github.com/travaj24/DynaMeta/tree/main/docs/audit).

## Testing

```bash
python -m pytest tests/            # fast CI gate (numpy/scipy only)
python -m validation.run_all       # full solver-backed suite ([solvers] extra)
```

See [[Validation and Accuracy]] for what each file proves.

## Project links

- **Source:** https://github.com/travaj24/DynaMeta
- **Issues:** https://github.com/travaj24/DynaMeta/issues
- **License:** Apache-2.0

## See also

- [[Validation and Accuracy]] — the oracle index.
- [[Home]] — the chapter map.
- [[Architecture Overview]] — the design these limitations sit within.
