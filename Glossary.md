# Glossary and conceptual cheat-sheets

A one-page reference for the DynaMeta vocabulary and the decision trees for the
most common questions. For the full treatment of any term, follow the link.

## Decision cheat-sheets

**Which carrier solver?** (Stage 1 — see [[Guide Choosing a Carrier Solver]])

| If... | Use |
|---|---|
| Gated capacitor, no DC current (the usual case) | `physics="equilibrium"` |
| There is a current path / you want J–V | `physics="drift_diffusion"` |
| p–n junction, photodetector (electrons + holes) | `physics="bipolar_dd"` |
| The accumulation layer is ~1–2 nm; the dead layer matters | `SchrodingerPoissonCarrier` |

**Which optical backend?** (Stage 3 — see [[Guide Choosing an Optical Backend]])

| If... | Use |
|---|---|
| Laterally uniform / graded stack; need the exact oracle | **TMM** (`make_layered_tmm_solver`) |
| 2-D patterned periodic cell | **RCWA** (`make_lumenairy_rcwa_solver`) |
| 1-D lamellar, TM metal, or out-of-plane tensor ε | **PMM** (`make_lumenairy_pmm_solver`) |
| Arbitrary 3-D, conductive sheets, anisotropy | **FEM** (default `solve_fem`) |
| Broadband, nonlinear, magneto-optic, gain, or autodiff | **FDTD** (`make_fdtd_sweep_optical_solver`) |

**Which modulation mechanism?** (Stage 2 — see [[Physics IX Modulation Mechanisms]])

| Knob | Effect model |
|---|---|
| Carrier density $n$ | `DrudeOptical` (ENZ), `BursteinMossEdge` |
| Electric field $E$ | `PockelsEffect`, `KerrEffect`, `FranzKeldyshEffect`, `ElectroAbsorptionModel` (QCSE) |
| Temperature $T$ | `ThermoOpticModel`, `AnisotropicThermoOpticModel` |
| Magnetization | `MagnetoOpticModel`, `VectorMagnetoOpticModel` |
| Structural phase | `PCMModel` |
| Director orientation | `LiquidCrystalModel` |
| Fermi level (2-D sheet) | `graphene_sigma` / `sheet_rt` |

## Conventions, in one block

- **Time dependence:** $e^{-i\omega t}$. **Im(ε) > 0 = loss, Im(ε) < 0 = gain.**
- **Units:** SI everywhere. Carrier densities in **m⁻³**; the one nm exception is
  `wavelengths_nm` / `lambda_nm`.
- **Roles are derived from materials:** semiconductor iff a `TransportModel`,
  metal iff `is_metal=True`, else dielectric.
- **DC vs optical ε:** gate oxides carry `eps_static_dc` (large, drives the gate
  capacitance) separately from their optical ε.
- See [[Theory and Conventions]] for the complete statement.

## Term index

- **Accumulation / depletion** — the gate-induced increase / decrease of carrier
  density at the oxide interface. The accumulation layer's density profile is the
  Stage-1 output. See [[Physics II Semiconductor Electrostatics]].
- **Adjoint method** — obtaining the gradient of a figure of merit with respect to
  all design parameters from one extra (backward) solve; here, JAX reverse-mode
  autodiff of the FDTD engine. See [[Physics XIII Inverse Design and Topology Optimization]].
- **Aymerich-Humet F₁ᐟ₂** — the rational approximation to the Fermi-Dirac integral
  of order ½ used in place of DEVSIM's broken built-in. See
  [[Physics II Semiconductor Electrostatics]].
- **BDDC** — Balancing Domain Decomposition by Constraints, the default FEM
  preconditioner, robust in the ENZ regime. See [[Physics VI Optical Finite-Element Maxwell]].
- **Bloch-Floquet boundary** — the periodic boundary condition with a phase set by
  the in-plane wavevector; how one unit cell stands in for an infinite array. See
  [[Physics VI Optical Finite-Element Maxwell]].
- **BenDaniel-Duke** — the position-dependent-mass Schrödinger operator used in the
  quantum solvers. See [[Physics IV Quantum Carrier Models]].
- **Bridge** — the solver-agnostic spine (`assemble_eps` + lift + alignment) that
  maps the carrier field to the optical permittivity. See
  [[Physics V The Drude Bridge]], [[Architecture Overview]].
- **CarrierField** — the Stage-1 output: spatial maps of electron density and
  potential. See [[Function Reference Core Bridge and Backend]].
- **CFL condition** — the FDTD time-step stability bound; the numerical wave must
  not outrun one grid cell per step. See [[Physics VII The FDTD Engine]].
- **CPML** — convolutional perfectly-matched layer, the FDTD absorbing boundary.
  See [[Physics VII The FDTD Engine]].
- **Drude model** — the free-carrier permittivity
  $\varepsilon = \varepsilon_\infty - \omega_p^2/(\omega^2 + i\omega\gamma)$. See
  [[Physics V The Drude Bridge]].
- **EffectModel** — the interface that maps a field bundle to a permittivity; the
  general Stage-2 mechanism. See [[Physics IX Modulation Mechanisms]].
- **ENZ (epsilon-near-zero)** — the wavelength where Re(ε) crosses zero; the regime
  of huge field enhancement and sensitivity that makes ITO modulators work. See
  [[Physics V The Drude Bridge]].
- **Fermi-Dirac (degenerate)** — the carrier statistics required for ITO, where the
  Fermi level sits well inside the conduction band. See
  [[Physics II Semiconductor Electrostatics]].
- **Freedericksz transition** — the threshold voltage above which a liquid-crystal
  director tilts; thickness-independent. See
  [[Physics XI Liquid-Crystal and Magnetization Dynamics]].
- **Gap-plasmon resonator** — the patch-over-mirror optical cavity whose resonance
  the device tunes. See [[Physics I The Tunable Metasurface Modulator]].
- **Generalized Einstein factor** — the degeneracy correction $g(n) > 1$ to the
  diffusion-mobility relation. See [[Physics II Semiconductor Electrostatics]].
- **HCurl / Nédélec elements** — edge finite elements that enforce tangential-E
  continuity (and only that), the correct basis for vector Maxwell. See
  [[Physics VI Optical Finite-Element Maxwell]].
- **Kane nonparabolicity** — the band-curvature correction making the effective
  mass rise with energy/density. See [[Physics II Semiconductor Electrostatics]],
  [[Physics V The Drude Bridge]].
- **Kirchhoff transform** — a change of variable that linearises the
  temperature-dependent heat equation. See [[Physics X Thermal and Electro-Thermal Physics]].
- **Kramers-Kronig** — the causality relation linking an absorption change to the
  accompanying index change; used by every electro-absorption effect. See
  [[Physics IX Modulation Mechanisms]].
- **Lift (carrier-field)** — the 2-D → 3-D reconstruction of the carrier density
  (`IdentityLift` / `ExtrudeLift` / `SeparableXYLift`). See
  [[Physics V The Drude Bridge]].
- **LLG** — the Landau-Lifshitz-Gilbert magnetization equation (precession +
  damping). See [[Physics XI Liquid-Crystal and Magnetization Dynamics]].
- **MTTF / FIT** — mean time to failure / failures-in-10⁹-hours, the reliability
  outputs. See [[Physics XV Reliability Physics]].
- **OpticalResult** — the Stage-3 output: `r`, `R`, `phase_deg`, `t`, `T`, `A`,
  `A_independent`, … See [[Function Reference Optical FEM and Layered Solvers]].
- **PML / UPML** — perfectly-matched layer; the explicit UPML path is used for
  tensor ε. See [[Physics VI Optical Finite-Element Maxwell]].
- **PMM** — the polynomial modal method; no Fourier-factorization floor, the RCWA
  convergence referee. See [[Physics VIII RCWA PMM and TMM Backends]].
- **RCWA** — Rigorous Coupled-Wave Analysis (the Fourier modal method). See
  [[Physics VIII RCWA PMM and TMM Backends]].
- **Scharfetter-Gummel** — the exact-on-each-edge discretization of the
  drift-diffusion current; stable when drift dominates. See
  [[Physics III Drift-Diffusion Transport]].
- **Schrödinger-Poisson** — the self-consistent quantum carrier solver (sub-bands,
  dead layer). See [[Physics IV Quantum Carrier Models]].
- **TMM** — the coherent transfer-matrix method; exact for planar stacks, the
  validation oracle. See [[Physics VIII RCWA PMM and TMM Backends]].
- **Two-temperature model** — separate electron and lattice temperatures for
  ultrafast absorption. See [[Physics X Thermal and Electro-Thermal Physics]].

## See also

- [[Theory and Conventions]] — the canonical convention reference.
- [[Function Reference]] — the API index.
- [[Home]] — the chapter map.
