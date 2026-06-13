# Validation and Accuracy

DynaMeta is validated by a house rule: **every physics model is pinned to an
independent oracle** — an analytic limit, a closed-form solution, a reference
library (`tmm`, `grcwa`), or a published model — and the agreement is asserted, not
eyeballed. This page is the index of those validations and the accuracy you can
expect from each subsystem.

## The two test tiers

DynaMeta separates a fast, dependency-light gate from the heavy solver-backed
suite:

- **`tests/`** (~53 files) — the fast CI gate. NumPy/SciPy only: the data model,
  the dielectric database, Schrödinger-Poisson, the constitutive maps, and the
  solver-free bridge spine. Runs in seconds on a fresh checkout with no DEVSIM or
  NGSolve. `python -m pytest tests/`.
- **`validation/`** (~162 files) — the solver-backed physics. Each script ends
  with `raise SystemExit(0 if ok else 1)`, so `python -m validation.run_all` runs
  and gates the whole set by exit code. Needs the `[solvers]` extra
  (DEVSIM / NGSolve / gmsh); budget tens of minutes.

The flagship end-to-end run is [`examples/park_2021.py`](https://github.com/travaj24/DynaMeta/blob/main/examples/park_2021.py)
— the validated Park 2021 ITO modulator (see [[Tutorial The Park 2021 Modulator]]).

## The oracle, by stage

### Stage 1 — carriers ([[Physics II Semiconductor Electrostatics]], [[Physics III Drift-Diffusion Transport]], [[Physics IV Quantum Carrier Models]])

| What | Oracle | File |
|---|---|---|
| FEM electrostatics under a uniform gate | reduces exactly to the analytic series-capacitor field | `electrostatics_fem.py` |
| Degenerate ITO MOS-cap C–V | Halen-Pulfrey Fermi function (DEVSIM's built-in is broken at η ≳ 20) | `mos_cap_1d.py` |
| Drift-diffusion at zero current | matches the equilibrium Poisson profile to ~10⁻⁴; gate charge matches analytic C–V | `gated_dd.py` |
| Gummel vs Newton | machine-precision agreement; analytic ohmic limit σEL = V | `gummel_vs_newton.py` |
| Bipolar diode | Shockley diode equation; depletion-capacitance $C_j = \varepsilon A/W$ | `bipolar_diode.py`, `ac_diode.py` |
| 3-D equilibrium | series-cap to ~10⁻⁸, lateral invariance ~10⁻¹³, Gauss to ~12 % | `carriers_3d.py` |
| 3-D drift-diffusion | sign-correct accumulation; ~0.8 % to the 3-D equilibrium solve | `carriers_3d_dd.py` |
| Schrödinger-Poisson | infinite-square-well and triangular-well (Airy) sub-bands; flat-band $n_\text{bg}$ recovery | (eigensolve) |
| Density-gradient dead layer | vs the full Schrödinger-Poisson profile | `density_gradient_dead_layer.py` |
| Generalized-Einstein g-factor | numerically-integrated $\mathcal{F}_{1/2}/\mathcal{F}_{-1/2}$ | `tests/test_carriers_gfactor.py` |

### Stage 2 — bridge and effects ([[Physics V The Drude Bridge]], [[Physics IX Modulation Mechanisms]])

| What | Oracle | File |
|---|---|---|
| ITO Drude fit | Park 2021 Fig. S2 complex-permittivity data | (`fit_drude_params`) |
| Pockels phase modulator | analytic half-wave voltage $V_\pi L$ | `pockels_phase_modulator.py` |
| QCSE small-field shift | infinite-well 2nd-order Stark coefficient | `qcse_electroabsorption.py` |
| Magneto-optic | circular-eigenmode Faraday rotation; FEM R/T within ~2 % | `magneto_optic_faraday.py` |
| Liquid crystal | analytic $n_\text{eff}(\theta)$; diagonal + tilted FEM | `lc_uniaxial_fem.py`, `lc_tilted_fem.py` |
| Graphene σ | Falkovsky-Varlamov finite-T Kubo (exact sinh/cosh form) | (`graphene_sigma`) |
| Kramers-Kronig | bit-identical to the explicit loop (~10⁻¹⁷) | (`kramers_kronig_dn`) |
| Bring-your-own carrier solver | analytic Thomas-Fermi layer drives Drude through ENZ, no DEVSIM | `byo_carrier_solver.py` |

### Stage 3 — optics ([[Physics VI Optical Finite-Element Maxwell]], [[Physics VII The FDTD Engine]], [[Physics VIII RCWA PMM and TMM Backends]])

The **coherent TMM is the primary oracle**: it is exact for 1-D stacks, and every
other backend (FEM, FDTD, RCWA, PMM) is cross-checked against it on
laterally-uniform cells, plus against the `tmm` and `grcwa` libraries.

| What | Oracle | File |
|---|---|---|
| FEM vs TMM (uniform / graded) | coherent TMM | (built-in) |
| FEM oblique | `tmm` s/p; documents PML degradation (1 % @30°, 3 % @45°, 17 % @60°) | `oblique_vs_tmm.py` |
| FEM tensor-ε assembly | exact to ~10⁻¹⁶ (isolates the PML as the only tensor error) | `docs/ngsolve_offdiag_check.py` |
| FEM graphene sheet BC | analytic Fresnel sheet reflection | `graphene_sheet_fem.py` |
| FDTD vs TMM | byte-identical R/T on a uniform stack; lossless ⇒ R + T = 1 | `fdtd_2d_reduces.py` |
| FDTD magneto-optic | per-pol TMM + circular-eigenmode Faraday | `fdtd_mo_vs_tmm.py` |
| FDTD backends | numba/cupy/jax byte-exact vs numpy (≤ 10⁻¹²) | `fdtd_2d_autodiff.py`, `fdtd_gpu_nonlinear.py` |
| FDTD autodiff gradient | central finite differences (< 10⁻³) | `fdtd_2d_autodiff.py` |
| RCWA/PMM bridges | TMM 0-order r/R/T; round-trip translate fidelity | `lumenairy_pmm_bridge.py`, `lumenairy_translate.py` |

### Thermal, dynamics, gain ([[Physics X Thermal and Electro-Thermal Physics]], [[Physics XII Optical Gain and Lasing]], [[Physics XIV Transient and Small-Signal Dynamics]])

| What | Oracle | File |
|---|---|---|
| Thermal FEM | reduces to the analytic series-resistance temperature when Q = 0 | (built-in) |
| Two-temperature FEM | reduces to the lumped TTM ODE in the insulated limit | (built-in) |
| Kirchhoff transform | byte-identical to the linear solver when k is constant | (built-in) |
| Electro-thermal Picard | energy balance (Joule in = sink outflux) | `electrothermal_reliability.py` |
| Transient → DC | settles to the independent DC solution (~10⁻⁶) | `transient_diode.py` |
| ssac capacitance | analytic parallel-plate / depletion $C$ | `ac_capacitance.py` |
| Lasing cavity | five gates incl. the standing-wave clamp $u = 3$ at $r = 3$ | `fdtd_lasing_cavity.py` |
| LC / LLG dynamics | analytic Freedericksz $V_\text{th}$, relaxation $\tau = \gamma d^2/K\pi^2$, Larmor frequency, Stoner-Wohlfarth $H_K/2$ | `reconfigurable_modulators.py`, `tests/test_lc_director.py` |

### Reliability ([[Physics XV Reliability Physics]])

Each of the ten mechanisms is checked against its canonical reference or an
analytic limit — Black (1969) and Blech (1976) for electromigration, Deal-Grove
(1965) for oxidation, the closed-form CW thermal-runaway $I_\text{crit}$ for LIDT,
the semi-infinite error-function profile for stress migration, and Monte-Carlo
competing-risks + Weibull order statistics for the MTTF aggregation. See
`validation/reliability_*.py`.

## What "accurate" means here, and the known caveats

- **Oblique FEM above ~45°** is qualitative — the fixed-α PML creates energy at
  60° (R + T ≈ 1.17, report-only). The $|A - A_\text{independent}|$ diagnostic
  flags it. See [[Guide Oblique and Conical Incidence]].
- **`A = 1 − R − T` is a closure, not a measurement.** Trust the energy budget
  only when it agrees with the independent volumetric `A_independent`. See
  [[Theory and Conventions]] §9.
- **DC permittivities of high-k oxides** carry ~10–30 % model uncertainty;
  measured film values supersede the DFPT databases. See
  [[Physics II Semiconductor Electrostatics]] §5.
- **The peripheral ITO ground** is a modelling approximation that over-pins the
  ITO potential.
- **The separable lift** assumes a c4v device on a square cell with a single-sign
  lateral profile; it raises otherwise rather than producing a wrong answer.

## See also

- [[Status and Roadmap]] — the version, what is shipped, and the forward plan.
- [[Theory and Conventions]] — the convention rules these validations enforce.
- [[Tutorial The Park 2021 Modulator]] — the validated end-to-end device.
