# DynaMeta

**DynaMeta** (import `dynameta`) is a declarative **multi-physics simulation
library for tunable metasurface optical modulators**. It chains semiconductor
carrier transport, free-carrier and field-driven permittivity models, and
full-wave electromagnetic solvers into a single workflow: you *declare* a device
— a periodic unit cell, a vertical material stack, a set of electrodes — and a
*sweep* over bias voltage and wavelength, and DynaMeta returns the complex
reflection, transmission, and absorption of the device at every operating point.

It is built around one organising idea: **the optical response of a modulator
is a downstream consequence of where its charge sits.** Apply a gate voltage,
the carriers redistribute, the permittivity follows, and the metasurface tunes.
DynaMeta makes each link in that chain a swappable, individually-validated
solver.

## What problem does it solve?

A tunable metasurface modulator (the canonical example is the Park 2021 ITO
nanopatch reflector) is genuinely *multi-physics*: a single number — the
reflectance at 1550 nm under +2 V — depends on a semiconductor electrostatics
problem (how many carriers accumulate at the gate), a condensed-matter problem
(how those carriers change the dielectric function through the Drude/ENZ
response), and a full-wave electromagnetics problem (how the patterned cell
scatters light given that dielectric map). DynaMeta solves all three, in order,
and hands the coupling between them — the part that is easy to get subtly wrong —
to a validated, solver-agnostic **bridge**.

## The three-stage pipeline

```mermaid
graph LR
  D[Design + Sweep] --> S1
  subgraph S1[Stage 1 — Carriers]
    P[DEVSIM Poisson /<br/>drift-diffusion /<br/>Schrodinger-Poisson] --> CF[n, phi]
  end
  CF --> S2
  subgraph S2[Stage 2 — Permittivity bridge]
    DR[Drude / EffectModel<br/>n,E,T,state to eps] --> LF[carrier-field lift<br/>2D to 3D]
  end
  LF --> S3
  subgraph S3[Stage 3 — Optics]
    OPT[FEM / FDTD / RCWA /<br/>PMM / TMM] --> R[r, R, T, A]
  end
```

1. **Stage 1 — DC carriers.** A DEVSIM finite-volume solve of the gated device
   cross-section. The default `"equilibrium"` model is a single-variable
   nonlinear Poisson with a degenerate Fermi-Dirac electron density — the exact
   steady state of the gated capacitor. `"drift_diffusion"` adds the full
   Scharfetter-Gummel continuity solve; `SchrodingerPoissonCarrier` adds quantum
   confinement. See [[Physics II Semiconductor Electrostatics]] and
   [[Physics III Drift-Diffusion Transport]].

2. **Stage 2 — The permittivity bridge.** The carrier field `n(x, z, V)` is
   mapped to a complex permittivity `ε(x, z, V, λ)` through the
   density-dependent Drude model (or any of the field/state-driven
   `EffectModel`s), then *lifted* from the 2-D solve plane into the 3-D unit
   cell. See [[Physics V The Drude Bridge]] and [[Physics IX Modulation Mechanisms]].

3. **Stage 3 — Full-wave optics.** A periodic-cell electromagnetic solve reports
   the complex reflection coefficient `r` (plus optional transmission and
   absorption). Five interchangeable backends: 3-D finite-element Maxwell
   (NGSolve), time-domain FDTD, and the RCWA / PMM / TMM bridges. See
   [[Physics VI Optical Finite-Element Maxwell]] through
   [[Physics VIII RCWA PMM and TMM Backends]].

## Topic map

```mermaid
graph TD
  S[I want to...]
  S --> A{Predict R/T/A of<br/>a modulator vs bias?}
  S --> B{Model how carriers<br/>accumulate under a gate?}
  S --> C{Turn a control signal<br/>into an index change?}
  S --> E{Optimise / inverse-design<br/>a structure?}
  S --> F{Estimate device<br/>lifetime / reliability?}
  A -->|Run the pipeline| A1[Quickstart + Tutorial]
  B -->|Pick a carrier solver| B1[Physics II-IV + Guide]
  C -->|Pick a modulation effect| C1[Physics IX Modulation Mechanisms]
  E -->|Differentiable FDTD + adjoint| E1[Physics XIII Inverse Design]
  F -->|Arrhenius/Weibull post-processors| F1[Physics XV Reliability]
```

## Where to start

| If you want to... | Read |
|---|---|
| Install the library and its solver stack | [[Installation]] |
| Run your first pipeline in ~20 lines | [[Quickstart]] |
| Walk through a real end-to-end device | [[Tutorial The Park 2021 Modulator]] |
| Understand how the three stages fit together | [[Architecture Overview]] |
| Pin down the sign, unit, and convention rules | [[Theory and Conventions]] |
| Learn the `Design` / `Stack` / `Electrode` vocabulary | [[The Declarative Data Model]] |
| Read the physics chapters (textbook tour) | [[Physics I The Tunable Metasurface Modulator]] |
| Look up a specific function or class | [[Function Reference]] |
| Swap in your own carrier model or mesh | [[Pluggable Seams]] |
| See accuracy claims + validation oracles | [[Validation and Accuracy]] |
| Look up a term ("ENZ", "Scharfetter-Gummel", "Bloch") | [[Glossary]] |

## Tour: the fifteen physics chapters

The Physics chapters are a self-contained textbook on the physics DynaMeta
models. Read them in order for the full carrier-to-photon story; otherwise jump
to the chapter that names your problem. Every chapter keeps the full
mathematical rigour and adds the physical intuition — *most mathematics comes
from a simple idea*, and we try to state the simple idea first.

| Chapter | What it covers |
|---|---|
| [[Physics I The Tunable Metasurface Modulator]] | The device, the ENZ effect, and the carrier→permittivity→optics chain as a physical story |
| [[Physics II Semiconductor Electrostatics]] | Poisson's equation, Fermi-Dirac statistics, the Aymerich-Humet F₁ᐟ₂ approximation, Kane DOS mass, gate capacitance and accumulation |
| [[Physics III Drift-Diffusion Transport]] | Continuity, the Scharfetter-Gummel scheme, the degenerate diffusion enhancement, bipolar DD + SRH, mobility models, impact ionization |
| [[Physics IV Quantum Carrier Models]] | Schrödinger-Poisson (BenDaniel-Duke + Trellakis), subbands and the quantum dead layer, density-gradient corrections, the quantum-confined Stark effect |
| [[Physics V The Drude Bridge]] | The Drude free-carrier permittivity, epsilon-near-zero, plasma frequency, Matthiessen scattering, and the carrier-field lift |
| [[Physics VI Optical Finite-Element Maxwell]] | The curl-curl equation, HCurl/Nédélec elements, Bloch-Floquet boundaries, PML/UPML, BDDC/AMS, R/T/A extraction |
| [[Physics VII The FDTD Engine]] | The Yee grid, leapfrog updates, CFL stability, convolutional PML, broadband spectra from one run, oblique Bloch, magneto-optic and nonlinear media |
| [[Physics VIII RCWA PMM and TMM Backends]] | The Fourier modal method, the polynomial modal method, the transfer-matrix oracle, and the Lumenairy bridge |
| [[Physics IX Modulation Mechanisms]] | Pockels/Kerr/Franz-Keldysh, QCSE, thermo-optic, magneto-optic, phase-change/LC/graphene, Burstein-Moss, intersubband, and the EffectModel algebra |
| [[Physics X Thermal and Electro-Thermal Physics]] | The heat equation, thermal FEM (steady/transient), the two-temperature model, the Kirchhoff transform, electro-thermal Picard coupling |
| [[Physics XI Liquid-Crystal and Magnetization Dynamics]] | Frank-Oseen elasticity, the Freedericksz transition, Ericksen-Leslie dynamics, and Landau-Lifshitz-Gilbert magnetization |
| [[Physics XII Optical Gain and Lasing]] | Four-level rate equations, small-signal gain, cavity threshold, the standing-wave lasing clamp, relaxation oscillations |
| [[Physics XIII Inverse Design and Topology Optimization]] | The adjoint method and JAX autodiff, density filtering and projection, β-continuation |
| [[Physics XIV Transient and Small-Signal Dynamics]] | Transient carrier dynamics, small-signal AC admittance, transient optics, JMAK/CNT switching kinetics |
| [[Physics XV Reliability Physics]] | Arrhenius activation, Weibull statistics, acceleration factors, and ten device-degradation mechanisms |

## Conventions in one breath

- Time dependence: `exp(-i ω t)` throughout. **Im(ε) > 0 means loss; Im(ε) < 0 means gain.**
- Units: **SI everywhere** — metres, seconds, kelvin, volts. Carrier densities in **m⁻³** (not cm⁻³). The one exception is `wavelengths_nm` / `lambda_nm` in the sweep API.
- A material's *physics role* is **derived from the material**, never set on the geometry: a material is a semiconductor iff it carries a `TransportModel`, a metal iff `is_metal=True`, otherwise a dielectric.
- Gate dielectrics carry **both** an optical permittivity and a separate **DC** permittivity (`eps_static_dc`); the DC value drives gate accumulation and is usually much larger (HfO₂ ≈ 18 DC vs ≈ 4 optical).

The full statement of conventions — including the three distinct effective
masses, the eps storage axis order, and the time-convention lock in the bridge —
is in [[Theory and Conventions]].

## Project links

- **Source:** https://github.com/travaj24/DynaMeta
- **Issues:** https://github.com/travaj24/DynaMeta/issues
- **License:** Apache-2.0
- **Reference design:** [`examples/park_2021.py`](https://github.com/travaj24/DynaMeta/blob/main/examples/park_2021.py)
