# Theory and Conventions

This page is the single source of truth for the conventions DynaMeta follows.
When a result looks "off by a sign", "off by a factor of a million", or "the
wrong dielectric", this is the first page to check. Every downstream chapter
links back here rather than restating the rules.

---

## 1. Time-harmonic sign convention: `exp(-i ω t)`

Every complex field, permittivity, susceptibility, and surface conductivity in
DynaMeta assumes the time-harmonic dependence

$$E(\mathbf{r}, t) = \mathrm{Re}\big\{ E(\mathbf{r})\, e^{-i \omega t} \big\}.$$

This is the **physics / optics** convention. The single most consequential rule
that follows is the sign of the imaginary part of the permittivity:

> **Im(ε) > 0 ⇒ loss (absorption). Im(ε) < 0 ⇒ gain.**

A passive material always has Im(ε) ≥ 0. A Drude metal in this convention is

$$\varepsilon(\omega) = \varepsilon_\infty - \frac{\omega_p^2}{\omega^2 + i\,\omega\,\gamma},$$

with a **+i γ** in the denominator, giving Im(ε) > 0 for γ > 0. The library
enforces this actively: `DrudeOptical.eps` raises if you hand it a negative
damping, `ComposedEffect.eps` warns if a composed permittivity develops a
negative imaginary eigenvalue, and the TMM oracle raises `ValueError` if a
passive stack produces R < 0, T < 0, or A < 0 (the classic symptom of a buried
gain layer). An optical-gain medium (see [[Physics XII Optical Gain and Lasing]])
deliberately sits on the Im(ε) < 0 side, and the same convention makes that
sign meaningful rather than accidental.

**If you import a permittivity or field generated under `exp(+iωt)`,
conjugate it first.** The bridge will not do this for you — in fact it actively
*checks* the time convention (see §7).

---

## 2. Units: SI throughout (and the cm⁻³ trap)

Everything is **SI**: metres, seconds, kelvin, volts, amperes. There are no
nm / micron / cm shortcuts in the physics layer.

| Quantity | Field-name suffix | Unit |
|---|---|---|
| Length (thickness, period, position) | `_m` | metres |
| Carrier / dopant density | `_m3` | **m⁻³** |
| Mobility | `_m2Vs` | m²/(V·s) |
| Electric field | `_V_m` / `_Vm` | V/m |
| Temperature | `_K` | kelvin |
| Time, lifetime | `_s` | seconds |
| Angular frequency (plasma, damping) | `_rad_s` | rad/s |
| Effective mass | `_kg` | kilograms |
| Current density | `_A_m2` | A/m² |
| Energy (band gap, Fermi level) | `_eV` or `_J` | as named |

The single, deliberate exception is the **sweep / results API**, where
wavelengths are given in nanometres: `Sweep(wavelengths_nm=[1300, 1500])`,
`SweepRow.lambda_nm`. Everything else — including the `lambda_m` argument to the
solver internals — is metres.

> **The cm⁻³ trap.** Almost every number in the semiconductor literature is in
> CGS (cm⁻³, cm²/V·s, V/cm, cm⁻¹). DynaMeta is SI. The conversions that bite:
>
> | Literature value | DynaMeta value |
> |---|---|
> | n = 4.0 × 10²⁰ cm⁻³ | `n_bg_m3 = 4.0e26` |
> | μ = 30 cm²/V·s | `mobility_m2Vs = 30e-4` |
> | Chynoweth aₙ = 7.03 × 10⁵ cm⁻¹ | `7.03e7` m⁻¹ |
> | Threshold field bₙ = 1.231 × 10⁶ V/cm | `1.231e8` V/m |
>
> A factor of 10⁶ in a density or 10⁴ in a mobility is the most common
> first-time error.

---

## 3. Materials carry physics roles; geometry does not

DynaMeta deliberately separates *what a region is made of* from *what physics it
participates in*. The geometry objects (`Layer`, `Inclusion`, `Electrode`) only
ever name a material by string. The physics **role** is then derived, per
material, from the `MaterialRegistry`:

```python
Design.material_role(name)  # -> "metal" | "semiconductor" | "dielectric"
```

- A material is a **semiconductor** iff it carries a `TransportModel`
  (`material.is_semiconductor` is `True`). Stage 1 attaches Poisson /
  drift-diffusion physics to it.
- A material is a **metal** iff `is_metal=True`. Stage 1 treats it as an inert
  electrode; Stage 3 sees its (usually negative-real) optical permittivity.
- Everything else is a **dielectric**. Stage 1 attaches the source-free Poisson
  equation; Stage 3 sees its optical permittivity.

This means a single `Layer` can host regions of mixed role — an ITO background
(semiconductor) carrying a gold inclusion (metal) — and the solvers resolve the
role at build time by querying the registry. There is no `role=` field anywhere
in the geometry. See [[The Declarative Data Model]].

---

## 4. The DC-vs-optical permittivity split

A gate dielectric has **two** permittivities, and DynaMeta keeps them separate
because they differ by a factor of several and feed different stages:

- The **optical** permittivity (electronic polarisability only) lives in the
  material's `OpticalModel` and feeds Stage 2/3. For HfO₂ this is ≈ 4 (n ≈ 2).
- The **DC / static** permittivity (electronic **+** ionic/lattice
  polarisation) feeds the Stage-1 Poisson solve, because the gate-stack
  *capacitance* — and hence the accumulated carrier density — is set by the
  low-frequency value. For an HfO₂ ALD film this is ≈ 18.

Set the DC value with `eps_static_dc` on a dielectric `Material`, or with
`eps_static` on a semiconductor's `TransportModel`:

```python
Material("HfO2", ConstantOptical(4.0 + 0j), eps_static_dc=18.0)   # optical 4, DC 18
```

If you leave `eps_static_dc` unset on a gate oxide, Stage 1 falls back to the
optical value and prints a loud warning — for a high-k gate stack that single mistake
under-predicts the accumulation by **~4×**. The full measured-vs-DFPT story, and
the `DielectricDB` that sources these values with provenance, is in
[[Physics II Semiconductor Electrostatics]] and `docs/dielectrics.md`.

---

## 5. The three effective masses

In a nonparabolic conductor like ITO, three *different* effective masses appear,
and conflating any two silently produces wrong results. They coincide only in a
perfectly parabolic band.

| Mass | Lives in | Governs | Symbol here |
|---|---|---|---|
| **DOS mass** | `TransportModel.dos_mass_kg_of_n_m3` | The conduction-band density of states $N_c$, the Fermi level, the carrier density in Stage 1 | $m^*_\text{dos}$ |
| **Optical (conductivity) mass** | `DrudeOptical.m_opt_kg` / `KaneOpticalMass` | The plasma frequency $\omega_p^2 = nq^2/(\varepsilon_0 m_\text{opt})$ in Stage 2/3 | $m_\text{opt}$ |
| **DC conductivity mass** | `ScatteringModel.m_cond_kg` | The mobility in the τ → μ link | $m_\text{cond}$ |

The reference ITO model, for example, uses a Kane non-parabolic DOS mass
($m^*_\text{dos}(n)$, heavier) for Stage 1 and a lighter constant optical mass
($0.225\,m_e$) for the Drude response. See [[Physics V The Drude Bridge]].

---

## 6. Coordinates, grids, and the eps storage axis order

- **Geometry frame.** The unit cell spans `[0, period_x] × [0, period_y]` with
  origin at (0, 0); the cell centre is `(period_x/2, period_y/2)`. The stack
  grows in **+z**, with the bottom of the bottommost layer at z = 0. Layers are
  ordered **bottom-to-top** in `Stack.layers`. The superstrate sits above (+z),
  the substrate below.
- **Carrier solve frame.** The default 2-D DEVSIM solve is an `(x, z)`
  cross-section. The 3-D solve uses `(x, y, z)` with z through-stack.
- **`EpsField.values_zyx` axis order.** A gridded permittivity is stored in
  `(Nz, Ny, Nx)` order — the order NGSolve's `VoxelCoefficient` expects.
  *However*, the `eps_grid` contract that an `NToEpsMap` must satisfy returns
  `(Nx, Ny, Nz)` (or `(Nx, Ny, Nz, 3, 3)` for a tensor); the bridge transposes
  to NGSolve storage internally. Returning a pre-transposed array silently
  misplaces the permittivity. See [[Physics V The Drude Bridge]].
- **Internal mesh units.** The NGSolve and gmsh geometry kernels are built in
  **nanometres** (coordinate = metres × 10⁹) for numerical conditioning; this is
  an internal detail handled by `UnitScale` / `NM` and never leaks into the
  public API.

---

## 7. The time-convention lock in the bridge

`core.bridge.assemble_eps` — the function that turns a `CarrierField` into a
per-region `EpsField` map — checks `field.time_convention == "exp(-iwt)"` and
**raises** on a mismatch. This is deliberate: the library and the NGSolve PML
both assume `exp(-iωt)`, and a silently-flipped sign inverts Im(ε) everywhere,
turning every absorber into a gain medium. If you synthesise a `CarrierField`
from an external solver under the opposite convention, conjugate all
permittivities before handing them across.

---

## 8. The incidence / polarization convention

The optical solvers take incidence parameters on `OpticalSpec`:

- `polarization`: `"y"` is **s-polarization** (E perpendicular to the plane of
  incidence), `"p"` is **p-polarization / TM** (E in the x–z plane), and `"x"`
  is E along x — valid **only** at normal incidence (it is not transverse at an
  angle, and the constructor forbids it for oblique/conical).
- `incidence_angle_deg` (polar θ) and `azimuth_deg` (conical φ). Oblique
  incidence requires a **vacuum superstrate** (`n_super = 1`) and is capped at
  |θ| ≤ 60°; the fixed-α PML is angle-aware only up to ~30–45° (see
  [Guide Oblique and Incidence](Guide-Oblique-and-Conical-Incidence) and
  [[Physics VI Optical Finite-Element Maxwell]]).

The in-plane Bloch wavevector for the periodic cell is set from the vacuum
dispersion $k_x = k_0 \sin\theta\cos\phi$, $k_y = k_0 \sin\theta\sin\phi$.

---

## 9. The absorption budget: `A` vs `A_independent`

Every `OpticalResult` reports absorption two ways, and the difference between
them is a genuine numerical diagnostic, **not** a redundancy:

- `A = 1 − R − T` is the **energy-budget closure** — it is *tautologically*
  one minus reflectance minus transmittance. It tells you nothing on its own.
- `A_independent` is the **independently measured volumetric loss integral**
  $\frac{k_0}{\cos\theta \cdot A_\text{cell}} \int_V \mathrm{Im}(\varepsilon)\,|\mathbf{E}|^2\, dV$
  over the physical (non-PML) domain.

A small `|A − A_independent|` confirms the R/T extraction and the field are
self-consistent; a large gap (the solvers warn above 5×10⁻²) flags an
undecayed diffraction order, a PML leak, or an extraction error. The
report-only "energy creation" R + T > 1 seen at 60° oblique incidence is exactly
this diagnostic firing.

---

## 10. What is *not* assumed

- **No Boltzmann approximation** for the gate carriers. ITO at its background
  density is strongly degenerate (reduced Fermi level η ≈ 22); the library uses
  full Fermi-Dirac statistics via the Aymerich-Humet F₁ᐟ₂ approximation
  precisely because Boltzmann would under-count the charge by orders of
  magnitude. See [[Physics II Semiconductor Electrostatics]].
- **No paraxial / scalar approximation** in the optics. The FEM and FDTD engines
  solve the full vector Maxwell equations; RCWA/PMM are rigorous modal methods.
- **No silent failure.** The house style is to raise or warn loudly rather than
  return a plausible-but-wrong number: missing `eps_static_dc`, an out-of-range
  tabulated wavelength, an uncovered mesh region, a sign-changing lateral
  carrier profile fed to a separable lift, a non-vacuum superstrate at angle —
  all raise or warn. If a DynaMeta run is silent, it means the preconditions
  held.

---

## See also

- [[Glossary]] — the same conventions in one block, plus the vocabulary index.
- [[Architecture Overview]] — how the three stages and the bridge fit together.
- [[The Declarative Data Model]] — the geometry/material objects these
  conventions live on.
