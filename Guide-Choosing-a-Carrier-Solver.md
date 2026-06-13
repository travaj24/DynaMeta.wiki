# Guide — Choosing a Carrier Solver

Stage 1 of the DynaMeta pipeline converts a gate voltage into a spatial carrier
density $n(x,y,z)$ and electrostatic potential $\phi(x,y,z)$ — the `CarrierField`
that Stage 2 turns into permittivity. There are four ways to run Stage 1. This
guide explains what each one does, when to use it, and the practical things that
go wrong.

> **Background physics.** Before reading further you may want [[Physics II
> Semiconductor Electrostatics]] (Fermi-Dirac statistics, Poisson, gate
> capacitance), [[Physics III Drift-Diffusion Transport]] (Scharfetter-Gummel,
> Newton vs Gummel, bipolar SRH), and [[Physics IV Quantum Carrier Models]]
> (sub-band quantisation, the dead layer, density-gradient). The sign conventions
> and SI unit system are pinned in [[Theory and Conventions]].

---

## Decision table

| Option | `physics=` / class | Variables solved | Cost | Use when |
|---|---|---|---|---|
| **Equilibrium** | `"equilibrium"` | $\phi$ only (n derived) | Lowest — single Newton solve | Gated capacitor, no DC current; the fast, exact default |
| **Drift-diffusion** | `"drift_diffusion"` | $\phi$, $n$ | ~2–3× equilibrium | A current path exists; you need J-V, sheet resistance, or contact currents |
| **Bipolar DD** | `"bipolar_dd"` | $\phi$, $n$, $p$ | ~4–5× equilibrium | p-n junction, photodetector, SRH recombination matters |
| **Schrödinger-Poisson** | `SchrodingerPoissonCarrier(...)` | 1-D eigenproblem per column | ~10–100× equilibrium | Accumulation layer is only 1-3 nm; dead-layer placement affects the optical result |

---

## Equilibrium

```python
from dynameta.materials.transport_model import TransportModel
import numpy as np

tm = TransportModel(
    n_bg_m3=4.0e26,          # ITO background density, m^-3 (NOT cm^-3)
    eps_static=9.5,           # static DC permittivity for Poisson
    dos_mass_kg_of_n_m3=lambda n: 0.35 * 9.109e-31 * np.ones_like(n),
    physics="equilibrium",    # the default; shown explicitly for clarity
)
```

**What it solves.** A single nonlinear Poisson equation with the electron density
supplied as a derived Fermi-Dirac node model (Aymerich-Humet F$_{1/2}$). There is
one Newton-iterated solution variable: `Potential`. The density follows from it;
no continuity equation is added.

**Why it is the exact default for a gated capacitor.** When both contacts sit at
the same Fermi level and no current path exists, the carriers simply arrange
themselves to flatten the electrochemical potential. The equilibrium profile is
the *exact steady state* of that device — not an approximation. Adding a
continuity equation under these conditions costs solver time for no physical
benefit and can introduce convergence noise.

**Trade-off.** Cannot model any device where current flows. If you short the gate
to the ground contact and ask "what is the drain current?", the equilibrium model
is wrong by construction. Use `"drift_diffusion"` instead.

---

## Drift-diffusion

```python
tm = TransportModel(
    n_bg_m3=4.0e26,
    eps_static=9.5,
    dos_mass_kg_of_n_m3=lambda n: 0.35 * 9.109e-31 * np.ones_like(n),
    physics="drift_diffusion",
    mobility_m2Vs_of_n_m3=lambda n: np.full_like(n, 30e-4),  # 30 cm^2/Vs in SI
    # optional velocity saturation:
    # field_dependent_mobility=True,
    # v_sat_ms=1.0e5,
)
```

**What it solves.** Poisson coupled to an electron continuity equation with
Scharfetter-Gummel edge currents (two Newton variables: `Potential` and
`Electrons`). The degeneracy-enhanced generalized-Einstein relation scales the
Bernoulli argument by $g(n)$, so diffusion is correct for degenerate ITO.

**When to use it.** Any device with a net current path: a lateral transport
measurement, a J-V sweep, a contact-resistance extraction. Also use it when you
want the gated-capacitor charge self-consistently with a finite source-drain
field.

**Newton vs Gummel.** The default `method="newton"` (coupled Newton) is the
proven path for gated degenerate accumulation. `method="gummel"` is validated
only for unipolar ohmic transport; on a gated ITO structure it can limit-cycle.
Unless you have a specific reason to use Gummel, leave the default.

**Trade-off.** Requires a mobility. For silicon the Masetti impurity-dependent
model applies; for ITO, supply a constant or a density-callable. The Caughey-
Thomas saturation flag (`field_dependent_mobility=True`) also requires `v_sat_ms`
in m/s.

---

## Bipolar drift-diffusion

```python
tm = TransportModel(
    n_bg_m3=1.0e22,          # lightly doped n-side, m^-3
    eps_static=11.7,          # silicon
    dos_mass_kg_of_n_m3=lambda n: 1.08 * 9.109e-31 * np.ones_like(n),
    physics="bipolar_dd",
    mobility_m2Vs_of_n_m3=lambda n: np.full_like(n, 0.1350),   # m^2/Vs
    hole_mobility_m2Vs_of_n_m3=lambda n: np.full_like(n, 0.0480),
    n_i_m3=1.0e16,            # silicon intrinsic density, m^-3
    tau_srh_s=1.0e-6,
    acceptor=False,           # n-type; set True for p-type region
)
```

**What it solves.** Three Newton variables ($\phi$, $n$, $p$) with two
Scharfetter-Gummel continuity equations coupled through Shockley-Read-Hall
recombination $U_\mathrm{SRH}$ and the bipolar Poisson charge $-q(p - n + N_D)$.

**When to use it.** A real p-n junction (photodetector, diode, solar cell). The
`bipolar_dd` path is mandatory if minority-carrier injection, junction
recombination, or the built-in potential matter. For an in-region abrupt junction
pass `net_doping_expr` as a signed DEVSIM expression (e.g.
`"ifelse(x < 1.5e-7, -1.0e24, 1.0e24)"`).

**Recommended convergence recipe.** Seed from charge-neutral equilibrium, run a
coupled zero-bias Newton, then ramp the bias in steps of $\le 0.05$ V. Large
initial steps on a p-n junction diverge.

**Trade-off.** `hole_mobility_m2Vs_of_n_m3`, `n_i_m3`, and `tau_srh_s` are all
required; omitting any raises `ValueError` at construction. The SRH recombination
rate is quantitative only for low-injection; the model does not include Auger or
radiative recombination.

---

## SchrodingerPoissonCarrier

```python
from dynameta.carriers.sp_carrier import SchrodingerPoissonCarrier

carrier_solver = SchrodingerPoissonCarrier(
    semi_thk_m=12e-9,          # ITO film thickness
    n_bg_m3=4.0e26,            # m^-3 (NOT cm^-3)
    m_eff_kg=0.35 * 9.109e-31, # parabolic effective mass for the SP solve
    eps_static=9.5,
    T_K=300.0,
    nz=601,                    # z-grid points (more = slower but smoother)
    n_states=80,               # sub-band count to retain (slab mode: keep all)
    oxide_thk_m=10e-9,         # supply for calibrated Vg→ψ_s map
    eps_oxide=18.0,            # HfO2 static DC (amorphous ALD value)
    neumann_body=False,        # True removes ~0.4 nm body-side artifact
)
# Pass as carrier_solver= to the builder instead of a TransportModel:
# builder = LayeredDevsimBuilder(..., carrier_solver=carrier_solver)
```

**What it solves.** The BenDaniel-Duke Schrödinger equation coupled to 1-D
Poisson, iterated to self-consistency with Trellakis predictor-corrector
stabilisation. Each sub-band contributes a 2-D degenerate sheet density; the
result is a quantum charge profile $n(z)$ with the peak displaced ~1 nm from the
oxide interface — the quantum dead layer that the classical solver places exactly
at the wall.

**When to use it.** When the accumulation layer is only 1–3 nm thick and the
exact axial placement of the ENZ sheet relative to the optical-mode field matters
for your result. For a 5 nm ITO film the dead-layer shift is a large fractional
correction to the carrier profile.

**How it plugs in.** `SchrodingerPoissonCarrier` implements the `CarrierSolver`
protocol (`regions()` + `solve(bias)`). Pass it as `carrier_solver=` to the
builder; it replaces the DEVSIM Stage-1 entirely and emits a
`CarrierField(ndim=3)` that the bridge consumes without a FieldLift step.

**Known limitations (audit SP-3/SP-4).** The self-consistent solve is parabolic
($m^*$ constant through the Newton). Kane nonparabolicity is available only as a
post-hoc re-fill of the converged potential; do not treat accumulation magnitudes
as nonparabolic-accurate for ITO at $n > 10^{26}$ m⁻³. The body boundary is a
Dirichlet hard wall, which inserts a ~0.4 nm unphysical depletion at $z=0$; set
`neumann_body=True` to remove it if the body-side profile matters. The default
identity map $\psi_s = V_g$ over-estimates accumulation unless `oxide_thk_m` is
supplied for the calibrated series-capacitor division.

**Trade-off.** Significantly more expensive than the classical solvers —
eigenproblem at every self-consistency iteration. For a J-V sweep over many bias
points, run the equilibrium or DD solver first; switch to
`SchrodingerPoissonCarrier` only when the profile shape and absolute placement of
the ENZ peak are load-bearing for the optical result.

---

## Gotchas

**cm⁻³ → m⁻³ trap.** All carrier densities in DynaMeta are in SI (m⁻³). ITO's
background density is $4 \times 10^{20}$ cm⁻³ = $4 \times 10^{26}$ m⁻³. Passing
`n_bg_m3=4e20` is silently wrong — the Fermi-level calibration runs, the
degeneracy parameter $\eta$ will be far below the degenerate regime, and the
accumulation will be orders of magnitude too small with no error raised.

**`eps_static` vs optical permittivity.** `TransportModel.eps_static` is the
*static DC* permittivity that sets the gate capacitance and drives the Poisson
solve. For HfO₂ this is ~18 (amorphous ALD film); the optical value of ~4 would
under-predict the +2 V accumulation by ~4×. Do not copy the `eps_inf` from an
`OpticalModel` here. See [[Physics II Semiconductor Electrostatics]] §5 for the
full table.

**DD absolute-tolerance scaling.** In SI units the continuity residual is in
m⁻³ (~$10^{26}$), while Poisson's residual is in voltage units. Newton will
report a false "convergence failure" if the DD absolute tolerance is left at the
Poisson default. `LayeredDevsimBuilder` auto-scales it to
$\max(10^{10}, n_\mathrm{bg} \times 10^{-12})$; if you call `dc_solve` directly,
set the tolerance explicitly.

**Newton vs Gummel.** For gated degenerate accumulation, always use coupled Newton
(`method="newton"`). Gummel is validated only for ohmic unipolar transport. On a
gated ITO device it limit-cycles.

**Full-edge ground.** A contact placed at the domain corner captures only ~2 box
corner nodes — enough to pin $\phi$ in the equilibrium solve but too weak to
anchor the continuity equation for a DD device. `LayeredDevsimBuilder`
automatically inserts a thin (1.5 nm) inert edge-metal strip adjacent to
`"x_lo"`/`"x_hi"` grounds to capture the full column of DD nodes. A
`"y_lo"`/`"y_hi"` DD ground in the 2-D $(x,z)$ builder is not resolved and
raises a warning.

**`mobility_m2Vs_of_n_m3` units.** Mobility is in m² V⁻¹ s⁻¹ (SI). 30 cm²/Vs
= 30 × 10⁻⁴ m²/Vs = `30e-4`. Passing cm² units silently produces a current 10⁴×
too large.

**`SchrodingerPoissonCarrier` oxide map.** Without `oxide_thk_m` the solver uses
the identity $\psi_s = V_g$, which grossly over-estimates accumulation because
most of $V_g$ drops across the oxide once the channel accumulates. Supply
`oxide_thk_m` and `eps_oxide` to activate the calibrated series-capacitor
bisection.

---

> See [[Theory and Conventions]] for the full sign convention, the SI unit table,
> and the three distinct effective masses (DOS, optical, conductivity).

---

## See also

- [[Physics II Semiconductor Electrostatics]] — Fermi-Dirac statistics, Aymerich-
  Humet F$_{1/2}$, gate capacitance, `eps_static_dc`.
- [[Physics III Drift-Diffusion Transport]] — Scharfetter-Gummel, Newton vs
  Gummel, SRH, bipolar staged solve, DD tolerance scaling.
- [[Physics IV Quantum Carrier Models]] — sub-band quantisation, the dead layer,
  Trellakis self-consistency, density-gradient correction.
- [[Function Reference Carriers DC and Transport]] — every function signature,
  argument, and return type for the carriers module.
