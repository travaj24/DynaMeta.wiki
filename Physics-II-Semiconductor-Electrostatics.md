# Physics II — Semiconductor Electrostatics and Carrier Statistics

> Series chapter 2 of DynaMeta's physics textbook.
> Companion chapters: [[Physics I The Tunable Metasurface Modulator]],
> [[Physics III Drift-Diffusion Transport]],
> [[Physics V The Drude Bridge]], [[Theory and Conventions]] (reference card).

This is the first stage of the pipeline: **given a gate voltage, where do the
electrons go?** The answer is a spatial profile of electron density $n(x, z)$ and
electrostatic potential $\phi(x, z)$ — the `CarrierField` that Stage 2 turns into
permittivity. This chapter derives that profile from Poisson's equation, explains
why the *degenerate* statistics of ITO force us to abandon the textbook Boltzmann
approximation, and pins down the two quantities that decide the whole answer: the
gate capacitance (set by the oxide's DC permittivity) and the conduction-band
density of states (set by an effective mass).

The simple idea to keep in mind: **a gated semiconductor is a capacitor whose
charge does not sit on a surface but spreads into a diffuse cloud, and finding
that cloud is a balance between the gate pulling electrons in and the electrons'
own field pushing back.** Everything below is that sentence made quantitative.

The code lives in `dynameta/carriers/` (`electrostatics.py`,
`physics_equilibrium.py`, `einstein.py`, `devsim_layered.py`) and is driven, by
default, through `LayeredDevsimBuilder`.

---

## 1. The series-capacitor warm-up

Before any free charge, consider the gate stack as a stack of ideal dielectrics —
the simplest possible model, and the one every richer solver must reduce to. With
no free charge the normal electric displacement $D$ is continuous across the
layers (Gauss's law with no enclosed charge), so for a stack of layers with
permittivities $\varepsilon_i$ and thicknesses $d_i$ under an applied voltage
$V$:

$$D = \varepsilon_0 \varepsilon_i E_i = \text{const}, \qquad V = \sum_i E_i\, d_i \;\;\Rightarrow\;\; E_i = -\frac{V}{\varepsilon_i \sum_j d_j/\varepsilon_j}.$$

This is a **voltage divider**: each layer's "impedance" is $d/\varepsilon$, and a
low-permittivity layer (which polarises weakly) carries the larger field — exactly
like a series of capacitors with different dielectric constants. The sign
convention: a positive voltage on the top electrode gives $E_z < 0$ (the field
points down, $-z$).

DynaMeta exposes this closed form as
`electrostatics.layered_static_field_z(eps_static, thickness_m, applied_V)`. It is
not just a toy: it is the **analytic oracle** that the full FEM electrostatics
(`electrostatics_fem.solve_electrostatics_fem`) must reproduce exactly under a
uniform gate, and it is the conceptual core of the gate capacitance below.

> **Why the DC permittivity, not the optical one?** The capacitance that sets the
> gate field — and hence the accumulated charge — depends on the *static* (DC)
> permittivity, which from DC up through GHz is the electronic *plus* the
> ionic/lattice polarisation. The optical models (`DrudeOptical`,
> `ConstantOptical`) carry only the electronic part. For HfO₂ the electronic part
> is ≈ 4 but the static value is ≈ 18; using the optical value here
> under-predicts the gate capacitance — and the accumulation — by ~4×. This is why
> a gate dielectric must carry `eps_static_dc`. See [[Theory and Conventions]] §4
> and §5 of this chapter.

---

## 2. Poisson's equation with mobile charge

A real semiconductor is not an inert dielectric: it carries mobile electrons
whose density responds to the local potential. The electrostatic potential then
obeys the nonlinear **Poisson equation**

$$-\nabla \cdot \big(\varepsilon_s\, \nabla \phi\big) = q\big(n(\phi) - N_D\big),$$

where $N_D$ is the fixed (ionised donor) background and $n(\phi)$ is the electron
density, which itself depends on $\phi$. The nonlinearity is the physics: the
potential decides the density, and the density's charge re-shapes the potential.
The two must be found self-consistently — a Newton iteration in DEVSIM's
finite-volume discretisation.

> *Intuition — the solver is a guess-and-correct conversation between potential and charge.* Watch the iteration run: it starts with a trial potential $\phi$, asks the Fermi-Dirac statistics "how much charge would sit here under this potential?", then plugs that charge into Poisson's equation and measures how badly the two sides disagree — that mismatch is the **residual**. Newton reads the residual and the local slope (the Jacobian) and nudges $\phi$ in the direction that shrinks the mismatch, like adjusting a guess for a number after each "too high / too low" reply. The charge re-bends the potential, the new potential re-shapes the charge, and the loop repeats; each pass the residual drops roughly quadratically until the field stops moving and the potential and its own induced charge are finally consistent. Convergence *is* the answer: the profile that no longer changes when you recompute the charge it implies.

In the **equilibrium** model (`physics="equilibrium"`, the default and the exact
steady state of a gated capacitor carrying no DC current) this single Poisson
equation, with $n(\phi)$ supplied by statistics, *is* the entire Stage-1 problem.
There is no transport equation because, with both electrodes at the same Fermi
level and no current path, the carriers simply arrange themselves to make the
electrochemical potential flat. The accumulation layer is the equilibrium charge
of the capacitor — nothing is flowing.

The physical picture of accumulation: raising the gate voltage lowers the
conduction-band edge relative to the (fixed) Fermi level at the oxide interface,
which exponentially increases the occupancy of conduction states there. Electrons
pile up; their negative charge bends the bands back; equilibrium is the profile
where those two effects balance.

---

## 3. Why Boltzmann fails: Fermi-Dirac statistics for a degenerate gas

The textbook density-vs-potential relation is the Boltzmann form
$n \propto \exp(\phi/V_T)$, valid when the conduction band is sparsely filled. ITO
violates this badly. Its background density $n_\text{bg} \approx 4\times10^{26}$
m⁻³ puts the Fermi level *well inside the conduction band* — the reduced chemical
potential is $\eta \approx 22$, deep in the **degenerate** regime where Pauli
exclusion dominates. The correct relation uses the Fermi-Dirac integral of order
one-half:

$$n(\phi) = N_c\, \mathcal{F}_{1/2}\!\left(\frac{\phi - \Phi_{c0}}{V_T}\right), \qquad \mathcal{F}_{1/2}(\eta) = \int_0^\infty \frac{\varepsilon^{1/2}}{1 + e^{\varepsilon - \eta}}\, d\varepsilon, \qquad V_T = \frac{k_B T}{q}.$$

The intuition for *why* Boltzmann under-counts so severely: in a degenerate gas
most low-energy states are already occupied, so adding charge requires filling
higher-energy states — Pauli exclusion makes the gas "stiff". Boltzmann ignores
this and predicts a runaway exponential; Fermi-Dirac correctly saturates. For ITO
the difference is orders of magnitude, so this is not a refinement, it is the
difference between right and wrong.

> *Intuition — degeneracy makes the electron gas push back like a filling stadium.* Operationally the statistics function is the spring the solver pulls against. With Boltzmann, $n \propto e^{\phi/V_T}$ has no ceiling: every extra millivolt the gate applies multiplies the charge, so as Newton ramps the bias the implied density runs away exponentially and the residual never settles — the solver is fighting a gas with no back-pressure. Fermi-Dirac builds in Pauli exclusion: the low-energy levels are already full, so the next electron must climb to an empty higher state, and that costs ever more potential per electron added. The stadium fills bottom-up — the first fans grab seats instantly, but once it is nearly full each newcomer needs a much longer hunt for a seat — so $n$ grows only as $\eta^{3/2}$, not exponentially. That stiffness is what lets the Newton loop converge to a finite accumulation instead of diverging.

### 3.1 The Aymerich-Humet F₁ᐟ₂ approximation

There is a practical obstacle: DEVSIM's built-in `fermi` function is **broken** at
the degeneracy ITO operates at — it becomes non-monotonic for $\eta \gtrsim 20$,
which is precisely ITO's regime (this is the `DEVSIM_Fermi_bug` the library works
around). DynaMeta replaces it with the **Aymerich-Humet (1983)** rational
approximation, which is smooth and accurate across all degeneracy levels:

$$\mathcal{F}_{1/2}(\eta) \approx \frac{1}{A(\eta) + e^{-\eta}}, \qquad A(\eta) = \frac{3\sqrt{\pi}/4}{\big(\eta^4 + 50 + 33.6\,\eta\,[1 - 0.68\,e^{-0.17(\eta+1)^2}]\big)^{3/8}}.$$

It interpolates correctly between the Boltzmann limit ($\eta \to -\infty$) and the
fully degenerate limit ($\eta \to +\infty$), and — crucially for DEVSIM — it is
expressible in DEVSIM's expression language using only `pow()` and `exp()` (no
`sqrt()`, which DEVSIM lacks). It is exposed as `F12_aymerich_humet(eta)` (Python)
and `F12_aymerich_humet_expr(...)` (the DEVSIM node-model string).

> *Intuition — the approximation hands the solver a clean closed-form it can both evaluate and differentiate.* The true $\mathcal{F}_{1/2}$ is an integral with no elementary form, and DEVSIM's expression engine cannot integrate at every mesh node on every Newton step — and its built-in `fermi` already goes non-monotonic right in ITO's regime, which would feed Newton a charge curve that *decreases* as the band drops and send the iteration backwards. The Aymerich-Humet rational form replaces that with one algebraic line built from `pow()` and `exp()`: cheap to evaluate everywhere, and — because it is a smooth formula — DEVSIM's automatic differentiator can take its exact derivative to fill the Jacobian. So the win is not just accuracy but *mechanism*: the solver gets a charge-vs-potential law that is single-valued, monotone, and analytically differentiable, which is exactly the three things Newton needs from $n(\phi)$ to converge cleanly.

### 3.2 Calibrating the band reference $\Phi_{c0}$

The reference energy $\Phi_{c0}$ is set so that at zero bias the density equals the
background, $n(\phi{=}0) = n_\text{bg}$. This requires *inverting* $\mathcal{F}_{1/2}$:

$$\Phi_{c0} = -\eta_\text{bg}\, V_T, \qquad \eta_\text{bg} = \mathcal{F}_{1/2}^{-1}\!\left(\frac{n_\text{bg}}{N_c}\right),$$

done by bisection (`invert_F12`, 200 steps to 10⁻¹⁰) with explicit
bracket-overflow guards that *raise* rather than return a silently miscalibrated
reference — the house "no silent failure" rule. This calibration is performed by
`setup_phi_c0(device, region, n_bg_m3, dos_mass_kg)`.

> *Intuition — $\Phi_{c0}$ is a thermostat that pre-sets the band's zero before any bias is dialled in.* The whole density law is anchored to one reference energy, and bisection finds it the way a thermostat finds its set-point: it brackets the answer between an $\eta$ that gives too much charge and one that gives too little, then halves the interval again and again — 200 times, to a part in $10^{10}$ — until the predicted density at zero bias lands exactly on $n_\text{bg}$. This runs *once*, before the gate ramp, so that the un-biased device already reads its true equilibrium background instead of some arbitrary offset; only then does the main Newton solve start applying voltage on top of a correctly-zeroed band. If the bracket ever overflows, the routine raises rather than returning a quietly mis-set reference — a tripped thermostat is better than one silently stuck at the wrong temperature.

---

## 4. The density of states and the DOS effective mass

The prefactor $N_c$ — the effective conduction-band density of states — is set by
an effective mass:

$$N_c = 2\left(\frac{m^*_\text{dos}\, k_B T}{2\pi \hbar^2}\right)^{3/2} \quad [\text{m}^{-3}].$$

This is the **DOS mass** — one of the [three distinct effective masses](Theory-and-Conventions#5-the-three-effective-masses) in a nonparabolic conductor, and *not* the optical
mass that sets the Drude plasma frequency. In ITO the conduction band curves away
from parabolic (Kane nonparabolicity), so the DOS mass *rises with density* as the
Fermi level climbs into the flatter part of the band:

$$m^*_\text{dos}(n) = m_0\sqrt{1 + 2\alpha_\text{eV}\, E_F(n)/q}, \qquad E_F(n) = \frac{\hbar^2 (3\pi^2 n)^{2/3}}{2 m_0}.$$

You supply this as a callable `dos_mass_kg_of_n_m3` on the `TransportModel`. The
reference ITO model uses $m_0 = 0.27\,m_e$, $\alpha = 0.5$ eV⁻¹; the heavier
density-dependent DOS mass (Stage 1) sits alongside the lighter constant optical
mass $0.225\,m_e$ (Stage 2). Using one where the other belongs is a silent error.

---

## 5. Gate capacitance and the DC dielectric — where the answer is decided

Everything in this chapter funnels into one number: **how much charge accumulates
per volt.** That is the gate capacitance, and for the series oxide stack it is
$C_\text{gate} = \varepsilon_0 / \sum_i d_i/\varepsilon_i^\text{DC}$. The DC
permittivities of the oxides therefore set the modulation strength directly.

DynaMeta is opinionated about these values because the literature is a trap. For
a representative HfO₂/Al₂O₃ gate stack:

| Material | DFPT database (live) | Measured ALD film | Value used | Why |
|---|---|---|---|---|
| HfO₂ | 23.8 (orthorhombic phase) | ~16–20 (amorphous) | **18.0** | The device film is amorphous ALD, not the crystalline phase the database returns |
| Al₂O₃ | 12.0 (corundum) | ~7–9 (amorphous) | **9.0** | DFPT overestimates by ~25% even for the crystal |
| ITO (In₂O₃ host) | n/a | static ~8.9–10 | **9.5** static / **4.25** optical | anchored independently at both ends |

The lesson, encoded in `DielectricDB`: DFPT databases (JARVIS, Materials Project)
run *systematically high* and return the *most stable polymorph*, which is rarely
your film. Use them as a provenance-bearing cross-check; use the measured
thin-film value as the device value; and let a real C–V measurement of your own
film supersede both via `DielectricRecord.measured(...)`. The full story is
`docs/dielectrics.md`. The historical bug — feeding the *optical* eps to Stage 1 —
under-predicted the +2 V accumulation by ~4× (n_top/n_bg of 1.09 instead of 1.35),
which is exactly why `eps_static_dc` exists.

---

## 6. The generalized Einstein relation (a degeneracy correction you will meet again)

One more degeneracy effect deserves a mention here because it returns in
[[Physics III Drift-Diffusion Transport]]: the relationship between diffusion and
mobility. In the non-degenerate limit the Einstein relation is $D_n = \mu_n V_T$.
In a degenerate gas, Pauli exclusion *suppresses* diffusion — a diffusing electron
has fewer empty low-energy states to scatter into — so the diffusion coefficient
is reduced by a factor

$$g(n) = \frac{\mathcal{F}_{1/2}(\eta)}{\mathcal{F}_{-1/2}(\eta)} > 1, \qquad D_n = g(n)\,\mu_n V_T.$$

Because evaluating $g$ exactly inside a DEVSIM edge model would hang its automatic
differentiator, DynaMeta uses a rational fit in $x = n/N_c$ (coefficients in
`einstein.py`: GA 0.337, GB 0.134, GC 0.141, GD 0.206), exact in the Boltzmann
limit $g(0)=1$, ≲ 1.1 % error near $\eta\sim1$–2, and valid to $\eta\sim32$ — which
covers ITO's operating range. At ITO's background density $g$ is about 30 % above
the Boltzmann value, so omitting it would over-predict diffusion currents and
distort the accumulation profile.

---

## 7. The 2-D solve, contacts, and the FEM extension

The default Stage-1 builder, `LayeredDevsimBuilder`, assembles the design's
cross-section as a 2-D `(x, z)` DEVSIM device: it meshes the regions, attaches
the equilibrium Poisson physics to each semiconductor region
(`setup_semiconductor_region`), the source-free Poisson equation to each
dielectric (`setup_dielectric_region`), treats metals as inert, and pins each
contact to its bias voltage with a *uniquely named* Dirichlet node model (sharing
a name between two contacts on one region causes an empty-row singularity — a
guarded historical bug). It then runs a staged voltage ramp and returns a
resampled `CarrierField`.

> *Intuition — the device is diced into tiny control volumes, and the global solve is every local charge-balance satisfied at once.* Finite-volume meshing cuts the cross-section into a grid of small boxes, and DEVSIM writes one bookkeeping rule per box: the electric flux leaving through its faces must equal the net charge enclosed — Gauss's law, applied box by box, each box trading flux only with its immediate neighbours. Stack all those local balances together and you get one big sparse system, mostly zeros because each box touches only a handful of others. The Newton solve does not satisfy the boxes one at a time; it inverts the whole coupled matrix in a single step so that *every* box's balance holds simultaneously — push charge into one corner and the linear solve instantly propagates the potential adjustment to all its neighbours, the way pressing one spot on a tight net tugs the entire mesh taut. The staged voltage ramp just feeds this solver gentle increments so each bias step starts near the last converged shape rather than from scratch.

When the gate is *patterned* (a split or partial gate, so the field is no longer
purely vertical), the analytic series-capacitor field is insufficient and
`electrostatics_fem.solve_electrostatics_fem` solves the full
$\nabla\cdot(\varepsilon_s\nabla\phi)=0$ on an H¹ finite-element mesh, with a
laterally-varying top-gate voltage. Under a uniform gate it reduces *exactly* to
the series-capacitor result — the validation that ties the FEM back to the
analytic oracle.

> **A modelling caveat.** The peripheral ITO ground contacts at the cell edges
> (`"x_lo"`/`"x_hi"`) over-pin the ITO potential, because physically the ground
> pads are millimetres away, not at the unit-cell boundary. This is a documented
> approximation of the gated-capacitor geometry.

---

## 8. Validation

The electrostatics stage is pinned to analytic and independent oracles
throughout:

- **Series-capacitor reduction.** `validation/electrostatics_fem.py` confirms the
  FEM Laplace solve reduces to `layered_static_field_z` under a uniform gate.
- **Degenerate C–V.** `validation/mos_cap_1d.py` validates the degenerate ITO
  MOS-cap C–V using the Aymerich-Humet F₁ᐟ₂ against the Halen-Pulfrey Fermi
  function — precisely because DEVSIM's built-in is broken in this regime.
- **3-D consistency.** `validation/carriers_3d.py` shows the 3-D equilibrium solve
  matches the analytic series-cap to ~10⁻⁸ with lateral invariance to ~10⁻¹³ and
  Gauss's law closure to ~12 %.
- **g-factor fit.** `tests/test_carriers_gfactor.py` checks the rational Einstein
  fit against numerically integrated $\mathcal{F}_{1/2}/\mathcal{F}_{-1/2}$.

References: Aymerich-Humet (1983) for the F₁ᐟ₂ approximation; the
`DEVSIM_Fermi_bug` note for the replacement rationale; representative ITO data for the
ITO background density.

---

## See also

- [[Physics III Drift-Diffusion Transport]] — adding currents: continuity, the
  Scharfetter-Gummel scheme, and the same degeneracy enhancement at the edge level.
- [[Physics IV Quantum Carrier Models]] — when the accumulation layer is thin
  enough that quantum confinement and the dead layer matter.
- [[Physics V The Drude Bridge]] — turning $n(x,z)$ into the optical permittivity.
- [[Function Reference Carriers DC and Transport]] — every function and signature.
- [[Guide Choosing a Carrier Solver]] — equilibrium vs DD vs Schrödinger-Poisson.
