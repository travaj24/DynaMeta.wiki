# Physics IX — Modulation Mechanisms

> Series chapter 9 of DynaMeta's physics textbook.
> Companion chapters: [[Physics V The Drude Bridge]],
> [[Physics IV Quantum Carrier Models]],
> [[Physics XI Liquid-Crystal and Magnetization Dynamics]], [[Theory and Conventions]].

[Stage 2](Physics-V-The-Drude-Bridge) turns the carrier density into a
permittivity through the Drude model. But free-carrier accumulation is only *one*
way to modulate light. This chapter is the catalogue of the rest — every physical
mechanism by which a control signal (an electric field, a temperature, a magnetic
state, a structural phase, a molecular orientation, a Fermi level) changes the
permittivity. In DynaMeta they share one interface, the **`EffectModel`**, so any
of them drops into the same bridge and the same optical solvers. This is what
makes the library a *general* modulator simulator rather than an ITO-specific one.

The simple idea: **a modulator is anything that maps a knob to a refractive
index. Each mechanism is a different knob and a different physics, but they all
end at the same place — a complex permittivity (scalar or tensor) — so the library
gives them all the same plug.**

The code is `dynameta/core/effects/` (`electro.py`, `electroabsorption.py`,
`thermo.py`, `magneto.py`, `reconfigurable.py`, `base.py`) and `core/graphene.py`.

---

## 1. The EffectModel interface and the composition algebra

Every mechanism implements one method:

```python
class EffectModel(Protocol):
    def eps(self, fields: dict, lambda_m: float): ...   # -> (...) scalar or (...,3,3) tensor
```

It reads whatever fields it needs — `fields['E']`, `fields['T']`,
`fields['director_angle_rad']`, `fields['crystalline_fraction']`,
`fields['n']`, … — and returns a permittivity. The bridge supplies these fields
through the `extra_fields` seam (see [[Physics V The Drude Bridge]] §6). The
convention is fixed: $e^{-i\omega t}$, $\mathrm{Im}(\varepsilon) > 0$ for loss.

*Intuition — each EffectModel is a tiny pluggable transducer, and the optical
solver is colour-blind to which one is plugged in.* Whatever knob you turn — an
E-field, a temperature, a magnetization, a crystal fraction — there is one small
function that takes that knob and hands back the permittivity it produces, and
that single number is all the solver ever reads. The solver never asks *why* the
index is what it is; it just propagates light through it. That deliberate
ignorance is exactly what lets one pipeline carry every modulation type at once:
swap the transducer, keep the plug, and the rest of the machine doesn't notice.

Mechanisms **compose** by superposition of the *shifts* they induce:

$$\varepsilon_\text{total} = \varepsilon_\text{bg} + \sum_k \Delta\varepsilon_k.$$

`ComposedEffect(background, [delta_1, delta_2, …])` builds this, promoting scalars
to isotropic tensors with `as_tensor` and warning if the result develops a
negative imaginary eigenvalue (inadvertent gain). The crucial subtlety: each field-
effect model (`PockelsEffect`, `ThermoOpticModel`, …) returns the *full*
permittivity including its own background, so composing them naively double-counts
the background. You must wrap each in a **`DeltaEffect(effect, baseline_fields)`**
first, which subtracts the zero-drive value so only the genuine shift is added.
This is the single most common composition error and the docstrings call it out
explicitly.

*Intuition — DeltaEffect makes everyone chip in a tip, not re-pay the whole
bill.* Each effect quotes the *full* permittivity, background included, because in
isolation that is the honest answer to "what is the index now?" But two such
full quotes share the same underlying background, so adding them raw counts that
background twice — like two diners each handing over the entire restaurant tab.
`DeltaEffect` subtracts the zero-drive value first, leaving only the *shift* that
mechanism genuinely contributes. Then the sum is one shared bill plus everyone's
separate tip — exactly once each.

Two physics tools recur across mechanisms and live in `base.py`:

- **`as_tensor`** — promote a scalar ε to the isotropic tensor $\varepsilon\mathbf{I}$.
- **`kramers_kronig_dn`** — the Kramers-Kronig transform that turns an absorption
  change into the causally-required index change,
  $\Delta n(E) = \frac{\hbar c}{\pi}\mathcal{P}\!\int_0^\infty\frac{\Delta\alpha(E')}{E'^2-E^2}dE'$,
  computed by the vectorised Maclaurin alternate-point method. Every
  electro-absorption mechanism uses it.

*Intuition — Kramers-Kronig is causality's accountant, and it never lets you cook
the books.* You cannot change how much a material absorbs at one colour without
unavoidably changing how it bends light at every other colour — because cause must
precede effect, and that single rule ties absorption and refraction into one ledger
that must always balance. So when an electro-absorption effect computes the change
in absorption $\Delta\alpha$, the KK integral does the bookkeeping and hands back the
exact accompanying index change $\Delta n$ for free — no extra physics, just the entry
the ledger demands. A real modulator pockets both halves at once: the same drive that
darkens the material also re-phases it.

---

## 2. Electro-optic effects: Pockels, Kerr, Franz-Keldysh

These respond to an applied **electric field** `fields['E']`.

**Pockels (linear electro-optic).** In a non-centrosymmetric crystal the field
distorts the electron cloud *asymmetrically*, tilting the optical indicatrix
linearly in the field. In terms of the impermeability $\mathbf{B} = \varepsilon^{-1}$,

$$\Delta B_I = \sum_k r_{Ik}E_k, \qquad \varepsilon(\mathbf{E}) = (\mathbf{B}_0 + \Delta\mathbf{B})^{-1}.$$

Because the shift is *linear*, reversing the field reverses the induced
birefringence — the basis of LiNbO₃ phase modulators. `PockelsEffect(eps_bg,
r_voigt)` with the $6\times3$ EO tensor in m/V. (Typical $r\sim$ 10–200 pm/V gives
$\Delta n\sim10^{-4}$–$10^{-3}$ at $10^6$ V/m.)

**Kerr (quadratic electro-optic).** In a *centrosymmetric* medium Pockels vanishes
by symmetry and the leading response is quadratic, $\Delta\mathbf{B} = s_\text{Kerr}
|\mathbf{E}|^2\mathbf{I}$. Because it depends on $|E|^2$ it is single-signed
regardless of field direction. `KerrEffect(eps_bg, s_kerr)`.

**Franz-Keldysh (electro-absorption).** A strong field tilts the band edge so that
the conduction-band wavefunction leaks into the gap (Airy tails), and sub-gap
photons are suddenly absorbed — the absorption edge red-shifts and grows with
field. The simplified model is $\varepsilon(\mathbf{E}) = \varepsilon_\text{bg} +
i\beta|\mathbf{E}|$ (`FranzKeldyshEffect`); the rigorous Airy-function + KK version
is the quantum-well QCSE below.

---

## 3. Electro-absorption in quantum wells: QCSE, Burstein-Moss, intersubband

These are the field- and density-driven absorption mechanisms, all KK-consistent
(`electroabsorption.py`). The **quantum-confined Stark effect (QCSE)** is covered
in [[Physics IV Quantum Carrier Models]] §4: tilting a quantum well red-shifts and
bleaches the exciton, and `ElectroAbsorptionModel` assembles the field-induced
$\Delta\alpha$ (Gaussian or Voigt line, with optional band-gap renormalization,
exciton screening, and Mott-transition many-body corrections) and KK-transforms it
to $\Delta n$.

The **Burstein-Moss edge** (`BursteinMossEdge`) is the *density*-driven analogue.
Filling the conduction band (by doping or gating) Pauli-blocks the lowest interband
transitions, so the absorption onset *blue-shifts*:

$$\Delta E_\text{BM}(n) = \frac{\hbar^2}{2m_\text{vc}}(3\pi^2 n)^{2/3}, \qquad E_g^\text{opt}(n) = E_{g0} - \Delta E_\text{BGR}(n) + \Delta E_\text{BM}(n),$$

partially countered by the many-body band-gap renormalization $\Delta E_\text{BGR}
\propto n^{1/3}$. The intuition: the conduction band is a bucket; filling it raises
the lowest empty state, so light needs more energy to excite an electron. At ITO
densities this is tens to hundreds of meV — enough to move across the ENZ resonance,
which is why it sits alongside the Drude model. Use it as a `DeltaEffect` on a Drude
background.

The **intersubband effect** (`IntersubbandEffect`) makes a multi-sub-band quantum
well *uniaxially anisotropic*: z-polarized mid-IR photons drive dipole transitions
between sub-bands (a selection rule), so $\varepsilon_{zz} \ne \varepsilon_{xx}$. The
line strengths follow the Thomas-Reiche-Kuhn sum rule, in which the free mass
cancels exactly — it enters only through the Schrödinger-solved dipole matrix
elements $z_{ij}$ and sub-band gaps $\omega_{ij}$ (re-inserting the mass is a
classic double-counting bug the docstring warns against).

---

## 4. Thermo-optic: dn/dT

Temperature changes the index through thermal expansion and anharmonic phonon
effects. Over a moderate range the linear model suffices:

$$\varepsilon(T) = \Big(n_\text{ref} + \frac{dn}{dT}(T - T_\text{ref})\Big)^2.$$

`ThermoOpticModel(eps_ref, dn_dT)` (scalar) and `AnisotropicThermoOpticModel` (a
diagonal tensor with per-axis $dn/dT$, which generates field-induced birefringence
when a uniaxial crystal is heated). For silicon $dn/dT \approx +1.8\times10^{-4}$/K;
for silica it is ~16× smaller. The temperature field comes from the thermal solvers
of [[Physics X Thermal and Electro-Thermal Physics]], wired in via
`electrothermal_extra_fields`.

---

## 5. Magneto-optic: the gyrotropic tensor

A magnetised medium breaks time-reversal symmetry, coupling the two circular
polarizations and rotating the plane of polarization on propagation (Faraday
rotation). The permittivity becomes **gyrotropic** — Hermitian (and therefore
lossless) for real gyration, with the magnetization entering the off-diagonal
entries:

$$\boldsymbol\varepsilon = \begin{pmatrix}\varepsilon_r & ig & 0\\ -ig & \varepsilon_r & 0\\ 0 & 0 & \varepsilon_r\end{pmatrix}, \qquad \theta_F = \frac{\pi L}{\lambda}\,\mathrm{Re}(n_+ - n_-), \quad n_\pm = \sqrt{\varepsilon_r \pm g}.$$

The off-diagonal $ig$ are *not* losses — they are the circular-mode coupling. The
intuition: magnetization makes left- and right-circular light travel at slightly
different speeds, so after some thickness the recombined linear polarization has
rotated; a switchable magnet becomes a polarization (and, behind a polarizer,
amplitude) switch. `MagnetoOpticModel(eps_r, g)` fixes the magnetization along z;
`VectorMagnetoOpticModel(eps_r, g_s)` reads an arbitrary unit magnetization
`fields['m_vector']` (e.g. an LLG trajectory — see
[[Physics XI Liquid-Crystal and Magnetization Dynamics]]) and is rotation-
equivariant. The time-domain origin of this tensor is the cyclotron-coupled current
of the [FDTD MO solver](Physics-VII-The-FDTD-Engine).

---

## 6. Reconfigurable media: phase-change, liquid crystal, graphene

These switch between discrete or continuously-tunable states (`reconfigurable.py`,
`graphene.py`).

**Phase-change materials (PCM)** like GST switch non-volatilely between an
amorphous (transparent) and a crystalline (absorbing) phase. An intermediate
crystalline fraction $f$ blends the two end-state permittivities by **Bruggeman
effective-medium theory**:

$$f\,\frac{\varepsilon_c - \varepsilon}{\varepsilon_c + 2\varepsilon} + (1-f)\,\frac{\varepsilon_a - \varepsilon}{\varepsilon_a + 2\varepsilon} = 0,$$

solved analytically with the passive branch selected and exact end-states enforced
(`PCMModel(eps_amorphous, eps_crystalline)`). The crystallization *kinetics* — how
$f$ evolves under a heat pulse — live in [[Physics XIV Transient and Small-Signal Dynamics]].

**Liquid crystals** tune by *rotating* a fixed birefringence. The director tilt
$\theta$ (from the Freedericksz physics of
[[Physics XI Liquid-Crystal and Magnetization Dynamics]]) sets a uniaxial tensor

$$\boldsymbol\varepsilon = n_o^2\mathbf{I} + (n_e^2 - n_o^2)\,\hat n\otimes\hat n,$$

so a voltage that tilts the molecules changes the index a z-polarized wave sees, and
the off-diagonal $\varepsilon_{xz}$ at intermediate tilt mixes the modes — which the
FEM's UPML path handles correctly. `LiquidCrystalModel(n_o, n_e)`.

**Graphene** gates through its Dirac-cone surface conductivity. The interband term
($\mathrm{Re}(\sigma)\approx\sigma_0 = e^2/4\hbar$ per sheet, the universal
$\pi\alpha\approx2.3\%$ absorption) is **Pauli-blocked** when the gate pushes the
Fermi level above $2|E_F| > \hbar\omega$ — the sheet bleaches to transparency. The
finite-temperature Kubo conductivity `graphene_sigma(E_F_J, lambda_m)` and the
analytic sheet reflection `sheet_rt(n1, n2, sigma)` give the full gate-tuned R/T/A;
the intraband Drude term is JAX-differentiable in $E_F$ for inverse design. (Within
the FEM solver, graphene enters as the `sheet_bcs` surface-current boundary
condition of [[Physics VI Optical Finite-Element Maxwell]] §6.)

---

## 7. Validation

Each mechanism is pinned to an analytic or independent oracle:

- **Pockels** → the analytic half-wave voltage $V_\pi L$
  (`validation/pockels_phase_modulator.py`).
- **QCSE** → the infinite-well second-order Stark coefficient.
- **Magneto-optic** → a circular-eigenmode Faraday-rotation reference, with FEM R/T
  within ~2 % (`validation/magneto_optic_faraday.py`).
- **Liquid crystal** → the analytic ordinary/extraordinary $n_\text{eff}(\theta)$;
  diagonal and tilted FEM validated separately.
- **PCM** → exact end-states $f{=}0\to\varepsilon_a$, $f{=}1\to\varepsilon_c$, with
  the passive branch.
- **Graphene** → the Falkovsky-Varlamov finite-T Kubo formula (the exact sinh/cosh
  form, not the arctan smoothing that over-estimates the blocked tail ~100×).
- **Kramers-Kronig** → bit-identical to the explicit loop to ~10⁻¹⁷.

---

## See also

- [[Physics V The Drude Bridge]] — the carrier-density mechanism and the bridge
  these all plug into.
- [[Physics XI Liquid-Crystal and Magnetization Dynamics]] — the director and
  magnetization *dynamics* that drive the LC and MO effects.
- [[Physics XIV Transient and Small-Signal Dynamics]] — PCM crystallization
  kinetics and the time-domain modulator response.
- [[Function Reference Modulation Effects]] — every model, field, and parameter.
