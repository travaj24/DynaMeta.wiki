# Physics IV — Quantum Carrier Models

> Series chapter 4 of DynaMeta's physics textbook.
> Companion chapters: [[Physics II Semiconductor Electrostatics]],
> [[Physics III Drift-Diffusion Transport]],
> [[Physics IX Modulation Mechanisms]], [[Theory and Conventions]].

The classical Poisson and drift-diffusion solvers of the previous two chapters
treat the electron density as a smooth function of the local potential. But the
accumulation layer in a gated ENZ device is only a *nanometre or two* thick — and
on that scale, the electron is a quantum object that cannot be squeezed
arbitrarily close to a wall. This chapter covers the three places quantum
mechanics corrects the classical picture: the **Schrödinger-Poisson** solver
(sub-band quantization and the *quantum dead layer*), the **density-gradient**
correction (a cheaper quantum patch), and the **quantum-confined Stark effect**
(field-tuned absorption in a quantum well — a modulation mechanism in its own
right).

The simple idea: **confining an electron costs energy and forbids it from sitting
exactly at a hard wall, so the real charge peak sits a nanometre back from where
the classical solver puts it — and for a layer only a few nanometres thick, that
nanometre matters.**

The code is `dynameta/carriers/schrodinger_poisson.py`, `sp_carrier.py`,
`density_gradient.py`, and `qcse.py`.

---

## 1. Why classical statistics fail at the wall

The classical Fermi-Dirac density $n(\phi)$ peaks the accumulation charge *at* the
oxide interface, because that is where the potential is lowest. But quantum
mechanics forbids this. An electron confined to a thin well has a wavefunction
that must vanish at a hard (oxide) wall, so its probability density — and hence the
charge — must go to zero there too. The charge peak shifts ~1 nm *away* from the
wall, leaving a **quantum dead layer** of depleted density right at the interface.
For a 5 nm ITO film this is a large fractional correction, and it changes exactly
where the ENZ sheet sits relative to the gap-plasmon field.

There is a second quantum effect: the in-plane motion is free but the
perpendicular motion is quantized into **sub-bands** $E_0 < E_1 < \dots$ The
ground-state energy $E_0 > 0$ sits *above* the classical band edge — the
uncertainty-principle cost of squeezing the wavefunction into a nm-thick well. For
degenerate ITO ($E_F$ hundreds of meV above $E_c$) many sub-bands are occupied at
once, so the gas is genuinely multi-sub-band and degenerate.

---

## 2. The Schrödinger-Poisson solver

DynaMeta solves the coupled problem self-consistently in 1-D
(`SchrodingerPoisson1D`). The Schrödinger half uses the position-dependent
effective-mass (**BenDaniel-Duke**) Hamiltonian, which keeps the kinetic operator
Hermitian across a mass discontinuity:

$$-\frac{\hbar^2}{2}\frac{d}{dz}\!\left[\frac{1}{m^*(z)}\frac{d\psi_i}{dz}\right] + U(z)\,\psi_i = E_i\,\psi_i, \qquad U(z) = -q\phi(z).$$

This is a tridiagonal eigenproblem (built with half-node inverse masses,
$m^{-1}_{j+1/2} = 2/(m_j + m_{j+1})$) solved by `scipy.linalg.eigh_tridiagonal`,
requesting only the lowest few states. Each occupied sub-band contributes a 2-D
degenerate sheet density set by how far it lies below the Fermi level,

$$n_{s,i} = \frac{g_s g_v\, m^*\, k_B T}{2\pi\hbar^2}\,\ln\!\big(1 + e^{(E_F - E_i)/k_BT}\big), \qquad n(z) = \sum_i n_{s,i}\,|\psi_i(z)|^2,$$

(the log is the order-0 Fermi-Dirac integral; a Kane-nonparabolic correction adds
an order-1 term via the dilogarithm). The Poisson half then re-solves the
potential from this quantum density, and the two are iterated to self-consistency.

*Intuition — self-consistency is a negotiation between two solvers that disagree.* The Schrödinger solver speaks first: "given this potential well, here is exactly where the electrons want to live — these wavefunctions, these sub-band floors." It hands that charge distribution to the Poisson solver, which retorts: "if that is where the charge sits, then *this* is the potential it actually produces" — and the new potential is not the one Schrödinger assumed. So the answer goes back: Schrödinger re-solves its eigenproblem on the corrected well, gets slightly different wavefunctions, hands them back, and Poisson corrects again. Each pass the disagreement shrinks, the two answers converge toward each other, and when neither solver changes the other's input any more the handshake has settled — that fixed point is the self-consistent state.

### 2.1 The Trellakis predictor-corrector

Naively alternating the Schrödinger and Poisson solves *limit-cycles*: a small
potential change shifts the eigenvalues, which shifts the density, which
overshoots the potential. The **Trellakis** trick stabilises it: within each outer
iteration the quantum density is *predicted* by rigidly shifting each sub-band
floor with the potential change ($E_i \to E_i + \Delta U$), giving an analytic
Jacobian for an inner Newton step. Outer Picard under-relaxation (default 0.7)
damps the churn in the *set* of bound states. The solver flags `converged` — and in
isolated-well mode the state set can still churn (audit SP-1), so the robust
configuration for the degenerate ITO slab is slab mode (retain all sub-bands).

*Intuition — the predictor-corrector steers toward where the car will be, not where it is.* The naive loop limit-cycles because it trusts each new density completely: a nudge to the potential moves the sub-band floors, the floors move the charge, the charge over-corrects the potential, and the system oscillates around the answer without ever landing on it. Trellakis refuses to take the raw new density at face value. Instead it *predicts*, analytically, how each sub-band floor will glide as the potential shifts ($E_i \to E_i + \Delta U$) — it already knows which way the eigenvalues lean — and folds that prediction into a damped inner Newton step. So rather than chasing the car's current position and forever lagging behind, the solver aims at where the floors are heading, takes a measured step in that direction, and the oscillation collapses into a smooth glide to the fixed point.

### 2.2 Boundary conditions and the dead layer

The dead layer is a *boundary-condition* effect, and the solver gives you control:

*Intuition — the dead layer is something the eigenvalue solve simply cannot avoid.* The hard oxide wall enters as a Dirichlet condition: every wavefunction is pinned to zero there. So when `eigh_tridiagonal` enumerates the available states, *none of them* can have amplitude at the wall — there is no eigenstate the electron could occupy that would let it sit against the oxide. The charge is built from $\sum_i n_{s,i}|\psi_i(z)|^2$, and since every $\psi_i$ vanishes at the boundary, the sum is forced to zero there too, then climbs back up only over the next nanometre. The classical solver, with no wavefunctions to obey, happily piles charge right at the interface; the quantum solver structurally cannot, so the peak gets shoved ~1 nm back into the body. The dead layer is not added by hand — it falls out of the boundary condition the eigenproblem was handed.

- **Dirichlet both ends** (default): $\psi(0)=\psi(L)=0$, correct for the oxide
  hard wall but inserting an artificial ~0.4 nm dead layer on the *body* side too.
- **Neumann body** (`neumann_left=True`): zero-flux at the body, removing the
  spurious body-side dead layer while keeping the physical oxide one.
- **Bulk buffer** (`bulk_buffer_m > 0`): prepend a field-free slab so the physical
  body becomes an interior node recovering $n_\text{bg}$ with no pile-up.

`SchrodingerPoissonCarrier` wraps this as a drop-in `CarrierSolver` (per-column /
oxide-division / open-body variants), so swapping quantum confinement into the
pipeline is a one-line `carrier_solver=` override (see [[Pluggable Seams]]).

---

## 3. The density-gradient correction: quantum on a budget

Solving an eigenproblem at every Newton step is expensive. The **density-gradient**
method captures the leading quantum effect — the repulsion of charge from the wall
— without eigenstates, by adding a *quantum potential* $\Lambda$ to the classical
problem:

$$\Lambda(z) = b\,\frac{(\sqrt{n})''}{\sqrt{n}}, \qquad b = \frac{\gamma\hbar^2}{6 m^* q}, \qquad L_q = \sqrt{b/V_T} = \hbar\sqrt{\frac{\gamma}{6 m^* k_B T}} \approx 1.2~\text{nm for ITO}.$$

The intuition: $\Lambda$ acts like an extra repulsive potential that is strongest
where the density curves sharply — i.e. right at the wall — pushing electrons back
by the characteristic length $L_q$, which is exactly the dead-layer scale. The
density that results satisfies a nonlinear boundary-value problem in $u = \sqrt n$,
solved post-hoc on a frozen potential (`dg_correct_density_1d`, via
`scipy.solve_bvp` on a nondimensionalised system) or self-consistently inside the
DEVSIM Newton by promoting it to a 4-variable solve
(`setup_dg_quantum_correction`, adding `QSqrtN` and `QLambda`). The post-hoc form
is the validated dead-layer tool; the in-Newton hard-wall variant is marked
experimental.

*Intuition — density-gradient buys the dead layer without ever computing a wavefunction.* The Schrödinger-Poisson route pays for the dead layer by diagonalising an eigenproblem at every step — expensive, because it tracks every individual state just to learn that the charge must back away from the wall. Density-gradient skips all of that and bolts a single extra term onto the classical equations: a "quantum pressure" $\Lambda$ that flares up wherever $\sqrt{n}$ curves sharply, which is precisely at the wall where the classical density tries to spike. That pressure shoves charge away from the sharp gradient, all on its own, reproducing the same ~1 nm setback the eigenstates would have produced — but the solver never builds a $\psi$, never diagonalises anything, just carries one more field through the existing Newton loop. It is the quantum dead layer purchased on a budget: the *effect* of confinement without the *machinery* of confinement.

---

## 4. The quantum-confined Stark effect (QCSE)

A quantum well is also a *modulator*. Apply a field across the growth axis and the
well tilts: the electron rolls to one wall, the hole to the other. Two things
follow, and both are useful:

1. The electron and hole ground-state energies both drop, so the interband
   transition energy **red-shifts** — the absorption edge moves to longer
   wavelengths.
2. The electron and hole wavefunctions stop overlapping, so the oscillator
   strength **bleaches** — the absorption weakens.

$$E_T(F) = E_g + E_{e1}(F) + E_{hh1}(F) - E_\text{exciton}, \qquad \Delta E_1 \approx -\beta_\text{Stark}\frac{q^2 m^* F^2 L^4}{\hbar^2}.$$

The small-field shift is quadratic in $F$ (a second-order Stark effect), with the
infinite-well coefficient $\beta_\text{Stark} \approx 2.19\times10^{-3}$ serving
as the analytic oracle. `QuantumWell.solve(F)` solves the tilted-well
BenDaniel-Duke problem and returns a `StarkState` (energies, overlap,
wavefunctions); `ElectroAbsorptionModel` assembles the field-induced absorption
change $\Delta\alpha$ with a Gaussian or Voigt exciton line, applies optional
many-body corrections (bandgap renormalization, exciton screening, the Mott
transition), and — crucially — uses the **Kramers-Kronig** relation to get the
accompanying refractive-index change:

$$\Delta n(E) = \frac{\hbar c}{\pi}\,\mathcal{P}\!\int_0^\infty \frac{\Delta\alpha(E')}{E'^2 - E^2}\,dE'.$$

Kramers-Kronig is causality made quantitative: you cannot change absorption
without changing the phase, and the QCSE modulator exploits *both*. This effect
is the bridge into [[Physics IX Modulation Mechanisms]], where QCSE sits beside
Pockels, Franz-Keldysh, and the rest as an `EffectModel`. The KK transform itself
uses a vectorised Maclaurin alternate-point method (`kramers_kronig_dn`),
bit-identical to the explicit loop.

> **A QCSE caution.** At strong fields the well can field-ionize (the carrier
> tunnels out); the returned overlap and transition energy then become Dirichlet-
> box artifacts, and the solver warns (`ionized=True`). In a multi-quantum-well
> stack the electron and hole can localise in *different* wells at high tilt — a
> real effect, flagged with a warning.

---

## 5. Validation

- **Infinite square well.** The sub-band energies $E_n = \hbar^2\pi^2 n^2/(2m^*L^2)$
  and the triangular-well Airy sub-bands are the analytic oracles for
  `SchrodingerPoisson1D`; the flat-band limit must recover the bulk $n_\text{bg}$.
- **Dead layer.** `validation/density_gradient_dead_layer.py` checks the
  density-gradient profile against the full Schrödinger-Poisson dead layer.
- **QCSE small-field.** The electron Stark shift is checked against the analytic
  infinite-well coefficient `INFINITE_WELL_STARK_BETA`
  (`validation/qcse_electroabsorption.py`).
- **Degenerate sheet filling.** The order-1 Fermi-Dirac integral is checked to
  ~10⁻¹⁴ against direct quadrature, with $dF_1/dx = F_0$ to ~10⁻⁹.

---

## See also

- [[Physics II Semiconductor Electrostatics]] — the classical solver this
  chapter corrects.
- [[Physics V The Drude Bridge]] — how the (quantum-corrected) density profile
  becomes permittivity.
- [[Physics IX Modulation Mechanisms]] — QCSE as one of the modulation
  `EffectModel`s, with Kramers-Kronig and the exciton line in full.
- [[Function Reference Carriers Quantum Thermal and Dynamics]] — every signature.
- [[Guide Choosing a Carrier Solver]] — when the dead layer is worth the cost.
