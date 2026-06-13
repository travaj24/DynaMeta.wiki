# Physics III — Drift-Diffusion Transport

> Series chapter 3 of DynaMeta's physics textbook.
> Companion chapters: [[Physics II Semiconductor Electrostatics]],
> [[Physics IV Quantum Carrier Models]], [[Theory and Conventions]].

The equilibrium Poisson solve of [[Physics II Semiconductor Electrostatics]]
answers "where does the charge sit when nothing flows?" This chapter answers the
harder question: **what happens when current does flow?** That requires coupling
Poisson's equation to a *transport* equation — the continuity equation with the
drift-diffusion current — and discretising it in a way that does not fall apart
when drift dominates diffusion. The hero of the chapter is the **Scharfetter-
Gummel** scheme, one of the most quietly important ideas in device simulation.

The simple idea: **electron current has two drivers — the field pushing them
(drift) and the density gradient spreading them (diffusion) — and a naive
numerical scheme becomes unstable whenever drift wins. Scharfetter-Gummel solves
the current exactly on each mesh edge, so it never falls apart.**

The code is `dynameta/carriers/physics_drift_diffusion.py`,
`physics_bipolar_dd.py`, `mobility.py`, `impact_ionization.py`, and `dc_solve.py`.
Activate it with `physics="drift_diffusion"` (or `"bipolar_dd"`) on the
`TransportModel`.

---

## 1. The governing equations

Drift-diffusion couples Poisson to electron continuity. In steady state with no
recombination the electron current is divergence-free:

$$-\nabla\cdot(\varepsilon_s\nabla\phi) = q(n - N_D), \qquad \nabla\cdot\mathbf{J}_n = 0, \qquad \mathbf{J}_n = \underbrace{q\mu_n n\,\mathbf{E}}_\text{drift} + \underbrace{qD_n\nabla n}_\text{diffusion}.$$

Now there are **two** solution variables, `Potential` ($\phi$) and `Electrons`
($n$), solved together by Newton iteration. The drift term carries electrons
downhill in potential; the diffusion term spreads them from high to low density.
At equilibrium these balance exactly and $\mathbf{J}_n = 0$ — which is why, for
the gated capacitor with no DC current path, the drift-diffusion solve reduces to
the equilibrium profile of the previous chapter. Running it on that device is
therefore both a richer model *and* a self-validation of the DD machinery.

---

## 2. The Scharfetter-Gummel scheme: the heart of the matter

Here is the problem a naive scheme hits. Discretise the current on a mesh edge
between nodes $n_0$ and $n_1$ with a centred difference, and define the
dimensionless potential step $v = (\phi_{n_0} - \phi_{n_1})/V_T$. When $|v| \gg 1$
(strong drift — large fields, exactly the gate accumulation regime) the centred
scheme produces *negative densities* and spurious oscillations. It is the
convection-dominance instability that plagues every advection-diffusion problem.

Scharfetter and Gummel's insight (1969) was to *solve the 1-D continuity equation
exactly along the edge*, treating the current as constant between nodes. The exact
solution interpolates the density with an exponential, and the resulting edge
current is

$$J_n = \frac{q\mu_n V_T}{h}\Big[n_1\, B(-v) - n_0\, B(v)\Big], \qquad B(x) = \frac{x}{e^x - 1},$$

where $h$ is the edge length and $B$ is the **Bernoulli function**. The beauty is
in the limits of $B$: for small $v$ (diffusion-dominated) $B \to 1$ and the scheme
becomes a centred difference; for large $v$ (drift-dominated) $B(v) \to 0$ and
$B(-v) \to v$, so the scheme becomes pure upwinding. Scharfetter-Gummel
interpolates smoothly and *stably* between the two regimes with no tunable
parameter — it is the exact answer, not a stabilised approximation. DynaMeta
assembles it in a Kahan-summed form (`kahan3(n₁·B(−v), n₁·v, −n₀·B(v))`, using the
identity $B(x)+x = B(-x)$) for numerical stability.

> *Intuition — on each edge the solver routes the carriers through a pipe whose flow it already knows exactly.* When the assembly loop reaches a single mesh edge, it does not split the difference between the two node densities and hope. It pins down the one assumption that is physically true between adjacent nodes — that the current is constant along the short segment — and then solves the 1-D continuity equation in closed form, which forces the density to vary *exponentially* across the edge rather than linearly. So the scheme behaves like a plumber who knows the precise flow rate through a length of pipe and back-calculates the pressure at each end, instead of a guesser averaging the two ends and getting the middle wrong. That exactness is exactly why it never produces the negative, oscillating densities a centred difference spits out the moment the field starts shoving carriers faster than diffusion can smooth them.

> *Intuition — the Bernoulli function is a self-throwing switch between two physical regimes.* As the solver walks across the device, the potential step $v$ on each edge tells $B$ which world it is in, and $B$ flips behaviour with no knob for you to turn. Where the band is nearly flat ($v$ small) $B \to 1$ and the carriers are governed by their gradient — plain symmetric diffusion, both nodes weighted equally. Where the band tilts steeply ($v$ large) $B$ collapses one direction and stretches the other, so the carriers simply ride downhill with the field and the upstream node dictates the flow — pure upwinding. The switch is not a heuristic blend; it is the single exact formula whose two tails *are* those two limits, so every edge in between gets the correct interpolation for free.

### 2.1 The degeneracy enhancement, again

For a degenerate gas the diffusion is enhanced by the generalized-Einstein factor
$g$ of [Physics II §6](Physics-II-Semiconductor-Electrostatics#6-the-generalized-einstein-relation-a-degeneracy-correction-you-will-meet-again).
Scharfetter-Gummel incorporates it by scaling the Bernoulli argument and the
current:

$$J_n^\text{FD} = g\cdot\frac{q\mu_n V_T}{h}\Big[n_1\, B(-v/g) - n_0\, B(v/g)\Big],$$

with $g = g(\bar n/N_c)$ evaluated at the edge-averaged density (expressed in
`pow(Electrons, …)` so DEVSIM can differentiate it). The library warns at setup if
the background degeneracy $\eta_\text{bg} > 28$, near the edge of the fit's
validity.

---

## 3. Mobility models

The mobility $\mu_n$ that multiplies the current is not a constant in general.
DynaMeta provides (`mobility.py`):

**Masetti impurity-dependent low-field mobility** — mobility falls as ionised
impurities scatter carriers more:

$$\mu_\text{low}(N) = \mu_{\min1}\,e^{-P_c/N} + \frac{\mu_\max - \mu_{\min2}}{1 + (N/C_r)^\alpha} - \frac{\mu_1}{1 + (C_s/N)^\beta}.$$

The defaults are a silicon-electron template; for ITO the low-field mobility is
usually supplied directly as a constant and only the saturation factor below is
used (the Masetti coefficients are *not* calibrated for ITO).

**Caughey-Thomas velocity saturation** — at high field the drift velocity stops
rising because excess energy goes into optical-phonon emission rather than
acceleration:

$$\mu(E) = \frac{\mu_\text{low}}{\big(1 + (\mu_\text{low}|E|/v_\text{sat})^\beta\big)^{1/\beta}}, \qquad v_d(E) = \mu(E)|E| \to v_\text{sat}.$$

The simple idea: at low field carriers obey Ohm's law (constant mobility); at high
field they hit a speed limit set by phonon emission. Enable it with
`field_dependent_mobility=True` (which requires `v_sat_ms`). Inside DEVSIM the
field magnitude is smoothed, $|E|_s = \sqrt{E^2 + E_\text{smooth}^2}$, so the
Jacobian stays continuous through $E=0$ — a kink there stalls Newton near
equilibrium.

---

## 4. Bipolar transport: electrons, holes, and recombination

For a device where both carrier types matter — a p–n junction, a photodetector —
set `physics="bipolar_dd"`. Now there are **three** solution variables ($\phi$,
$n$, $p$) and two continuity equations, coupled through the bipolar Poisson charge
$-q(p - n + N_D)$ and through recombination. The dominant non-radiative channel is
**Shockley-Read-Hall** recombination through mid-gap traps:

$$U_\text{SRH} = \frac{np - n_i^2}{\tau_p(n + n_1) + \tau_n(p + p_1)}.$$

The physical reading: when the carrier product $np$ exceeds its equilibrium value
$n_i^2$, the excess recombines at a rate set by the SRH lifetimes; a large $\tau$
suppresses recombination (a clean material, or a device short enough that
recombination is negligible). The hole current uses the same Fermi-Dirac-enhanced
Scharfetter-Gummel as electrons, with its own valence-band DOS. Ohmic contacts are
pinned to the charge-neutral majority/minority densities with the built-in
potential offset $\phi_\text{bi} = -V_T\ln(n_0/n_i)$, and the recommended recipe is
a staged solve: seed from charge-neutral equilibrium, do a coupled zero-bias
Newton, then ramp the bias in fine ($\le 0.05$ V) steps to track the exponential
I–V.

> *Intuition — you walk the device up to its bias instead of slamming it there.* Newton only converges from a starting guess close to the answer, and the solution at the final voltage can be wildly far from the zero-bias profile — the carrier densities move exponentially with bias. So the solver does not hand Newton the destination cold; it raises the applied voltage a sliver at a time and re-solves at each rung, letting the converged profile from one step become the warm start for the next. It is easing a heavy door open one careful push at a time so it never jams, rather than throwing your shoulder at it and bouncing off. Each small step keeps Newton inside its basin of convergence, and the chain of warm starts walks the whole device smoothly up to the operating point that a single jump would have missed entirely.

---

## 5. Newton vs Gummel: how the nonlinear system is solved

The coupled nonlinear system can be attacked two ways (`dc_solve.py`):

- **Coupled Newton** (the default, `method="newton"`): solve all equations
  simultaneously as one large Jacobian system. Quadratic convergence near the
  solution; the only supported route for bipolar DD and the proven route for
  gated degenerate accumulation.
- **Gummel** (`method="gummel"`, experimental): decouple the equations and sweep
  them alternately — freeze the continuity equations and solve Poisson, then
  freeze Poisson and solve continuity, repeat to a relative-change tolerance. This
  is gentler per step but converges linearly, and is validated only for unipolar
  ohmic transport; for gated accumulation it limit-cycles, so Newton with the
  staged Poisson-presolve is the proven path. The `eq_registry` machinery exists to
  let Gummel surgically delete and re-add named equations.

> *Intuition — two ways to climb the same hill to the solution.* Newton takes the whole coupled system in one stride: it linearises *every* equation about the current guess at once and leaps toward where they all balance simultaneously. That is the long-legged climber who covers ground fast — quadratically — but needs to already be standing near the summit or the leap overshoots into nonsense. Gummel instead shuffles up one variable at a time: hold the carriers still and update the potential, then freeze the potential and update the carriers, and repeat. That is the cautious climber inching up one foothold per move — far steadier on easy slopes, but slow, and on the hard gated-accumulation face the two feet keep undoing each other's progress and the iteration limit-cycles in place instead of reaching the top.

A practical note on convergence tolerances: in SI units the continuity residual is
in carrier-density units (~$10^{26}$ m⁻³), so the default absolute tolerance used
for the voltage-unit Poisson residual is far below the machine-precision floor.
`LayeredDevsimBuilder` automatically scales the DD absolute tolerance to
$\max(10^{10}, n_\text{bg}\times10^{-12})$ — without which Newton reports a false
"convergence failure" on a solution that is in fact converged.

> **The full-edge ground.** A domain-boundary contact captures only ~2
> box-corner nodes — enough to pin $\phi$ (equilibrium) but too weak to anchor the
> continuity equation for a gated DD device. The fix is a thin (1.5 nm) inert
> "edge-metal strip" adjacent to the semiconductor, whose interface captures the
> full column of nodes. This is automated for `"x_lo"`/`"x_hi"` grounds; a
> `"y_lo"`/`"y_hi"` ground on a DD layer is not resolved in the 2-D `(x,z)` builder
> and warns.

---

## 6. Impact ionization (a post-processor)

At very high fields carriers can gain enough energy to knock additional
electron-hole pairs out of the lattice — impact ionization, the seed of avalanche.
DynaMeta computes it as a *post-processor* on a solved DD field using the
Chynoweth model:

$$\alpha_{n,p}(E) = a_{n,p}\,e^{-b_{n,p}/E} \;[\text{m}^{-1}], \qquad I_\text{sub} = \int(\alpha_n|J_n| + \alpha_p|J_p|)\,dV.$$

The built-in constants are van Overstraeten & de Man (1970) for silicon, in SI.
This is quantitative only for *low* multiplication ($I_\text{sub} \ll I$): the
generated carriers do not feed back into Newton, so it cannot model avalanche
breakdown. It feeds the substrate current used by the hot-carrier-injection
reliability model of [[Physics XV Reliability Physics]].

---

## 7. Validation

- **DD reduces to equilibrium.** `validation/gated_dd.py` confirms the 1-D DD
  profile matches the equilibrium Poisson profile to ~10⁻⁴ at zero current, with
  the gate charge $Q(V_g)$ matching the analytic C–V.
- **Gummel == Newton.** `validation/gummel_vs_newton.py` pins the Gummel fixed
  point to the coupled Newton solution (and to the analytic ohmic limit
  $\sigma E L = V$) at machine precision.
- **Bipolar diode.** `validation/bipolar_diode.py` checks the staged solve against
  the Shockley diode equation and the small-signal junction capacitance against
  the analytic depletion formula $C_j = \varepsilon A/W_\text{dep}$.
- **3-D DD.** `validation/carriers_3d_dd.py` confirms sign-correct
  accumulation/depletion and ~0.8 % reduction to the 3-D equilibrium solve at +1 V.
- **Impact ionization** is checked against a closed-form constant-field bar.

References: Scharfetter & Gummel (1969); van Overstraeten & de Man (1970) for the
Chynoweth coefficients; Caughey & Thomas (1967) for velocity saturation; Masetti
(1983) for the impurity mobility.

---

## See also

- [[Physics II Semiconductor Electrostatics]] — the equilibrium model DD reduces
  to, and the Fermi-Dirac/Einstein machinery DD reuses.
- [[Physics IV Quantum Carrier Models]] — when the classical density is wrong
  near the oxide wall.
- [[Physics XIV Transient and Small-Signal Dynamics]] — time-domain and
  small-signal (admittance, switching) extensions of the same DEVSIM device.
- [[Guide Choosing a Carrier Solver]] — when to pay for DD over equilibrium.
- [[Function Reference Carriers DC and Transport]] — every function and signature.
