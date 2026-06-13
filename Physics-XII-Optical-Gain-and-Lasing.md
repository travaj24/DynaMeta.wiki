# Physics XII — Optical Gain and Lasing

> Series chapter 12 of DynaMeta's physics textbook.
> Companion chapters: [[Physics VII The FDTD Engine]],
> [[Physics V The Drude Bridge]], [[Theory and Conventions]].

So far every material has been *passive* — it can only absorb or reshape light. A
gain medium does the opposite: pumped out of equilibrium, it *amplifies*. This
chapter covers DynaMeta's optical-gain physics — the four-level rate equations, the
small-signal gain, the cavity threshold, the standing-wave clamp that pins a laser
above threshold, and the relaxation oscillations — which together let the library
design and verify active metasurfaces and the gain ADE of the
[FDTD engine](Physics-VII-The-FDTD-Engine).

The simple idea: **pump electrons up to a long-lived excited level so there are
more electrons up than down (population inversion); a passing photon then
stimulates them down, cloning itself — that is gain. Put the gain in a cavity and
once the round-trip gain beats the round-trip loss, it lases; above threshold the
gain saturates to exactly cancel the loss, no more.**

The code is `dynameta/optics/gain_medium.py`.

---

## 1. The sign of gain

In the $e^{-i\omega t}$ convention, **loss is $\mathrm{Im}(\varepsilon) > 0$ and
gain is $\mathrm{Im}(\varepsilon) < 0$** (see [[Theory and Conventions]] §1). This
is the opposite sign from some textbook Drude formulas written in $e^{+i\omega t}$,
and getting it right is the whole ball game — a sign slip turns an amplifier into
an absorber. The gain susceptibility at line centre has $\mathrm{Im}(\chi) < 0$ for
a positive inversion, consistent throughout the library.

---

## 2. Four-level rate equations

The standard gain medium is a **four-level** system: a pump lifts electrons from
the ground level 0 to a high level 3, which drains fast to the metastable upper
laser level 2; the lasing transition is 2 → 1; level 1 drains fast to ground. With
a constant pump rate $W_p$ the populations obey a *linear* system $d\mathbf N/dt =
A\mathbf N$ whose matrix $A$ has every column summing to zero — which guarantees
total population is conserved to machine precision. DynaMeta exploits this: rather
than stiff ODE stepping (real lasers span $\tau_{32}/\tau_{21}\sim10^6$), it uses
the exact matrix exponential $\exp(A\Delta t)$ (`FourLevelSystem.evolve`).

*Intuition — the exact answer in one jump instead of a million tiny steps.* A naive
stiff solver would have to creep through this system in steps no longer than the
fastest lifetime, taking a million-fold more steps than the slow level needs just to
stay stable. But the rate equations are *linear*, and for a linear system the exact
state after any interval is a single matrix multiply: the solver forms $\exp(A\Delta
t)$ once and teleports the four populations forward by one whole output time in a
single shot. Because every column of $A$ sums to zero, that matrix is exactly
probability-conserving, so total population stays pinned to machine precision for
free — no accumulating round-off, no shrinking step to chase the stiffness.

The steady-state inversion is

$$\Delta N_\text{ss} = N_2 - N_1 = \frac{W_p N_{0,\text{ss}}(\tau_{21}-\tau_{10})}{1 + W_p(\tau_{10}+\tau_{21}+\tau_{32})},$$

positive (gain) precisely when the metastable lifetime exceeds the lower-level
drain time, $\tau_{21} > \tau_{10}$ — i.e. electrons bottleneck in the upper level.
That bottleneck *is* the inversion.

---

## 3. Small-signal gain and the cavity threshold

The inversion couples to the optical field through a Lorentz-oscillator gain
polarization (the FDTD gain ADE, R20): $\ddot P + \Delta\omega_a\dot P + \omega_a^2 P
= -\kappa\,\Delta N\,E$ with $\kappa = q^2/m_\text{eff}$. The line-centre intensity
gain coefficient is

$$g_0 = \frac{\kappa\,\Delta N}{n c\varepsilon_0\Delta\omega_a}\quad[\text{m}^{-1}],$$

positive for $\Delta N > 0$. Put the medium in a Fabry-Perot cavity of length $L$,
mirror reflectances $R_1, R_2$, internal loss $\alpha_i$, confinement $\Gamma$. The
round-trip survives when gain beats loss, $\Gamma g_\text{th} = \alpha_m + \alpha_i$
with the distributed mirror loss $\alpha_m = \ln(1/R_1R_2)/2L$, giving the
**threshold inversion**

$$\Delta N_\text{th} = \frac{(\alpha_m + \alpha_i)\,n c\varepsilon_0\Delta\omega_a}{\Gamma\kappa}.$$

The cold-cavity photon lifetime uses the *exact* mirror loss (not the low-loss
$1-R$ shortcut): $\tau_p = (2n_g L/c)/(\ln(1/R_1R_2) + 2\alpha_i L)$.

---

## 4. The lasing clamp: a standing-wave subtlety

Above threshold the field grows until the *spatially-averaged* gain clamps back to
threshold — the laser cannot have more net gain than zero in steady state. But in a
*standing-wave* cavity the field is non-uniform, so the local inversion burns down
non-uniformly, $\Delta N(z) = \Delta N_0/(1 + u\sin^2 kz)$ with $u$ the normalised
intracavity intensity. Requiring the mode-weighted average to equal $\Delta N_\text{th}$
gives a transcendental clamp condition:

$$r\cdot\frac{2}{u}\Big(1 - \frac{1}{\sqrt{1+u}}\Big) = 1, \qquad r = \frac{\Delta N_0(W_p)}{\Delta N_\text{th}}.$$

This has the clean exact solution $u = 3$ at $r = 3$ — a fact DynaMeta uses as a
*hard* validation oracle: a full FDTD lasing run must reproduce $u(r{=}3) = 3$. Note
the subtlety, easy to get wrong: $r$ is the *zero-field inversion ratio*, not the
pump ratio $W_p/W_{p,\text{th}}$ — the four-level chain denominator makes those two
differ. The relaxation-oscillation frequency of a perturbed class-B laser is
$\omega_\text{RO} = \sqrt{(r-1)/(\tau_p\tau_{21}) - \gamma_\text{RO}^2}$.

*Intuition — the field grows until its gain is sanded down to exactly match the
loss, not a hair more.* Above threshold the laser is a self-regulating thermostat:
the field amplifies, and as it amplifies it burns down the very inversion that feeds
it, until the round-trip gain it experiences has dropped to *precisely* the
round-trip loss and growth stalls at steady state. The standing-wave twist is that
the burning is uneven — the bright antinodes of the cavity mode chew through their
local inversion far harder than the dim nodes — so the solver cannot just take a
simple gain-over-loss ratio; it must solve the transcendental balance where the
*mode-weighted* gain equals threshold. The clean closed-form payoff, $u = 3$ at $r =
3$, is the checkpoint a full FDTD lasing run has to hit on the nose.

---

## 5. Validation

The lasing physics is gated against five independent oracles in
`validation/fdtd_lasing_cavity.py`, comparing the closed-form formulas to a full
~6–8 minute FDTD run:

- **Gate A** — cold-cavity ring-down measures $\tau_p$ within 5 % of
  `cavity_photon_lifetime_s`.
- **Gate B** — the net envelope growth/decay rate straddles zero at the right pump.
- **Gate C** — the standing-wave clamp ratio matches the transcendental oracle
  ($u = 3$ exactly at $r = 3$).
- **Gate D** — the relaxation-oscillation frequency lands in the $[hot, cold]$
  $\tau_p$ bracket.
- **Gate E** — total population conserved to < 10⁻⁹ after 45 ps.

Plus the worked design point pinned in `tests/` (e.g. $\tau_p = 87.8$ fs,
$\Delta N_\text{th} = 8.99\times10^{23}$ m⁻³, to 0.2 %), and the conservation /
inversion identities to ~10⁻¹².

---

## See also

- [[Physics VII The FDTD Engine]] — the gain ADE and the full lasing simulation.
- [[Physics XIII Inverse Design and Topology Optimization]] — designing active
  structures with the differentiable forward model.
- [[Function Reference Inverse Design and Optimization]] — `FourLevelSystem`, the
  cavity formulas, every signature.
