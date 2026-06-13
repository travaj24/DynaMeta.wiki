# Physics XIV — Transient and Small-Signal Dynamics

> Series chapter 14 of DynaMeta's physics textbook.
> Companion chapters: [[Physics III Drift-Diffusion Transport]],
> [[Physics X Thermal and Electro-Thermal Physics]],
> [[Physics IX Modulation Mechanisms]], [[Theory and Conventions]].

The forward pipeline computes the *steady* optical response at each bias. But a
modulator is judged by how *fast* it switches and what its small-signal bandwidth
is. This chapter covers the time- and frequency-domain machinery: large-signal
carrier transients, small-signal AC admittance, the switching kinetics of
phase-change and liquid-crystal states, and the transient-optics loop that turns a
carrier-density trajectory into the modulator's $R(t)$ waveform.

The simple idea: **switching speed is set by how fast the controlling state can
change — the gate RC for carriers, the crystallization kinetics for a phase-change
material, the viscous relaxation for a liquid crystal — and the optical response
follows quasi-statically, because light settles in femtoseconds while the state
changes in picoseconds or longer.**

The code is `dynameta/carriers/transient.py`, `ac_analysis.py`, `switching.py`,
and `dynameta/transient_optics.py`.

---

## 1. Large-signal carrier transients

To see how the accumulation layer fills after a voltage step, the DEVSIM device of
[[Physics III Drift-Diffusion Transport]] is integrated forward in time with an
adaptive BDF1 scheme (`transient_step`). The time derivative enters through the
carrier-charge node models (`NCharge`/`PCharge`) — the same charge term that, in a
DC solve, is dormant. The step controller grows $\Delta t$ on accepted steps and
halves it on a Newton failure, down to a $10^{-19}$ s floor. A practical caution:
the initial step must not be far smaller than the device's RC time, or the
charge/$\Delta t$ term dominates and ill-conditions the Jacobian.

*Intuition — the transient solve is a movie of the gate charging, frame by frame.*
The solver walks the device through real time, and at every step it asks the same
question: given the voltage a little later, where must the carriers settle so that
current, charge, and field all balance? It answers with a Newton solve at that
instant, then takes a step forward. When the device is coasting calmly it stretches
the step to cover more time per frame; when Newton starts to struggle near a fast
transition it shrinks back down — exactly like a video that drops to slow-motion for
the action and fast-forwards through the quiet parts. The result is a sequence of
self-consistent snapshots that, played in order, show the accumulation layer
filling.

---

## 2. Small-signal AC admittance

For the small-signal *bandwidth*, DEVSIM's linearised frequency-domain (ssac)
solver computes the complex device admittance $Y(f)$ at a DC operating point from a
unit AC excitation. The capacitance and conductance fall straight out:

$$Y(f) = -\frac{I_\text{source}(f)}{V_\text{AC}}, \qquad C(f) = \frac{\mathrm{Im}(Y)}{\omega}, \qquad G(f) = \mathrm{Re}(Y).$$

The sign convention gives $C > 0$ for a passive capacitor (current flows *into* the
source), validated against the parallel-plate $C = \varepsilon_0\varepsilon_r/d$.
The contact is wired to a circuit AC source (`setup_circuit_contact`); the sweep is
`ssac_admittance(frequencies)`. This is the device-physics route to the gate
capacitance that, with the access resistance, sets the RC-limited modulation
bandwidth — the analysis-side `lumped_rc_bandwidth` and `modulator_figure_of_merit`
helpers (see [[Function Reference Analysis Viz and IO]]) roll it into an
$f_\text{3dB}$.

*Intuition — ssac taps the device and listens to how it rings.* Hold the DC
operating point perfectly still, then wiggle the voltage by an infinitesimal sine.
The solver linearises around that fixed point and reports two numbers: the part of
the current that swings in step with the voltage (the conductance $G$) and the part
that lags a quarter cycle behind it (the capacitance $C$). Because the device is
just a fixed linear RC in this tiny neighbourhood, a single frequency sweep reveals
the *entire* admittance — there is no need to re-solve the nonlinear physics at each
tone, only to ask how the already-frozen device passes a small jiggle through. That
is why one cheap linear solve per frequency hands you the whole $Y(f)$ curve.

---

## 3. Switching kinetics: phase-change and liquid-crystal

Non-carrier states switch by their own kinetics (`switching.py`):

**Phase-change (JMAK).** Crystallization of a phase-change material follows the
Johnson-Mehl-Avrami-Kolmogorov isokinetic rule with an Arrhenius rate:

$$x(t) = 1 - e^{-\theta^n}, \qquad \theta(t) = \int_0^t K(T)\,dt', \qquad K(T) = K_0\,e^{-E_a/k_BT}.$$

A melt-quench above $T_\text{melt}$ resets to amorphous; below the glass
temperature nothing changes. `PCMSwitching` gives the fixed-exponent Avrami model;
`PCMClassicalNucleation` resolves it into separate nucleation and growth rates
(classical nucleation theory + an exact O(n) moment scheme) with the correct
$n = 3$ (growth-only) and $n = 4$ (nucleation + growth) limits. The crystalline
fraction $x$ feeds the `PCMModel` Bruggeman blend of
[[Physics IX Modulation Mechanisms]] via `pcm_extra_fields`.

**Liquid-crystal relaxation.** The field-off director decays exponentially with the
single-constant time $\tau = \gamma d^2/(K\pi^2)$ (`LCRelaxation`) — the same
relaxation time derived in [[Physics XI Liquid-Crystal and Magnetization Dynamics]].

---

## 4. Transient optics: the R(t) waveform

The quasi-static optical response of the modulator as its state evolves is computed
by `optical_transient_response`, which chains three physics stages at each instant:

1. **Carrier dynamics** → $n(z, t)$. Either the large-signal RC charging model
   $n(t) = n_\text{off} + (n_\text{on} - n_\text{off})(1 - e^{-t/\tau})$
   (`rc_accumulation`), or an externally-supplied DEVSIM transient.
2. **Free-carrier Drude permittivity** → $\varepsilon(z, t)$, resolving the depth
   profile across the accumulation layer including the ENZ crossing.
3. **Coherent TMM** → $R(t)$, $T(t)$. A `LayeredStack` is assembled and solved at
   each carrier snapshot.

This is the **quasi-static approximation**: the optical field is solved in steady
state at each carrier snapshot, valid because the carrier dynamics ($\tau\sim$
10–100 ps) are far slower than the optical settling (~10 fs).

*Intuition — light is fast enough that the solver can treat every carrier snapshot
as frozen.* The optical field finishes ringing into its steady reflectance in
femtoseconds, while the carriers it sees take picoseconds to move — a thousandfold
slower. So the solver never has to chase a moving target: at each instant it grabs
the current carrier profile, treats it as a still photograph, and computes the plain
static reflectance of *that* frozen stack. The $R(t)$ waveform is then just those
stills laid end to end — recomputing the steady reflectance at each moment's carrier
density and flipping through them fast enough that the sequence looks like a moving
picture. An optional
`drude_of_t(t)` callback supplies a per-instant material model — for example a
carrier-heating coupling where the hot-electron temperature (from the
[two-temperature model](Physics-X-Thermal-and-Electro-Thermal-Physics)) raises the
effective mass and damping, producing a self-induced ENZ nonlinearity. The returned
front-ITO permittivity trajectory $\varepsilon_\text{front}(t)$ tracks the ENZ
crossing directly (it starts with $\mathrm{Re}(\varepsilon) > 1$ and ends with
$\mathrm{Re}(\varepsilon) < 1$).

---

## 5. Validation

- **Transient → DC.** `validation/transient_diode.py` confirms the final bias of a
  BDF1 transient settles to the independent DC solution to ~10⁻⁶.
- **AC capacitance.** `validation/ac_capacitance.py` checks the ssac junction
  capacitance against the parallel-plate / depletion analytic $C$.
- **Switching limits.** PCM `integrate()` reduces to the closed-form isothermal
  Avrami at constant $T$; the classical-nucleation model reduces to the $n = 3$ and
  $n = 4$ limits.
- **Transient optics.** `tests/test_transient_optics.py` checks the $t{=}0$ and
  $t{\to}\infty$ endpoints against the static TMM at the OFF/ON densities, a
  modulation contrast $> 0.03$, the ENZ crossing, and monotonic turn-on.

---

## See also

- [[Physics III Drift-Diffusion Transport]] — the DEVSIM device these transients
  integrate.
- [[Physics X Thermal and Electro-Thermal Physics]] — carrier heating and the
  two-temperature model that drives the ENZ nonlinearity.
- [[Physics IX Modulation Mechanisms]] / [[Physics XI Liquid-Crystal and Magnetization Dynamics]]
  — the PCM and LC states whose kinetics live here.
- [[Function Reference Carriers Quantum Thermal and Dynamics]] — every signature.
