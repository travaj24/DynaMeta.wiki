# Physics XI — Liquid-Crystal and Magnetization Dynamics

> Series chapter 11 of DynaMeta's physics textbook.
> Companion chapters: [[Physics IX Modulation Mechanisms]],
> [[Physics XIV Transient and Small-Signal Dynamics]], [[Theory and Conventions]].

[[Physics IX Modulation Mechanisms]] showed how a liquid-crystal director angle or
a magnetization direction maps to a permittivity. This chapter is where those
*states* come from: the order-parameter dynamics that turn a control signal into a
director tilt or a magnetization vector. Both are governed by a torque balance —
an elastic (or anisotropy) restoring torque against a field-driven torque against a
viscous (or damping) drag — and both have a beautiful threshold/relaxation
structure that sets the modulator's switching speed.

The simple idea: **a liquid-crystal molecule and a magnetic moment are both little
arrows that want to point a certain way (set by elasticity or anisotropy); a field
tries to rotate them; friction sets how fast they turn. The physics is the torque
balance, and the speed is set by how strong the field is versus how stiff and how
viscous the medium is.**

The code is `dynameta/carriers/lc_director.py`, `lc_director_2d.py`,
`lc_dynamics.py`, and `llg.py`.

---

## 1. Liquid-crystal elasticity: the Frank-Oseen energy

A nematic liquid crystal is a fluid of rod-like molecules that locally align along
a unit-vector **director** $\hat n(\mathbf r)$. Distorting the director costs elastic
energy, captured by the **Frank-Oseen** free-energy density:

$$f = \tfrac12 K_{11}(\nabla\cdot\hat n)^2 + \tfrac12 K_{22}(\hat n\cdot\nabla\times\hat n)^2 + \tfrac12 K_{33}|\hat n\times\nabla\times\hat n|^2,$$

with the three Frank constants penalising **splay** ($K_{11}$), **twist**
($K_{22}$), and **bend** ($K_{33}$). The library implements one-, two-, and
three-constant models. An applied field adds a dielectric energy
$f_\text{elec} = -\tfrac12\varepsilon_0\Delta\varepsilon E^2\sin^2\theta$ (for a
positive-anisotropy nematic), and the equilibrium director minimises the total —
an Euler-Lagrange torque balance.

---

## 2. The Freedericksz transition

Below a threshold voltage nothing happens — the elastic torque wins and the cell
stays flat. Above it the director tilts toward the field. The remarkable result is
that the **Freedericksz threshold** is *independent of cell thickness*:

$$V_\text{th} = \pi\sqrt{\frac{K}{\varepsilon_0\,\Delta\varepsilon}}.$$

The reason is a clean cancellation: the elastic restoring torque scales as
$K\theta/d^2$ and the dielectric driving torque as
$\varepsilon_0\Delta\varepsilon(V/d)^2\theta$ — the $d$'s cancel because the
boundary condition is *constant voltage*, not constant field. This is one of those
results where the math (`freedericksz_threshold_V`) and the intuition land in
exactly the same place: a thicker cell has a weaker field for the same voltage, but
also a softer elastic spring, and the two effects exactly trade off.

Above threshold the tilt profile is found by an elliptic-quadrature bisection
(`director_profile`, the exact 1-constant reference) or a robust boundary-value
solve through the pitchfork (`director_profile_bvp`, two-constant, with voltage
continuation), and the cell acts as a **voltage-controlled wave plate** — the
fixed birefringence $n_e, n_o$ is rotated, tuning the effective index a beam sees.
A 2-D solver (`director_profile_2d`) handles laterally-patterned gates with
fringing fields by relaxing the director on a Laplace electrostatic field. Chiral
/ twisted-nematic cells add an azimuthal twist and the Gooch-Tarry transmission.

*Intuition — the threshold is a tug-of-war, and past it the solver has to jump to the tilted rope.* Below threshold the elastic "stiffness" of the director wins: the field's torque cannot overcome the spring that anchors the molecules flat, so the only solution is the flat one. Crank the voltage past $V_\text{th}$ and the field's torque finally out-pulls the spring, and the molecules tilt. The catch for the solver is that this is a *pitchfork* bifurcation — right at threshold the flat solution does not vanish, it just goes unstable, so a naive minimizer started cold will happily sit on the still-valid-looking flat branch and report "nothing happened." That is why `director_profile_bvp` ramps the voltage up from just above threshold and *seeds* a small tilt: it nudges the solver onto the new tilted branch and then follows it by continuation, instead of trying to find the tilt from a standing start where the flat answer is a trap.

> **A convention warning.** Two angle conventions coexist: the 1-constant solver
> uses the *plate-plane* convention ($\theta = 0$ planar), the BVP/dynamics use the
> *field-axis* convention ($\theta = 0$ homeotropic). The bridge
> `director_to_extra_fields` applies the $\pi/2$ flip exactly once — never write
> ad-hoc `pi/2 - theta` at call sites.

---

## 3. Ericksen-Leslie director dynamics

Switching *speed* comes from the rotational-viscosity torque balance
(Ericksen-Leslie):

$$\gamma_1\frac{\partial\theta}{\partial t} = K_\text{eff}\frac{\partial^2\theta}{\partial z^2} + (K_{11}-K_{33})\sin\theta\cos\theta\,(\theta')^2 - \varepsilon_0\Delta\varepsilon E^2\sin\theta\cos\theta,$$

with $\gamma_1$ the rotational viscosity. Solved by the method of lines (BDF in
time, a 3-point Laplacian in space). The slowest field-off relaxation mode decays
with the analytic time constant

$$\tau = \frac{\gamma_1 d^2}{K\pi^2},$$

which is the validation oracle (`LCDynamics.tau_1const_s`). The intuition: turn the
field off and the elastic energy relaxes the director back to flat, diffusively,
on a timescale set by viscosity over elasticity. An optional backflow model (an
effective viscosity reduced by the Leslie coefficients) speeds up reorientation —
treated as an upper bound, since the local model neglects the wall flow boundary
conditions.

*Intuition — the time integration is molasses-damped un-tilting, not a snap.* Cut the field and the molecules do not spring back to flat in an instant: they have to turn through a viscous fluid, like an arrow embedded in honey. The method-of-lines solver marches the tilt angle $\theta(z,t)$ forward step by step, and at every step it weighs two opposing torques against each other — the elastic restoring torque ($K\,\partial^2\theta/\partial z^2$) that wants the director flat, pulling against the rotational drag ($\gamma_1\,\partial\theta/\partial t$) that resists any turning. Because the spring is weak and the drag is heavy, the cell eases back rather than ringing; the slowest mode bleeds off exponentially on the timescale $\gamma_1 d^2/(K\pi^2)$, which is exactly the decay the solver should reproduce.

---

## 4. Landau-Lifshitz-Gilbert magnetization dynamics

For a magneto-optic modulator the state is a unit magnetization $\hat m = \mathbf M/M_s$
evolving under the **Landau-Lifshitz-Gilbert (LLG)** equation:

$$\frac{d\hat m}{dt} = -\frac{\gamma_0\mu_0}{1+\alpha^2}\Big[\hat m\times\mathbf H_\text{eff} + \alpha\,\hat m\times(\hat m\times\mathbf H_\text{eff})\Big],$$

with the effective field $\mathbf H_\text{eff} = \mathbf H_\text{applied} +
H_K(\hat m\cdot\hat u)\hat u - M_s\mathbf N\hat m$ combining the applied field,
the uniaxial anisotropy ($H_K = 2K_u/\mu_0 M_s$), and the demagnetisation tensor
$\mathbf N$. The two terms have distinct physical jobs:

- The first term is **Larmor precession** — $\hat m$ orbits $\mathbf H_\text{eff}$
  at $\omega_L = \gamma_0\mu_0|\mathbf H_\text{eff}|$ with $|\hat m|$ exactly
  conserved.
- The second (double cross-product) is **Gilbert damping** — always opposing the
  precessional velocity, it spirals $\hat m$ toward $\mathbf H_\text{eff}$ while the
  energy monotonically decreases.

So $\alpha = 0$ is pure precession (energy conserved); $\alpha > 0$ is a ring-down
spiral to alignment. The explicit $\mu_0$ in the coefficient is essential because
$\mathbf H$ is in A/m while the torque needs $B = \mu_0 H$. Integrated by BDF with
per-step unit-sphere renormalization (`LLGMacrospin.simulate`). The resulting
$\hat m(t)$ feeds the `VectorMagnetoOpticModel` of
[[Physics IX Modulation Mechanisms]] via the `llg_extra_fields` driver.

*Intuition — the magnetization is a tetherball that orbits before it settles.* The vector $\hat m$ does not simply swing to point along the field — it *orbits* the field. The first term is Larmor precession, the same way a spinning top sweeps a cone around gravity instead of falling straight down; on its own it would orbit forever. The second term, Gilbert damping, is the friction in the tether: it always drags $\hat m$ a little toward the field axis, so the orbit slowly spirals inward like a tetherball winding down its pole. The solver time-steps this orbit-and-spiral together, and crucially it renormalizes $\hat m$ back to unit length after every step — so $|\hat m| = 1$ is held exactly (precession only rotates, it never stretches) while the magnetic energy slides monotonically downhill to the aligned state.

---

## 5. Wiring dynamics into the pipeline

The `drivers/state_glue.py` factories run these state solvers to steady state under
the bias and hand the result to the optical bridge:

- `lc_extra_fields(V_of_bias)` → solves the director BVP at each bias, returns
  `{"director_angle_rad": …}`.
- `llg_extra_fields(macrospin, H_of_bias, t_settle_s, m0)` → settles the LLG and
  returns `{"m_vector": …}` (it *raises* if the trajectory has not settled — no
  silent unconverged state).
- `pcm_extra_fields(...)` → the phase-change kinetics of
  [[Physics XIV Transient and Small-Signal Dynamics]].

---

## 6. Validation

- **Freedericksz threshold.** `freedericksz_threshold_V` is the exact
  $V_\text{th}$; the elliptic-quadrature profile converges onto it from above.
- **Static vs dynamic.** `LCDynamics.simulate` steady state matches
  `director_profile_bvp` to < 0.04°; weak-anchoring dynamics match the
  Rapini-Papoular static BVP to < 0.5°.
- **Relaxation time.** `tau_1const_s = γ₁d²/(Kπ²)` is the field-off decay oracle.
- **LLG.** Pure precession conserves $|\hat m| = 1$ and gives the Larmor frequency;
  the nonlinear axial ring-down has a closed-form $\tan(\theta/2)$ decay; energy is
  a Lyapunov function for $\alpha > 0$; Stoner-Wohlfarth switching occurs at $H_K/2$
  at 45°.

---

## See also

- [[Physics IX Modulation Mechanisms]] — the LC uniaxial tensor and the
  magneto-optic gyrotropic tensor these states drive.
- [[Physics XIV Transient and Small-Signal Dynamics]] — PCM switching kinetics and
  the time-domain optical response.
- [[Function Reference Carriers Quantum Thermal and Dynamics]] — every signature.
