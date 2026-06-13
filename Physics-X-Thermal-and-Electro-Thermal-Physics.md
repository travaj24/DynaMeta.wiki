# Physics X — Thermal and Electro-Thermal Physics

> Series chapter 10 of DynaMeta's physics textbook.
> Companion chapters: [[Physics IX Modulation Mechanisms]],
> [[Physics XIV Transient and Small-Signal Dynamics]],
> [[Physics XV Reliability Physics]], [[Theory and Conventions]].

Heat is unavoidable in a real modulator: the gate leaks, the ENZ layer absorbs,
the metal Ohmic-heats. Temperature then feeds back into the optics through the
thermo-optic effect and into the carrier statistics, and it is the dominant driver
of the reliability mechanisms in [[Physics XV Reliability Physics]]. This chapter
covers DynaMeta's thermal solvers — the steady and transient heat equation by
finite elements, the two-temperature electron/lattice model for ultrafast
absorption, the Kirchhoff transform for temperature-dependent conductivity, and the
electro-thermal Picard loop that closes the field → heat → temperature cycle.

The simple idea: **heat obeys a diffusion equation just like charge — it flows down
a temperature gradient at a rate set by the thermal conductivity, piles up where
it is generated, and reaches steady state when what flows out the heat sink equals
what is generated. The wrinkles are when the conductivity itself depends on
temperature, and when the electrons get hot faster than the lattice can follow.**

The code is `dynameta/carriers/thermal.py`, `thermal_fem/` (steady, transient,
two-temperature, Kirchhoff), `electrothermal.py`, and `carrier_heating.py`.

---

## 1. The heat equation and its 1-D analytic limit

Heat conduction obeys

$$\rho C_p\frac{\partial T}{\partial t} = \nabla\cdot(k\,\nabla T) + Q,$$

with thermal conductivity $k$, volumetric heat capacity $\rho C_p$, and a heat
source $Q$ (Joule heating, optical absorption). In steady state with a layered
geometry and no internal source, the heat *flux* $q$ is uniform (conservation), and
the temperature rises across each layer by $\Delta T_i = q\,R_i$ with thermal
resistance $R_i = d_i/k_i$ — the exact thermal analogue of the series-capacitor
voltage divider of [[Physics II Semiconductor Electrostatics]]. This closed form
(`steady_layered_temperature`) is the analytic oracle every FEM solver must reduce
to when $Q = 0$.

A useful timescale falls straight out: a layer of thickness $L$ thermalises in
$\tau \sim \rho C_p L^2/k$. For a 100 nm ITO film this is ~30 ps — much slower than
the femtosecond optical transit but much faster than the device's electrical RC,
which is why thermal and carrier dynamics decouple cleanly in the transient model.

---

## 2. Thermal FEM: steady and transient

For real (2-D/3-D, patterned) geometries the heat equation is solved by H¹ finite
elements (`thermal_fem/steady.py`, `transient.py`), Dirichlet $T = T_\text{sink}$
on the bottom, an inflow flux on top, insulated lateral faces. The weak form is the
standard $\int k\,\nabla T\cdot\nabla v = \int Q v + \int_\text{top} q_\text{flux} v$.

The transient solve uses the **θ-method**:

$$(\mathbf{M} + \theta\Delta t\,\mathbf{K})T^{n+1} = \mathbf{M}T^n - (1-\theta)\Delta t\,\mathbf{K}T^n + \Delta t\big[(1-\theta)f^n + \theta f^{n+1}\big],$$

with $\theta = 1$ (backward Euler, unconditionally stable and monotone — the
default) or $\theta = 0.5$ (Crank-Nicolson, second-order but can ring on sharp
transients). For constant $k$ the system matrix is factored once and only the
right-hand side reassembles each step. (An internal detail: the mesh is built in
nanometres, so the volumetric source scales as $Q/S^2$ and the surface flux as
$q/S$ with $S = 10^9$ — get this wrong and you get a silent factor-of-$S^3$ error.)

*Intuition — each tick is a tiny accounting of heat in versus heat out.* At every
time step the solver does a local ledger at each mesh point: it weighs how fast that
point's temperature is allowed to change against how much heat is diffusing in from
its hotter neighbours plus whatever is generated locally, then nudges the whole field
forward by one small $\Delta t$. Backward Euler ($\theta=1$) is the cautious
bookkeeper — it evaluates the diffusion using the *new* temperatures it is solving
for, which is why it never overshoots and never blows up no matter how large the step:
it can only ever relax the field smoothly toward steady state. Crank-Nicolson is
faster and more accurate but splits the difference between old and new, so on a sharp
turn-on it can ring like a struck bell before settling. Watching it run, you see a
settling temperature field that quietly slumps toward the steady-state profile of
Section 1, one stable step at a time.

---

## 3. The two-temperature model: when electrons outrun the lattice

When an optical pump dumps energy into the electrons, they thermalize among
themselves in ~10 fs (electron-electron scattering) reaching a high electron
temperature $T_e$, while the lattice stays cold and only heats over ~1 ps through
electron-phonon coupling. A single temperature cannot capture this sub-picosecond
rise and picosecond relaxation. The **two-temperature model** uses two coupled heat
equations:

$$C_e(T_e)\frac{\partial T_e}{\partial t} = \nabla\cdot(k_e\nabla T_e) - G_{e\text{-}l}(T_e - T_l) + S_e, \qquad C_l\frac{\partial T_l}{\partial t} = \nabla\cdot(k_l\nabla T_l) + G_{e\text{-}l}(T_e - T_l) + S_l,$$

with the electronic heat capacity $C_e \propto T_e$ for a degenerate gas. The
coupling block $G_{e\text{-}l}(T_e - T_l)$ must enter the FEM stiffness with the
*dissipative* sign (positive semi-definite); the flipped sign is anti-dissipative
and the temperatures blow up exponentially.

*Intuition — electrons and lattice run on two different clocks.* The pump light
couples almost entirely to the lightweight electrons, so they heat first, in
femtoseconds, while the heavy ions of the lattice barely notice. Only later does that
energy leak across into the slow, massive lattice over picoseconds. The solver
therefore carries **two** coupled temperature fields side by side and steps them
together: a fast, easily-warmed $T_e$ that the pump source feeds directly, and a
sluggish $T_l$ that warms only second-hand. The coupling term $G_{e\text{-}l}(T_e-T_l)$
acts like a spring stretched between the two — it continuously drains heat out of the
hot electrons and into the cold lattice at a rate set by how far apart their
temperatures are, until the two clocks finally read the same time and the spring goes
slack. The lumped version
(`two_temperature_response`, a stiff ODE solved by BDF) and the spatially-resolved
FEM (`solve_thermal_twotemp_fem`) agree in the insulated limit — the validation
seam. This is the engine of the ENZ optical nonlinearity: hot electrons (via
`carrier_heating.py`) raise the band-averaged optical mass (Sommerfeld expansion)
and the phonon damping, pushing the Drude permittivity through ENZ — a self-induced
modulation fed back into the [transient optics](Physics-XIV-Transient-and-Small-Signal-Dynamics).

---

## 4. The Kirchhoff transform: temperature-dependent conductivity for free

Real materials have $k = k(T)$, which makes the steady heat equation *nonlinear*.
The **Kirchhoff transform** is a beautiful trick that linearises it exactly. Define
the Kirchhoff potential

$$\Theta(T) = \int_{T_\text{sink}}^T k(T')\,dT' \quad\Rightarrow\quad \nabla\cdot(k(T)\nabla T) = \nabla^2\Theta.$$

The nonlinear conductivity is absorbed into the change of variable, leaving a
*linear* Laplace problem $\nabla^2\Theta = -Q$. One linear FEM solve gives $\Theta$;
the temperature is recovered pointwise by the monotone inversion $T = \Theta^{-1}$
(Brent's method).

*Intuition — switch to log-paper and the bent curve becomes a straight line.*
Because $k$ rises or falls with $T$, the steady heat equation is genuinely nonlinear:
solve it directly and you would have to iterate, guessing $T$, recomputing $k(T)$,
re-solving, over and over. The Kirchhoff transform sidesteps all of that by
inventing a new variable $\Theta$ that has already swallowed every bit of the
temperature-dependence of $k$ inside its definition. In that variable the problem is
an ordinary linear Laplace solve — the solver does it in **one shot**, no iteration —
and only afterward un-bends the answer back to real temperature through a single
monotone table lookup $T=\Theta^{-1}$. It is the same move as plotting an
exponential on log-paper so that the awkward curve straightens out, doing the easy
straight-line work, then reading the answer back off the curved axis. The off-switch ($k$ const) reproduces the linear solver
byte-identically. The single-material FEM version
(`solve_thermal_kirchhoff_fem`) needs one global $k(T)$ (different per-layer
$k_i(T)$ break $\Theta$-continuity at interfaces); the exact multi-layer case is
handled in 1-D by walking layer-by-layer (`solve_thermal_kirchhoff_layered_1d`),
and the transient $k(T)$ case falls back to a per-step Picard re-assembly.

---

## 5. The electro-thermal Picard loop

The full coupling is a fixed point: the electric field drives Joule heating, the
heating raises the temperature, the temperature changes the conductivity (and hence
the heating). `solve_electrothermal_picard` closes it:

1. Solve electrostatics → $|E|^2$ per layer.
2. Joule source $Q_i = \sigma_i(T_i)|E_i|^2$.
3. Thermal FEM → $T_i$.
4. Under-relax $T_i$ and repeat until $\max|\Delta T| < \text{tol}$.

*Intuition — a thermostat hunting for the temperature it already believes.* The
three quantities chase each other in a circle: the field heats the device (Joule),
the heat shifts the conductivity, and the shifted conductivity changes the heating.
The Picard loop breaks the circle by *assuming* an answer and checking it against
itself — it guesses a temperature, computes the heating that temperature would imply,
solves the heat equation to see what temperature that heating actually produces, then
blends the guess with the result (the under-relaxation keeps it from over-correcting
and oscillating). Each pass the assumed and the computed temperature get closer; the
loop stops the moment the temperature it fed in equals the temperature it gets back
out. That self-consistent fixed point is the real operating temperature of the
device, and it is exactly the value handed off to the thermo-optic model downstream.

The thermal stiffness is factored once outside the loop; only the Joule load
reassembles. An energy-balance cross-check (`total_joule_W` vs
`total_sink_outflux_W`) confirms conservation. The factory
`electrothermal_extra_fields` exposes this as an `extra_fields(bias) -> {"T": …}`
closure that feeds the `ThermoOpticModel` of
[[Physics IX Modulation Mechanisms]] — closing the loop from gate bias to optical
index through temperature.

---

## 6. Validation

- **Steady reduction.** `solve_thermal_fem` reduces to `steady_layered_temperature`
  exactly when $Q = 0$; the transient solve converges to it as $t\to\infty$.
- **Two-temperature seam.** The insulated-bottom spatially-resolved 2T FEM reduces
  to the lumped `two_temperature_response` ODE; constant pump with $G_{e\text{-}l}=0$
  gives $T_e$ linear in $t$.
- **Kirchhoff.** Constant $k$ → byte-identical to the linear solver; the layered
  1-D constant-$k$ case → `steady_layered_temperature`.
- **Electro-thermal.** Energy balance (`total_joule_W` vs sink outflux); the
  `max_iter=1` weak-coupling limit is a gated reference.

---

## See also

- [[Physics IX Modulation Mechanisms]] — the thermo-optic effect this feeds.
- [[Physics XIV Transient and Small-Signal Dynamics]] — carrier heating and the
  ENZ optical nonlinearity that uses the two-temperature model.
- [[Physics XV Reliability Physics]] — temperature drives every Arrhenius
  degradation rate.
- [[Function Reference Carriers Quantum Thermal and Dynamics]] — every thermal
  solver and signature.
