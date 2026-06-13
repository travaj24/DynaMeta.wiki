# Physics I — The Tunable Metasurface Modulator

> Series chapter 1 of DynaMeta's physics textbook.
> Companion chapters: [[Physics II Semiconductor Electrostatics]],
> [[Physics V The Drude Bridge]], [[Theory and Conventions]] (reference card).

The rest of this wiki is organised around *doing* — declaring devices, solving
carrier fields, computing spectra. This chapter is the physical story those
computations tell. We start from the question "what is a tunable metasurface
modulator and why is it hard to simulate?", build the device from its three
physical sub-problems, and end with a map of which later chapter solves which
piece. No equation here is heavy; the heavy ones live in the chapters this one
points to. The goal is intuition you can hang the rest of the library on.

If a single sentence summarises the chapter it is this: **a tunable metasurface
modulator is an optical resonator whose resonance you steer by electrically
moving charge into a sub-wavelength film, and simulating it means solving — in
order — where the charge goes, what permittivity that charge produces, and how
light scatters off the resulting structure.**

---

## 1. What a metasurface is, and why "tunable" is the hard word

A **metasurface** is a flat optical element patterned with sub-wavelength
features — pillars, patches, slits — that together behave like an effective
optical medium with properties you cannot get from a natural material: a chosen
phase profile, a chosen polarisation response, a chosen resonance. Because the
features are smaller than the wavelength, an incoming wave does not "see" the
individual elements; it sees an averaged, engineered response. A static
metasurface is set at fabrication time.

A **tunable** metasurface adds a knob: an applied voltage (or temperature, or
magnetic field, or optical pump) that changes the effective medium *after*
fabrication, in real time. This is what turns a fixed lens into a beam-steerer, a
fixed filter into a modulator, a fixed reflector into a spatial light modulator
pixel. The knob is the whole point — and the knob is what makes the simulation
multi-physics. A static metasurface is one electromagnetics problem. A tunable
one is an electromagnetics problem whose *input* (the permittivity map) is itself
the output of a semiconductor problem.

DynaMeta exists to chain those problems correctly.

---

## 2. The three sub-problems

Take the canonical device — the Park 2021 ITO nanopatch reflector of the
[[Tutorial The Park 2021 Modulator|tutorial]] — and ask what determines its
reflectance at 1550 nm under +2 V. Three independent physics problems hide in
that one number.

### 2.1 Electrostatics: where does the charge go?

The metal patch and the back mirror are the two plates of a capacitor; the gate
oxides (HfO₂, Al₂O₃) are the dielectric between them; and the thin ITO film sits
inside that dielectric stack. Apply a voltage and the device charges like any
capacitor — but because ITO is a semiconductor, the charge does not sit on a
metal surface as a sheet; it forms a **diffuse accumulation (or depletion)
layer** inside the ITO, with a spatial profile $n(z)$ set by the balance between
the gate field pulling electrons in and the electrons' own electrostatic
repulsion pushing back. Finding $n(z)$ is a nonlinear **Poisson** problem, and
because ITO is *degenerate* (so many electrons that quantum statistics matter), it
must be solved with full **Fermi-Dirac** statistics, not the textbook Boltzmann
approximation. This is Stage 1; the physics is
[[Physics II Semiconductor Electrostatics]].

The simple idea: *a capacitor's charge is set by its capacitance, and the gate
capacitance is set by the DC permittivity of the oxide stack.* This is why
DynaMeta insists on a separate `eps_static_dc` for the oxides — get the
capacitance wrong and you get the accumulated charge, and hence everything
downstream, wrong.

### 2.2 The Drude response: what permittivity does that charge produce?

ITO's free electrons respond to an optical field exactly like the electron sea in
a metal — they slosh, with inertia (their effective mass) and friction (their
scattering rate). That sloshing is the **Drude model**, and it gives ITO a
permittivity that depends on the electron density $n$:

$$\varepsilon(\omega, n) = \varepsilon_\infty - \frac{\omega_p^2(n)}{\omega^2 + i\,\omega\,\gamma}, \qquad \omega_p^2(n) = \frac{n\, e^2}{\varepsilon_0\, m_\text{opt}}.$$

The plasma frequency $\omega_p$ — the natural frequency of the electron sea — rises
with $n$. The remarkable consequence is that somewhere in the near-IR the real
part of $\varepsilon$ passes through **zero**. This is the **epsilon-near-zero
(ENZ)** condition, and it is the engine of the whole device: near ENZ the optical
field is hugely enhanced and the index changes violently for a small change in
$n$. Move the carriers (Stage 1) and you move the ENZ wavelength — a small
electrical push becomes a large optical change. This is Stage 2; the physics is
[[Physics V The Drude Bridge]].

The simple idea: *the electron sea has a natural frequency; below it the material
reflects like a metal, above it it transmits like a dielectric, and right at it —
ENZ — the material is exquisitely sensitive.* Gating slides that crossover point.

### 2.3 Full-wave optics: how does light scatter off the structure?

Now you have a 3-D map of permittivity in a sub-wavelength unit cell — the gold
patch, the oxides, the bias-dependent ITO with its ENZ sheet, the mirror — and a
plane wave coming in. You must solve **Maxwell's equations** in that structure
and extract the reflected, transmitted, and absorbed power. The patch-over-mirror
geometry forms a **gap-plasmon resonator**: a standing optical mode trapped in
the oxide gap, whose resonance wavelength depends on the gap's effective index —
which the ENZ layer controls. This is Stage 3, and DynaMeta offers five ways to
solve it (finite-element, FDTD, RCWA, PMM, TMM), covered in
[[Physics VI Optical Finite-Element Maxwell]] through
[[Physics VIII RCWA PMM and TMM Backends]].

The simple idea: *the patch and mirror trap light in a tiny cavity; the cavity's
note depends on what fills it; gating retunes the filling, so the device reflects
a different colour.*

---

## 3. Why the coupling is the hard part

Each of the three sub-problems is, individually, a solved field with mature
tools — TCAD for carriers, condensed-matter models for permittivity, full-wave
solvers for optics. The difficulty, and the reason a dedicated library earns its
keep, is the *seams between them*:

- The carrier solver works in a 2-D `(x, z)` cross-section on its own mesh; the
  optical solver works in a 3-D unit cell on a different mesh. Mapping $n(x, z)$
  onto the optical $\varepsilon(x, y, z)$ — the **carrier-field lift** — has to
  respect the device's symmetry and must lift the *density* (so the background
  reaches the right ε), not the permittivity.
- The permittivity has a **DC value** that matters for the capacitor and an
  **optical value** that matters for the light, and they differ by a factor of
  several. Mixing them is a silent ~4× error in the accumulation.
- The **sign convention** ($e^{-i\omega t}$, Im ε > 0 for loss) must be identical
  in all three stages, or a buried gain layer appears where there should be an
  absorber.

DynaMeta puts a thin, strict **bridge** at these seams (see
[[Architecture Overview]] and [[Pluggable Seams]]) and validates each crossing.
Most of the subtle bugs in multi-physics modulator simulation live in exactly
these seams, which is why the library is organised around making them explicit
and checkable rather than hiding them.

---

## 4. The chain as a pipeline

The three sub-problems run strictly in order — carriers set permittivity sets
optics — because the coupling is one-directional at the level of a single
operating point: the optical field does not (to first order) move the DC charge.
That is what makes the **pipeline** the right abstraction:

$$\underbrace{V_\text{bias}}_{\text{input}} \;\xrightarrow{\text{Stage 1}}\; n(x,z) \;\xrightarrow{\text{Stage 2}}\; \varepsilon(x,y,z;\lambda) \;\xrightarrow{\text{Stage 3}}\; r,\,R,\,T,\,A.$$

The one place the arrow reverses is when the optical field deposits enough energy
to *heat* the carriers or the lattice — then the optical absorption feeds back
into the permittivity through carrier heating or the thermo-optic effect. That
two-way coupling is handled by the transient and electro-thermal machinery of
[[Physics X Thermal and Electro-Thermal Physics]] and
[[Physics XIV Transient and Small-Signal Dynamics]], outside the steady forward
pipeline.

---

## 5. Beyond the free-carrier modulator

The ITO/ENZ device is DynaMeta's anchor, but the *same pipeline* models a whole
family of modulation mechanisms, because Stage 2 is general: anything that maps a
control field to a permittivity is an `EffectModel`. The control knob can be:

| Knob | Mechanism | Chapter |
|---|---|---|
| Carrier density $n$ | Drude / ENZ, Burstein-Moss band-filling | [[Physics V The Drude Bridge]] |
| Electric field $E$ | Pockels, Kerr, Franz-Keldysh, quantum-confined Stark | [[Physics IX Modulation Mechanisms]] |
| Temperature $T$ | Thermo-optic $dn/dT$ | [[Physics IX Modulation Mechanisms]] |
| Magnetic state $\mathbf{m}$ | Magneto-optic / Faraday | [[Physics IX Modulation Mechanisms]] · [[Physics XI Liquid-Crystal and Magnetization Dynamics]] |
| Structural phase | Phase-change materials (GST) | [[Physics IX Modulation Mechanisms]] · [[Physics XIV Transient and Small-Signal Dynamics]] |
| Molecular orientation | Liquid-crystal director | [[Physics XI Liquid-Crystal and Magnetization Dynamics]] |
| Fermi level | Graphene gating | [[Physics IX Modulation Mechanisms]] |

In every case the architecture is identical: a state solver produces a field, the
bridge maps it to ε, and a full-wave solver reports the optical response. The ITO
modulator is simply the case where the state solver is a semiconductor Poisson
solve and the field is carrier density.

---

## 6. What a working engineer also wants: figures of merit, dynamics, reliability

A modulator is judged by more than its static contrast:

- **How fast?** The switching speed is RC-limited (gate capacitance × access
  resistance) or governed by carrier/thermal/director dynamics. See
  [[Physics XIV Transient and Small-Signal Dynamics]].
- **How efficient?** Switching energy $\tfrac12 C V^2$ per area, contrast per
  femtojoule. `modulator_figure_of_merit` collects these (see
  [[Function Reference Analysis Viz and IO]]).
- **How long does it live?** A device that detunes, corrodes, or breaks down
  after a billion cycles is not a product. The reliability axis estimates
  lifetime against ten degradation mechanisms — see
  [[Physics XV Reliability Physics]].
- **Can we design it automatically?** Given a differentiable forward solver, the
  structure can be inverse-designed by gradient descent — see
  [[Physics XIII Inverse Design and Topology Optimization]].

These are the chapters past the core chain. They share its philosophy: rigorous
physics, validated against an analytic or independent oracle, with the simple
idea stated first.

---

## 7. Reading order

- For the **carrier → photon chain**: read II → III → (IV) → V → VI in order.
  That is the steady forward pipeline of the ITO modulator, end to end.
- For **other modulation mechanisms**: jump to IX, then XI for the dynamic
  director/magnetisation knobs.
- For **the optics in depth**: VI (finite element) is the default; VII (FDTD)
  for broadband and nonlinear; VIII (RCWA/PMM/TMM) for fast periodic and the
  validation oracle.
- For **engineering** the device: XII–XV (gain, inverse design, dynamics,
  reliability).

The next chapter, [[Physics II Semiconductor Electrostatics]], starts the chain
at the beginning: how a gate voltage decides where the electrons sit.
