# Physics V — From Carriers to Permittivity: The Drude Bridge

> Series chapter 5 of DynaMeta's physics textbook.
> Companion chapters: [[Physics II Semiconductor Electrostatics]],
> [[Physics VI Optical Finite-Element Maxwell]],
> [[Physics IX Modulation Mechanisms]], [[Theory and Conventions]].

This is the hinge of the whole library. Stage 1 gave us a carrier density
$n(x, z)$; Stage 3 needs a permittivity $\varepsilon(x, y, z; \lambda)$. **Stage 2
— this chapter — is the map between them.** It has two parts: the *physics* of how
free carriers produce a permittivity (the Drude model and the epsilon-near-zero
effect that makes ITO modulators work), and the *plumbing* of getting a 2-D
carrier field correctly into a 3-D optical cell (the carrier-field lift and the
bridge).

The simple idea: **a free-electron sea sloshes when you push it with light; the
heavier and more numerous the electrons and the more they collide, the more they
resist — and at one special frequency the sea's response exactly cancels the
background, leaving epsilon at zero, where everything interesting happens.**

The code is `dynameta/materials/optical_model.py` and `scattering.py` (the Drude
physics) and `dynameta/core/` — `n_to_eps.py`, `eps_field.py`, `lift.py`,
`bridge.py`, `alignment.py` (the plumbing).

---

## 1. The Drude permittivity

A free electron in an oscillating field $E\,e^{-i\omega t}$ obeys Newton's law with
inertia (its mass) and friction (its scattering rate $\gamma$). Solving for the
collective polarisation of $n$ such electrons per cubic metre gives the **Drude
permittivity**:

$$\varepsilon(\omega, n) = \varepsilon_\infty - \frac{\omega_p^2(n)}{\omega^2 + i\,\omega\,\gamma}, \qquad \omega_p^2(n) = \frac{n\, e^2}{\varepsilon_0\, m_\text{opt}}.$$

Each symbol is a physical knob:

- $\varepsilon_\infty$ — the background from the bound electrons and the lattice,
  the permittivity the material would have with the free carriers removed.
- $\omega_p$ — the **plasma frequency**, the natural oscillation frequency of the
  electron sea. It rises as $\sqrt{n}$: more electrons, stiffer collective spring.
- $\gamma$ — the **damping** (collision) rate; it controls the loss, since
  $\mathrm{Im}(\varepsilon) > 0$ in the $e^{-i\omega t}$ convention (see
  [[Theory and Conventions]] §1). The library *enforces* $\gamma \ge 0$:
  `DrudeOptical.eps` raises on negative damping, because that would be gain.
- $m_\text{opt}$ — the **optical (conductivity) effective mass**, distinct from the
  DOS mass of [[Physics II Semiconductor Electrostatics]]. This is one of the
  [three masses](Theory-and-Conventions#5-the-three-effective-masses) and using
  the wrong one is a silent error.

*Intuition — the electron sea is a mass on a spring with friction, and light is the hand that shakes it.* The carriers have inertia (the mass), a restoring stiffness set by their own collective pull (the plasma frequency), and drag from collisions (the damping). Drive this oscillator below its natural frequency and it moves in step and shoves back — the field bounces off, and the material looks like a metal. Drive it faster than it can possibly respond and it simply can't keep up, so the light slips straight through and the material looks like a dielectric. Right at the crossover the sea's pushback exactly cancels the bound-electron background: the net response goes to zero, the field inside balloons, and the index turns hypersensitive — a tiny nudge in how many electrons are present swings the optics enormously.

The interface is `DrudeOptical(eps_inf, m_opt_kg, gamma_rad_s)`; the mass and
damping can be callables of $n$, and `fit_drude_params(...)` least-squares-fits the
three constants to measured complex-permittivity samples (representative ITO fit:
$\varepsilon_\infty \approx 4.25$, $m^*/m_e \approx 0.225$,
$\gamma \approx 1.1\times10^{14}$ rad/s).

---

## 2. Epsilon-near-zero: why this is the whole game

Look at where the real part of the Drude permittivity vanishes. Ignoring damping,
$\mathrm{Re}(\varepsilon) = 0$ when $\omega^2 = \omega_p^2/\varepsilon_\infty$ —
the **screened plasma frequency**. Below it, $\mathrm{Re}(\varepsilon) < 0$ and the
material reflects like a metal; above it, $\mathrm{Re}(\varepsilon) > 0$ and it
transmits like a dielectric. Right at it — **epsilon-near-zero (ENZ)** — three
remarkable things happen at once:

1. The continuity of normal displacement $D = \varepsilon E$ forces the field $E$
   *inside* an ENZ layer to be huge — a small $\varepsilon$ means a large field for
   the same $D$. The light is concentrated exactly in the active film.
2. The index $n = \sqrt\varepsilon$ changes violently for a small change in
   $\varepsilon$ near zero (the square root has infinite slope at the origin), so a
   small change in carrier density produces a large change in optical response.
3. The loss peaks there too (the imaginary part is no longer screened), which is
   both the source of absorption modulation and the origin of the
   carrier-heating nonlinearity of [[Physics X Thermal and Electro-Thermal Physics]].

Because $\omega_p^2 \propto n$, **gating the device moves the ENZ wavelength**. For
ITO the crossing lands in the near-IR at accumulation densities of order $10^{26}$
to $10^{27}$ m⁻³ — exactly the regime the gate reaches. This is why the entire
device is built around an ENZ film, and why getting the Stage-1 density right
(previous chapters) matters so much.

---

## 3. Scattering: where γ and μ come from together

The damping $\gamma$ is not a free parameter; it is $1/\tau$, the inverse
momentum-relaxation time, and the *same* collisions that broaden the Drude
resonance also limit the DC mobility. DynaMeta ties them through one
`ScatteringModel` so the optical loss and the transport mobility cannot drift
apart:

$$\gamma_\text{optical}(n) = \frac{1}{\tau(n)}, \qquad \mu_\text{drift}(n) = r_H\,\frac{q}{m_\text{cond}(n)\,/\,\tau(n)}.$$

The relaxation rate itself adds up over independent channels by **Matthiessen's
rule** — each scattering mechanism contributes an independent inverse lifetime
(`MatthiessenGamma`):

$$\Gamma(n, T) = r_\text{opt/dc}\left[\underbrace{\frac{1}{\tau_\text{gb}}}_\text{grain bdry} + \underbrace{\frac{1}{\tau_\text{phonon}(T)}}_\text{phonons} + \underbrace{\frac{1}{\tau_\text{ii}(n)}}_\text{ionized impurities}\right].$$

The intuition for each: grain boundaries set a constant floor; phonons dominate at
high temperature (linear in $T$ for acoustic phonons, with a Bose-Einstein
saturation for optical phonons); ionised impurities dominate at high density
(screened Coulomb scattering, scaling as $n^p$). The factor $r_\text{opt/dc}$
accounts for the known difference between the optical scattering rate (which sets
$\gamma$) and the DC transport rate (which sets $\mu$). The optical mass itself is
density-dependent through Kane nonparabolicity (`KaneOpticalMass`):
$m_\text{opt}(n) = m_0(1 + 2\alpha_\text{eV} E_F(n)/q)^p$ — hotter, denser
electrons sit in the flatter part of the band and weigh more, which *limits* the
ENZ shift at high accumulation.

---

## 4. The n→ε map and the EffectModel seam

Turning a field bundle into a permittivity is the job of an `NToEpsMap`. The
default `MaterialEpsMap` reads `fields['n']` and calls the material's
`DrudeOptical.eps(λ, n)`. But Stage 2 is deliberately general: `EffectEpsMap`
routes each material to an arbitrary `EffectModel`, which can read *any* field —
carrier density, electric field, temperature, director angle, magnetisation,
crystalline fraction — and return a scalar or a full $3\times3$ tensor
permittivity. Multiple effects compose:

$$\varepsilon_\text{total} = \varepsilon_\text{bg} + \sum_k \Delta\varepsilon_k,$$

where each $\Delta\varepsilon_k$ is a `DeltaEffect` (the shift relative to the
zero-drive baseline, to avoid double-counting the background). `ComposedEffect`
even checks passivity — it warns if the composed permittivity develops a negative
imaginary eigenvalue (inadvertent gain). This algebra is the subject of
[[Physics IX Modulation Mechanisms]]; here the point is that the *same bridge*
carries the carrier-density Drude path and every other modulation mechanism
through one seam.

*Intuition — the n→ε map is just a per-point lookup that translates "where the charge is" into "what the light feels."* Hand it the local state at a single point — carrier density, and optionally the field, temperature, or material state sitting there — and it hands back one complex permittivity number the optical solver can actually use. It runs once for every point in the cell, so the whole spatial map of electrons becomes a whole spatial map of permittivity. This is the exact seam where the electrostatics vocabulary ends and the optics vocabulary begins; everything upstream speaks in charge, everything downstream speaks in ε, and this lookup is the dictionary between them.

---

## 5. The carrier-field lift: 2-D → 3-D

The carrier solver works in a 2-D `(x, z)` cross-section; the optical solver needs
a 3-D `ε(x, y, z)`. Bridging the missing $y$ dimension is the **carrier-field
lift**, and a load-bearing design decision is that *the lift operates on the
carrier density, not on the permittivity* — so the background $n_\text{bg}$ reaches
the correct ε through the same `NToEpsMap`, avoiding a class of grid-corner
background bugs. The three lifts (`core/lift.py`):

*Intuition — lift the raw ingredient, not the cooked dish.* It is tempting to lift the permittivity directly, but ε is the nonlinear end-product, and stretching it into the empty $y$-cells contaminates the untouched background with whatever rounding the map happened to produce there. Lift the density instead — the genuine physical quantity — and only afterward run every point, accumulated or not, through the *same* n→ε map. Then the regions that never accumulated land on exactly the baseline permittivity by construction, because they were fed exactly the baseline density.

- **`IdentityLift`** — a native 3-D carrier field, passed through.
- **`ExtrudeLift`** — a $y$-translationally-invariant device (a 1-D grating): the
  2-D profile is repeated along $y$. Honest only for genuinely $y$-invariant
  geometries.
- **`SeparableXYLift`** — the physically-motivated reconstruction for a centred,
  4-fold-symmetric (`c4v`) device on a **square** cell. The c4v symmetry means the
  $x$-profile and the $y$-profile of the accumulation are the *same* function, so
  the lift synthesises the $y$-profile from the $x$-profile and forms their
  normalised outer product at each vertical level. It captures the square symmetry
  of patch-corner accumulation that pure extrusion misses.

*Intuition — the lift reconstructs a whole 3-D loaf from a single 2-D slice.* The carrier solver only ever computed one `(x, z)` cross-section, so the missing $y$-direction has to be invented rather than measured. `ExtrudeLift` is the dumb-but-honest version: smear that one slice straight through $y$, valid only when the device genuinely doesn't change along $y$. `SeparableXYLift` is the smarter reconstruction for a four-fold-symmetric square patch — there the accumulation looks the same along $y$ as along $x$, so the lift reuses the $x$-profile as the $y$-profile and multiplies the two together (an outer product) at each height. That product naturally piles charge up in the corners of the square, the way it physically does, which a plain extrusion would flatten away.

`choose_lift(device_symmetry, "auto", ...)` selects `SeparableXYLift` for a c4v
device and `ExtrudeLift` otherwise. The separable lift enforces two preconditions
at apply time, in the no-silent-failure spirit: the cell must be square (the
$x$-span must match $period_y$ within 2 %), and the lateral carrier deviation must
be single-signed (a profile that both accumulates and depletes laterally cannot be
separably reconstructed — use a native 3-D solve with `lift="identity"`).

---

## 6. The bridge: alignment, axis order, and the time-convention lock

`core.bridge.assemble_eps` is the function that runs the lift and the n→ε map for
every region and returns the `EpsField` map the optical solver consumes. It is
deliberately strict:

- **Coverage.** `alignment.validate_coverage(mesh_regions)` insists every optical
  mesh region maps exactly once to either a carrier-driven region or a
  fixed-permittivity material; a typo raises rather than silently defaulting a
  region to vacuum.
- **Axis order.** The `eps_grid` contract returns `(Nx, Ny, Nz)` (or
  `(…, 3, 3)` for a tensor); the bridge transposes to NGSolve's `(Nz, Ny, Nx)`
  storage internally. Returning a pre-transposed array silently misplaces ε. See
  [[Theory and Conventions]] §6.
- **Time-convention lock.** It checks `field.time_convention == "exp(-iwt)"` and
  raises on mismatch — a flipped sign would invert $\mathrm{Im}(\varepsilon)$
  everywhere, turning absorbers into gain media (§7 of
  [[Theory and Conventions]]).
- **Extra fields.** It merges the `extra_fields` bundle (`E`, `T`,
  `director_angle_rad`, …) into the per-point fields so the `EffectModel` path
  works through the same code.

The result for each region is an `EpsField` — uniform scalar, uniform tensor, or a
gridded `values_zyx` array (scalar or tensor) — the common currency Stage 3
consumes.

---

## 7. Validation

- **Drude fit.** `fit_drude_params` is validated against representative near-IR
  ITO complex-permittivity data.
- **ENZ crossing.** The reliability `enz_wavelength_m` helper finds the ENZ
  wavelength by `brentq` root-finding on the *actual* `DrudeOptical` model, used as
  an independent cross-check of the ε(n) map (see
  [[Physics XV Reliability Physics]]).
- **Lift symmetry.** The separable lift's preconditions (square cell, single-sign
  deviation) are enforced and tested; the bridge's coverage check is exercised on
  the validated reference mesh.
- **Bring-your-own.** `examples/byo_carrier_solver.py` injects an analytic
  Thomas-Fermi accumulation layer and confirms it drives the Drude ε through ENZ
  with no DEVSIM — a direct test of the bridge in isolation.

---

## See also

- [[Physics II Semiconductor Electrostatics]] — where $n(x,z)$ comes from.
- [[Physics IX Modulation Mechanisms]] — the full EffectModel algebra and every
  non-Drude modulation mechanism the bridge can carry.
- [[Physics VI Optical Finite-Element Maxwell]] — what Stage 3 does with the
  `EpsField` map.
- [[Function Reference Materials]] — `DrudeOptical`, `ScatteringModel`, the masses.
- [[Function Reference Core Bridge and Backend]] — `assemble_eps`, the lifts,
  `EpsField`, `EffectEpsMap`.
