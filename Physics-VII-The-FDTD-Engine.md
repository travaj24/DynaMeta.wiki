# Physics VII — The FDTD Engine

> Series chapter 7 of DynaMeta's physics textbook.
> Companion chapters: [[Physics VI Optical Finite-Element Maxwell]],
> [[Physics VIII RCWA PMM and TMM Backends]],
> [[Physics XIII Inverse Design and Topology Optimization]], [[Theory and Conventions]].

The finite-element solver of the previous chapter works one wavelength at a time
in the frequency domain. The **finite-difference time-domain (FDTD)** engine does
the opposite: it marches Maxwell's equations forward in *time* with a broadband
pulse, and a single run yields the entire spectrum at once. FDTD is DynaMeta's tool
for broadband response, for dispersive and *nonlinear* media (Kerr, second-harmonic
generation, Raman, optical gain), for magneto-optic Faraday rotation, and — through
its JAX backend — for the differentiable forward model that
[inverse design](Physics-XIII-Inverse-Design-and-Topology-Optimization) needs.

The simple idea: **lay the electric and magnetic fields on interleaved grids,
update each from the curl of the other in tiny time steps (leapfrog), kick the
system with a short broadband pulse, and Fourier-transform what comes out — one
time-domain run gives the whole frequency response.**

The code is `dynameta/optics/fdtd.py` (1-D), `fdtd_mo.py` (1-D magneto-optic),
`fdtd_nd/` (2-D/3-D, GPU/JAX backends), and `fdtd_seam.py` (the pipeline adapter).

---

## 1. Maxwell in the time domain

FDTD discretises Maxwell's two curl equations directly:

$$\mu_0\frac{\partial\mathbf{H}}{\partial t} = -\nabla\times\mathbf{E}, \qquad \varepsilon_0\varepsilon_r\frac{\partial\mathbf{E}}{\partial t} = \nabla\times\mathbf{H} - \mathbf{J},$$

where $\mathbf{J}$ is an auxiliary polarisation current that carries all the
dispersive and nonlinear physics (§5–6). There is no matrix to invert — each field
component at the next time step is an explicit function of its neighbours now. That
explicitness is FDTD's great virtue (trivially parallel, naturally broadband) and
its constraint (the time step is bounded — §3).

*Intuition — E and H are two rowers whose strokes alternate.* The leapfrog march
never solves the two curl equations together; it lets the fields take turns. H
updates from the curl of E half a step in the past, then E updates from the curl of
the H that was just produced — each stroke pulls the boat forward using the other's
last pull. Nothing is ever inverted: every cell simply reads its immediate
neighbours and steps once forward, which is exactly why FDTD parallelises trivially
— no cell waits on a distant solve, only on the patch next door.

---

## 2. The Yee grid: why E and H are staggered

The foundational trick (Yee, 1966) is to place $\mathbf{E}$ and $\mathbf{H}$ on
grids offset by *half a cell in space and half a step in time*. In 3-D the $E$
components sit on cell edges, the $H$ components on cell faces, and $H$ is advanced
a half-step ahead of $E$. The reason is elegant: the finite-difference curl of $E$
lands *exactly* where an $H$ component lives, and vice versa, so every curl is a
clean second-order central difference using only nearest neighbours — no
interpolation, and the discrete divergence stays exactly zero if it starts zero.
The 2-D reductions carry $\{E_y, H_x, H_z\}$ (TE) or $\{H_y, E_x, E_z\}$ (TM); the
1-D case carries $\{E_x, H_y\}$.

*Intuition — the staggering is what makes each curl land on its own peg.* A curl is
a difference of one field taken across a little loop, and its natural home is the
centre of that loop. By putting E on the cell edges and H on the cell faces, Yee
arranges things so the curl of E falls precisely where an H component already sits,
and the curl of H falls precisely where an E component sits. The solver therefore
never has to average a field over to where it is needed — the value is already
there — and because every loop closes cleanly, whatever divergence the fields start
with they keep, so charge is conserved for free rather than having to be policed.

The leapfrog updates, with a semi-implicit Drude current, are

$$\mathbf{H}^{n+1/2} = \mathbf{H}^{n-1/2} - \frac{\Delta t}{\mu_0}(\nabla\times\mathbf{E})^n, \qquad \varepsilon_0\varepsilon_\infty\frac{\mathbf{E}^{n+1}-\mathbf{E}^n}{\Delta t} = (\nabla\times\mathbf{H})^{n+1/2} - \frac{\mathbf{J}^{n+1}+\mathbf{J}^n}{2}.$$

---

## 3. The CFL stability limit

Because the scheme is explicit, the time step cannot be arbitrary. The
**Courant-Friedrichs-Lewy (CFL)** condition is

$$\Delta t \le \frac{S}{c\sqrt{\sum_i 1/\Delta x_i^2}}, \qquad S < 1\ (\text{default } 0.5).$$

The physical meaning is intuitive: the *numerical* wave speed $\Delta x/\Delta t$
must exceed the *physical* wave speed, so that nothing in the simulation can
causally outrun one time step — a numerical signal must not jump more than one cell
per step. Exceed CFL and the simulation blows up exponentially. DynaMeta defaults
to a conservative $S = 0.5$ for Drude media (the semi-implicit dispersion adds
stability constraints near the plasma edge) and sizes the grid from the
*dispersive* $|n|(\omega_\text{min})$ so a below-plasma metal's skin depth is never
under-resolved.

*Intuition — CFL is the simulation's posted speed limit.* Each step, the leapfrog
only lets information hop from a cell to its immediate neighbour, so the grid can
move news at most one cell per tick. If you make the time step too large, you are
asking real light to cross more than one cell in that tick — the physics needs to
tell a far cell something the grid has no way to deliver in time. The unsupportable
signal does not just lose accuracy; it teleports ahead of where causality allows,
feeds back on itself, and the field amplitude doubles and redoubles into a numerical
explosion. Keeping $\Delta t$ under the limit guarantees the grid can always carry
the message at least as fast as the wave demands.

---

## 4. Absorbing boundaries and the two-run spectrum

Like the FEM solver, FDTD truncates the open $z$ direction with a **perfectly
matched layer** — here the convolutional CFS-CPML (Roden-Gedney), implemented as a
first-order memory recursion $\psi^{n+1} = b\,\psi^n + c\,\partial_z F$ with a
polynomially-graded conductivity, impedance-matched to the end media. The $x$ and
$y$ directions are periodic. A soft modulated-Gaussian plane wave is injected at a
fixed $z$-plane.

The key to FDTD spectroscopy is the **two-run reference method**. Run once with a
homogeneous superstrate (no structure) to record the incident field
$E_\text{inc}(t)$; run again with the structure to record the total field
$E_\text{tot}(t)$. Then DFT both and divide:

$$R(\omega) = \left|\frac{\mathcal{F}[E_\text{tot,L} - E_\text{inc,L}]}{\mathcal{F}[E_\text{inc,L}]}\right|^2, \qquad T(\omega) = \left|\frac{\mathcal{F}[E_\text{tot,R}]}{\mathcal{F}[E_\text{inc,R}]}\right|^2\frac{n_\text{sub}}{n_\text{super}}.$$

One broadband pulse gives $R(\omega)$ and $T(\omega)$ across the whole band at once
— this is FDTD's signature advantage. A `band` mask drops frequencies the pulse
under-excited (below 5 % of peak amplitude).

*Intuition — one sharp tap rings every colour at once.* A short, sharp pulse is not
a single frequency; by the uncertainty of the Fourier transform a brief flash in
time contains every colour in the band simultaneously. So you strike the structure
once with that broadband tap, record how the field wiggles as the structure rings,
and Fourier-transform the wiggle — a single time-domain run reads off R and T at
every frequency at once, instead of re-running per colour. The reference run, with
no structure present, is simply the recording of "what went in," and dividing the
structured response by it isolates "what the structure did" from "what the tap
already contained." For *diffracting* structures the
solver separates the specular (0-order, from the spatial-average field) from the
total flux (from the time-averaged Poynting vector summed over the probe plane,
which by Parseval captures every diffraction order).

---

## 5. Oblique incidence by complex-envelope Bloch

Oblique incidence in a periodic FDTD cell is subtle because a tilted plane wave is
not periodic over one cell. DynaMeta uses the **complex-envelope Bloch** method:
write the field as a slowly-varying periodic envelope times a Bloch phase,
$\mathbf{F}(x,z,t) = \boldsymbol\Psi(x,z,t)\,e^{ik_\parallel x}$, which replaces
every transverse derivative $\partial_x \to \partial_x + ik_\parallel$ and makes the
fields complex but the envelope strictly periodic. A neat consequence: a single
constant-$k_\parallel$ run gives a *broadband angular sweep*, because the physical
angle $\theta(f) = \arcsin(k_\parallel c/2\pi f)$ is frequency-dependent. Validated
against s- and p-pol Fresnel/TMM.

*Intuition — peel off the tilt and time-step only the leftover.* A tilted wave
won't repeat across one cell — its crests march sideways as they cross — so the
periodic box can't hold it directly. The solver's trick is to factor the wave into
the part it already knows (the steady sideways tilt phase $e^{ik_\parallel x}$) times
a remainder that *does* repeat cell-to-cell, and then march only that slowly-varying
remainder, slipping the known tilt into every $x$-derivative. Because the solver
fixes the sideways wavenumber $k_\parallel$ rather than the angle, one run quietly
covers a fan of angles: low frequencies see that same sideways push as a steep tilt
and high frequencies as a shallow one, so the band sweeps the angle for free.

---

## 6. Dispersive, magneto-optic, and nonlinear media

All the frequency-dependent and field-dependent physics enters through the
auxiliary current $\mathbf{J}$, via **auxiliary differential equations (ADE)**:

- **Drude** (`drude_wp_rad_s`, `drude_gamma_rad_s`): the semi-implicit current
  above, unconditionally stable for $\gamma > 0$ — the free-carrier plasma.
- **Lorentz** (`lorentz_*`): a bound-electron resonance via a second-order
  central-difference ADE — interband features of gold-like metals.
- **Magneto-optic** (`fdtd_mo.py`, `solve_fdtd_3d_mo`): a magnetised plasma whose
  current obeys $\dot{\mathbf{J}} + \gamma\mathbf{J} + \omega_c(\hat z\times\mathbf{J})
  = \varepsilon_0\omega_p^2\mathbf{E}$, coupling $J_x\leftrightarrow J_y$ via the
  cyclotron frequency $\omega_c$. The two circular eigenmodes see different indices,
  giving Faraday rotation — the time-domain origin of the off-diagonal $ig$ tensor
  of [[Physics IX Modulation Mechanisms]]. Solved per-cell with a 2×2
  Crank-Nicolson update.
- **Kerr (χ³)**: $\varepsilon_\text{eff} = \varepsilon_\infty + \chi_3|E|^2$,
  evaluated each step — the intensity-dependent index.
- **Second-harmonic generation (χ²)**, **Raman**, and a **clamped-inversion gain
  line** (the FDTD face of [[Physics XII Optical Gain and Lasing]]) are all
  additional ADE polarisations, with the gain line optionally driven by dynamic
  four-level rate equations.

Each is a field on `FDTDLayer`; see [[Function Reference FDTD]] for the full
parameter set and the stability guards (e.g. the Raman and SHG explicit schemes
require a resolved resonance and a perturbative drive).

---

## 7. Backends: NumPy, Numba, CuPy, JAX

The same kernels run on four interchangeable backends, dispatched by
`available_backends()` / `_resolve_backend`:

| Backend | Role |
|---|---|
| `numpy` | Reference; the byte-exact oracle the others are checked against |
| `numba` | JIT CPU kernels, ~500–1900 Mcell/s — the fast CPU default |
| `cupy` | NVIDIA GPU, wins on large 3-D volumes |
| `jax` | XLA + **autodiff** — the differentiable forward model for inverse design |

`'auto'` never silently picks the GPU — it chooses the fastest CPU backend; GPU is
opt-in. The JAX, numba, and cupy kernels are validated byte-exact (≤ 10⁻¹²) against
NumPy.

> **The sweep seam.** `make_fdtd_sweep_optical_solver` plugs FDTD into
> `run_pipeline` and exposes a `solve_sweep` method: it samples the per-layer ε at a
> few wavelengths, fits one Drude pole per layer, and serves the *entire* requested
> wavelength band from a **single** broadband run — 10–100× fewer settling tails
> than solving each wavelength separately.

---

## 8. Validation

- **TMM reduction.** `validation/fdtd_2d_reduces.py` confirms a laterally-uniform
  stack gives byte-identical R/T to the 1-D TMM oracle; lossless ⇒ R + T = 1.
- **Magneto-optic.** `validation/fdtd_mo_vs_tmm.py` checks 1-D MO against
  per-polarization TMM and a circular-eigenmode Faraday-rotation oracle.
- **Oblique.** Validated against s- and p-pol Fresnel/TMM at $\theta(f)$.
- **Autodiff.** `validation/fdtd_2d_autodiff.py`/`fdtd_3d_autodiff.py` confirm the
  JAX gradient matches central finite differences to < 10⁻³, and the JAX/numba/cupy
  kernels match NumPy to ≤ 10⁻¹².
- **Structured vs RCWA.** `solve_fdtd_3d_mo` with a patterned tensor is validated
  per-component against grcwa.

Reference: the CFS-CPML follows Roden-Gedney (Taflove & Hagness,
*Computational Electrodynamics*, 3rd ed.).

---

## See also

- [[Physics VI Optical Finite-Element Maxwell]] — the frequency-domain alternative.
- [[Physics VIII RCWA PMM and TMM Backends]] — faster still for purely periodic
  cells, and the planar oracle FDTD is validated against.
- [[Physics XII Optical Gain and Lasing]] — the gain-medium ADE and the lasing
  clamp the FDTD engine reproduces.
- [[Physics XIII Inverse Design and Topology Optimization]] — using the JAX FDTD as
  a differentiable forward model.
- [[Function Reference FDTD]] — `FDTDLayer`, every solver, the result objects.
