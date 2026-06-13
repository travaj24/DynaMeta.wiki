# Physics VI — Optical Finite-Element Maxwell

> Series chapter 6 of DynaMeta's physics textbook.
> Companion chapters: [[Physics V The Drude Bridge]],
> [[Physics VII The FDTD Engine]],
> [[Physics VIII RCWA PMM and TMM Backends]], [[Theory and Conventions]].

This is the default Stage-3 optical solver. Given the bias-dependent permittivity
map from the bridge, it solves the full vector Maxwell equations in the 3-D
periodic unit cell and reports the complex reflection, transmission, and
absorption. It is the most general of DynaMeta's five optical backends — it
handles arbitrary 3-D patterning, anisotropic (tensor) permittivities, conductive
sheets, and oblique/conical incidence — and the chapter explains the four ideas
that make a finite-element electromagnetic solve correct: the right elements
(HCurl), the right boundary conditions (Bloch-Floquet), the right way to truncate
space (PML), and the right way to solve the resulting hard linear system (BDDC).

The simple idea: **chop the unit cell into tetrahedra, expand the field in
basis functions that automatically keep the *tangential* field continuous across
material interfaces (because that is what Maxwell requires), and solve the
resulting big sparse linear system — taking care because the epsilon-near-zero
regime makes that system genuinely ill-conditioned.**

The code is `dynameta/optics/solver.py`, `ngsolve_layered.py`,
`eps_assembler.py`, built on NGSolve.

---

## 1. The governing equation and the scattered-field formulation

For a non-magnetic medium and time-harmonic $e^{-i\omega t}$ fields, eliminating
$\mathbf{H}$ from Maxwell's curl equations gives the **curl-curl** (vector
Helmholtz) equation:

$$\nabla\times(\nabla\times\mathbf{E}) - k_0^2\,\varepsilon\,\mathbf{E} = 0, \qquad k_0 = \omega/c.$$

DynaMeta solves it in **scattered-field** form: write $\mathbf{E} = \mathbf{E}_\text{bg}
+ \mathbf{E}_\text{scat}$, where $\mathbf{E}_\text{bg}$ is an analytic background
(the incident wave plus the Fresnel reflection/transmission of the bare
superstrate/substrate interface). Substituting leaves a driven equation for
$\mathbf{E}_\text{scat}$ whose source, $k_0^2(\varepsilon - \varepsilon_\text{bg})
\mathbf{E}_\text{bg}$, is nonzero *only inside the structured device layers*. The
advantage is numerical: the solver only has to represent the *scattered* field —
the difference from a known background — which is smaller and better-behaved than
the total field, and the absorbing boundaries only have to absorb the scattered
part.

*Intuition — the solver photographs only what changed between two frames.* Instead of computing the entire field — the blazing incident beam plus every ripple the structure adds — it first writes down the field that *would* exist if the device were not there (the bare incident wave and its plain-interface reflections), then subtracts it away analytically. What remains to be solved for is just the disturbance the structure stirs up: a faint, localized correction that lives only where the patterning sits. The solver spends all its resolution on that small difference rather than on a giant signal it already knew, so round-off errors and the absorbing borders only ever see the gentle scattered part.

---

## 2. Why HCurl (Nédélec) elements

The single most important choice in a vector FEM Maxwell solver is the basis. The
physical boundary condition across a material interface is that the **tangential**
component of $\mathbf{E}$ is continuous, while the *normal* component jumps (it is
the normal $\mathbf{D}$ that is continuous). Standard node-based (H¹) elements
enforce full-vector continuity including the normal component — which is *wrong* at
a dielectric interface — and they admit a huge space of spurious zero-eigenvalue
modes that pollute the solution.

**HCurl (edge / Nédélec) elements** are built precisely to impose tangential
continuity and nothing more. They assign degrees of freedom to mesh *edges* rather
than nodes, and the basis functions are tangentially continuous but normally
discontinuous across faces — exactly the physics. This eliminates both failure
modes.

*Intuition — each edge holds a little loop of circulation, and the loops tile into a curl-respecting field.* Picture a mesh edge as a tiny segment along which the field is allowed to "flow"; the unknown the solver stores is how much field runs *along* that edge. Because neighboring tetrahedra share an edge, they automatically agree on the field's component pointing along it — the tangential part — while letting the perpendicular part jump freely across the face between them, which is precisely what Maxwell allows at a material interface. The result is that the basis can never accidentally manufacture a smooth full-vector field where the physics demands a kink, so the swarm of spurious zero-energy modes that plague node-based elements simply has nowhere to live. The Galerkin weak form solved is

$$\int_\Omega\Big[(\nabla\times\mathbf{E}_\text{scat})\cdot(\nabla\times\mathbf{v}) - k_0^2\,\varepsilon\,\mathbf{E}_\text{scat}\cdot\mathbf{v}\Big]\,dV = k_0^2\int_\Omega(\varepsilon - \varepsilon_\text{bg})\,\mathbf{E}_\text{bg}\cdot\mathbf{v}\,dV$$

for all test functions $\mathbf{v}$ in the periodic HCurl space. For an
**anisotropic tensor** $\varepsilon$ (magneto-optic, tilted liquid crystal,
gyrotropic) the mass term becomes the explicit component sum
$\sum_{ij}\varepsilon_{ij} u_j v_i$ and the form is assembled non-symmetric. The
permittivity coefficient function is assembled by `eps_assembler.assemble_eps_cf`,
which has two subtle but verified requirements: the per-material domain dispatch
must be the *outermost* coefficient function, and zero off-diagonal tensor entries
must be exact integer `0` (not `0j`) to stay on NGSolve's sparse matrix path.

---

## 3. Bloch-Floquet periodic boundaries

A metasurface is a periodic array, so we solve one unit cell with **Bloch-Floquet**
boundary conditions: the field on opposite faces differs only by a phase set by the
in-plane wavevector,

$$\mathbf{E}(\mathbf{r} + P_x\hat{x}) = e^{i k_x P_x}\,\mathbf{E}(\mathbf{r}), \qquad \mathbf{E}(\mathbf{r} + P_y\hat{y}) = e^{i k_y P_y}\,\mathbf{E}(\mathbf{r}).$$

Physically the Bloch phase encodes the phase a plane wave accumulates across one
period at the chosen angle; without it the cell would solve the normal-incidence
(Γ-point) problem regardless of the set angle. The in-plane wavevectors come from
the vacuum dispersion, $k_x = k_0\sin\theta\cos\phi$, $k_y = k_0\sin\theta\sin\phi$
— which is why oblique incidence requires a vacuum superstrate (see §6).

> **A genuinely nasty silent failure.** NGSolve applies the Bloch phase per face
> identification, in idnr order — and for a multi-layer glued stack, netgen emits
> the x- and y-face identifications *interleaved*. Putting the phase on the wrong
> identification silently applies phase 1 to the x-faces (plain periodicity),
> returning the *normal-incidence* solution at every oblique angle — which still
> validates at θ = 0. The solver's `_detect_bloch_dirs` defends against this by
> toggling a marker phase on each idnr and measuring which boundary it perturbs.

---

## 4. PML: truncating an infinite half-space

The cell is periodic in $x$ and $y$ but *open* in $z$ — light radiates away above
and below. A **perfectly matched layer (PML)** is a fictitious absorbing region
that swallows outgoing waves before they reach the mesh boundary, mimicking a
semi-infinite medium. It works by a complex stretch of the $z$ coordinate,
$\tilde z = z + (\alpha/i\omega)\int_0^z\sigma\,dz'$, which turns a propagating wave
into an exponentially decaying one inside the PML while leaving it untouched
outside. For the constant-stretch HalfSpace PML, the stretch factor folds into a
diagonal anisotropic material tensor $\Lambda = \mathrm{diag}(s_z, s_z, 1/s_z)$.

*Intuition — the PML is a thin border of fictitious molasses that quietly drowns an outgoing wave before it can bounce back.* Real space ends at the mesh boundary, but a wave heading off to infinity would normally hit that wall and reflect, contaminating the answer with a phantom echo. The PML fakes the missing infinity by warping the $z$ coordinate into the complex plane, which to a traveling wave looks exactly like wading into ever-thickening syrup: it keeps moving forward but loses amplitude with every step, fading to nothing well before it reaches the edge. Because the warp is perfectly impedance-matched at the entrance, the wave slides into the molasses without noticing the boundary — no reflection forms — and the device sees a clean, semi-infinite half-space above and below.

For **scalar** ε, NGSolve's built-in `mesh.SetPML(HalfSpace(alpha=1j))` is the
heavily-validated path. For **tensor** ε it is *wrong* — the coordinate stretch
mis-transforms the anisotropic medium, perturbing the off-diagonal component by a
resolution-independent ~3 %. The solver therefore switches automatically to an
explicit **UPML** (folding $\Lambda^{-1}$ directly into the bilinear form) whenever
ε is a tensor, recovering the rigorous result. A proof of this is in
`docs/ngsolve_offdiag_check.py`: NGSolve's *assembly* of off-diagonal ε is exact to
~10⁻¹⁶; the 3 % error is entirely the PML.

> **The angle limit.** The constant stretch factor $\alpha = i$ is *not*
> angle-aware. It is exact at θ = 0 and degrades with angle: measured against TMM,
> ~1 % through 30°, ~3 % at 45°, and ~17 % at 60° — where it visibly *creates*
> energy (R + T ≈ 1.17). The solver emits a warning and the
> $|A - A_\text{independent}|$ diagnostic fires (see [[Theory and Conventions]] §9).
> Do not trust oblique FEM above ~45° quantitatively.

---

## 5. Solving the linear system in the ENZ regime

Assembling the weak form gives a large, sparse, *indefinite* complex linear system
— indefinite because the curl-curl operator has a huge null space (all gradient
fields) and the $-k_0^2\varepsilon$ mass term straddles zero. The
**epsilon-near-zero** regime makes this much worse: where $\mathrm{Re}(\varepsilon)
\approx 0$, the mass term nearly vanishes while the curl-curl term is full
strength, leaving the system badly conditioned and iterative solvers prone to
stalling. The solver checks the relative residual after the solve and warns above
$10^{-3}$.

*Intuition — the ENZ regime is a tug-of-war with one side gone limp.* The matrix the solver iterates on is a balance between two forces: the curl-curl term, which resists the field bending in space, and the mass term, weighted by $\varepsilon$, which ties the field to the local material response. When $\mathrm{Re}(\varepsilon)$ drops toward zero, the mass team lets go of the rope while the curl-curl team keeps pulling at full strength, so the two scales the solver must juggle drift wildly apart. With nothing to hold the gradient (curl-free) part of the field in check, GMRes wanders — each correction barely shrinks the residual — and the iteration stalls or creeps, which is exactly why ENZ devices need the strongest preconditioning the solver has.

The default preconditioner is **BDDC** (Balancing Domain Decomposition by
Constraints) paired with GMRes — `linear_solver="bddc_gmres"` — which decomposes
the mesh into subdomains, solves each exactly, and enforces continuity through a
coarse global solve, well-matched to the HCurl space.

*Intuition — "assemble and solve" is a room full of people each solving their own patch, then reconciling the seams.* The weak form turns Maxwell into one enormous linear system $A\mathbf{x} = \mathbf{b}$ with millions of unknowns — but the matrix is almost entirely zeros, because each edge's equation only touches its immediate neighbors. GMRes never inverts that matrix outright; it makes a guess at the field, sees how badly that guess fails to satisfy the equations (the residual), and nudges it, over and over, walking downhill toward the true answer. BDDC is what makes those steps land: it hands each subdomain to its own "solver" to work out exactly, then runs a small global negotiation to make the patches agree along their shared boundaries — many people each finishing their corner of the puzzle, then stitching the seams so the picture is continuous everywhere. For very large 3-D problems
the auxiliary-space Maxwell solver **AMS** (HYPRE) is spectrally optimal, but it
requires NGSolve built with HYPRE and is gated behind `DYNAMETA_AMG_OK=1` because
the standard wheel lacks it and attempting it segfaults; it is *not* the default
precisely because the sign-changing ENZ system is hard for it. A direct UMFPACK
solve always converges but is memory-limited.

---

## 6. Extracting R, T, A

After the solve, the zeroth Bloch order is extracted by fitting the cell-averaged
(demodulated) field in the superstrate and substrate buffer bands to a two-wave
model, recovering the scattered reflection and transmission coefficients and
adding the analytic Fresnel background. The power coefficients are

$$R = |r|^2, \qquad T = |t|^2\,\frac{\mathrm{Re}(k_z^\text{sub})}{\mathrm{Re}(k_z^\text{super})\cos\theta}, \qquad A = 1 - R - T.$$

The `OpticalResult` reports both the fit-based `R`/`T` and a fit-independent
Poynting-flux pair (`R_flux`/`T_flux`), which is the correct path for gyrotropic ε
where the single-projection fit can spuriously report T > 1. Crucially it reports
absorption *two ways* — `A = 1 − R − T` (the energy-budget closure) and
`A_independent` (the volumetric loss integral $\frac{k_0}{\cos\theta\,A_\text{cell}}
\int\mathrm{Im}(\varepsilon)|\mathbf{E}|^2\,dV$, optionally resolved per region) —
and the gap between them is a genuine numerical diagnostic (see
[[Theory and Conventions]] §9). A conductive **sheet** (graphene) enters as a
surface-current boundary condition via `sheet_bcs={boundary: σ_S}`.

Incidence and polarization are set on `OpticalSpec`: `"y"` is s-pol, `"p"` is
TM/p-pol, `"x"` is normal-incidence E∥x; `incidence_angle_deg` and `azimuth_deg`
set the polar/conical angles. Oblique incidence requires a vacuum superstrate
($n_\text{super} = 1$; the solver raises otherwise) and θ ≤ 60° (see
[[Guide Oblique and Conical Incidence]]).

---

## 7. Validation

- **TMM oracle.** Every laterally-uniform (no-inclusion) configuration is
  cross-checked against the coherent transfer-matrix method
  (`tmm_reference.layered_rta`), which is exact for 1-D stacks. This is the
  primary ground truth for FEM, FDTD, RCWA, and PMM alike.
- **Oblique vs TMM.** `validation/oblique_vs_tmm.py` sweeps θ = 0–60° and documents
  the PML degradation (~1 % at 30°, ~3 % at 45°, ~17 % at 60°).
- **Graphene sheet.** `validation/graphene_sheet_fem.py` checks the conductive-
  sheet BC against the analytic Fresnel sheet reflection of
  [[Physics IX Modulation Mechanisms]].
- **Tensor-ε exactness.** `docs/ngsolve_offdiag_check.py` proves the off-diagonal
  assembly is exact to ~10⁻¹⁶ (isolating the PML as the sole tensor error).
- **Energy conservation.** $R + T + A \approx 1$ on a lossless stack confirms the
  ε placement and the solve.

---

## See also

- [[Physics VII The FDTD Engine]] — the time-domain alternative: broadband in one
  run, nonlinear and magneto-optic media, GPU/autodiff.
- [[Physics VIII RCWA PMM and TMM Backends]] — fast modal methods for periodic
  cells and the planar oracle.
- [[Physics V The Drude Bridge]] — where the `EpsField` map comes from.
- [[Guide Choosing an Optical Backend]] — when to pick FEM over the others.
- [[Function Reference Optical FEM and Layered Solvers]] — `solve_fem`,
  `OpticalResult`, `OpticalSpec`, every signature.
