# Physics VIII — RCWA, PMM, and TMM Backends

> Series chapter 8 of DynaMeta's physics textbook.
> Companion chapters: [[Physics VI Optical Finite-Element Maxwell]],
> [[Physics VII The FDTD Engine]], [[Theory and Conventions]].

The finite-element and FDTD solvers are fully general but expensive. For the
common case — a *periodic, layered* metasurface — three specialised methods are far
faster and, for laterally-uniform stacks, *exact*. This chapter covers the three
non-FEM optical backends: the **transfer-matrix method (TMM)**, the planar oracle
that pins everything else; **RCWA**, the Fourier modal method; and **PMM**, the
polynomial modal method that has no Fourier-factorization accuracy floor. The
RCWA/PMM backends are bridges to the companion [Lumenairy](https://github.com/travaj24/LumenAiry)
library, which DynaMeta depends on as a core dependency.

The simple idea: **a layered periodic structure is the same problem in every
slab — expand the field in a basis (plane waves for RCWA, polynomials for PMM),
turn Maxwell into an eigenvalue problem for the modes that propagate in each slab,
and cascade the slabs with scattering matrices. For a uniform stack there is one
mode per polarization and the cascade is the exact transfer-matrix product.**

The code is `dynameta/optics/tmm_reference.py`,
`optics/lumenairy_bridge/rcwa_backend.py` / `pmm_backend.py` / `translate.py`, and
the shared `core/layered.py` data spine.

---

## 1. TMM: the exact planar oracle

For a laterally uniform stack (no inclusions) the **transfer-matrix method** is
exact. It propagates the tangential $E$ and $H$ through the stack using one
$2\times2$ characteristic matrix per layer; for s-polarization,

$$M_k = \begin{pmatrix}\cos\delta_k & -\frac{i}{\eta_k}\sin\delta_k \\ -i\eta_k\sin\delta_k & \cos\delta_k\end{pmatrix}, \qquad \delta_k = \frac{2\pi n_k d_k\cos\theta_k}{\lambda}.$$

The product $M = M_1 M_2\cdots M_N$ connects superstrate to substrate and yields the
exact complex $r$, $t$, and $R$, $T$, $A = 1 - R - T$. This is `tmm_reference`'s
role: it is the **ground-truth oracle** against which the FEM, FDTD, RCWA, and PMM
backends are all validated on uniform stacks.

*Intuition — TMM marches the boundary conditions floor-by-floor through the building.* Each uniform layer is a room where the wave does only one boring, predictable thing: it travels as a clean plane wave and picks up a known phase, $\delta_k$. So instead of resolving the field everywhere inside the room, you write down a single $2\times2$ ledger that relates the tangential $E$ and $H$ at the ceiling to the same quantities at the floor. Walking the stack is then just handing that pair of numbers from one layer's floor to the next layer's ceiling — and multiplying the per-layer ledgers in order *is* propagating the wave through the entire stack in one matrix product. It is exact precisely because nothing surprising can happen inside a uniform slab; all the physics lives at the interfaces, which is exactly what the matrix product threads together. It is deliberately strict — it raises
`ValueError` if a passive stack produces $R < 0$, $T < 0$, or $A < 0$ (the symptom
of a buried gain layer from a sign error), and its `_passive_sqrt` forces
$\mathrm{Im}(n) \ge 0$ for a near-lossless metal so a spurious $-0j$ cannot silently
flip the metal into a gain medium (see [[Theory and Conventions]] §1).

For a graded film (e.g. the carrier-accumulation ε(z) profile from the bridge) the
profile is sliced into thin uniform sublabs (`slice_profile`, trapezoidal
averaging) and TMM is applied to the staircase. The `TmmLayeredSolver` and
`make_layered_tmm_solver` factory plug this into `run_pipeline` as an
`optical_solver`; it is the fastest backend and the default validation reference,
and is used directly by the transient-optics machinery of
[[Physics XIV Transient and Small-Signal Dynamics]].

---

## 2. RCWA: the Fourier modal method

When the cell *is* patterned, **RCWA** (Rigorous Coupled-Wave Analysis, a.k.a. the
Fourier Modal Method) is the workhorse. The idea: expand the periodic permittivity
and the fields in plane-wave harmonics of the reciprocal lattice. In that Fourier
basis, Maxwell's equations within each slab become an **eigenvalue problem** for the
modal propagation constants; the modes of adjacent slabs are coupled by an
**S-matrix** cascade (numerically stable, unlike the naive transfer-matrix product
for evanescent orders). RCWA is spectrally exact as the number of retained orders
$N \to \infty$.

*Intuition — the eigenproblem asks the slab for its natural standing patterns.* Once you Fourier-expand the periodic permittivity, you have turned "the field varies across the unit cell" into "the field is a weighted sum of a fixed set of plane-wave harmonics." Plugging that into Maxwell inside one slab no longer asks for the field at every point — it asks a sharper question: *what are the self-consistent transverse patterns that simply propagate up or down this slab unchanged in shape, and how fast does each one go?* That is an eigenvalue problem, and its answers are the slab's modes, with eigenvalues setting their propagation constants. The structure is then carried not as a dense spatial grid but as a short list of these modes and their amplitudes — a few well-chosen patterns standing in for the whole field.

Its one well-known weakness is the **Fourier-factorization accuracy floor** for
metallic gratings under TM polarization: naively Fourier-expanding a product of two
discontinuous functions converges slowly, and Li's factorization rules are needed to
fix it. The DynaMeta bridge (`design_to_rcwa_stack`, `make_lumenairy_rcwa_solver`)
translates a `Design` into a Lumenairy `RCWAStack` per wavelength, rasterising
inclusion layers onto an $S_x\times S_y$ grid that satisfies the Nyquist sampling
requirement $S_x \ge 4N_x + 1$, and supports gridded (carrier-modulated) ε,
anisotropic tensor ε, and the `"laurent"`/`"fff"` Fourier formulations. Results map
to an `OpticalResult` with R/T as the order-summed efficiencies and r/t as the
zeroth-order co-polarized Jones elements; a p-polarization basis-conversion factor
($r_{xx} = -r_p$ at oblique incidence in the Byrnes/tmm convention) is applied so
the phase matches the TMM convention.

*Intuition — the S-matrix keeps the books on what enters and leaves each interface.* Multiplying transfer matrices is the natural-looking move, but it forces you to carry every mode's full trajectory across the slab — and an evanescent order, which decays exponentially, gets exponentiated into a runaway number that swamps the arithmetic and corrupts the answer. The scattering matrix sidesteps this by refusing to track trajectories at all: at each interface it records only what flows *in* and what flows *out*, like accounting for the money entering and leaving each room rather than following every dollar's path between the walls. Because a decaying mode only ever shows up as a small amount that *went in and never came back out*, it is never exponentiated into overflow. Cascading these in/out ledgers across all the interfaces yields the same physics as the transfer-matrix product, but stays bounded and well-conditioned for evanescent orders.

---

## 3. PMM: the polynomial modal method (and the convergence referee)

**PMM** (the Polynomial Modal Method) is a subsectional spectral-element modal
method: each layer is divided into sections and the field within each section is
expanded in high-degree **Legendre polynomials** rather than a global Fourier
series. The payoff is that PMM has **no Fourier-factorization accuracy floor** for
1-D metallic gratings under TM polarization — the exact case where RCWA converges
slowly. That makes PMM the natural **convergence referee**: when you need to know
whether your RCWA order count is enough, PMM is the independent check.

*Intuition — PMM hugs the metal edge that Fourier can only ring around.* A global Fourier series is a sum of smooth waves, so when it tries to represent the abrupt permittivity jump at a sharp metal edge — especially with the field discontinuity that TM polarization puts right at that wall — it overshoots and ripples near the cliff, the Gibbs-like ringing that drags RCWA's convergence to a crawl. PMM changes the basis: it chops the cell into sub-sections and expands the field on each section in high-degree polynomials, so a section boundary can be placed *exactly* on the discontinuity and each piece stays smooth on its own side of the wall. The edge is then resolved cleanly instead of approximated by a chorus of ringing sinusoids. That clean handling of the very case RCWA finds hardest is why PMM is the trustworthy referee for the question "is my RCWA order count actually enough?"

Differences from RCWA, encoded in the bridge (`pmm_backend.py`):

- Accuracy is controlled by polynomial `degree`, not by a Fourier truncation.
- PMM operates on *analytic segments* `[(width_fraction, ε)]`, not a rasterised
  grid — so a laterally-structured gridded `EpsField` *raises* (use the RCWA
  bridge); the v1 scope is 1-D lamellar devices with full-y-period rectangular
  inclusions and in-plane incidence.
- PMM carries the **full $3\times3$ tensor** ε including out-of-plane couplings,
  which lets it represent gyrotropic and slanted-LC cells the RCWA in-plane tensor
  path cannot.
- PMM exposes no transmission Jones matrix (`OpticalResult.t = None`); T comes from
  the order-summed efficiencies.

> **Version floor.** The bridge requires `lumenairy >= 5.14.2`, which carries the
> all-uniform PMM fix (earlier versions are silently wrong for an all-uniform
> stack) and the full-tensor `PMMStack`. `_require_lumenairy` raises with an install
> hint otherwise.

---

## 4. The shared layered spine

All three non-FEM backends share `core/layered.py`. A `LayeredSlab` carries exactly
one of: a scalar ε (uniform), an `eps_cell` $(S_x, S_y)$ isotropic pattern, an
`eps_tensor_cell` $(S_x, S_y, 3, 3)$ anisotropic pattern, or analytic shapes. A
`LayeredStack` is the superstrate, the slabs **in superstrate-first order**, and the
substrate. Two helpers bridge from the bridge's FEM-region-keyed output:
`collapse_regions_to_layers` re-keys mesh regions to design layers (dropping
`__incl` overlays), and `slice_eps_field` slices a gridded `EpsField` into slabs
(laterally uniform → scalar, structured → `eps_cell` per z-slice). A confusion of
the bottom-to-top design order vs. superstrate-first slab order silently inverts the
stack — the translators handle it with `reversed(design.stack.layers)`.

The `translate.py` module also runs the bridge *backwards*: `rcwa_stack_to_design`
imports a Lumenairy `RCWAStack` into a DynaMeta `Design` (uniform layers), and
`CallableOptical` / `optical_model_to_lumenairy_eps` adapt material models across
the two libraries.

---

## 5. Choosing among them

| Backend | Best for | Exact? | Notes |
|---|---|---|---|
| **TMM** | Laterally uniform / graded stacks | Yes (1-D) | The oracle; fastest; transient-optics engine |
| **RCWA** | 2-D patterned periodic cells | As $N\to\infty$ | Fourier floor for TM metals; gridded + tensor ε |
| **PMM** | 1-D lamellar, TM metals, OOP tensor | No floor | Convergence referee; analytic segments only |
| **FEM** | Arbitrary 3-D, conductive sheets | — | [[Physics VI Optical Finite-Element Maxwell]] |
| **FDTD** | Broadband, nonlinear, MO, autodiff | — | [[Physics VII The FDTD Engine]] |

The decision tree is laid out in [[Guide Choosing an Optical Backend]].

---

## 6. Validation

- **TMM is the oracle.** RCWA, PMM, FDTD, and FEM are all cross-checked against
  `tmm_reference.stack_rta` / `layered_rta` on uniform cells.
- **PMM bridge.** `validation/lumenairy_pmm_bridge.py` checks PMM 0-order r/R/T
  against TMM, including the r-phase basis conversion.
- **Round-trip.** `validation/lumenairy_translate.py` confirms
  `rcwa_stack_to_design` → `design_to_rcwa_stack` fidelity.
- **PMM as referee.** The 1-D PMM (no Fourier floor, per Edee & Granet 2024) sets
  the RCWA truncation for TM-metal cases.

---

## See also

- [[Physics VI Optical Finite-Element Maxwell]] / [[Physics VII The FDTD Engine]] —
  the general-purpose backends.
- [[Physics XIV Transient and Small-Signal Dynamics]] — the transient-optics engine
  built on TMM.
- [[Function Reference RCWA PMM and TMM]] — every bridge function and the
  `OpticalResult` mapping.
- [[Guide Choosing an Optical Backend]] — the decision tree.
