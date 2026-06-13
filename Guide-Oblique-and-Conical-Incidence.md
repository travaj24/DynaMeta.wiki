# Guide — Oblique and Conical Incidence

Off-normal illumination is supported across all three frequency-domain optical
backends (FEM, FDTD complex-envelope Bloch, TMM). You set the angle on
`OpticalSpec` and the backend picks up the wavevector automatically. This guide
explains every knob, the two hard rules that raise immediately when broken, and
the accuracy envelope you should expect from each backend.

> **Background physics.** See [[Theory and Conventions]] for the sign convention
> ($e^{-i\omega t}$), the vacuum-dispersion Bloch wavevector, and the energy-budget
> diagnostic $|A - A_\text{independent}|$ that you should monitor at oblique angles.

---

## The OpticalSpec knobs

```python
from dynameta.geometry.specs import OpticalSpec

spec = OpticalSpec(
    polarization="p",          # "y" = s-pol, "p" = TM/p-pol, "x" = normal-incidence only
    incidence_angle_deg=30.0,  # polar angle θ from the surface normal (0 = normal incidence)
    azimuth_deg=0.0,           # in-plane azimuth φ; φ ≠ 0 is conical incidence
    incidence_side="top",      # only "top" is implemented
)
```

| Field | Meaning | Notes |
|---|---|---|
| `polarization="y"` | s-pol — E perpendicular to the plane of incidence, along the global y-axis at φ = 0 | Default-safe for all angles up to 45° |
| `polarization="p"` | TM / p-pol — E in the x-z plane of incidence | Validated against TMM; gate ≤ 30° for quantitative FEM work |
| `polarization="x"` | Normal-incidence E along x | **Forbidden at oblique or conical angles** — raises `NotImplementedError` |
| `incidence_angle_deg` | Polar angle θ (degrees) | Must satisfy \|θ\| ≤ 60°; see hard rules below |
| `azimuth_deg` | In-plane azimuth φ (degrees); φ = 0 means the x-z plane is the plane of incidence | φ ≠ 0 activates conical incidence; both `"y"` and `"p"` are supported |

The in-plane Bloch-Floquet wavevector the solver uses is

$$k_x = k_0\sin\theta\cos\phi, \qquad k_y = k_0\sin\theta\sin\phi, \qquad k_0 = 2\pi/\lambda,$$

with **vacuum dispersion** ($k_0 = \omega/c$, not $n_\text{super}\,k_0$). The vacuum
dispersion is exact when $n_\text{super} = 1$ and is **why the vacuum-superstrate
rule exists** (see next section).

For s-pol the unit polarization vector rotates with the azimuth:
$\hat{e}_s = (-\sin\phi,\,\cos\phi,\,0)$, reducing to $(0, 1, 0)$ at φ = 0. For
p-pol, the transverse component lies along $(\cos\phi,\,\sin\phi,\,0)$ and the
z-component along the propagation direction, splitting over both x and y at
conical angles.

---

## The hard rules

### 1. Vacuum superstrate required at oblique angles

`solve_fem` derives the in-plane wavevector as $k_x = k_0\sin\theta$, where $k_0$
is the **vacuum** wavenumber. If the incidence medium were denser ($n_\text{super}
\neq 1$), the correct dispersion would use $n_\text{super} k_0$; using the vacuum
value silently gives the wrong angle inside the medium and a wrong R/T
normalization. The solver raises rather than return a silently-wrong result:

```
NotImplementedError: oblique incidence assumes a vacuum/air incidence medium
(n_super=1); got n_super=<value>.
```

This guard fires **only at oblique angles**. Normal incidence (`incidence_angle_deg=0`)
works with any lossless superstrate index.

### 2. Polar-angle cap: |θ| ≤ 60°

The HalfSpace PML uses a constant stretch factor $\alpha = i$ that is not
angle-aware. Its accuracy degrades rapidly with angle (see the next section). Any
`OpticalSpec` with `|incidence_angle_deg| > 60` raises at construction:

```
NotImplementedError: incidence_angle_deg=<value> exceeds the supported range
(|theta| <= 60 deg); the fixed-alpha z-PML is validated to ~1% through 30 deg only.
```

### 3. polarization="x" forbidden at oblique and conical angles

`"x"` (E along the global x-axis) is not transverse to an oblique wavevector in the
x-z plane, so it does not correspond to a physical polarization state at θ ≠ 0 or
φ ≠ 0. The `OpticalSpec.__post_init__` validator raises immediately:

```
NotImplementedError: oblique incidence requires polarization='y' (s-pol) or 'p'
(p-pol); 'x' (E along x) is not transverse to an oblique x-z-plane wavevector.
```

The same error fires for conical incidence (φ ≠ 0) with `"x"`. There is no
workaround — choose `"y"` or `"p"`.

---

## Accuracy by backend

### FEM (NGSolve HCurl, `solve_fem`)

The PML is a constant-stretch HalfSpace (`α = i`, not angle-aware). Measured
against the TMM oracle (`validation/oblique_vs_tmm.py`, lossless dielectric slab):

| Polar angle θ | Typical R/T error | Energy-closure A = 1 − R − T | Practical gate |
|---|---|---|---|
| 0° | < 0.1 % | closed | full |
| ≤ 30° | ~ 1 % | closed | s-pol and p-pol both safe |
| 45° | ~ 3 % | closed (marginal) | s-pol only recommended |
| 60° | ~ 17 % | **violated** (R + T ≈ 1.17, energy created) | diagnostic only |

At every oblique angle the solver emits a `RuntimeWarning`:

```
oblique incidence: the fixed-alpha HalfSpace z-PML is not angle-aware.
Measured vs tmm: ~1% errors through 30 deg, ~3% at 45 deg; above ~50 deg R/T
become unreliable (energy non-conservation, +17% at 60 deg).
```

The `OpticalResult.A` field (`= 1 − R − T`) and the `A_independent` volumetric
integral both fire when energy conservation is violated; use their gap
`|A − A_independent|` as a live health indicator.

**Recommended gates for FEM:**

- **s-pol (`"y"`)**: quantitative work up to 45°; treat 45–60° as qualitative.
- **p-pol (`"p"`) / conical / lossy structures**: quantitative work up to 30°; treat
  30–45° as approximate, 45–60° as diagnostic only.

### FDTD complex-envelope Bloch (`dynameta.optics.fdtd`)

FDTD propagates the field in time with a fixed in-plane wavevector $k_\parallel$
(set once via the `OpticalSpec`). Because the simulation is broadband (a pulsed
source), **a single constant-$k_\parallel$ run delivers R(λ) and T(λ) across the
full wavelength range simultaneously** — the angle is fixed but the spectral sweep
is free. This is the natural approach for an angular sweep at fixed wavelength:
run once per angle, get broadband spectra, slice at the target wavelength.

The Bloch phase condition is enforced on the field directly (not through a PML
stretch), so the FDTD path does not carry the FEM PML degradation. Its accuracy
at oblique angles is limited instead by the dispersion of the Yee grid
(staircase-sampling artifacts on tilted features) and by the bandwidth of the
excitation pulse — not by a fixed-angle PML.

### TMM (`dynameta.optics.tmm_reference`)

Exact to machine precision for any laterally-uniform stack at any angle. Used as
the oracle for FEM and FDTD validation. Conical incidence (φ ≠ 0) of a
rotationally symmetric stack is φ-invariant — the TMM result is the same for all φ
(verified in `validation/oblique_vs_tmm.py`). For patterned (non-uniform) cells
TMM is not applicable.

---

## Validation

The primary validation script is `validation/oblique_vs_tmm.py`. It:

1. Builds a lossless dielectric slab on a vacuum substrate.
2. Sweeps θ = 0°, 15°, 30°, 45°, 60° for both s-pol and p-pol.
3. Compares FEM `R`, `T` against the TMM oracle at each angle.
4. Reports the error envelope and checks `|A − A_independent| < threshold`.

Key confirmed results:

- **s-pol and p-pol R/T** agree with TMM to < 1 % through 30° for both polarizations.
- **Conical φ-invariance**: running the same stack at φ = 0°, 30°, 60° with s-pol
  gives identical TMM R/T (the 1-D stack has rotational symmetry about z), confirming
  the Bloch phase assignment and the s-pol projection vector are correct.
- **Energy creation at 60°**: R + T ≈ 1.17 observed, triggering the `A < −5e-2`
  backstop warning in `solve_fem`.

---

## Short example

```python
from dynameta.geometry.specs import OpticalSpec
from dynameta.optics.solver import solve_fem

# p-pol at 30° — safe quantitative FEM regime
spec = OpticalSpec(
    polarization="p",
    incidence_angle_deg=30.0,
    azimuth_deg=0.0,
)

# conical s-pol at 20° polar / 45° azimuth
spec_conical = OpticalSpec(
    polarization="y",
    incidence_angle_deg=20.0,
    azimuth_deg=45.0,
)

# normal incidence — polarization="x" is fine here
spec_normal = OpticalSpec(
    polarization="x",
    incidence_angle_deg=0.0,
)

# Pass spec to the pipeline or call solve_fem directly:
# result = solve_fem(geo, lambda_m, eps_cf, spec, n_super=1.0, n_sub=n_sub)
# print(result.R, result.T, result.A, result.A_independent)
```

Monitor `result.A` (energy-budget closure) and `result.A_independent`
(volumetric loss integral) together. A gap `|A − A_independent| > 0.05` at oblique
angles indicates PML degradation; reduce the angle or switch to FDTD.

---

## See also

- [[Physics VI Optical Finite-Element Maxwell]] — the FEM formulation, HCurl
  elements, PML derivation, and the BDDC linear solver.
- [[Physics VII The FDTD Engine]] — constant-$k_\parallel$ Bloch FDTD, broadband
  angular sweeps, and when to prefer FDTD over FEM at large angles.
- [[Function Reference Geometry]] — `OpticalSpec`, `Mesh3DSpec`, and related
  dataclasses with all field defaults.
- [[Function Reference Optical FEM and Layered Solvers]] — `solve_fem`,
  `OpticalResult` fields (`R`, `T`, `A`, `A_independent`, `R_flux`, `T_flux`,
  `per_region_absorption`), and `sheet_bcs`.
