# Function Reference — Inverse Design & Optimization

DynaMeta's inverse-design and topology-optimization subsystem couples a differentiable JAX-FDTD
forward model to standard gradient-based optimisers, enabling adjoint sensitivity analysis for
metasurface and cavity design directly in Python.  The optical-gain and lasing-design module
(`gain_medium`) provides exact four-level population dynamics and cavity threshold analytics.

> JAX autodiff (set `JAX_ENABLE_X64=1`). exp(-iωt): gain is Im(ε) < 0. SI units.
> See [[Theory and Conventions]]; physics in [[Physics XIII Inverse Design and Topology Optimization]]
> and [[Physics XII Optical Gain and Lasing]].

---

## Inverse design

Source: `dynameta/optics/inverse_design.py`

The inverse-design engine runs `jax.grad` straight through the FDTD time loop — no finite-difference
re-solves.  The typical pattern is: build a differentiable `loss(params)` that maps design parameters
to an eps grid, calls the JAX-FDTD backend, and returns a figure of merit; then hand that loss to
`optimize_fdtd`.  `Fdtd2dDesignProblem` provides a batteries-included 2-D-TE wrapper for the common
free-standing-slab spectral-inverse-design problem.  See [[Physics VII The FDTD Engine]] for the
forward model.

---

### `weighted_objective`

```python
weighted_objective(terms) -> Callable[[params], jax_scalar]
```

Combine multiple per-wavelength or per-figure-of-merit objective terms into a single differentiable
scalar loss suitable for `topology_optimize` / `optimize_fdtd`.

Each element of `terms` is a dict with the following keys:

| Key | Type | Required | Description |
|-----|------|----------|-------------|
| `"value"` | `Callable[[p], jax scalar]` | yes | Differentiable forward evaluation (e.g. `prob.R`) |
| `"weight"` | `float` | no (default `1.0`) | Relative weighting |
| `"sense"` | `"max"` or `"min"` | one of `sense`/`target` | Maximise or minimise `value` |
| `"target"` | `float` | one of `sense`/`target` | Drive `value` towards this target via squared-magnitude residual |

`"sense"` and `"target"` are mutually exclusive; supplying both raises `ValueError`.

**Return** — `loss(p)` that accumulates `sum_i w_i * term_i(p)` with signs applied so minimising
`loss` achieves all objectives simultaneously.

**Example** — wavelength-selective reflector:

```python
loss = weighted_objective([
    {"value": prob.R_at_850nm, "weight": 1.0, "sense": "max"},
    {"value": prob.R_at_1550nm, "weight": 1.0, "sense": "min"},
])
```

---

### `Fdtd2dDesignProblem`

```python
class Fdtd2dDesignProblem:
    def __init__(self, *, period_x_m, lambdas_m, slab_thickness_m,
                 n_des=4, eps_lo=1.0, eps_hi=12.0, resolution=11,
                 n_pad_wave=1.1, courant=0.5, settle=None, nx=None)
```

Differentiable 2-D-TE FDTD forward over a designable density slab, for multi-wavelength /
multi-objective inverse design.  Builds the grid and a vacuum-reference run once at construction;
subsequent calls to `spectrum` are single FDTD solves that are differentiable end-to-end.

The design slab sits between vacuum pads (the canonical free-standing patterned-slab geometry);
the patterned region is x-periodic.  Material interpolation is linear between `eps_lo` and `eps_hi`.
Requires JAX (x64).

**Constructor fields**

| Parameter | Units | Default | Description |
|-----------|-------|---------|-------------|
| `period_x_m` | m | — | Lateral period of the design slab |
| `lambdas_m` | m (array) | — | Target wavelengths; each gets its own R/T bin |
| `slab_thickness_m` | m | — | Physical thickness of the patterned layer |
| `n_des` | — | `4` | Number of z-cells in the design layer |
| `eps_lo` | — | `1.0` | Permittivity for density = 0 (void) |
| `eps_hi` | — | `12.0` | Permittivity for density = 1 (solid) |
| `resolution` | cells/λ_min | `11` | Spatial resolution relative to the shortest wavelength |
| `n_pad_wave` | — | `1.1` | Padding on each side in units of λ_max |
| `courant` | — | `0.5` | Courant number |
| `settle` | multiples of τ | `None` (→ 12) | Source settle time |
| `nx` | — | `None` (auto) | Override lateral cell count |

**Instance attributes** (read-only after construction)

| Attribute | Description |
|-----------|-------------|
| `lambdas_m` | ndarray of target wavelengths (m) |
| `eps_lo`, `eps_hi` | Material bounds |
| `n_des` | z-cells in design layer |
| `des_z` | JAX int array of design layer z-indices |
| `eps_base` | JAX (nx, nz) background eps (vacuum) |
| `bins` | JAX int array — frequency-bin indices per wavelength |
| `mL_inc`, `mR_inc` | Vacuum reference spectral amplitudes (normalisation) |

**Raises** `ValueError` if the vacuum reference amplitude is ~0 at any target bin (R/T would be
NaN).

---

#### `Fdtd2dDesignProblem.spectrum`

```python
def spectrum(self, rho_p) -> tuple[jax_array, jax_array]
```

Run one differentiable FDTD solve and return `(R, T)` at the target wavelengths.

| Argument | Shape | Description |
|----------|-------|-------------|
| `rho_p` | `(nx, n_des)`, values in [0, 1] | Projected density field |

**Returns** `(R, T)` — JAX arrays of length `len(lambdas_m)`, dimensionless intensity
reflectance and transmittance.  Differentiable with respect to `rho_p` via `jax.grad`.

---

#### `Fdtd2dDesignProblem.R` / `.T`

```python
def R(self, rho_p) -> jax_array
def T(self, rho_p) -> jax_array
```

Convenience wrappers returning only the reflectance or transmittance array from `spectrum`.
Useful as the `"value"` callable in `weighted_objective` terms.

---

### `optimize_fdtd`

```python
optimize_fdtd(loss_fn, params0, *, n_steps: int = 60, lr: float = 0.05,
              b1: float = 0.9, b2: float = 0.999, eps: float = 1e-8,
              clip=None, callback=None) -> tuple[np.ndarray, list[float]]
```

Adam optimiser over a differentiable JAX-FDTD loss.  `jax.value_and_grad(loss_fn)` is JIT-compiled
once; steps after the first are fast.  Enables `jax_enable_x64` internally for FDTD accuracy.

| Parameter | Units | Default | Description |
|-----------|-------|---------|-------------|
| `loss_fn` | — | — | `loss_fn(params) -> scalar`; must be JAX-differentiable through the FDTD time loop |
| `params0` | — | — | Initial scalar or array of design parameters |
| `n_steps` | — | `60` | Total Adam iterations |
| `lr` | — | `0.05` | Adam learning rate (step size) |
| `b1` | — | `0.9` | Adam first-moment decay |
| `b2` | — | `0.999` | Adam second-moment decay |
| `eps` | — | `1e-8` | Adam denominator stabiliser |
| `clip` | `(lo, hi)` or `None` | `None` | Box constraint applied after each step (e.g. `(1.0, 9.0)` to keep ε physical) |
| `callback` | `Callable` or `None` | `None` | `callback(step, loss_val, params_np)` called each iteration |

**Returns** `(params_opt, history)` where `params_opt` is a numpy array and `history` is a list of
per-step loss values.  If the loss or gradient becomes non-finite the run halts early and `nan` is
appended to `history`; `params_opt` is the last finite iterate.

**Cross-link** — See [[Physics XIII Inverse Design and Topology Optimization]] for the adjoint /
Adam derivation and convergence expectations.

---

## Topology optimization

Source: `dynameta/optics/topology_opt.py`

Standard density-based topology optimisation (Sigmund/Wang filter+projection; Molesky et al.
adjoint photonics).  A continuous density `rho` ∈ [0, 1] is mapped to a manufacturable eps grid
through a differentiable pipeline:

```
rho  --(density_filter)--> rho_f  --(project)--> rho_p  --(eps_from_density)--> eps(x,z)
```

`topology_optimize` drives this pipeline with an annealed beta schedule (gray → binary).

---

### `density_filter`

```python
density_filter(rho, radius, periodic_axes=(0,)) -> jax_array
```

Conic (linear-decay) spatial filter on a 2-D density array.  Imposes a minimum feature size;
eliminates checkerboard and pixel-scale artefacts.

| Parameter | Description |
|-----------|-------------|
| `rho` | 2-D JAX density array |
| `radius` | Filter radius in **cells** (float); `None` or ≤ 0 → identity |
| `periodic_axes` | Axes with periodic boundary (`jnp.roll`); others use edge-clamp padding. Default `(0,)` = periodic x, clamped z (2-D FDTD). Pass `(0, 1)` for a 3-D-FDTD lateral pattern. |

Differentiable with respect to `rho`.

---

### `project`

```python
project(rho, beta, eta=0.5) -> jax_array
```

Smooth threshold projection toward binary 0/1 (Wang 2011).

| Parameter | Default | Description |
|-----------|---------|-------------|
| `rho` | — | Filtered density array |
| `beta` | — | Projection sharpness; annealed upward over optimisation stages; β → ∞ gives a hard threshold |
| `eta` | `0.5` | Threshold level |

Formula: `(tanh(β η) + tanh(β (ρ − η))) / (tanh(β η) + tanh(β (1 − η)))`.
Differentiable with respect to `rho`.

---

### `eps_from_density`

```python
eps_from_density(rho, eps_lo, eps_hi) -> jax_array
```

Linear material interpolation: `ε = ε_lo + ρ (ε_hi − ε_lo)`.

| `rho` | Result |
|-------|--------|
| 0 | `eps_lo` (void / low index) |
| 1 | `eps_hi` (solid / high index) |

Differentiable with respect to `rho`.

---

### `binarization`

```python
binarization(rho_p, tol=0.05) -> float
```

Manufacturability metric: fraction of cells within `tol` of 0 or 1.  Returns 1.0 for a fully
binary design.  Plain numpy; not differentiable.

---

### `topology_optimize`

```python
topology_optimize(forward_loss, rho0, *, filter_radius, periodic_axes=(0,),
                  betas=(1.0, 2.0, 4.0, 8.0, 16.0), steps_per_beta=20,
                  lr=0.05, eta=0.5, callback=None
                  ) -> tuple[np.ndarray, np.ndarray, list[float]]
```

Full density topology optimisation loop with beta annealing.  Internally applies
`density_filter → project → forward_loss` and Adam-steps `rho` via `optimize_fdtd`.

| Parameter | Default | Description |
|-----------|---------|-------------|
| `forward_loss` | — | `forward_loss(rho_projected) -> scalar` — builds FDTD eps from the projected density and returns the objective to **minimise** |
| `rho0` | — | Initial density array (same shape as the design region) |
| `filter_radius` | — | Conic-filter radius in cells (controls minimum feature size) |
| `periodic_axes` | `(0,)` | Passed to `density_filter` |
| `betas` | `(1.0, 2.0, 4.0, 8.0, 16.0)` | Projection-sharpness annealing schedule (gray → binary) |
| `steps_per_beta` | `20` | Adam steps per beta stage |
| `lr` | `0.05` | Adam learning rate |
| `eta` | `0.5` | Projection threshold (passed to `project`) |
| `callback` | `None` | `callback(beta_float, history_for_stage)` called after each beta stage |

**Returns** `(rho_opt, rho_projected, history)`:
- `rho_opt` — raw (unfiltered, unprojected) optimised density, numpy array
- `rho_projected` — `project(density_filter(rho_opt, ...), betas[-1], eta)`, numpy array
- `history` — concatenated per-step loss values across all beta stages

Rho is clipped to [0, 1] after each Adam step.

**Cross-link** — See [[Physics XIII Inverse Design and Topology Optimization]] for the TO
formulation; [[Physics VII The FDTD Engine]] for the forward model.

---

## Optical gain & lasing

Source: `dynameta/optics/gain_medium.py`

Exact four-level population dynamics (via matrix-exponential propagation) and closed-form cavity
threshold analytics.  Convention: exp(−iωt), so gain is Im(ε) < 0.  Pure numpy/scipy; no JAX
dependency.

Level scheme: pump W_p [1/s] promotes N₀ → N₃; N₃ → N₂ fast (τ₃₂), N₂ → N₁ is the lasing
transition (τ₂₁, the metastable lifetime), N₁ → N₀ drains (τ₁₀).

The FDTD coupling (gain ADE) uses the clamped inversion via `FDTDLayer.gain_dN_m3`; dynamic
field-population saturation is a follow-on — see [[Physics XII Optical Gain and Lasing]].

---

### `FourLevelSystem`

```python
@dataclass(frozen=True)
class FourLevelSystem:
    tau_32_s: float
    tau_21_s: float
    tau_10_s: float
    W_p_per_s: float = 0.0
    N_total_m3: float = 1.0
```

Immutable dataclass describing the four-level gain medium.

**Fields**

| Field | Units | Description |
|-------|-------|-------------|
| `tau_32_s` | s | N₃ → N₂ (fast non-radiative) lifetime; must be > 0 |
| `tau_21_s` | s | N₂ → N₁ (lasing transition) lifetime; must be > 0 |
| `tau_10_s` | s | N₁ → N₀ (fast drain) lifetime; must be > 0 |
| `W_p_per_s` | 1/s | Pump rate per ground-state atom; ≥ 0 (default 0) |
| `N_total_m3` | m⁻³ | Total population density (conserved); > 0 (default 1) |

Population inversion requires `tau_21_s > tau_10_s`.

#### `FourLevelSystem.rate_matrix`

```python
def rate_matrix(self) -> np.ndarray  # shape (4, 4)
```

Rate matrix **A** such that dN/dt = A N, N = (N₀, N₁, N₂, N₃).  Every column sums to zero
(total population conservation).  Returns a (4, 4) float64 numpy array.

#### `FourLevelSystem.evolve`

```python
def evolve(self, t_s, N0=None) -> np.ndarray  # shape (nt, 4)
```

Populations at times `t_s` [s] via the **exact** matrix-exponential propagator `expm(A Δt)`.
Handles stiff systems (τ₃₂/τ₂₁ can span 10⁶) exactly with no explicit-stepping artefacts.

| Parameter | Description |
|-----------|-------------|
| `t_s` | 1-D non-decreasing array of times [s] |
| `N0` | Initial populations (4,) [m⁻³]; default = all population in N₀ |

Returns `(nt, 4)` float64 array.  Raises `ValueError` on non-decreasing `t_s` or negative `N0`.

#### `FourLevelSystem.steady_state`

```python
def steady_state(self) -> np.ndarray  # shape (4,)
```

Exact steady-state population vector scaled to `N_total_m3`.  At `W_p_per_s = 0` all population
is in N₀.  Returns (4,) float64 array [m⁻³].

#### `FourLevelSystem.inversion_ss_m3`

```python
def inversion_ss_m3(self) -> float
```

Steady-state population inversion N₂ − N₁ [m⁻³].  Positive when `tau_21_s > tau_10_s`.
Evaluates `steady_state()` and returns the scalar difference.

---

### `small_signal_gain_per_m`

```python
small_signal_gain_per_m(kappa_C2_kg: float, dN_m3: float,
                        n_refr: float, dw_rad_s: float) -> float
```

Line-center small-signal **intensity** gain coefficient [m⁻¹]:

```
g₀ = κ ΔN / (n c ε₀ Δω)
```

Negative for `dN_m3 < 0` (absorption).

| Parameter | Units | Description |
|-----------|-------|-------------|
| `kappa_C2_kg` | C² kg⁻¹ | Lorentz coupling constant κ = q²/m_eff |
| `dN_m3` | m⁻³ | Population inversion N₂ − N₁ |
| `n_refr` | — | Phase refractive index |
| `dw_rad_s` | rad/s | Transition linewidth (HWHM in angular frequency) |

Raises `ValueError` if `kappa`, `n_refr` or `dw_rad_s` ≤ 0.

---

### `cavity_photon_lifetime_s`

```python
cavity_photon_lifetime_s(L_m: float, n_group: float, R1: float, R2: float,
                         alpha_i_per_m: float = 0.0) -> float
```

Cold-cavity photon lifetime of a Fabry-Pérot resonator [s]:

```
τ_p = 2 n_g L / (c (ln(1/(R₁ R₂)) + 2 α_i L))
```

Mirror loss uses the **exact** `ln(1/R)` form, not the low-loss shortcut `(1−R)` (56% error at
R ≈ 0.57).

| Parameter | Units | Default | Description |
|-----------|-------|---------|-------------|
| `L_m` | m | — | Round-trip half-length (physical cavity length) |
| `n_group` | — | — | Group refractive index |
| `R1`, `R2` | — | — | Intensity mirror reflectances ∈ (0, 1] |
| `alpha_i_per_m` | m⁻¹ | `0.0` | Internal (non-mirror) loss coefficient |

Raises `ValueError` for unphysical inputs or a lossless cavity (R₁ = R₂ = 1, α_i = 0).

---

### `threshold_inversion_m3`

```python
threshold_inversion_m3(kappa_C2_kg: float, n_refr: float, dw_rad_s: float,
                       L_m: float, R1: float, R2: float, *,
                       Gamma: float = 1.0, alpha_i_per_m: float = 0.0) -> float
```

Threshold inversion density [m⁻³] from the round-trip condition Γ g_th = α_m + α_i:

```
ΔN_th = (α_m + α_i) n c ε₀ Δω / (Γ κ),    α_m = ln(1/(R₁ R₂)) / (2 L)
```

`n_refr` is the **phase** index (enters through the wave impedance in g₀); the group-index
subtlety cancels in ΔN_th.

| Parameter | Units | Default | Description |
|-----------|-------|---------|-------------|
| `kappa_C2_kg` | C² kg⁻¹ | — | Lorentz coupling constant |
| `n_refr` | — | — | Phase refractive index |
| `dw_rad_s` | rad/s | — | Transition linewidth (HWHM) |
| `L_m` | m | — | Cavity length |
| `R1`, `R2` | — | — | Intensity mirror reflectances ∈ (0, 1] |
| `Gamma` | — | `1.0` | Confinement factor ∈ (0, 1] |
| `alpha_i_per_m` | m⁻¹ | `0.0` | Internal loss |

---

### `pump_threshold_per_s`

```python
pump_threshold_per_s(dN_th_m3: float, sysm: FourLevelSystem) -> float
```

Pump rate W_p [1/s per ground-state atom] at which the four-level steady-state inversion reaches
`dN_th_m3`, by inverting:

```
ΔN_ss(W) = N W (τ₂₁ − τ₁₀) / (1 + W Σ τ)
```

| Parameter | Units | Description |
|-----------|-------|-------------|
| `dN_th_m3` | m⁻³ | Target threshold inversion (must be > 0) |
| `sysm` | — | `FourLevelSystem` instance |

Raises `ValueError` if `dN_th_m3 ≤ 0` or if the threshold is unreachable (the chain saturates
below `dN_th_m3` at any pump rate — denominator ≤ 0).

---

### `relaxation_oscillation_rad_s`

```python
relaxation_oscillation_rad_s(r_pump: float, tau_p_s: float,
                             tau_21_s: float) -> tuple[float, float]
```

Relaxation-oscillation frequency and damping of a class-B four-level laser:

```
γ_RO = r / (2 τ₂₁),    ω_RO = sqrt( (r−1)/(τ_p τ₂₁) − γ_RO² )
```

Returns `(omega_RO_rad_s, gamma_RO_per_s)`.  Returns `omega_RO = 0.0` when overdamped.

| Parameter | Units | Description |
|-----------|-------|-------------|
| `r_pump` | — | Zero-field inversion ratio ΔN₀(W_p)/ΔN_th (must be > 1, i.e. above threshold). **Not** W_p/W_p_th — the chain denominator makes them differ. |
| `tau_p_s` | s | Cold-cavity photon lifetime (from `cavity_photon_lifetime_s`) |
| `tau_21_s` | s | Lasing transition lifetime |

**Validity:** class-B approximation (T₂ = 2/Δω ≪ τ_p ≪ τ₂₁) and ideal four-level reduction
(τ₁₀, τ₃₂ ≪ τ₂₁).

Raises `ValueError` if `r_pump ≤ 1` or either tau ≤ 0.

---

## See also

- [[Physics XIII Inverse Design and Topology Optimization]] — adjoint formulation, TO pipeline, beta annealing, convergence
- [[Physics XII Optical Gain and Lasing]] — four-level rate equations, Lorentz gain ADE, lasing threshold derivation
- [[Function Reference FDTD]] — JAX-FDTD forward model and the `_run_2d_te_jax` / `_run_3d_jax` backends
- [[Physics VII The FDTD Engine]] — FDTD algorithm, CPML, Courant condition, source injection
- [[Theory and Conventions]] — sign conventions, unit system, exp(-iωt) convention
