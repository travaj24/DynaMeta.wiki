# Function Reference — Carriers (Quantum, Thermal & Dynamics)

This page covers the quantum, thermal, and dynamics carrier-physics modules under
`dynameta/carriers/`. It is the companion to the [[Function Reference — Carriers (Drift-Diffusion)]]
page and shares the same import namespace. The functions here are pure-Python/NumPy/SciPy/NGSolve
(no DEVSIM) unless noted.

> SI units; energies in Joules unless named `_eV`; densities m⁻³. See [[Theory and Conventions]].

---

## Schrödinger-Poisson

**Module:** `dynameta.carriers.schrodinger_poisson`
**Theory:** [[Physics IV Quantum Carrier Models]]

A 1-D BenDaniel-Duke Schrödinger solver coupled self-consistently to Poisson via the
Trellakis predictor-corrector (nonlinear-Poisson Newton inner loop). All grids in metres,
potential energy `U(z) = -q*phi(z)`. The degenerate 2-D sub-band filling uses the complete
Fermi-Dirac integral of order 0 (log-sum-exp stable); optionally the order-1 integral for
Kane in-plane nonparabolicity.

### `SubbandResult`

Dataclass produced by `SchrodingerPoisson1D.density()` and `solve_self_consistent()`.

| Field | Type | Description |
|---|---|---|
| `energies_J` | `ndarray` | Bound-state energies (ascending), J |
| `psi` | `ndarray` | `(n_interior, n_states)` — eigenfunctions normalised to `sum |ψ|² dz = 1` |
| `z_m` | `ndarray` | Interior z-nodes (Dirichlet ends excluded) |
| `sheet_density_m2` | `ndarray` | Per-subband 2-D sheet density nₛᵢ [m⁻²] |
| `density_m3` | `ndarray` or `None` | n(z) [m⁻³], filled by `density()` |
| `fermi_level_J` | `float` or `None` | E_F used, filled by `density()` |
| `converged` | `bool` or `None` | Set by `solve_self_consistent`; `None` if not applicable |

### `SchrodingerPoisson1D`

```python
SchrodingerPoisson1D(
    z_m: np.ndarray,
    m_eff_kg: float,
    *,
    T_K: float = 300.0,
    g_s: int = 2,
    g_v: int = 1,
)
```

Effective-mass 1-D solver on a **uniform** z-grid.  
`z_m` — grid [m], must be 1-D, ≥ 5 nodes, uniformly spaced.  
`m_eff_kg` — isotropic effective mass [kg].  
`T_K` — lattice temperature [K].  
`g_s`, `g_v` — spin/valley degeneracy (ITO default: 2, 1).

#### `.solve_schrodinger`

```python
solve_schrodinger(
    U_J: np.ndarray,
    *,
    m_eff_z_kg: Optional[np.ndarray] = None,
    n_states: Optional[int] = None,
    neumann_left: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]
```

Solves `−ℏ²/2 d/dz(1/m dψ/dz) + U ψ = E ψ` (BenDaniel-Duke; half-node mass averaging).
Returns `(E_J, psi, z_interior)`.  
`neumann_left=True` — zero-flux (Neumann) body BC at z=0, removing the ~0.4 nm Dirichlet dead layer.  
Only the lowest `n_states` eigenpairs are computed when specified (faster for n_states ≪ N).

#### `.density`

```python
density(
    U_J: np.ndarray,
    E_F_J: float,
    *,
    m_eff_z_kg: Optional[np.ndarray] = None,
    n_states: Optional[int] = None,
    bound_tol: float = 1e-3,
    alpha_np_per_eV: float = 0.0,
    neumann_left: bool = False,
) -> SubbandResult
```

Fills sub-bands to Fermi level `E_F_J` with the degenerate 2-D occupation:

```
n(z) = Σᵢ (gₛ gᵥ m* kT / 2π ℏ²) ln(1 + exp((E_F − Eᵢ)/kT)) |ψᵢ(z)|²
```

`bound_tol` — edge-amplitude threshold for keeping a state (default `1e-3` for isolated wells; pass
a large value such as `1e9` for the degenerate-bulk slab mode to keep ALL states up to E_F).  
`alpha_np_per_eV` — Kane in-plane nonparabolicity α [eV⁻¹]; uses the closed-form F₁ integral
(parabolic at α=0). Emits a `RuntimeWarning` if the top solved sub-band is not > 5 kT above E_F.

#### `.solve_self_consistent`

```python
solve_self_consistent(
    *,
    eps_r: float,
    doping_m3: np.ndarray,
    E_F_J: float,
    U_init_J: Optional[np.ndarray] = None,
    phi_left_V: float = 0.0,
    phi_right_V: float = 0.0,
    m_eff_z_kg: Optional[np.ndarray] = None,
    max_outer: int = 60,
    tol_V: float = 1e-4,
    n_states: Optional[int] = None,
    bound_tol: float = 1e-3,
    relax: float = 0.7,
    alpha_np_per_eV: float = 0.0,
    neumann_left: bool = False,
    bulk_buffer_m: float = 0.0,
    verbose: bool = False,
) -> Tuple[np.ndarray, np.ndarray, SubbandResult]
```

Self-consistent Schrödinger-Poisson via the Trellakis predictor-corrector (nonlinear Poisson Newton
inner loop + outer relaxed Picard). Returns `(phi_V, n_m3, SubbandResult)`.  
`doping_m3` — ionised net donor N_D⁺ profile on the full grid [m⁻³].  
`relax` — outer under-relaxation factor (0, 1]; use < 1 for degenerate accumulation layers.  
`bulk_buffer_m` — prepend a field-free bulk buffer of this length on the body side (the "open BC"
that removes both the Dirichlet dead layer and the Neumann pile-up); mutually exclusive with
`neumann_left`.  
`.converged` on the returned result is `False` and a warning is emitted when `tol_V` is not reached
— the returned (phi, n) is **not trustworthy** in that case.

---

### `SchrodingerPoissonCarrier`

**Module:** `dynameta.carriers.sp_carrier`

```python
SchrodingerPoissonCarrier(
    *,
    semi_thk_m: float = 12e-9,
    n_bg_m3: float = 4e26,
    m_eff_kg: float = 0.35 * M_E,
    eps_static: float = 9.5,
    T_K: float = 300.0,
    lateral_m: float = 12e-9,
    semi_material: str = "ITO",
    nz: int = 601,
    n_lateral: int = 4,
    n_states: int = 80,
    oxide_thk_m: Optional[float] = None,
    eps_oxide: float = 18.0,
    alpha_np_per_eV: float = 0.0,
    g_s: int = 2,
    g_v: int = 1,
    neumann_body: bool = False,
    surface_potential_of_gate: Optional[Callable[[float], float]] = None,
    surface_potential_xy: Optional[Callable[[float, float, float], float]] = None,
)
```

A `CarrierSolver`-protocol class that wraps `SchrodingerPoisson1D` and emits a
`CarrierField(ndim=3)`. The bulk degenerate Fermi level is set from the parabolic
`(6π²n/(gₛgᵥ))^(2/3) ℏ²/2m*` relation (Kane-corrected when `alpha_np_per_eV > 0`).  
`oxide_thk_m` — when given, the gate→surface-potential map uses the series-capacitor oxide-voltage
division (calibrated); otherwise the identity map (over-estimate, documented).  
`surface_potential_xy` — callable `(x_m, y_m, Vg) → psi_s` for laterally non-uniform devices;
per-column solves are cached by rounded psi_s value.

#### `.regions() → List[RegionInfo]`

Returns one `RegionInfo` for the semiconductor slab (role `"semiconductor"`).

#### `.solve(bias) → CarrierField`

Runs the self-consistent SP solve at gate voltage `bias.voltages["gate"]`. Returns a `CarrierField`
with `ndim=3`, `ELECTRON_DENSITY` and `POTENTIAL` on a laterally-uniform (or per-column) 3-D grid.
Extras include `"quantum": True` and the surface potential(s).

---

## Density Gradient

**Module:** `dynameta.carriers.density_gradient` (post-hoc closure)  
**Module:** `dynameta.carriers.physics_density_gradient` (in-Newton DEVSIM)  
**Theory:** [[Physics IV Quantum Carrier Models]]

The density-gradient (DG) model adds the quantum potential Λ = b (√n)″/√n to drift-diffusion,
where `b = γ ℏ²/(6 m q)` [V m²] and the characteristic dead-layer length is
`L_q = ℏ √(γ/(6 m kBT))`.

### Post-hoc functions (`density_gradient`)

#### `dg_length_m`

```python
dg_length_m(m_eff_kg: float, *, gamma: float = 1.0, T_K: float = 300.0) -> float
```

Returns the DG dead-layer length `L_q = ℏ √(γ/(6 m kBT))` [m].

#### `quantum_potential_V`

```python
quantum_potential_V(
    z_m,
    n_m3,
    m_eff_kg: float,
    *,
    gamma: float = 1.0,
) -> np.ndarray
```

Λ(z) = b (√n)″/√n [V] on a solved density profile (second-order finite differences; non-uniform z
supported). `gamma=0` → exactly zeros.

#### `dg_correct_density_1d`

```python
dg_correct_density_1d(
    z_m,
    n_cl_m3,
    m_eff_kg: float,
    *,
    gamma: float = 1.0,
    T_K: float = 300.0,
    hard_wall: str = "left",
    conserve_charge: bool = False,
    tol: float = 1e-6,
    max_nodes: int = 100000,
) -> np.ndarray
```

Quantum-corrected density n_dg(z) from a classical profile n_cl(z) by solving the frozen-potential
DG BVP:

```
b u″ = Vₜ u ln(u²/n_cl(z)),   u(0)=0 (oxide hard wall),   u(L)=√(n_cl(L))
```

`hard_wall` — `"left"` or `"right"`: which end carries the insulator wall.  
`conserve_charge=True` — rescales n_dg so ∫n dz matches the classical value.  
`gamma=0` → returns `n_cl` exactly (off-switch). Uses `scipy.integrate.solve_bvp` internally;
raises `RuntimeError` if the BVP does not converge.

### In-Newton functions (`physics_density_gradient`, requires DEVSIM)

#### `dg_b_coefficient`

```python
dg_b_coefficient(m_eff_kg: float, gamma: float = 1.0) -> float
```

Returns `b = γ ℏ²/(6 m q)` [V m²].

#### `setup_dg_quantum_correction`

```python
setup_dg_quantum_correction(
    device: str,
    region: str,
    *,
    m_eff_kg: float,
    gamma: float = 1.0,
) -> None
```

Adds the `(QSqrtN, QLambda)` solution variables + equations to a DEVSIM region that already has the
classical unipolar setup. Re-points the electron continuity at the quantum-shifted Scharfetter-Gummel
current. Must be called before the gamma ramp.

#### `setup_contact_dg`

```python
setup_contact_dg(device: str, contact: str, n_contact_m3: float) -> None
```

Bulk-ohmic DG contact: u = √(n_contact), Λ = 0.

#### `setup_dg_hard_wall`

```python
setup_dg_hard_wall(
    device: str,
    contact: str,
    *,
    lambda_pin_factor: float = 15.0,
) -> None
```

**EXPERIMENTAL — not yet validated.** Oxide/insulator hard-wall BC for the in-Newton DG system.
Pins `QSqrtN` to a tiny floor (u → 0) and `QLambda` to a deep regularisation value
`-lambda_pin_factor × Vₜ`. The log-singular Λ diverges at the wall; the pin value is insensitive
(gate B of the validation). Use `dg_correct_density_1d` for the validated dead-layer result.

#### `seed_dg_from_solution`

```python
seed_dg_from_solution(device: str, region: str) -> None
```

Seeds `QSqrtN = √(Electrons)` and `QLambda = 0` from the current classical solution. Call after a
converged classical solve, before the gamma ramp.

#### `set_dg_gamma`

```python
set_dg_gamma(device: str, region: str, frac: float) -> None
```

Scales `b_dg` to `frac` of its full value (gamma-ramp convergence aid; `frac ∈ [0, 1]`). Co-ramps
the hard-wall Λ pin when present.

---

## Thermal — Analytic & FEM

**Modules:** `dynameta.carriers.thermal`, `dynameta.carriers.thermal_fem`  
**Theory:** [[Physics X Thermal and Electro-Thermal Physics]]

### Analytic (1-D series resistance)

#### `steady_layered_temperature`

```python
steady_layered_temperature(
    k_thermal,
    thickness_m,
    flux_W_m2,
    T_sink_K: float = 300.0,
) -> np.ndarray
```

Per-layer mean temperature [K] under a steady heat flux conducted to a sink (layers ordered
sink-side first). Returns one value per layer.  
`k_thermal` — array of thermal conductivities [W/(m K)].  
`thickness_m` — array of layer thicknesses [m].  
`flux_W_m2` — heat flux toward the sink [W/m²].

#### `uniform_temperature_rise`

```python
uniform_temperature_rise(
    power_per_area_W_m2,
    k_thermal,
    thickness_m,
    T_sink_K: float = 300.0,
) -> float
```

Lumped temperature `T = T_sink + q × R_total` where `R_total = Σ dᵢ/kᵢ`. The simplest
thermo-optic drive.

---

### Layer Dataclasses

#### `ThermalLayer`

```python
@dataclass
class ThermalLayer:
    name: str
    thickness_m: float
    k_thermal: float            # W/(m K)
    rho_kg_m3: float = 0.0      # mass density [kg/m³]  (transient only; required > 0 there)
    Cp_J_kgK: float = 0.0       # specific heat [J/(kg K)]  (transient only; required > 0 there)
```

One layer of the conduction stack (sink-side first). The steady solver ignores `rho_kg_m3` and
`Cp_J_kgK`, so existing steady callers are byte-identical when the defaults are kept.

#### `ThermalLayerTwoTemp`

```python
@dataclass
class ThermalLayerTwoTemp(ThermalLayer):
    G_e_l: float = 0.0          # electron-phonon coupling [W/(m³ K)]
    C_e_J_m3K: float = 0.0      # volumetric electron heat capacity [J/(m³ K)]  (required > 0)
    k_electron: Optional[float] = None  # electron thermal conductivity; None → k_thermal

    def k_e(self) -> float: ...
```

Two-temperature layer (R14). The lattice channel reuses `ThermalLayer`'s `k_thermal` / `rho` /
`Cp`; the electron channel adds volumetric `C_e_J_m3K` and electron-phonon coupling `G_e_l`.
`G_e_l = 0` decouples the two fields.

---

### FEM Solvers (NGSolve)

All FEM solvers build the mesh internally in **nm coordinates** (the internal `_S = 1e9` nm/m
scaling), then convert results back to SI. Layers ordered sink-first.

#### `ThermalResult`

```python
@dataclass
class ThermalResult:
    mesh: object                 # ng.Mesh (coordinates in nm)
    T: object                    # ng.GridFunction, temperature [K]
    layers: List[ThermalLayer]

    def mean_T_per_layer(self) -> np.ndarray: ...
    def T_at(self, x_m, y_m, z_m) -> float: ...
```

#### `solve_thermal_fem`

```python
solve_thermal_fem(
    layers: List[ThermalLayer],
    *,
    period_x_m: float,
    period_y_m: float,
    flux_W_m2: float = 0.0,
    T_sink_K: float = 300.0,
    joule_W_m3: Optional[Union[float, Dict[str, float], object]] = None,
    maxh_m: Optional[float] = None,
    order: int = 2,
    linear_solver: str = "umfpack",
) -> ThermalResult
```

Steady heat equation `div(k ∇T) = −Q` on the layered box (period_x × period_y × Σdᵢ). Bottom
face Dirichlet `T = T_sink_K`; top face Neumann inflow `flux_W_m2`; lateral faces insulated.
`joule_W_m3` — uniform float, `{layer_name: Q}` dict, or an NGSolve CoefficientFunction.

---

#### `ThermalTransientResult`

```python
@dataclass
class ThermalTransientResult:
    mesh: object
    layers: List[ThermalLayer]
    t_s: np.ndarray                          # sample times [s]
    mean_T_per_layer_t: np.ndarray           # (n_times, n_layers)
    T_final: object                          # ng.GridFunction at the last step
    flux_W_m2: float
    T_sink_K: float
    joule_W_m3: object
    T_snapshots: Optional[List[object]] = None

    def mean_T_per_layer(self) -> np.ndarray: ...
    def T_at(self, x_m, y_m, z_m) -> float: ...

    @property
    def steady_limit_T(self) -> Optional[np.ndarray]: ...
```

#### `solve_thermal_transient_fem`

```python
solve_thermal_transient_fem(
    layers: List[ThermalLayer],
    *,
    period_x_m: float,
    period_y_m: float,
    t_end_s: float,
    dt_s: float,
    flux_W_m2: float = 0.0,
    T_sink_K: float = 300.0,
    joule_W_m3: Optional[Union[float, Dict[str, float], object]] = None,
    T_init_K: Optional[Union[float, object]] = None,
    theta: float = 1.0,
    maxh_m: Optional[float] = None,
    order: int = 2,
    linear_solver: str = "umfpack",
    flux_of_t: Optional[Callable[[float], float]] = None,
    joule_of_t: Optional[Callable[[float], object]] = None,
    store_every: int = 1,
    store_fields: bool = False,
) -> ThermalTransientResult
```

Transient heat equation `ρ Cp ∂T/∂t = div(k ∇T) + Q` via the θ-method.  
`theta=1.0` — backward-Euler (unconditionally stable, monotone); `theta=0.5` — Crank-Nicolson.  
Every layer must have `rho_kg_m3 > 0` and `Cp_J_kgK > 0`.  
`flux_of_t` / `joule_of_t` — time-dependent loading; the system matrix is factored once when loading
is constant. `store_fields=True` keeps full GridFunction copies at sampled times.

---

#### Two-temperature FEM (R14)

##### `ThermalTwoTempResult`

```python
@dataclass
class ThermalTwoTempResult:
    mesh: object
    Te: object                   # ng.GridFunction on component H1 space [K]
    Tl: object
    layers: List[ThermalLayerTwoTemp]

    def mean_Te_per_layer(self) -> np.ndarray: ...
    def mean_Tl_per_layer(self) -> np.ndarray: ...
    def Te_at(self, x_m, y_m, z_m) -> float: ...
    def Tl_at(self, x_m, y_m, z_m) -> float: ...
```

##### `ThermalTransientTwoTempResult`

```python
@dataclass
class ThermalTransientTwoTempResult:
    mesh: object
    layers: List[ThermalLayerTwoTemp]
    t_s: np.ndarray
    mean_Te_per_layer_t: np.ndarray     # (n_times, n_layers)
    mean_Tl_per_layer_t: np.ndarray
    Te_final: object
    Tl_final: object
    flux_W_m2: float
    T_sink_K: float
    snapshots: Optional[List[Tuple[object, object]]] = None

    def Te_at(self, x_m, y_m, z_m) -> float: ...
    def Tl_at(self, x_m, y_m, z_m) -> float: ...
```

##### `solve_thermal_twotemp_fem`

```python
solve_thermal_twotemp_fem(
    layers: List[ThermalLayerTwoTemp],
    *,
    period_x_m: float,
    period_y_m: float,
    flux_W_m2: float = 0.0,
    T_sink_K: float = 300.0,
    source_e_W_m3: Optional[Union[float, Dict[str, float], object]] = None,
    source_l_W_m3: Optional[Union[float, Dict[str, float], object]] = None,
    maxh_m: Optional[float] = None,
    order: int = 2,
    linear_solver: str = "umfpack",
) -> ThermalTwoTempResult
```

Steady two-temperature solve: `0 = div(kₑ ∇Tₑ) − G(Tₑ − Tₗ) + Sₑ` and
`0 = div(kₗ ∇Tₗ) + G(Tₑ − Tₗ) + Sₗ`. Top-face flux heats the **electron** field. `G → ∞` collapses
to the single-T solve; `G = 0` decouples the fields.

##### `solve_thermal_transient_twotemp_fem`

```python
solve_thermal_transient_twotemp_fem(
    layers: List[ThermalLayerTwoTemp],
    *,
    period_x_m: float,
    period_y_m: float,
    t_end_s: float,
    dt_s: float,
    flux_W_m2: float = 0.0,
    T_sink_K: float = 300.0,
    source_e_W_m3: Optional[...] = None,
    source_l_W_m3: Optional[...] = None,
    Te_init_K: Optional[float] = None,
    Tl_init_K: Optional[float] = None,
    theta: float = 1.0,
    maxh_m: Optional[float] = None,
    order: int = 2,
    linear_solver: str = "umfpack",
    flux_of_t: Optional[Callable[[float], float]] = None,
    source_e_of_t: Optional[Callable[[float], object]] = None,
    source_l_of_t: Optional[Callable[[float], object]] = None,
    bottom_bc: str = "sink",
    store_every: int = 1,
    store_fields: bool = False,
) -> ThermalTransientTwoTempResult
```

Spatially-resolved two-temperature transient (R14). `bottom_bc="insulated"` gives the pure-Neumann
configuration that reduces exactly to the lumped `two_temperature_response` ODE (the oracle seam).
Both `C_e_J_m3K` and `rho_kg_m3 × Cp_J_kgK` are required > 0.

---

### Kirchhoff Transform — Temperature-Dependent k(T) (R21)

**Module:** `dynameta.carriers.thermal_fem.kirchhoff`

#### `kirchhoff_theta`

```python
kirchhoff_theta(k_of_T, T_K, T_ref_K: float) -> float
```

Kirchhoff potential `θ(T) = ∫_{T_ref}^{T} k(T′) dT′` [W/m] (adaptive quadrature).

#### `invert_kirchhoff`

```python
invert_kirchhoff(k_of_T, theta_W_m: float, T_ref_K: float, *, T_max_K: float = 5000.0) -> float
```

Inverts `θ` back to T via `scipy.optimize.brentq` (monotone since k > 0).

#### `ThermalKirchhoffResult`

```python
@dataclass
class ThermalKirchhoffResult:
    mesh: object
    theta: object                # ng.GridFunction [W/m]; θ(T_sink) = 0
    k_of_T: object
    T_sink_K: float
    layers: List[ThermalLayer]

    def theta_at(self, x_m, y_m, z_m) -> float: ...
    def T_at(self, x_m, y_m, z_m) -> float: ...    # exact Kirchhoff inversion
    def T_profile(self, z_points_m, x_m, y_m) -> np.ndarray: ...
```

#### `solve_thermal_kirchhoff_fem`

```python
solve_thermal_kirchhoff_fem(
    layers: List[ThermalLayer],
    k_of_T,
    *,
    period_x_m: float,
    period_y_m: float,
    flux_W_m2: float = 0.0,
    T_sink_K: float = 300.0,
    joule_W_m3: Optional[Union[float, Dict[str, float], object]] = None,
    maxh_m: Optional[float] = None,
    order: int = 2,
    linear_solver: str = "umfpack",
) -> ThermalKirchhoffResult
```

Solves `div(k(T) ∇T) = −Q` exactly (one linear solve) using the Kirchhoff substitution
`θ = ∫k dT` → `div(∇θ) = −Q`. **Scope v1:** one `k(T)` for the whole stack (single-material);
per-layer `k(T)` uses `solve_thermal_kirchhoff_layered_1d`.

#### `ThermalKirchhoffLayeredResult`

Exact 1-D multi-layer `k(T)` steady result with per-layer inversion. Key method:

```python
def T_at_z(self, z_m: float) -> float: ...  # piecewise Kirchhoff inversion
```

#### `solve_thermal_kirchhoff_layered_1d`

```python
solve_thermal_kirchhoff_layered_1d(
    layers: List[ThermalLayer],
    k_of_T_by,
    *,
    flux_W_m2: float = 0.0,
    T_sink_K: float = 300.0,
    joule_W_m3: Optional[Dict[str, float]] = None,
) -> ThermalKirchhoffLayeredResult
```

Exact 1-D steady with per-layer `k_i(T)`. `k_of_T_by` — a single callable (shared by all layers)
or `{layer_name: callable}`. Constant callables reproduce `steady_layered_temperature` exactly.

#### `solve_thermal_transient_kt_fem`

```python
solve_thermal_transient_kt_fem(
    layers: List[ThermalLayer],
    k_of_T_by,
    *,
    period_x_m: float,
    period_y_m: float,
    t_end_s: float,
    dt_s: float,
    flux_W_m2: float = 0.0,
    T_sink_K: float = 300.0,
    joule_W_m3: Optional[Union[float, Dict[str, float], object]] = None,
    T_init_K: Optional[float] = None,
    theta: float = 1.0,
    maxh_m: Optional[float] = None,
    order: int = 2,
    linear_solver: str = "umfpack",
    store_every: int = 1,
    rhoCp_of_T_by = None,
    bottom_bc: str = "sink",
) -> ThermalTransientResult
```

Transient `ρ Cp(T) ∂T/∂t = div(k(T) ∇T) + Q` via θ-method with elementwise-lagged coefficients
(Picard on k/C at T^n). The system matrix is refactored every step. `bottom_bc="insulated"` gives
the enthalpy-balance configuration. `rhoCp_of_T_by=None` keeps the constant `rho × Cp` from the
layers on the exact existing code path.

---

## Electro-Thermal

**Module:** `dynameta.carriers.electrothermal`  
**Theory:** [[Physics X Thermal and Electro-Thermal Physics]]

### `ElectroThermalLayer`

```python
@dataclass
class ElectroThermalLayer:
    name: str
    thickness_m: float
    eps_static: float            # relative permittivity for the electrostatic solve
    k_thermal: float             # W/(m K)
    sigma_S_m: Union[float, Callable[[float], float]] = 0.0  # DC conductivity or sigma(T_K)

    @property
    def electrostatic(self) -> ElectrostaticLayer: ...
    @property
    def thermal(self) -> ThermalLayer: ...

    @classmethod
    def compose(
        cls,
        electrostatic: ElectrostaticLayer,
        thermal: ThermalLayer,
        sigma_S_m: ... = 0.0,
    ) -> "ElectroThermalLayer": ...
```

Facade combining an electrostatic layer and a thermal layer. `sigma_S_m` may be a constant [S/m]
or a callable `sigma(T_K) → S/m` for temperature-feedback.

### `ElectroThermalResult`

| Field | Type | Description |
|---|---|---|
| `E_result` | `ElectrostaticResult` | Final electrostatic field |
| `T_result` | `ThermalResult` | Final temperature field |
| `layers` | `List[ElectroThermalLayer]` | Input layers |
| `T_per_layer` | `ndarray` | Converged per-layer mean temperature [K] |
| `joule_per_layer` | `ndarray` | Converged per-layer Joule density [W/m³] |
| `n_iter` | `int` | Number of Picard iterations |
| `converged` | `bool` | Whether tol_T_K was reached |
| `residual_history` | `List[float]` | Per-iteration max |ΔT| [K] |
| `total_joule_W` | `float` | ∫Q dV [W] |
| `total_sink_outflux_W` | `float` | Conductive power out the sink face [W] |
| `applied_V` | `float` | Applied voltage [V] |
| `T_sink_K` | `float` | Sink temperature [K] |

### `solve_electrothermal_picard`

```python
solve_electrothermal_picard(
    layers: List[ElectroThermalLayer],
    applied_V: float,
    *,
    period_x_m: float,
    period_y_m: float,
    T_sink_K: float = 300.0,
    flux_W_m2: float = 0.0,
    max_iter: int = 50,
    tol_T_K: float = 1e-3,
    relax: float = 1.0,
    maxh_m: Optional[float] = None,
    order: int = 2,
    linear_solver: str = "umfpack",
) -> ElectroThermalResult
```

Fixed-point (Picard) electro-thermal solve: static E from `applied_V` → Joule Q = σ(T)|E|²→ thermal
solve → update T → iterate. `eps_static` is temperature-independent (E solved once). Raises
`RuntimeError` if not converged in `max_iter > 1` iterations.

### `electrothermal_extra_fields`

```python
electrothermal_extra_fields(
    layers: List[ElectroThermalLayer],
    *,
    period_x_m: float,
    period_y_m: float,
    voltage_of_bias: Callable[[object], float],
    optical_region: str,
    T_sink_K: float = 300.0,
    flux_W_m2: float = 0.0,
    **picard_kw,
) -> Callable[[object], dict]
```

Builds an `extra_fields` closure `fn(bias_point) → {"T": <mean T of optical_region>}` for
`pipeline.run_pipeline` / `core.bridge.assemble_eps`. Pairs with a `ThermoOpticModel`.

---

## Carrier Heating / Two-Temperature

**Module:** `dynameta.carriers.carrier_heating`  
**Theory:** [[Physics X Thermal and Electro-Thermal Physics]]

The two-temperature model (TTM) for ultrafast carrier heating in ENZ films: absorbed optical power
heats the electron gas, the hot electrons shift the Drude mass via Kane nonparabolicity, and the
heat drains via electron-phonon coupling. The electron heat capacity `C_e(T_e) ~ γₑ Tₑ` (degenerate
gas) gives the characteristic sub-ps rise / few-ps relaxation.

### `fermi_energy_J`

```python
fermi_energy_J(
    n_m3,
    m0_kg: float,
    alpha_per_eV: float = 0.0,
    *,
    g_s: int = 2,
    g_v: int = 1,
) -> float or ndarray
```

Kane Fermi energy E_F(n) [J]: `γ_F = (ℏ²/2m₀)(6π²n/(gₛgᵥ))^(2/3)`; for α > 0,
`E_F = (−1 + √(1 + 4αγ_F)) / (2α)`.

### `kane_mass_of_Te`

```python
kane_mass_of_Te(
    m0_kg: float,
    alpha_per_eV: float,
    n_m3,
    Te_K,
    *,
    g_s: int = 2,
    g_v: int = 1,
    exponent: float = 1.0,
) -> float or ndarray
```

Band-averaged Kane optical mass `⟨m*(Tₑ)⟩ = m₀ (1 + 2α⟨E⟩(Tₑ)/q)^exponent` [kg].
`⟨E⟩(Tₑ) = (3/5) E_F [1 + (5π²/12)(kBTₑ/E_F)²]` (Sommerfeld degenerate-gas mean energy).
Emits `RuntimeWarning` when `kBTₑ > E_F` (outside Sommerfeld validity).  
`alpha_per_eV = 0` → returns `m0` exactly (off-switch).

### `gamma_of_Te`

```python
gamma_of_Te(
    gamma0_rad_s: float,
    Te_K,
    *,
    p: float = 1.0,
    T_ref_K: float = 300.0,
) -> float or ndarray
```

Phonon-scattering Drude damping: `Γ(Tₑ) = Γ₀ (Tₑ/T_ref)^p` [rad/s]. `p=0` → `Γ₀` exactly.

### `TwoTempParams`

```python
@dataclass
class TwoTempParams:
    C_e: Union[float, Callable[[float], float]]   # electron heat capacity [J/(m³ K)] or callable C_e(Te)
    C_l: float                                    # lattice heat capacity [J/(m³ K)]
    G_e_l: float                                  # electron-phonon coupling [W/(m³ K)]
    alpha_abs: float = 1.0                        # absorbed-power coupling: alpha_abs × I = W/m³

    def C_e_of(self, Te: float) -> float: ...
```

### `two_temperature_response`

```python
two_temperature_response(
    times_s,
    intensity_of_t: Callable,
    params: TwoTempParams,
    *,
    T0_K: float = 300.0,
    max_step: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]
```

Integrates the TTM ODE system from `t=0` to `times_s[-1]` (stiff BDF integrator). Returns
`(t_s, Te, Tl)`. `max_step` defaults to the output sample spacing to prevent stepping over narrow
pump pulses.

### `carrier_heating_transient`

```python
carrier_heating_transient(
    times_s,
    intensity_of_t: Callable,
    lambda_m: float,
    *,
    drude0: DrudeOptical,
    ttm_params: TwoTempParams,
    n_m3: float,
    alpha_per_eV: float,
    m0_kg: Optional[float] = None,
    g_s: int = 2,
    g_v: int = 1,
    gamma_p: float = 1.0,
    mass_exponent: float = 1.0,
    build_stack: Optional[Callable] = None,
    T0_K: float = 300.0,
) -> Tuple[np.ndarray, ...]
```

Full carrier-heating ENZ transient. Solves the TTM for Tₑ(t), then feeds the transient optics loop
per-instant `DrudeOptical` closures capturing `⟨m*(Tₑ)⟩` and `Γ(Tₑ)`. Returns
`(t_s, R, T, eps_front, Te, Tl)`.

---

## Transient & AC

**Module:** `dynameta.carriers.transient` — large-signal BDF transient (requires DEVSIM)  
**Module:** `dynameta.carriers.ac_analysis` — small-signal AC admittance (requires DEVSIM)  
**Theory:** [[Physics XIV Transient and Small-Signal Dynamics]]

### `transient_step`

```python
transient_step(
    v_to: float,
    *,
    t_end: float,
    dt0: float = 1.0e-14,
    dt_growth: float = 1.3,
    dt_cap_frac: float = 20.0,
    source_name: str = "V1",
    charge_error: float = 1.0e30,
    max_steps: int = 2000,
    absolute_error: float = 1.0e18,
    relative_error: float = 1.0e-6,
    maximum_iterations: int = 40,
) -> Tuple[np.ndarray, np.ndarray]
```

Changes circuit source `source_name` to `v_to` [V] and integrates the device to `t_end` [s] via
DEVSIM BDF1. Returns `(t_s, I)` — arrays of accepted step times [s] and terminal current [A].
`dt` grows by `dt_growth` per accepted step (capped at `t_end / dt_cap_frac`) and halves on Newton
failure down to a 1e-19 s floor. The device must be at a prior DC operating point. Raises
`RuntimeError` if `max_steps` is hit before `t_end`.

### `setup_circuit_contact`

```python
setup_circuit_contact(
    device: str,
    contact: str,
    *,
    edge_charge_model: str = "PotentialEdgeFlux",
    source_name: str = "V1",
    node_name: str = "vac",
) -> Tuple[str, str]
```

Wires `contact` to a circuit AC voltage source for DEVSIM small-signal analysis. Returns
`(source_name, node_name)`. Use this **instead of** `physics_equilibrium.setup_contact` on the
driven gate; other contacts remain as ordinary grounded contacts.

### `ssac_admittance`

```python
ssac_admittance(
    frequencies,
    *,
    source_name: str = "V1",
    v_ac: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]
```

Small-signal admittance Y(f) = G + iωC via DEVSIM ssac. The caller must have solved DC first.
Returns `(freqs, C, G)`:  
`C = −Im(I_source)/(ω v_ac)` [F or F/m² in 1-D]  
`G = −Re(I_source)/v_ac` [S or S/m²]  
A passive capacitor gives C > 0, G ≈ 0 (validated against an exact parallel-plate result).

---

## Switching Kinetics

**Module:** `dynameta.carriers.switching`  
**Theory:** [[Physics XIV Transient and Small-Signal Dynamics]]

### `PCMSwitching`

```python
@dataclass
class PCMSwitching:
    K0_per_s: float          # JMAK rate prefactor [1/s]
    E_a_J: float             # crystallization activation energy [J]
    T_glass_K: float         # crystallization onset [K]
    T_melt_K: float          # melt/amorphization threshold [K]
    avrami_n: float = 3.0    # Avrami exponent
```

JMAK isokinetic-additivity PCM crystallization model for GST, Sb₂S₃, etc. (not VO₂).  
Crystalline fraction x ∈ [0, 1].

- **`.rate_K(T_K)`** — Arrhenius JMAK rate K(T) = K₀ exp(−Eₐ/kBT) [1/s].
- **`.fraction_isothermal(t_s, T_K, x0=0.0) → ndarray`** — closed-form Avrami curve.
- **`.integrate(t_s, T_K, x0=0.0) → ndarray`** — x(t) over a temperature pulse; melt-quench resets
  to amorphous.

### `PCMClassicalNucleation`

```python
@dataclass
class PCMClassicalNucleation:
    I0_per_m3_s: float       # CNT nucleation rate prefactor [1/(m³ s)]
    sigma_J_m2: float        # surface energy [J/m²]
    dHf_J_m3: float          # enthalpy of fusion per volume [J/m³]
    Omega_m3: float          # atomic/formula-unit volume [m³]
    u0_m_s: float            # growth velocity prefactor [m/s]
    Ea_d_J: float = 0.0      # diffusion activation energy [J]
    Ea_g_J: float = 0.0      # growth activation energy [J]
    T_glass_K: float = 450.0
    T_melt_K: float = 900.0
    N0_per_m3: float = 0.0   # pre-existing nuclei density [1/m³]
    enabled: bool = True
```

Classical Nucleation Theory + growth companion to `PCMSwitching`. Uses the exact O(n) KJMA moment
scheme for the crystallized fraction.

- **`.nucleation_rate_I(T_K)`** — CNT nucleation rate I(T) [1/(m³ s)]; exactly zero outside
  (T_glass, T_melt).
- **`.growth_velocity_u(T_K)`** — crystal growth velocity u(T) [m/s].
- **`.fraction_isothermal(t_s, T_K, x0=0.0)`** — closed-form isothermal KJMA.
- **`.integrate(t_s, T_K, x0=0.0)`** — x(t) via the O(n) moment scheme; melt-quench resets.

### `LCRelaxation`

```python
@dataclass
class LCRelaxation:
    K_elastic_N: float       # Frank elastic constant [N]
    gamma_visc_Pa_s: float   # rotational viscosity [Pa s]
    d_m: float               # cell thickness [m]
```

Single-constant LC director relaxation (field-off): `θ(t) = θ₀ exp(−t/τ)`.

- **`.tau_s() → float`** — relaxation time `τ = γ d² / (K π²)` [s].
- **`.relax(t_s, theta0_rad) → ndarray`** — midplane tilt decay trace.

---

## Liquid-Crystal Director

**Module:** `dynameta.carriers.lc_director`  
**Theory:** [[Physics XI Liquid-Crystal and Magnetization Dynamics]]

All director functions use two conventions — see `theta_plate_from_field` / `theta_field_from_plate`
for the canonical conversion. The two-constant BVP and dynamics use the **field-axis** convention
(θ = 0 homeotropic, θ = π/2 planar). The legacy 1-constant driver and the optical `LiquidCrystalModel`
use the **plate-plane** convention (θ = 0 planar).

### `freedericksz_threshold_V`

```python
freedericksz_threshold_V(K_elastic: float, dEps_static: float) -> float
```

`V_th = π √(K / (ε₀ ΔεS))` [V]. Cell-thickness independent. K-selection note: pass K₁₁ (splay)
for a planar cell, K₃₃ (bend) for a homeotropic cell.

### Temperature-dependent material constants

```python
haller_order_parameter(T_K, T_NI_K, *, beta=0.22) -> float
```
Nematic order parameter `S = (1 − T/T_NI)^β`; returns 0 at/above T_NI.

```python
K_of_temperature(K_ref, T_K, *, T_ref_K=300.0, T_NI_K=380.0, beta=0.22) -> float
```
Frank elastic constant scaled as `K ~ S²`.

```python
gamma1_of_temperature(gamma1_ref, T_K, *, T_ref_K=300.0, E_a_eV=0.4, T_NI_K=None, beta=0.22) -> float
```
Rotational viscosity `γ₁ ~ exp(Eₐ/kBT) × S` (Diogo-Martins; falls with temperature).

### `DirectorProfile`

```python
@dataclass
class DirectorProfile:
    z_m: np.ndarray
    theta_rad: np.ndarray      # plate-plane tilt (0 = planar, pi/2 = homeotropic)
    theta_max_rad: float
    V_applied: float
    V_th: float
```

### `director_profile` (1-constant exact, plate-plane)

```python
director_profile(
    K_elastic: float,
    dEps_static: float,
    eps_perp: float,
    d_m: float,
    applied_V: float,
    *,
    nz: int = 201,
) -> DirectorProfile
```

Equilibrium tilt θ(z) for the 1-constant planar cell via elliptic-quadrature bisection (exact,
no initial guess, no pretilt). Retained as the Freedericksz bifurcation reference; use
`director_profile_bvp` for general two-constant modeling.

### `LCGeometry`

```python
@dataclass
class LCGeometry:
    geometry: str      # 'planar' | 'cyl'
    d_lc: float
    z_m: np.ndarray
    r_m: np.ndarray    # radial coordinate (= z for planar)
    r_in: float
    r_out: float
```

```python
compute_lc_geometry(
    *,
    geometry: str = "planar",
    nz: int = 201,
    d_planar: Optional[float] = None,
    a: Optional[float] = None,
    b: Optional[float] = None,
    t_in: float = 0.0,
    t_out: float = 0.0,
) -> LCGeometry
```

Planar gap or coaxial cell. `d_planar` — metal-to-metal gap [m]; `a`, `b` — inner/outer radii [m].
Fixed-dielectric layers `t_in`, `t_out` are subtracted from the LC gap.

### Electric field helpers

```python
eps_along_field(theta, eps_para, eps_perp) -> ndarray
```
`ε(θ) = ε_∥ cos²θ + ε_⊥ sin²θ` (field-axis convention).

```python
flexo_p_along_field(theta, dtheta_dz, e1, e3, *, geometry="planar", r=None) -> ndarray
```
Flexoelectric polarisation along the field [C/m²].

```python
flexo_direct_torque(theta, E, dE_dz, e1, e3, *, geometry="planar", r=None) -> ndarray
```
Flexoelectric direct-torque contribution to the director equation.

```python
solve_lc_field_profile(theta, V_app, geo, *, eps_para, eps_perp,
                        field_model="poisson", t_in=0.0, t_out=0.0,
                        eps_in=7.5, eps_out=7.5,
                        a=None, b=None, e1=0.0, e3=0.0,
                        flexo_self_consistent=False) -> Tuple[ndarray, float]
```
Returns `(E(z), V_lc)`. `field_model="uniform"` → E = V_app/d; `"poisson"` → quasi-static
voltage division through fixed layers + θ-dependent eps.

### Optical helpers

```python
n_local_from_theta(theta, n_o, n_e, model="extra_k_radial") -> ndarray
```
Local refractive index for a field-axis θ. Models: `"ordinary"`, `"extra_k_axis"`,
`"extra_k_radial"`.

```python
n_eff_from_theta_profile(theta, z, n_o, n_e, *, model="extra_k_radial",
                          d_lc=None, n_opt_fine=271,
                          include_fixed=False, n_fixed_in=1.0, n_fixed_out=1.0,
                          t_in=0.0, t_out=0.0) -> float
```
OPL-average effective index over a field-axis θ(z).

### Convention bridge

```python
theta_plate_from_field(theta_field_rad) -> ndarray    # field-axis -> plate-plane: π/2 − θ
theta_field_from_plate(theta_plate_rad) -> ndarray    # plate-plane -> field-axis
director_to_extra_fields(theta_field_rad) -> dict     # → {"director_angle_rad": theta_plate}
reduce_director(theta_zt_rad, *, t_index=-1, reduce="profile") -> dict
```

`reduce_director` selects a time slice from `LCDynamicsResult.theta_zt_rad` and converts to the
`{"director_angle_rad": ...}` optics bundle. `reduce` ∈ `{"profile", "midplane", "mean"}`.

### `LCStaticResult`

```python
@dataclass
class LCStaticResult:
    V_app: float
    V_lc: float
    n_eff: float
    z_m: np.ndarray
    theta_field_rad: np.ndarray    # field-axis tilt
    theta_b_rad: float
    success: bool = True
    message: str = ""
```

### `director_profile_bvp`

```python
director_profile_bvp(
    *,
    K11: float,
    K33: float,
    eps_para: float,
    eps_perp: float,
    V_app: float,
    geo: Optional[LCGeometry] = None,
    geometry: str = "planar",
    d_planar: Optional[float] = None,
    nz: int = 201,
    theta_b_rad: float = math.radians(89.9),
    field_model: str = "uniform",
    t_in: float = 0.0,
    t_out: float = 0.0,
    eps_in: float = 7.5,
    eps_out: float = 7.5,
    a: Optional[float] = None,
    b: Optional[float] = None,
    include_cyl_elastic_corr: bool = False,
    e1: float = 0.0,
    e3: float = 0.0,
    include_flexo: bool = False,
    flexo_self_consistent: bool = False,
    n_o: Optional[float] = None,
    n_e: Optional[float] = None,
    opt_model: str = "extra_k_radial",
    rtol: float = 1e-6,
    W_anchor_J_m2: Optional[float] = None,
    theta_easy_rad: Optional[float] = None,
) -> LCStaticResult
```

Two-constant (K₁₁ splay / K₃₃ bend) static director BVP at one applied voltage (field-axis θ).
Voltage-continuation ladder + multi-seed branch selection, robust through the Freedericksz pitchfork.
`W_anchor_J_m2` enables finite Rapini-Papoular surface anchoring.

### Chiral / Twisted Nematic

```python
cholesteric_q0(pitch_m: float) -> float        # natural twist wavenumber q₀ = 2π/pitch [rad/m]
mauguin_number(d_lc, dn, wavelength, twist_total_rad=0.5*pi) -> float
gooch_tarry_transmission(d_lc, dn, wavelength, *, twist_total_rad=0.5*pi) -> float
```

```python
@dataclass
class LCChiralResult:
    V_app: float; V_lc: float; z_m: np.ndarray
    theta_field_rad: np.ndarray   # tilt from field/z axis
    phi_rad: np.ndarray           # azimuthal twist about z
    theta_b_rad: float; phi_bottom_rad: float; phi_top_rad: float
    twist_energy_J_m2: float; n_eff: float
    success: bool; message: str
```

```python
chiral_director_profile_bvp(
    *,
    K11: float,
    K22: float,    # twist elastic constant [N]
    K33: float,
    eps_para: float,
    eps_perp: float,
    V_app: float,
    d_planar: float,
    nz: int = 201,
    theta_b_rad: float = math.radians(89.9),
    phi_bottom_rad: float = 0.0,
    phi_top_rad: float = 0.5 * math.pi,
    pitch_m: Optional[float] = None,
    q0_rad_m: float = 0.0,
    field_model: str = "uniform",
    t_in: float = 0.0,
    t_out: float = 0.0,
    eps_in: float = 7.5,
    eps_out: float = 7.5,
    n_o: Optional[float] = None,
    n_e: Optional[float] = None,
    opt_model: str = "extra_k_radial",
    rtol: float = 1e-6,
) -> LCChiralResult
```

Three-constant (K₁₁/K₂₂/K₃₃) static BVP for a chiral/twisted-nematic planar cell. Solves the
coupled tilt θ(z) and azimuthal twist φ(z). Reduces to `director_profile_bvp` when
`phi_top = phi_bottom` and `q0 = 0`.

---

### `LCDynamics` — Erickson-Leslie Dynamics

**Module:** `dynameta.carriers.lc_dynamics`  
**Theory:** [[Physics XI Liquid-Crystal and Magnetization Dynamics]]

```python
@dataclass
class LCDynamics:
    K11: float                            # splay elastic constant [N]
    K33: float                            # bend elastic constant [N]
    gamma1: float                         # rotational viscosity [Pa s]
    eps_para: float                       # parallel relative permittivity
    eps_perp: float                       # perpendicular relative permittivity
    theta_b_rad: float = math.radians(89.9)
    geometry: str = "planar"
    d_planar: Optional[float] = None
    a: Optional[float] = None
    b: Optional[float] = None
    t_in: float = 0.0; t_out: float = 0.0
    eps_in: float = 7.5; eps_out: float = 7.5
    field_model: str = "uniform"
    include_cyl_elastic_corr: bool = False
    include_flexo: bool = False
    flexo_e1: float = 0.0; flexo_e3: float = 0.0
    flexo_self_consistent: bool = False
    n_o: Optional[float] = None; n_e: Optional[float] = None
    opt_model: str = "extra_k_radial"
    nz: int = 121
    W_anchor_J_m2: Optional[float] = None
    theta_easy_rad: Optional[float] = None
    gamma_s_Pa_s_m: float = 1.0e-10       # surface viscosity [Pa s m]
    include_backflow: bool = False         # local Leslie backflow model
    alpha2_Pa_s: float = -0.08            # Leslie coefficient [Pa s] (~5CB)
    alpha3_Pa_s: float = -0.003
    eta_shear_Pa_s: float = 0.08

    def tau_1const_s(self, K=None) -> float: ...    # analytic 1-constant τ = γ₁d²/(K π²) [s]
    def geometry_obj(self) -> LCGeometry: ...
```

Method-of-lines Erickson-Leslie PDE integrator. Field-axis θ convention.
`include_backflow=True` enables the local Leslie coupling (effective viscosity model; speeds up
switching; see limitations in docstring).

#### `LCDynamicsResult`

```python
@dataclass
class LCDynamicsResult:
    t_s: np.ndarray
    theta_zt_rad: np.ndarray     # (nz, nt) field-axis tilt
    theta_mid_rad: np.ndarray    # (nt,) midplane tilt
    V_app_V: np.ndarray
    V_lc_V: np.ndarray
    n_eff: np.ndarray            # (nt,) optical n_eff (NaN if n_o/n_e not given)
    z_m: np.ndarray
    rise_10_90_s: float = nan
    decay_90_10_s: float = nan
```

#### `.simulate`

```python
simulate(
    t_eval,
    V_func: Callable[[float], float],
    theta0_rad: Optional[np.ndarray] = None,
    *,
    method: str = "BDF",
    rtol: float = 1e-6,
    atol: float = 1e-9,
    fit_ton_s: Optional[float] = None,
    max_step_to_eval: bool = False,
) -> LCDynamicsResult
```

Evolves θ(z,t) under drive `V_func(t)`. `fit_ton_s` triggers computation of 10-90 rise and 90-10
decay switching times.

#### `.simulate_pulse`

```python
simulate_pulse(
    V0: float,
    Ton: float,
    T_end: float,
    *,
    n_t: int = 400,
    waveform: str = "step",
    tau_rc: float = 0.0,
    method: str = "BDF",
    rtol: float = 1e-6,
    atol: float = 1e-9,
) -> LCDynamicsResult
```

Convenience: one on/off pulse (step or RC-smoothed) from a fresh planar start, with rise/decay
metrics.

#### Drive-waveform helpers

```python
v_step(t, V0, Ton) -> float             # ideal step pulse
v_rc_mirrored(t, V0, Ton, tau_rc) -> float  # first-order RC rise/fall
make_three_stage_voltage_func(V_turn, V_max, V_decay, T_turn, T_max,
                              waveform="step", tau_rc=0.0) -> Callable
```

#### Switching-metric helpers

```python
crossing_time(t, y, level, direction) -> float   # first crossing by linear interpolation
step_rise_10_90(t, y, Ton) -> float               # 10-90 rise time on the ON segment
step_decay_90_10(t, y, Ton, *, min_swing=1e-3, on_swing_frac=0.1) -> float  # 90-10 decay time
```

---

### 2-D Director (`lc_director_2d`)

**Module:** `dynameta.carriers.lc_director_2d`

```python
@dataclass
class LC2DResult:
    x_m: np.ndarray                  # (nx,)
    z_m: np.ndarray                  # (nz,)
    theta_field_rad: np.ndarray      # (nx, nz) field-axis tilt
    Ex: np.ndarray                   # (nx, nz) lateral field
    Ez: np.ndarray                   # (nx, nz) normal field
    V: np.ndarray                    # (nx, nz) electrostatic potential
    n_eff_of_x: np.ndarray           # (nx,) per-column OPL n_eff
    theta_b_rad: float
    iters: int; residual: float
    x_boundary: str; success: bool; message: str
```

```python
director_profile_2d(
    *,
    K: float,                                     # 1-constant Frank elastic [N]
    eps_para: float,
    eps_perp: float,
    V_top: Union[float, np.ndarray, Callable[[np.ndarray], np.ndarray]],
    d_planar: float,
    Lx_m: float,
    nx: int = 49,
    nz: int = 41,
    theta_b_rad: float = math.radians(89.9),
    field: str = "laplace",                       # 'laplace' | 'uniform_columns'
    x_boundary: str = "periodic",                 # 'periodic' | 'neumann'
    n_o: Optional[float] = None,
    n_e: Optional[float] = None,
    opt_model: str = "extra_k_radial",
    max_iter: int = 4000,
    tol: float = 1e-7,
    omega: float = 0.8,                           # under-relaxation factor
) -> LC2DResult
```

1-constant 2-D director θ(x, z) for a laterally-patterned planar cell. `field="laplace"` solves
the 2-D electrostatic potential (fringing fields); `"uniform_columns"` gives the per-column 1-D
limit. Seeded column-by-column from `director_profile_bvp`. Reduces to `director_profile_bvp(K11=K33=K)`
at every column for uniform V_top.

---

## LLG Magnetization

**Module:** `dynameta.carriers.llg`  
**Theory:** [[Physics XI Liquid-Crystal and Magnetization Dynamics]]

Landau-Lifshitz-Gilbert macrospin integrator. H_eff in A/m everywhere; `gamma0` in rad/(s T).

### `LLGResult`

```python
@dataclass
class LLGResult:
    t_s: np.ndarray              # (nt,)
    m_t: np.ndarray              # (nt, 3) unit magnetization trace
    energy_J_m3: np.ndarray      # (nt,) U(m(t)) — Lyapunov function; non-increasing for α > 0
    precession_rad_s: float      # γ₀ μ₀ |H_eff(t₀)| [rad/s]
```

### `LLGMacrospin`

```python
@dataclass
class LLGMacrospin:
    Ms_A_m: float                                           # saturation magnetisation [A/m]
    alpha: float = 0.0                                      # Gilbert damping dimensionless
    gamma0_rad_sT: float = GAMMA_ELECTRON_RAD_ST            # 1.760859630e11 rad/(s T)
    K_u_J_m3: float = 0.0                                   # uniaxial anisotropy [J/m³]
    easy_axis: np.ndarray = [0, 0, 1]                       # normalised easy axis
    N_demag: Optional[np.ndarray] = None                    # (3,) diag or (3,3) tensor
    H_applied_A_m: Optional[Callable[[float], np.ndarray]] = None  # H(t) [A/m]
```

The effective field:

```
H_eff = H_applied(t) + H_K (m · û) û − Mₛ (N m)
H_K = 2 K_u / (μ₀ Mₛ)
```

and the energy density:

```
U(m) = −μ₀ Mₛ (m · H_applied) − K_u (m · û)² + ½ μ₀ Mₛ² (m · N m)   [J/m³]
```

#### `.H_eff_A_m(t, m) → ndarray`

Returns the total effective field at (t, m) [A/m].

#### `.energy_J_m3(t, m) → float`

Returns the energy density U(m) [J/m³] (monotone non-increasing for α > 0 under constant H).

#### `.simulate`

```python
simulate(
    t_eval,
    m0,
    *,
    method: str = "BDF",
    rtol: float = 1e-10,
    atol: float = 1e-12,
    max_step: Optional[float] = None,
) -> LLGResult
```

Integrates the LLG equation from `t_eval[0]` to `t_eval[-1]`. `m0` — initial magnetisation
(3-vector, normalised automatically). `max_step` defaults to the output sample spacing.
|m| = 1 is maintained by per-step renormalisation. Raises `RuntimeError` on `solve_ivp` failure.

---

## See Also

- [[Physics IV Quantum Carrier Models]] — Schrödinger-Poisson theory, BenDaniel-Duke operator,
  Trellakis predictor-corrector, degenerate 2-D filling, Kane nonparabolicity, density-gradient model
- [[Physics X Thermal and Electro-Thermal Physics]] — 1-D series resistance, FEM heat equation,
  two-temperature model, Kirchhoff transform, electro-thermal Picard, carrier heating ENZ nonlinearity
- [[Physics XI Liquid-Crystal and Magnetization Dynamics]] — Freedericksz transition, Frank
  elasticity, Erickson-Leslie dynamics, Gooch-Tarry optics, LLG equation, anisotropy and demagnetisation
- [[Physics XIV Transient and Small-Signal Dynamics]] — BDF transient, small-signal AC admittance,
  JMAK/CNT PCM kinetics, switching-time metrics
