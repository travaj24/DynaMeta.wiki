# Function Reference — Carriers (DC & Transport)

The Stage-1 carrier solvers cover the full DC electrostatics and transport pipeline: analytic series-capacitor and FEM electrostatic field drivers for field-effect modulators; DEVSIM-based equilibrium nonlinear Poisson (Aymerich-Humet Fermi-Dirac); single-carrier unipolar drift-diffusion with a degenerate Fermi-Dirac diffusion-enhancement (ITO); full bipolar drift-diffusion with Shockley-Read-Hall recombination; the 2D layered builder (`LayeredDevsimBuilder`) and the 3D stacked gated-cap builder (`Devsim3DEquilibrium` / `Stacked3DSpec`); and supporting physics modules for mobility, the generalized-Einstein degeneracy factor, the equation registry used by the Gummel solver, and impact ionization post-processing.

> SI units throughout — carrier densities in m⁻³ (NOT cm⁻³). exp(-iωt). See [[Theory and Conventions]]; physics in [[Physics II Semiconductor Electrostatics]] and [[Physics III Drift-Diffusion Transport]].

---

## The DEVSIM builders

### `LayeredDevsimBuilder`

`dynameta.carriers.devsim_layered`

A 2D (x, z) DEVSIM device built from a `Design` object. Dispatches per-region physics according to `TransportModel.physics` ∈ `{"equilibrium", "drift_diffusion", "bipolar_dd"}`. Automatically inserts thin edge-metal strips for full-edge ohmic grounds where required by gated drift-diffusion.

```python
class LayeredDevsimBuilder:
    def __init__(
        self,
        design: Design,
        *,
        mesh_name: str = "ms_mesh",
        device_name: str = "ms_device",
    ) -> None: ...
```

| Arg | Type | Description |
|---|---|---|
| `design` | `Design` | The device geometry, materials, stack, and electrodes. |
| `mesh_name` | `str` | DEVSIM mesh identifier (must be unique per active session). |
| `device_name` | `str` | DEVSIM device identifier. |

#### Key methods

```python
def build_device(self) -> None
```
Construct the DEVSIM 2D mesh, regions, interfaces, contacts, and physics models. Called automatically by `solve()` on first call.

```python
def solve(
    self,
    bias,
    *,
    grid_n_x: int = 256,
    grid_n_z: int = 32,
    rel_tol: float = 1e-5,
    max_iter: int = 60,
    v_step: float = 0.25,
    abs_tol: Optional[float] = None,
    verbose: bool = False,
) -> CarrierField
```
Run the DC solve and return a `CarrierField`. Voltage ramps from zero bias to the target in steps of `v_step` [V]. `abs_tol` defaults to a carrier-density-scaled tolerance (`n_bg * 1e-12`); the Poisson-only (equilibrium) path keeps `1e10`.

| Arg | Units | Notes |
|---|---|---|
| `bias` | — | `BiasPoint`: `.label` + `.voltages` dict keyed by electrode name [V]. |
| `grid_n_x`, `grid_n_z` | — | Output Cartesian resampling grid counts. |
| `rel_tol` | — | Newton relative convergence tolerance. |
| `v_step` | V | Voltage ramp step; bipolar path uses `min(v_step, 0.05)` V. |

```python
def regions(self) -> List[RegionInfo]
```
Return the list of meshed regions (name, role, material, bounding box in metres, ndim=2).

```python
def set_ssac_gate(
    self,
    electrode_name: str,
    *,
    source_name: str = "V1",
    node_name: str = "vac",
) -> Tuple[str, str]
```
Repoint an already-built electrode from its bias-parameter Dirichlet to a circuit-driven gate for small-signal AC (`ac_analysis.ssac_admittance`) or large-signal transient. Returns `(source_name, node_name)`.

```python
def teardown(self) -> None
```
Delete all DEVSIM devices and meshes, clear the equation registry.

**Physics dispatch** — `TransportModel.physics` on each semiconductor region:
- `"equilibrium"` → `setup_semiconductor_region` (single-variable Poisson + Fermi-Dirac `n`).
- `"drift_diffusion"` → `setup_semiconductor_region_dd` (Poisson + FD-enhanced SG electron continuity).
- `"bipolar_dd"` → `setup_bipolar_region` (Poisson + FD-enhanced SG electrons + holes + SRH).

Contacts follow the same logic: equilibrium contacts pin only `Potential`; DD contacts pin `Potential` + `Electrons`; bipolar contacts pin `Potential`, `Electrons`, and `Holes` to charge-neutral equilibrium.

See [[Guide Choosing a Carrier Solver]] for when to use the 2D vs 3D builder.

---

### `Stacked3DSpec`

`dynameta.carriers.devsim_3d`

Dataclass specifying a 3D stacked gated-capacitor geometry (all SI). Passed to `Devsim3DEquilibrium`.

```python
@dataclass
class Stacked3DSpec:
    semi_material:     str   = "ITO"
    oxide_material:    str   = "HfO2"
    lateral_m:         float = 12e-9
    semi_thk_m:        float = 12e-9
    oxide_thk_m:       float = 8e-9
    n_bg_m3:           float = 4e26
    eps_semi:          float = 9.5
    eps_oxide:         float = 18.0
    dos_mass_kg:       float = 0.35 * M_E
    mobility_m2Vs:     float = 0.004
    physics:           str   = "equilibrium"
    # bipolar_dd extras
    n_i_m3:            Optional[float] = None
    mobility_p_m2Vs:   float = 0.001
    tau_srh_s:         float = 1.0e-7
    dos_mass_p_kg:     Optional[float] = None
    acceptor:          bool  = False
    net_doping_expr:   Optional[str] = None
    # geometry
    gate_patch_frac:   float = 1.0
    mesh_min_nm:       float = 0.5
    mesh_max_nm:       float = 3.0
    grid_n:            Tuple[int, int, int] = (16, 16, 33)
    field_region_name: str   = "semi"
    gate_name:         str   = "gate"
    body_name:         str   = "body"
    extra_dielectrics: List[Tuple[str, float, float]] = field(default_factory=list)
    extra_semiconductors: List[Tuple[str, str, float, float, float]] = field(default_factory=list)
    inclusions:        List[Inclusion3D] = field(default_factory=list)
```

| Field | Units | Notes |
|---|---|---|
| `lateral_m` | m | Square cell side. Non-square cells are rejected by `from_design`. |
| `semi_thk_m`, `oxide_thk_m` | m | Semiconductor and gate-oxide layer thicknesses. |
| `n_bg_m3` | m⁻³ | Background donor (or intrinsic) density. |
| `eps_semi`, `eps_oxide` | — | DC relative permittivities; must be ≥ 1.0. |
| `dos_mass_kg` | kg | Conduction-band DOS effective mass (electron FD g-factor). |
| `mobility_m2Vs` | m²/V·s | Low-field electron mobility (DD only). |
| `physics` | — | `"equilibrium"`, `"drift_diffusion"`, or `"bipolar_dd"`. |
| `n_i_m3` | m⁻³ | Intrinsic density; required for `bipolar_dd`. |
| `mobility_p_m2Vs` | m²/V·s | Hole mobility; bipolar only. |
| `tau_srh_s` | s | SRH carrier lifetime (electrons and holes); use a large value to suppress recombination. |
| `gate_patch_frac` | — | Gate footprint as a fraction of the cell (1.0 = full-cell gate). |
| `mesh_min_nm` | nm | Mesh size floor near the semi/oxide interface. |
| `extra_dielectrics` | — | `List[(material, thickness_m, eps_static)]` of extra gate-side dielectric layers outward from the oxide. |
| `extra_semiconductors` | — | `List[(region_name, material, thickness_m, eps_static, n_bg_m3)]` heterostack; equilibrium only. |
| `inclusions` | — | `List[Inclusion3D]` lateral pillars; triggers the adjacency-based OCC mesh build. |

```python
@classmethod
def from_design(
    cls,
    design,
    *,
    gate_patch_frac=None,
    grid_n=(16, 16, 33),
    mesh_min_nm: float = 0.5,
    mesh_max_nm: float = 3.0,
) -> "Stacked3DSpec"
```
Derive a `Stacked3DSpec` from a `Design`. Finds the semiconductor layer, all gate-side dielectric layers (series-capacitor exact), and the gate/body electrode names. The cell must be square.

```python
def dielectric_stack_m(self) -> List[Tuple[str, str, float, float]]
def field_devsim_region(self) -> str
def semiconductor_nbg(self, region_name: str) -> float
def layer_stack_nm(self) -> List[Tuple[str, str, str, float, float, float]]
```

---

### `Devsim3DEquilibrium`

`dynameta.carriers.devsim_3d`

3D DEVSIM CarrierSolver (equilibrium, drift-diffusion, or bipolar DD) over a `Stacked3DSpec`. Builds a gmsh MSH 2.2 mesh in nm and scales to metres at write time.

```python
class Devsim3DEquilibrium:
    def __init__(
        self,
        spec: Stacked3DSpec,
        *,
        mesh_name: str = "ms3d_mesh",
        device_name: str = "ms3d_device",
        msh_path: Optional[str] = None,
    ) -> None: ...
```

```python
def build_device(self) -> None
```
Generate the gmsh mesh, import it into DEVSIM, attach physics, interfaces, and contacts.

```python
def solve(self, bias) -> CarrierField
```
Run the DC solve for the gate/body bias specified in `bias.voltages` (keys `spec.gate_name` / `spec.body_name`, values in V). Returns `CarrierField(ndim=3)`. Gate ramp: equilibrium uses a single Newton call; DD uses 0.25 V steps; bipolar uses 0.05 V steps from the built-in seed. The bipolar path applies the reference-frame fix `gate_bias = applied_Vg + phi_bi` so that `Vg = 0` maps to flat-band.

```python
def regions(self) -> List[RegionInfo]
def teardown(self) -> None
```

---

### `Inclusion3D`

`dynameta.carriers.devsim_3d`

A lateral material inclusion (centered rectangular pillar) embedded in one layer of the 3D stack.

```python
@dataclass
class Inclusion3D:
    name:     str
    material: str
    role:     str   = "dielectric"   # "dielectric" | "semiconductor" | "metal"
    eps:      float = 1.0
    in_layer: str   = "oxide"
    x_frac:   float = 0.5
    y_frac:   float = 0.5
```

---

## Analytic electrostatics

`dynameta.carriers.electrostatics`

### `layered_static_field_z`

```python
def layered_static_field_z(
    eps_static,       # array-like, shape (N,)
    thickness_m,      # array-like, shape (N,) [m]
    applied_V: float, # [V]
) -> np.ndarray      # E_z per layer [V/m], signed
```

Per-layer static field for a layered dielectric stack from the exact series-capacitor result: `E_i = -V / (eps_i * sum_j(d_j/eps_j))`. Returns one `E_z` value per layer (negative for `applied_V > 0`, i.e. the field points along −z with the top electrode at +V).

### `parallel_plate_field_z`

```python
def parallel_plate_field_z(
    eps_static: float,
    gap_m: float,     # [m]
    applied_V: float, # [V]
) -> float            # E_z [V/m]
```

Single-layer parallel-plate field `E_z = -V/gap`. `eps_static` cancels for a single layer but is kept for API symmetry.

---

### FEM electrostatics

`dynameta.carriers.electrostatics_fem`

Solves `div(eps_static grad phi) = 0` on a layered dielectric box using NGSolve. Handles laterally non-uniform geometry (split/patterned gates); reduces exactly to the series-capacitor result for a uniform stack.

#### `ElectrostaticLayer`

```python
@dataclass
class ElectrostaticLayer:
    name:        str
    thickness_m: float   # [m]
    eps_static:  float   # DC relative permittivity
```

#### `ElectrostaticResult`

```python
@dataclass
class ElectrostaticResult:
    mesh:   object   # ng.Mesh (coordinates in nm)
    phi:    object   # ng.GridFunction, electrostatic potential [V]
    E_cf:   object   # ng.CoefficientFunction, E = -grad(phi) [V/m]
    layers: List[ElectrostaticLayer]

    def mean_Ez_per_layer(self) -> np.ndarray: ...
    # Volume-averaged E_z [V/m] per layer (bottom->top order).

    def E_at(self, x_m: float, y_m: float, z_m: float) -> np.ndarray: ...
    # E = (Ex, Ey, Ez) [V/m] at a physical point [m].
```

#### `solve_electrostatics_fem`

```python
def solve_electrostatics_fem(
    layers: List[ElectrostaticLayer],
    applied_V: float,
    *,
    period_x_m: float,
    period_y_m: float,
    maxh_m: Optional[float] = None,
    order: int = 2,
    top_voltage_cf: Optional[object] = None,
    linear_solver: str = "umfpack",
) -> ElectrostaticResult
```

Solve the Laplace equation on the layered box (`period_x_m × period_y_m × sum-of-thicknesses`). Dirichlet `phi = applied_V` on the top face; `phi = 0` on the bottom; lateral faces are Neumann. `top_voltage_cf` (optional NGSolve `CoefficientFunction` in mesh nm coordinates) sets a laterally-varying top electrode.

---

## FEM mesh (shared)

`dynameta.carriers.fem_mesh`

```python
def build_layered_box_mesh(
    layers,         # sequence with .name and .thickness_m, bottom->top
    period_x_m: float,
    period_y_m: float,
    maxh_m,         # Optional[float]; default = min(thinnest layer, total/6)
) -> ng.Mesh        # coordinates in nm, 'top'/'bot' faces named
```

Shared OCC layered-box mesh for both the electrostatic and thermal FEM solvers. Mesh unit: `coordinate = metres × 1e9` (nm). The scale factor `_S = 1e9` is module-level and used by both callers.

---

## Equilibrium physics

`dynameta.carriers.physics_equilibrium`

Single-variable nonlinear Poisson with Fermi-Dirac carrier density. No continuity equation. The Aymerich-Humet `F_1/2` approximation is used in place of DEVSIM's built-in Fermi function (which is broken at the degenerate `eta` values ITO operates at).

### `require_positive`

```python
def require_positive(**named_values) -> None
```

Anti-silent-failure guard. Raises `ValueError` if any value is not finite and strictly positive. Shared by all carrier-physics setup functions.

### `F12_aymerich_humet`

```python
def F12_aymerich_humet(eta: float) -> float
```

Scalar Fermi-Dirac integral `F_1/2(eta)` using the Aymerich-Humet approximation. Used for unit tests and Phi_c0 calibration.

### `F12_aymerich_humet_expr`

```python
def F12_aymerich_humet_expr(eta_expr: str = "eta") -> str
```

Returns a DEVSIM-compatible string expression for `F_1/2(eta_expr)` using only `pow()` and `exp()` (no `sqrt()`).

### `invert_F12`

```python
def invert_F12(
    target: float,
    eta_min: float = -20.0,
    eta_max: float = 80.0,
    tol: float = 1e-10,
) -> float
```

Bisection inversion of `F_1/2`. Used to compute `Phi_c0` so that `n(V=0) = n_bg`. Raises `ValueError` if `target` is outside the bracket `[F_1/2(eta_min), F_1/2(eta_max)]` (e.g. `n_bg/N_c > F_1/2(80) ≈ 538`). Raises `RuntimeError` on non-convergence.

### `setup_phi_c0`

```python
def setup_phi_c0(
    device: str,
    region: str,
    n_bg_m3: float,     # background electron density [m⁻³]
    dos_mass_kg: float, # conduction-band DOS effective mass [kg]
) -> float              # Phi_c0 [V]
```

Compute `N_c`, invert `F_1/2` to find `eta_bg = invert_F12(n_bg/N_c)`, set `Phi_c0 = -eta_bg * V_t`, and register `Phi_c0`, `N_c`, `N_D` as DEVSIM region parameters.

### `setup_dielectric_region`

```python
def setup_dielectric_region(
    device: str,
    region: str,
    eps_static: float,   # DC relative permittivity
) -> None
```

Attach pure Poisson (no charge) physics to a dielectric region: sets `Permittivity = eps_static * eps_0` and registers the `PotentialEquation`.

### `setup_semiconductor_region`

```python
def setup_semiconductor_region(
    device: str,
    region: str,
    *,
    n_bg_m3: float,      # [m⁻³]
    eps_static: float,
    dos_mass_kg: float,  # [kg]
) -> None
```

Nonlinear Poisson with Fermi-Dirac electron density `n = N_c * F_1/2((V - Phi_c0)/V_t)`. Solution variable: `Potential` only. Use for equilibrium (no DC current). See [[Physics II Semiconductor Electrostatics]].

### `setup_interface`

```python
def setup_interface(device: str, interface: str) -> None
```

Enforce `Potential` continuity across a region-region interface via an interface equation.

### `setup_contact`

```python
def setup_contact(device: str, contact: str) -> None
```

Dirichlet `Potential = <contact>_bias` (initialised to 0 V). Uses unique per-contact node-model names to avoid the empty-row singularity when two grounds share one region.

---

## Drift-diffusion physics

`dynameta.carriers.physics_drift_diffusion`

Single-carrier (electron) drift-diffusion with Fermi-Dirac diffusion enhancement. Solution variables: `Potential` and `Electrons`. Uses the Scharfetter-Gummel edge scheme with a rational-fit generalized-Einstein g-factor. See [[Physics III Drift-Diffusion Transport]].

### `setup_semiconductor_region_dd`

```python
def setup_semiconductor_region_dd(
    device: str,
    region: str,
    *,
    n_bg_m3: float,           # [m⁻³]
    eps_static: float,
    dos_mass_kg: float,       # [kg]
    mobility_m2Vs: float,     # low-field electron mobility [m²/V·s]
    field_mobility: bool = False,
    v_sat_ms: Optional[float] = None,    # saturation velocity [m/s]; required if field_mobility=True
    ct_beta: float = 2.0,
    e_smooth_Vm: float = 1.0,           # smoothing floor for |E| [V/m]
) -> None
```

Attach 2-variable (Poisson + electron continuity) drift-diffusion physics. When `field_mobility=True`, the low-field `mobility_m2Vs` is replaced by a Caughey-Thomas velocity-saturated edge model `mu_n_edge(|E|)` derived from `v_sat_ms` and `ct_beta`; `v_sat_ms` must be a positive finite value in m/s. Issues a `UserWarning` if the background degeneracy `eta_bg > 28` (near the g-factor fit's validity edge of ~eta=32).

Also defines `NCharge = -q * Electrons` as a `time_node_model` so the region is transient- and ssac-ready.

**Validated regimes**: unipolar transport (metal/ITO/metal slab), gated accumulation in 1D and 2D (requires full-edge ohmic ground; see `LayeredDevsimBuilder`). The Gummel outer iteration (`solve_dc(method='gummel')`) is validated on unipolar ohmic transport only.

### `setup_contact_ohmic_dd`

```python
def setup_contact_ohmic_dd(device: str, contact: str) -> None
```

Ohmic contact for the drift-diffusion solve: pins `Potential = <contact>_bias` and `Electrons = N_D` (charge-neutral n-type). Also registers `edge_current_model="ElectronCurrent"` so `extract_contact_currents` returns the terminal current.

---

## Bipolar physics

`dynameta.carriers.physics_bipolar_dd`

Three-variable (Potential + Electrons + Holes) bipolar drift-diffusion with Shockley-Read-Hall recombination. Solution variables: `Potential`, `Electrons`, `Holes`. Same Fermi-Dirac g-factor rational fit as the unipolar module, applied separately to electrons (using `N_dos = N_c`) and holes (using `N_dos_p = N_v`). See [[Physics III Drift-Diffusion Transport]].

### `setup_bipolar_region`

```python
def setup_bipolar_region(
    device: str,
    region: str,
    *,
    eps_static: float,
    n_dos_m3: float,           # conduction-band effective DOS N_c [m⁻³]
    n_i_m3: float,             # intrinsic carrier density [m⁻³]
    mobility_n_m2Vs: float,    # electron mobility [m²/V·s]
    mobility_p_m2Vs: float,    # hole mobility [m²/V·s]
    tau_n_s: float,            # electron SRH lifetime [s]
    tau_p_s: float,            # hole SRH lifetime [s]
    fd_enhancement: bool = True,
    n_dos_p_m3: "float | None" = None,  # valence-band effective DOS N_v [m⁻³]; defaults to n_dos_m3
) -> None
```

Attach the full 3-variable bipolar physics: bipolar Poisson `PotentialNodeCharge = -q(p - n + NetDoping)`, electron and hole FD-enhanced Scharfetter-Gummel currents, SRH recombination `USRH`, and transient charge models `NCharge`/`PCharge`. The region must carry a `NetDoping` node model before this call. Supply `n_dos_p_m3 = N_v` for a degenerate p-region; otherwise `N_v = N_c` (non-degenerate default).

### `setup_equilibrium_seed_models`

```python
def setup_equilibrium_seed_models(device: str, region: str) -> None
```

Create `IntrinsicElectrons` / `IntrinsicHoles` charge-neutral equilibrium node models so the staged solve can seed `Electrons` and `Holes` before the coupled Newton.

### `setup_contact_ohmic_bipolar`

```python
def setup_contact_ohmic_bipolar(device: str, contact: str) -> None
```

Bipolar ohmic contact: pins `Potential` (with the built-in `+/- V_t log(n0/n_i)` offset), `Electrons` to the majority charge-neutral equilibrium, and `Holes` to the minority charge-neutral equilibrium.

### `setup_contact_ohmic_bipolar_circuit`

```python
def setup_contact_ohmic_bipolar_circuit(
    device: str,
    contact: str,
    *,
    node_name: str = "vac",
    source_name: str = "V1",
) -> tuple   # (source_name, node_name)
```

Circuit-driven bipolar ohmic contact for small-signal AC (ssac) or large-signal transient. Ties `Potential` to a DEVSIM circuit node `node_name` driven by an AC source `source_name`; all three contact currents (Potential + Electrons + Holes) couple into that node so `<source_name>.I` is the total small-signal terminal current. Use on the probed contact; the other contact uses `setup_contact_ohmic_bipolar`.

**Staged solve recipe** (bipolar): (1) seed from `IntrinsicElectrons`/`IntrinsicHoles`; (2) coupled 3-variable Newton at 0 bias; (3) fine bias ramp. `variable_update`: `"log_damp"` for Potential, `"positive"` for Electrons/Holes.

---

## DC solve dispatcher

`dynameta.carriers.dc_solve`

### `solve_dc`

```python
def solve_dc(
    device: str,
    *,
    method: str = "newton",
    abs_tol: float = 1e10,
    rel_tol: float = 1e-5,
    max_iter: int = 60,
    gummel_outer_max: int = 120,
    gummel_tol: float = 1e-5,
    gummel_inner_iter: int = 30,
    semiconductor_regions: Sequence[str] = (),
    verbose: bool = False,
) -> None
```

DC solver dispatcher. `method="newton"` (default): calls `ds.solve(type="dc", ...)` directly — coupled Newton, quadratic convergence. `method="gummel"`: decoupled Gummel outer iteration (alternates Poisson and continuity sub-solves by deleting/re-adding equations via the registry). The Gummel path is **EXPERIMENTAL** for the degenerate gated-accumulation case; the validated route for that regime is the staged Poisson-presolve + coupled Newton (see `gated_dd*.py` validations).

**`abs_tol` guidance**: in SI, the electron-continuity residual is in carrier-density units (~n_bg ≈ 10²⁶ m⁻³). The default `abs_tol = 1e10` is below the precision floor for a DD region and must be overridden to `n_bg * 1e-12` (the `LayeredDevsimBuilder._dc_abs_tol()` recipe) so `rel_tol` becomes the binding convergence gate.

---

## Mobility

`dynameta.carriers.mobility`

Pure NumPy (no DEVSIM). SI units throughout.

### `MasettiParams`

```python
@dataclass(frozen=True)
class MasettiParams:
    mu_max:   float = 0.1414     # m²/V·s   (1414 cm²/V·s)
    mu_min1:  float = 0.00685    # m²/V·s   (68.5 cm²/V·s)
    mu_min2:  float = 0.00685    # m²/V·s
    mu1:      float = 0.0        # m²/V·s   (set >0 for the high-doping upturn term)
    Pc_m3:    float = 0.0        # m⁻³      (set >0 for exp(-Pc/N) term)
    Cr_m3:    float = 9.2e22     # m⁻³      (9.2e16 cm⁻³)
    Cs_m3:    float = 3.41e26    # m⁻³      (3.41e20 cm⁻³)
    alpha:    float = 0.711
    beta:     float = 1.98
```

Silicon-electron defaults (Masetti 1983, converted from cm units). Recalibrate per material. For ITO, supply the low-field mobility directly as a constant and use only the velocity-saturation factor.

### `masetti_mu_low`

```python
def masetti_mu_low(
    N,               # array-like, ionized impurity density [m⁻³]
    p: MasettiParams = MasettiParams(),
) -> np.ndarray      # mu_low(N) [m²/V·s]
```

Masetti low-field mobility `mu_low(N)`. Monotone-decreasing in N; → `mu_max` as N → 0 (when `Pc = mu1 = 0`).

### `caughey_thomas`

```python
def caughey_thomas(
    mu_low,          # array-like [m²/V·s]
    E,               # array-like, electric field [V/m]
    v_sat_ms: float, # saturation velocity [m/s]; inf = no saturation
    beta: float = 2.0,
) -> np.ndarray      # mu(E) [m²/V·s]
```

Velocity-saturated mobility `mu(E) = mu_low / (1 + (mu_low |E| / v_sat)^beta)^(1/beta)`.

### `mu_field_density`

```python
def mu_field_density(
    E, N,
    *,
    mu_low_const=None,
    masetti=None,
    v_sat_ms=float("inf"),
    beta=2.0,
) -> np.ndarray
```

Full `mu(E, N)`: low-field part from constant `mu_low_const` OR `masetti_mu_low(N)`, then the Caughey-Thomas field factor. Exactly one of `mu_low_const` / `masetti` must be given.

### `drift_velocity`

```python
def drift_velocity(
    E,
    mu_low,
    v_sat_ms: float,
    beta: float = 2.0,
) -> np.ndarray       # v(E) [m/s]
```

`v(E) = mu(E) * |E|`; saturates to `v_sat` as `E → ∞`.

### `mu_edge_expr_devsim`

```python
def mu_edge_expr_devsim(
    *,
    mu_low: str = "mu_n",
    efield: str = "ElectricField",
    v_sat: str = "v_sat",
    e_smooth: str = "E_smooth",
    beta: float = 2.0,
) -> str
```

Returns the Caughey-Thomas field factor as a DEVSIM edge-model string. Uses `sqrt(efield^2 + e_smooth^2)` for the field magnitude to keep `diff()` continuous through `E = 0`. Shares `beta` with `caughey_thomas` so the NumPy and DEVSIM forms cannot diverge.

---

## Generalized Einstein factor

`dynameta.carriers.einstein`

Single source of the rational-fit Fermi-Dirac degeneracy factor `g(x) = F_1/2(eta)/F_{-1/2}(eta)` (shared by `physics_drift_diffusion` and `physics_bipolar_dd`).

```
g(x) = 1 + (a x + c x^(4/3)) / (1 + b x^(1/3) + d x^(2/3)),   x = n/N_c
```

Coefficients: `GA = 0.33717`, `GB = 0.13356`, `GC = 0.14143`, `GD = 0.20570`. Boltzmann limit `g(0) = 1` is exact; valid to ~eta = 32; undershoots beyond (the degenerate asymptote is ~15% low in `c/d`). Peak error ~1.1%; < 0.5% over ITO's regime (eta ≥ 10).

### `g_einstein`

```python
def g_einstein(x) -> np.ndarray
# x = n/N_c >= 0, array-broadcasting; g(0) = 1.
```

### `g_expr_devsim`

```python
def g_expr_devsim(
    var: str,
    denom: str,
    s: str = "",
) -> str
```

The same `g(x)` as a DEVSIM expression string with `pow()` and no `sqrt()`. `x = var{s}/denom` (e.g. `var='Electrons'`, `denom='N_c'` for unipolar; `var=<carrier>`, `denom='N_dos'` for bipolar). Shares `GA/GB/GC/GD` with `g_einstein`.

---

## Equation registry

`dynameta.carriers.eq_registry`

Records every `ds.equation` / `ds.contact_equation` / `ds.interface_equation` call so the Gummel solver can delete and re-add equations to freeze variables. Newton solves ignore the registry entirely.

### Registration

```python
def record_region_equation(device: str, region: str, **kwargs) -> None
def record_contact_equation(device: str, contact: str, **kwargs) -> None
def record_interface_equation(device: str, interface: str, **kwargs) -> None
```

Call these instead of the raw `ds.*` functions in all physics-setup code. Internally calls the DEVSIM function and appends a spec record.

### Gummel freeze/restore

```python
def delete_by_name(device: str, eq_name: str) -> None
# Delete every recorded equation with this name (freezes that variable).

def reapply_by_name(device: str, eq_name: str) -> None
# Re-create every recorded equation with this name (models persist; just re-binds).
```

### Utility

```python
def forget(
    device: str,
    eq_name: str,
    *,
    loc: str = None,
) -> None
```

Drop a registry record WITHOUT touching the live DEVSIM equation. Use when repointing a contact (e.g. `set_ssac_gate`): call `ds.delete_contact_equation`, then `forget`, then record the replacement, so a later `reapply_by_name` does not resurrect the deleted equation.

```python
def edge_with_derivs(
    device: str, region: str,
    name: str, eq: str,
    wrt,             # iterable of variable names
) -> None
# Create an edge model + @n0/@n1 Jacobian derivatives w.r.t. each variable in `wrt`.

def node_with_derivs(
    device: str, region: str,
    name: str, eq: str,
    wrt,
) -> None
# Create a node model + derivatives w.r.t. each variable in `wrt`.

def equation_names(device: str) -> set
# Return the set of equation names recorded for `device`.

def clear(device: str) -> None
# Remove all registry entries for `device` (call before teardown).
```

---

## Contact current & impact ionization

### `extract_contact_currents`

`dynameta.carriers.contact_current`

```python
def extract_contact_currents(
    device: str,
    *,
    depth_m: Optional[float] = None,
) -> Dict[str, float]
# {contact_name: terminal current}
```

Integrates the carrier flux through every contact that carries at least one `ElectronContinuityEquation` or `HoleContinuityEquation` (electron + hole summed when both exist). Contacts with no continuity equation (Poisson-only gates, equilibrium devices) are skipped, so an equilibrium solve returns `{}`.

**Units**: the 2D layered mesh is in metres with an implicit out-of-plane depth; `depth_m = period_y_m` [m] scales the result from A/m to A. The 3D gmsh mesh is already in metres; pass `depth_m=None`.

**Sign**: DEVSIM reports current flowing **into** the device at each contact; `sum(I) ≈ 0` for a two-terminal resistive device (charge conservation).

---

### `ChynowethParams`

`dynameta.carriers.impact_ionization`

```python
@dataclass(frozen=True)
class ChynowethParams:
    a_n_per_m:   float   # electron pre-exponential [1/m]
    b_n_V_per_m: float   # electron exponent field [V/m]
    a_p_per_m:   float   # hole pre-exponential [1/m]
    b_p_V_per_m: float   # hole exponent field [V/m]

    def alpha_n(self, E_V_per_m) -> np.ndarray: ...
    # alpha_n(E) [1/m]; exactly 0 for E <= 0.

    def alpha_p(self, E_V_per_m) -> np.ndarray: ...
    # alpha_p(E) [1/m]; exactly 0 for E <= 0.
```

Built-in constant: `SILICON_VANOVERSTRAETEN` (van Overstraeten & de Man 1970, 300 K, SI).

### `impact_generation_edges`

```python
def impact_generation_edges(
    device: str,
    region: str,
    params: ChynowethParams,
) -> Dict[str, np.ndarray]
# Keys: "E_V_per_m", "Jn_A_m2", "Jp_A_m2", "weight_volume", "qG_A_m3"
```

Per-edge impact-ionization profile on a solved bipolar-DD region. Requires the region to carry `ElectricField`, `ElectronCurrent`, `HoleCurrent` edge models (set by `setup_bipolar_region`).

### `substrate_current`

```python
def substrate_current(
    device: str,
    region: str,
    params: ChynowethParams,
    *,
    depth_m: Optional[float] = None,
) -> float    # I_sub [A/m] (2D) or [A] (3D with depth_m=None)
```

Impact-generated (substrate) current `I_sub = ∫ (alpha_n |J_n| + alpha_p |J_p|) dV` via the directional finite-volume edge quadrature. **Post-processor only**: generated carriers do not feed back into the Newton solve; quantitative only for low multiplication (`I_sub << I`). The model cannot simulate avalanche breakdown.

---

## See also

- [[Physics II Semiconductor Electrostatics]] — equilibrium Poisson, Fermi-Dirac statistics, Aymerich-Humet, depletion/accumulation theory
- [[Physics III Drift-Diffusion Transport]] — Scharfetter-Gummel discretization, FD g-factor derivation, SRH recombination, bipolar sign conventions
- [[Function Reference Carriers Quantum Thermal and Dynamics]] — Schrödinger-Poisson confinement, transient carrier dynamics, SSAC
- [[Function Reference Materials]] — `TransportModel`, material roles, `eps_static_dc`, `dos_mass_kg`, `n_bg_m3`
- [[Guide Choosing a Carrier Solver]] — when to use equilibrium vs DD vs bipolar; 2D layered vs 3D stacked builder
