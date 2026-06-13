# Function Reference — Pipeline, Sweep & Results

`run_pipeline` is the top-level entry point that orchestrates the three stages of a DynaMeta simulation: carrier physics, optical geometry, and the per-(bias, wavelength) optical solve. `Sweep` declares the operating grid — the list of bias conditions and wavelengths to cover. `SweepResults` pivots the flat `List[SweepRow]` that `run_pipeline` returns into a gridded, serializable container ready for analysis and plotting.

> wavelengths in nm (the one nm exception); everything else SI. See [[Theory and Conventions]] and [[Architecture Overview]].

---

## `run_pipeline`

```python
def run_pipeline(
    design: Design,
    sweep: Sweep,
    *,
    verbose: bool = True,
    carrier_solver: Optional[CarrierSolver] = None,
    optical_builder: Optional[OpticalGeometryBuilder] = None,
    optical_solver: Optional[Callable[..., OpticalResult]] = None,
    n_to_eps: Optional[NToEpsMap] = None,
    extra_fields: Optional[object] = None,
) -> List[SweepRow]:
```

Runs the full `Design` + `Sweep` through three sequential stages and returns a flat `List[SweepRow]`.

**Stage 1 — Carriers.** Calls `carrier_solver.solve(bias_point)` once for every `BiasPoint` in `sweep.bias_points`, collecting a `CarrierField` for each. After all biases are solved, `carrier_solver.teardown()` is called if present, freeing the DEVSIM device. Default: `LayeredDevsimBuilder(design)` (imported lazily; DEVSIM not required if a custom `carrier_solver` is supplied).

**Stage 2 — Optical geometry.** Calls `optical_builder.build()` once to obtain the mesh geometry handle, then `optical_builder.alignment()` and `optical_builder.mesh_regions()` to produce the `GeometryAlignment` contract used by the bridge. `alignment.validate_coverage(mesh_regions)` is called before any optical solve. Default: `LayeredOpticalBuilder(design)` (imported lazily).

**Stage 3 — Bridge + optical solve.** Iterates over every `(bias_point, wavelength_nm)` pair. At each pair: `assemble_eps` maps the `CarrierField` through the `NToEpsMap` into a per-region `EpsField` dict; `optical_solver` (or the default NGSolve FEM) consumes that dict and returns an `OpticalResult`. Each result is wrapped in a `SweepRow` and appended to the output list.

**`solve_sweep` fast path.** If the supplied `optical_solver` exposes a `solve_sweep` attribute (i.e. it is sweep-aware, such as a broadband FDTD adapter), `run_pipeline` calls `solve_sweep(design, geo, assemble_at_closure, lams, n_super, n_sub)` once per bias instead of once per wavelength. The solver must return exactly one `OpticalResult` per requested wavelength, in order; a length mismatch raises `ValueError`.

**Parameters.**

| Parameter | Type | Description |
|---|---|---|
| `design` | `Design` | Device geometry, materials, and optical/mesh configuration. |
| `sweep` | `Sweep` | The (bias, wavelength) grid to run. Must contain at least one bias point and one wavelength. |
| `verbose` | `bool` | Print stage progress to stdout (default `True`). |
| `carrier_solver` | `CarrierSolver` or `None` | Override the default `LayeredDevsimBuilder`. Must satisfy the `CarrierSolver` protocol. |
| `optical_builder` | `OpticalGeometryBuilder` or `None` | Override the default `LayeredOpticalBuilder`. Supply a stub that exposes only `alignment()` / `mesh_regions()` (with a no-op `build()`) to skip the NGSolve mesh build entirely. |
| `optical_solver` | `Callable[..., OpticalResult]` or `None` | Replace the per-(bias, wavelength) FEM solve. Signature: `fn(design, geo, eps_by_region, lambda_m, n_super, n_sub) -> OpticalResult`. Pass `dynameta.optics.tmm_reference.make_layered_tmm_solver()` for a laterally-uniform stack. A future RCWA backend plugs in the same way. |
| `n_to_eps` | `NToEpsMap` or `None` | The per-region response map. Default: `MaterialEpsMap(design.materials)` (reads `fields['n']` via the carrier/Drude path). Pass `EffectEpsMap(design.materials, effects={...})` to engage Pockels / Kerr / Franz-Keldysh / thermo-optic / QCSE / PCM / LC / magneto-optic effect models through the same bridge. |
| `extra_fields` | `dict`, `Callable[[BiasPoint], dict]`, or `None` | The field bundle the effect models read alongside `'n'`. Keys: `'E'` (V/m, array), `'T'` (K, array), `'director_angle_rad'` (rad, scalar or array), `'crystalline_fraction'` (dimensionless 0–1), `'magnetization'` (dimensionless unit vector array). A static `dict` is reused at every bias; a **callable** `fn(bias_point) -> dict` is invoked per bias (the normal case when the applied field or temperature varies). Contract: a callable must return the **same key set** at every bias — a key that appears or disappears mid-sweep triggers a `RuntimeWarning`. `None` (default) leaves the carrier-only path byte-identical. |

**Returns.** `List[SweepRow]` — one entry per (bias, wavelength) pair, in bias-first order. Pass directly to `SweepResults.from_rows()`.

**Raises.** `ValueError` if `sweep` is empty (zero bias points or zero wavelengths).

See also [[Architecture Overview]], [[Pluggable Seams]], [[The Declarative Data Model]].

---

## `Sweep` & `BiasPoint`

Both are plain `@dataclass` objects declared in `dynameta/sweep.py`.

### `BiasPoint`

```python
@dataclass
class BiasPoint:
    voltages: Dict[str, float]   # {electrode_name: volts}
    label:    str
```

| Field | Type | Units | Description |
|---|---|---|---|
| `voltages` | `Dict[str, float]` | V | Applied voltages keyed by electrode name as defined in `Design.electrodes`. |
| `label` | `str` | — | Human-readable identifier (e.g. `"0V"`, `"5V"`, `"off"`). Must be non-empty; raises `ValueError` otherwise. Used as the row key in `SweepResults`. |

### `Sweep`

```python
@dataclass
class Sweep:
    bias_points:    List[BiasPoint]
    wavelengths_nm: List[float] = field(default_factory=list)
```

| Field | Type | Units | Description |
|---|---|---|---|
| `bias_points` | `List[BiasPoint]` | — | Ordered list of bias conditions. `run_pipeline` iterates these in declaration order. |
| `wavelengths_nm` | `List[float]` | **nm** | Free-space wavelengths to simulate. This is the one place DynaMeta uses nm rather than SI metres; the pipeline converts to metres internally (`lambda_m = lam_nm * 1e-9`). |

---

## `SweepRow` & `OpticalResult`

### `SweepRow`

```python
@dataclass
class SweepRow:
    bias_label: str
    lambda_nm:  float
    result:     OpticalResult
```

The atomic output unit of `run_pipeline`. `SweepResults.from_rows` consumes a flat list of these.

### `OpticalResult`

Defined in `dynameta/core/interfaces.py`. Holds the outcome of one optical solve at one (bias, wavelength) operating point. Detailed solver documentation lives in [[Function Reference Optical FEM and Layered Solvers]]; the fields are:

```python
@dataclass
class OpticalResult:
    r:                     complex
    R:                     float
    phase_deg:             float
    solve_time_s:          float
    t:                     Optional[complex]          = None
    T:                     Optional[float]            = None
    A:                     Optional[float]            = None
    A_independent:         Optional[float]            = None
    R_flux:                Optional[float]            = None
    T_flux:                Optional[float]            = None
    per_region_absorption: Optional[Dict[str, float]] = None
```

| Field | Type | Units | Description |
|---|---|---|---|
| `r` | `complex` | — | Amplitude reflection coefficient (0th-order). |
| `R` | `float` | — | Reflectance (0–1). |
| `phase_deg` | `float` | degrees | Phase of `r` in degrees. |
| `solve_time_s` | `float` | s | Wall-clock time for this solve. |
| `t` | `complex` or `None` | — | Amplitude transmission coefficient; `None` until Phase 3 transmission is computed. |
| `T` | `float` or `None` | — | Transmittance (0–1); `None` until Phase 3. |
| `A` | `float` or `None` | — | Energy-budget closure: `1 - R - T`; `None` until Phase 3. |
| `A_independent` | `float` or `None` | — | Independently measured absorbed fraction via normalised volumetric loss integral `k₀ ∫ Im(ε)|E|² dV / (cos θ · cell_area)` over the non-PML domain. `|A - A_independent|` is a non-tautological numerics diagnostic. |
| `R_flux` | `float` or `None` | — | Fit-independent reflectance from the time-averaged z-Poynting flux `Sz = 0.5 Re(Ex Hy* − Ey Hx*)`. Captures full transmitted power including cross-polarisation; trustworthy for off-diagonal / gyrotropic tensors where the single-projection amplitude fit cannot see the cross-pol component. |
| `T_flux` | `float` or `None` | — | Fit-independent transmittance from z-Poynting flux (same basis as `R_flux`). |
| `per_region_absorption` | `Dict[str, float]` or `None` | — | Region/layer name → absorbed fraction of incident power. Same normalisation as `A_independent` restricted to one region; `sum(values) == A_independent` by domain additivity (FEM path, non-PML regions only). TMM path fills it per slab from `tmm.absorp_in_each_layer`. Used by REL5/LIDT and electro-thermal Joule maps. `None` by default (byte-identical for existing callers). |

---

## `SweepResults`

```python
@dataclass
class SweepResults:
    bias_labels:    List[str]
    wavelengths_nm: np.ndarray        # (n_wl,) sorted ascending
    fields:         dict              # name -> (n_bias, n_wl) real or complex array
```

Defined in `dynameta/results.py`. Pivots the flat `List[SweepRow]` from `run_pipeline` into `(n_bias, n_wl)` arrays. Missing fields (e.g. `T` / `A` before transmission is computed) become `NaN`. Complex fields `r` and `t` are stored split as `<name>_real` / `<name>_imag` on disk and recombined on load.

**Gridded fields** (all shape `(n_bias, n_wl)`):

| Field | dtype | Description |
|---|---|---|
| `R` | `float` | Reflectance. |
| `T` | `float` | Transmittance (`NaN` if not computed). |
| `A` | `float` | Energy-budget absorption `1 - R - T` (`NaN` if not computed). |
| `A_independent` | `float` | Volumetric absorption integral (`NaN` if not computed). |
| `R_flux` | `float` | Poynting-flux reflectance (`NaN` if not computed). |
| `T_flux` | `float` | Poynting-flux transmittance (`NaN` if not computed). |
| `phase_deg` | `float` | Reflection phase in degrees. |
| `solve_time_s` | `float` | Per-point wall-clock time in seconds. |
| `r` | `complex` | Amplitude reflection coefficient. |
| `t` | `complex` | Amplitude transmission coefficient (`NaN+0j` if not computed). |

**Properties.**

```python
@property
def n_bias(self) -> int: ...   # number of bias points
@property
def n_wl(self) -> int: ...     # number of wavelengths
```

**`__getattr__` access.** Any key in `fields` is accessible as a direct attribute: `sr.R`, `sr.T`, `sr.phase_deg`, etc. This is syntactic sugar over `sr.fields['R']`.

### `SweepResults.from_rows`

```python
@classmethod
def from_rows(cls, rows: List[SweepRow]) -> SweepResults:
```

Pivot a `List[SweepRow]` into the gridded container. Bias order = first appearance in `rows`; wavelengths are sorted ascending. Raises `ValueError` if two wavelengths are within 1e-6 nm of each other (a degenerate sweep would silently overwrite rows).

### `SweepResults.spectrum`

```python
def spectrum(self, bias_label: str, metric: str = "R") -> np.ndarray:
```

Returns the `(n_wl,)` metric spectrum at one named bias. `metric` is any key in `fields` (e.g. `"R"`, `"T"`, `"phase_deg"`).

### `SweepResults.contrast`

```python
def contrast(self, metric: str = "R", ref: Optional[str] = None) -> np.ndarray:
```

Returns a `(n_bias, n_wl)` array of `|metric(bias) - metric(ref)|` — the modulation against a reference bias (default: the first bias in `bias_labels`). This is the OFF/ON contrast spectrum of the modulator.

### `SweepResults.max_contrast`

```python
def max_contrast(self, metric: str = "R", ref: Optional[str] = None) -> float:
```

Returns the largest `|Δmetric|` over all biases and wavelengths — the peak modulation figure of merit.

### `SweepResults.save`

```python
def save(self, path: str, *, fmt: str = "auto") -> str:
```

Persist to HDF5 (`.h5` / `.hdf5`) or Zarr (`.zarr`), chosen by file extension or explicit `fmt`. Complex fields are split into `<name>_real` / `<name>_imag`. Bias labels and schema version go in the file metadata. Returns the final written path.

### `SweepResults.load`

```python
@classmethod
def load(cls, path: str, *, fmt: str = "auto") -> SweepResults:
```

Round-trip counterpart to `save`. Recombines `<name>_real` + `<name>_imag` back into complex arrays on load. Delegates to `dynameta.io.store.load_arrays`.

---

## The pluggable protocols

Defined in `dynameta/core/interfaces.py`. These are `@runtime_checkable` `Protocol` classes — see [[Pluggable Seams]] for the design rationale.

### `CarrierSolver`

```python
@runtime_checkable
class CarrierSolver(Protocol):
    def regions(self) -> List[RegionInfo]: ...
    def solve(self, bias: BiasPoint) -> CarrierField: ...
```

| Method | Description |
|---|---|
| `solve(bias)` | Workhorse. Solve the carrier physics at `bias` and return a `CarrierField`. Called once per `BiasPoint` in Stage 1. |
| `regions()` | Optional introspection hook. Returns a list of `RegionInfo` objects describing each solved region (`name`, `role`, `material`, `bbox_m` in metres, `ndim`). Not on the hot path — the default pipeline builds its alignment from the optical builder. Useful for tooling and BYO inspection. |

`teardown()` is not part of the formal protocol but is called if present (duck-typed) to free the DEVSIM device after Stage 1.

### `OpticalGeometryBuilder`

```python
@runtime_checkable
class OpticalGeometryBuilder(Protocol):
    def build(self): ...
    def mesh_regions(self) -> List[str]: ...
    def alignment(self) -> GeometryAlignment: ...
```

| Method | Description |
|---|---|
| `build()` | Build and return an opaque geometry handle (typically an NGSolve mesh object). Called once in Stage 2. |
| `mesh_regions()` | Return the list of all subdomain material names in the mesh. |
| `alignment()` | Return the `GeometryAlignment` bridge contract mapping mesh regions to carrier regions and fixed-eps regions. |

Supply a stub with a no-op `build()` (returning `None`) and the appropriate `alignment()` / `mesh_regions()` to skip the NGSolve dependency entirely when pairing with a non-FEM `optical_solver`.

### `OpticalSolver`

```python
@runtime_checkable
class OpticalSolver(Protocol):
    def __call__(
        self,
        design,
        geometry,
        eps_by_region: Dict[str, EpsField],
        lambda_m: float,
        n_super: complex,
        n_sub: complex,
    ) -> OpticalResult: ...
```

A plain callable invoked once per (bias, wavelength). `lambda_m` is the free-space wavelength in **metres**; `n_super` and `n_sub` are the complex refractive indices of the superstrate and substrate at that wavelength. The default is `_fem_optical_solver` (assembles the NGSolve `VoxelCoefficient` and calls `solver.solve_fem`). A BYO backend (e.g. a future RCWA adapter) supplied via `run_pipeline(optical_solver=...)` must match this signature exactly.

Note: this protocol is **distinct from `LayeredStackSolver`** (which consumes a `LayeredStack` slab representation, not the per-mesh-region voxel eps the FEM uses).

### `NToEpsMap`

```python
@runtime_checkable
class NToEpsMap(Protocol):
    def eps_grid(
        self,
        material_name: str,
        fields: dict,
        lambda_m: float,
    ) -> np.ndarray: ...

    def scalar_eps(
        self,
        material_name: str,
        lambda_m: float,
    ) -> complex: ...
```

The per-region response map. Translates a local field bundle (`fields` dict with keys `'n'`, `'E'`, `'T'`, etc.) and free-space wavelength (`lambda_m` in **metres**) into a complex permittivity array.

Two built-in implementations:

- **`MaterialEpsMap(materials)`** — default. Reads `fields['n']` via `OpticalModelEffect` (the carrier/Drude path). No effect-model coupling.
- **`EffectEpsMap(materials, effects={material_name: EffectModel, ...})`** — dispatches each named material to an explicit `EffectModel` that reads the full field bundle (`'E'`, `'T'`, `'director_angle_rad'`, etc.). Materials with no registered effect fall back to `OpticalModelEffect`. Pair with the `extra_fields` argument of `run_pipeline` to reach Pockels / Kerr / Franz-Keldysh / thermo-optic / QCSE / PCM / LC / magneto-optic paths.

---

## State-driver glue

Defined in `dynameta/drivers/state_glue.py`. Three factory functions that wrap validated state solvers (LLG macrospin, PCM crystallization kinetics, LC director BVP) into `extra_fields` callables with the key-set stability contract `run_pipeline` requires. Pure numpy/scipy — no DEVSIM or NGSolve dependency.

### `llg_extra_fields`

```python
def llg_extra_fields(
    macrospin: LLGMacrospin,
    H_of_bias: Callable[[object], np.ndarray],
    *,
    t_settle_s: float,
    m0: np.ndarray,
    n_steps: int = 200,
) -> Callable[[object], dict]:
```

Returns an `extra_fields` closure. At each bias, relaxes the macrospin under the static field `H_of_bias(bias_point)` (shape `(3,)`, units **A/m**) for `t_settle_s` seconds and emits the final unit magnetization.

Emitted dict key: `{'m_vector': np.ndarray}` — shape `(3,)`, dimensionless unit vector. Consumed by `VectorMagnetoOpticModel`.

| Parameter | Units | Description |
|---|---|---|
| `macrospin` | — | Configured `LLGMacrospin` instance (must have `alpha > 0`; raises `ValueError` otherwise). |
| `H_of_bias` | A/m | Callable returning the applied field vector for a given `BiasPoint`. |
| `t_settle_s` | s | Integration duration. Must cover the Gilbert relaxation time `~1/(α·ω_p)`. |
| `m0` | — | Initial unit magnetization vector, shape `(3,)`. |
| `n_steps` | — | Number of time-evaluation points (default 200; must be ≥ 5). |

Raises `RuntimeError` if the trailing quarter of the trajectory deviates from the final value by more than 1e-3 (the spin has not settled); increase `t_settle_s` or `alpha`.

### `pcm_extra_fields`

```python
def pcm_extra_fields(
    switching: PCMSwitching,
    pulse_of_bias: Callable[[object], tuple],
    *,
    x0: float = 0.0,
) -> Callable[[object], dict]:
```

Returns an `extra_fields` closure. At each bias, integrates the JMAK crystallization kinetics through the thermal pulse `pulse_of_bias(bias_point) -> (t_s, T_K)` (equal-length 1-D arrays; `t_s` in **s**, `T_K` in **K**) starting from crystalline fraction `x0`, and emits the final fraction.

Emitted dict key: `{'crystalline_fraction': float}` — dimensionless 0–1. Consumed by `PCMModel`.

| Parameter | Units | Description |
|---|---|---|
| `switching` | — | Configured `PCMSwitching` instance (holds JMAK parameters and `T_melt`). |
| `pulse_of_bias` | — | Callable returning `(t_s, T_K)` arrays for a given `BiasPoint`. |
| `x0` | — | Initial crystalline fraction (default 0.0 = amorphous). Must be in [0, 1]. |

Melt-quench (`T >= T_melt`) resets to amorphous inside the integrator. The emitted value is `x(t_end)`.

### `lc_extra_fields`

```python
def lc_extra_fields(
    V_of_bias: Callable[[object], float],
    *,
    reduce: str = "midplane",
    **bvp_kwargs,
) -> Callable[[object], dict]:
```

Returns an `extra_fields` closure. At each bias, solves the two-constant static director BVP at `V_app = V_of_bias(bias_point)` (**V**) and emits the plate-plane director angle.

Emitted dict key: `{'director_angle_rad': float or np.ndarray}` — angle in **rad**, plate-plane convention. Consumed by `LiquidCrystalModel`. The BVP returns a field-axis tilt; the `π/2` plate-plane flip is applied exactly once inside the factory via `director_to_extra_fields`.

| Parameter | Units | Description |
|---|---|---|
| `V_of_bias` | V | Callable returning the applied voltage for a given `BiasPoint`. |
| `reduce` | — | `'midplane'` (default) — cell-centre angle, natural scalar for a thin film; `'mean'` — profile average; `'profile'` — full `(nz,)` gridded angle (caller responsible for aligning to the optics grid). |
| `**bvp_kwargs` | various | Passed verbatim to `director_profile_bvp`: `K11`, `K33` (**N**), `eps_para`, `eps_perp` (dimensionless), `d_planar` (**m**) or `geo`, `anchoring`, `flexo`, etc. |

Raises `RuntimeError` if the BVP does not converge (`result.success` is `False`) instead of silently clamping `n_eff`.

---

## See also

- [[Architecture Overview]] — the three-stage pipeline in context; bridge data flow diagram
- [[Pluggable Seams]] — how to wire a BYO carrier solver, optical builder, or optical solver
- [[Function Reference Analysis Viz and IO]] — `SweepResults` plotting helpers (`dynameta.viz`) and the HDF5/Zarr IO layer (`dynameta.io.store`)
