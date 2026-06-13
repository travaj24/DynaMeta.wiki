# Function Reference — Core (Bridge & Backend)

The solver-agnostic spine of DynaMeta: `CarrierField` carries the carrier-solve result; `EpsField` carries the per-region optical permittivity output; the n→ε maps (`NToEpsMap`, `MaterialEpsMap`, `EffectEpsMap`) translate carrier density (and any extra field bundle) into complex permittivity; the `FieldLift` reconstructs a 3-D carrier volume from a 2-D solve; `assemble_eps` (the bridge) ties it together into `{mesh_region: EpsField}`; `GeometryAlignment` / `RegionAlignment` hold the coordinate/identity contract between solvers; `UnitScale` eliminates hardcoded `1e9` factors; and `array_namespace` / `to_numpy` / `to_backend` provide backend dispatch so constitutive maps run unmodified on NumPy, CuPy, or JAX.

> `exp(-iωt)` is LOCKED by the bridge (it raises on mismatch). `eps_grid` returns `(Nx,Ny,Nz)`; stored `values_zyx` is `(Nz,Ny,Nx)`. SI; densities m⁻³. See [[Theory and Conventions]]; physics in [[Physics V The Drude Bridge]].

---

## CarrierField

**Module:** `dynameta.core.carrier_field`

The solver-agnostic carrier-solve result that flows from Stage 1 into the bridge. Schema v2: dimension-agnostic (ndim 2 or 3), mode-discriminated by field-key presence rather than a flag.

### CarrierRegion

```python
@dataclass
class CarrierRegion:
    name:         str
    role:         str
    material:     str
    nodes_m:      np.ndarray                        # (N, ndim) SI metres
    node_fields:  Dict[str, np.ndarray]             # name -> (N,) or (N, ndim)
    grid_axes_m:  Optional[Dict[str, np.ndarray]]   # {"x":.., "y":.., ["z":..]}
    grid_fields:  Optional[Dict[str, np.ndarray]]   # name -> gridded array
```

| Field | Type | Description |
|---|---|---|
| `name` | `str` | Region identifier; must match the key in `CarrierField.regions`. |
| `role` | `str` | Semantic label (e.g. `"active"`, `"gate"`, `"contact"`). |
| `material` | `str` | Material registry key used by `NToEpsMap`. |
| `nodes_m` | `ndarray (N, ndim)` | Unstructured node coordinates, SI metres. |
| `node_fields` | `dict[str, ndarray]` | Per-node scalar (N,) or vector (N, ndim) fields. |
| `grid_axes_m` | `dict[str, ndarray] or None` | Resampled regular-grid axes, SI metres; keys are `"x"`, `"y"`, and optionally `"z"`. Set by `resample_to_grid`. |
| `grid_fields` | `dict[str, ndarray] or None` | Gridded field arrays parallel to `grid_axes_m`. |

### CarrierField

```python
@dataclass
class CarrierField:
    bias_label:      str
    voltages:        Dict[str, float]
    ndim:            int
    temperature_K:   float
    regions:         Dict[str, CarrierRegion]
    n_bg_by_region:  Dict[str, float]
    unit_cell_m:     Tuple[float, float]             # (period_x, period_y) SI metres
    time_convention: str = "exp(-iwt)"
    extras:          Dict[str, object] = field(default_factory=dict)
```

| Field | Type | Description |
|---|---|---|
| `bias_label` | `str` | Human-readable bias point label (e.g. `"Vg=1.0V"`). |
| `voltages` | `dict[str, float]` | Named electrode voltages in Volts. |
| `ndim` | `int` | Dimensionality of the carrier solve (2 or 3). |
| `temperature_K` | `float` | Lattice temperature in Kelvin. |
| `regions` | `dict[str, CarrierRegion]` | Carrier regions keyed by region name. |
| `n_bg_by_region` | `dict[str, float]` | Background electron density (m⁻³) per region; determines the deviation that the `FieldLift` reconstructs. |
| `unit_cell_m` | `(float, float)` | Lateral unit-cell periods `(period_x, period_y)` in SI metres. |
| `time_convention` | `str` | Must be `"exp(-iwt)"` — the bridge raises otherwise. |
| `extras` | `dict` | Arbitrary metadata; not read by the bridge. |

### Field-name contract

Stage 2/3 read fields by canonical name. Mismatch raises loudly.

| Constant | Value | Meaning |
|---|---|---|
| `ELECTRON_DENSITY` | `"electron_density_m3"` | Default density field consumed by the bridge. |
| `POTENTIAL` | `"potential_V"` | Electrostatic potential in Volts. |

**Equilibrium fields:** `potential_V`, `electron_density_m3`.
**Drift-diffusion extras:** `hole_density_m3`, `electron_qfl_V`, `hole_qfl_V`, `Jn_A_m2`, `Jp_A_m2`, `recomb_rate_m3_s`.

### field_vocab

```python
def field_vocab(self) -> List[str]:
```

Returns the sorted union of all node-field and grid-field names across all regions. Used by the bridge to validate expected keys at entry.

### dump_carrier_field / load_carrier_field

```python
def dump_carrier_field(field: CarrierField, path: Path) -> Path
def load_carrier_field(path: Path) -> CarrierField
```

Round-trip serialisation via Zarr (schema version 2). `dump_carrier_field` writes nodes, axes, fields, voltages, and all metadata to a Zarr group at `path`; returns the path. `load_carrier_field` re-hydrates the full dataclass including resampled grids. Raises `ValueError` on schema-version mismatch.

---

## EpsField

**Module:** `dynameta.core.eps_field`

The bridge's per-region optical-permittivity output. Either a uniform value (scalar or 3×3 tensor, for fixed-material regions) or a 3-D complex grid on axes expressed in the *target solver's* length units. The NGSolve adapter turns a uniform `EpsField` into a `CoefficientFunction`; a gridded one into a `VoxelCoefficient`.

```python
@dataclass
class EpsField:
    scalar:          Optional[complex] = None
    x_axis_u:        Optional[np.ndarray] = None    # target length units (e.g. nm)
    y_axis_u:        Optional[np.ndarray] = None
    z_axis_u:        Optional[np.ndarray] = None
    values_zyx:      Optional[np.ndarray] = None    # complex (Nz,Ny,Nx) scalar
                                                    #   OR (Nz,Ny,Nx,3,3) tensor
    tensor:          Optional[np.ndarray] = None    # uniform anisotropic 3×3
    time_convention: str = "exp(-iwt)"
```

| Field | Type | Description |
|---|---|---|
| `scalar` | `complex or None` | Uniform isotropic permittivity. Set for fixed-material regions. |
| `x_axis_u`, `y_axis_u`, `z_axis_u` | `ndarray or None` | Voxel-centre coordinate axes in target solver units (nm for NGSolve). |
| `values_zyx` | `ndarray or None` | Graded complex permittivity in NGSolve's expected `(Nz,Ny,Nx)` storage order. Scalar field has ndim 3; tensor field has ndim 5 with trailing `(3,3)`. |
| `tensor` | `ndarray (3,3) or None` | Uniform anisotropic permittivity tensor (complex). |
| `time_convention` | `str` | Convention tag inherited from the originating `CarrierField`; always `"exp(-iwt)"` within the library. |

**Axis-order note:** `eps_grid` (the n→ε map) is called with and returns `(Nx,Ny,Nx)` order. The bridge transposes to `(Nz,Ny,Nx)` before storing in `values_zyx`, so the adapter needs no further transpose. See [[Physics V The Drude Bridge]].

### Properties

```python
@property
def is_uniform(self) -> bool
```
`True` when either `scalar` or `tensor` is set; no voxel grid.

```python
@property
def is_tensor(self) -> bool
```
`True` when the permittivity is a 3×3 tensor — either a uniform `tensor` field or a graded `values_zyx` with ndim 5.

### voxel_bounds_u

```python
def voxel_bounds_u(self) -> Tuple[Tuple[float, float, float],
                                   Tuple[float, float, float]]
```

Returns `(start, end)` as `(x, y, z)` in target solver units, suitable for constructing a `VoxelCoefficient` bounding box. Raises `ValueError` on a uniform `EpsField`.

---

## The n→ε maps

**Module:** `dynameta.core.n_to_eps`

The per-region response map: carrier density (plus any extra field bundle) + wavelength → complex permittivity. Pluggable seam — any object satisfying the `NToEpsMap` protocol can be passed to `assemble_eps`. See [[Pluggable Seams]].

### NToEpsMap (Protocol)

```python
@runtime_checkable
class NToEpsMap(Protocol):
    def eps_grid(self, material_name: str, fields: dict,
                  lambda_m: float) -> np.ndarray: ...
    def scalar_eps(self, material_name: str, lambda_m: float) -> complex: ...
```

`eps_grid` must return one of:
- scalar `(Nx,Ny,Nz)` complex array (axis order matches the carrier grid),
- tensor `(Nx,Ny,Nz,3,3)` complex array,
- a uniform scalar (`ndim == 0`),
- a uniform `(3,3)` tensor.

The bridge validates shape and raises `ValueError` on mismatch.

`scalar_eps` returns a single complex permittivity for uniform fixed regions at background carrier density.

### MaterialEpsMap

```python
@dataclass
class MaterialEpsMap:
    materials: MaterialRegistry
```

Default response map. Dispatches each material to `OpticalModelEffect(mat).eps(fields, lambda_m)`, which reads `fields["n"]` (the electron density in m⁻³) through the Drude/optical formula. Background eps is correct for free: a region at `n = n_bg` maps through the same formula with no special-casing.

```python
def eps_grid(self, material_name: str, fields: dict, lambda_m: float) -> np.ndarray
def scalar_eps(self, material_name: str, lambda_m: float) -> complex
```

### EffectEpsMap

```python
@dataclass
class EffectEpsMap:
    materials: MaterialRegistry
    effects: Dict[str, object] = field(default_factory=dict)  # material_name -> EffectModel
```

An `NToEpsMap` that dispatches each material to an explicit `EffectModel` reading the full field bundle `{n, E, T, director_angle_rad, ...}`. A material with no registered effect falls back to `OpticalModelEffect` (the carrier/Drude path). Pair with `assemble_eps(extra_fields=...)` to drive field-effect models (Pockels, ThermoOptic, LiquidCrystal, …) without a manual per-region call.

```python
def eps_grid(self, material_name: str, fields: dict, lambda_m: float) -> np.ndarray
def scalar_eps(self, material_name: str, lambda_m: float) -> complex
```

See [[Physics V The Drude Bridge]] for the Drude formula convention and [[Pluggable Seams]] for how to register a custom `EffectModel`.

---

## The bridge

**Module:** `dynameta.core.bridge`

### assemble_eps

```python
def assemble_eps(field: CarrierField,
                   alignment: GeometryAlignment,
                   n_to_eps: NToEpsMap,
                   lift: FieldLift,
                   lambda_m: float,
                   *,
                   mesh_regions: Optional[List[str]] = None,
                   density_field: str = ELECTRON_DENSITY,
                   extra_fields: Optional[Dict[str, object]] = None
                   ) -> Dict[str, EpsField]
```

The main entry point. Returns `{mesh_region: EpsField}` — spatial (carrier-derived) `EpsField`s for the aligned semiconductor regions, and uniform scalar `EpsField`s for all fixed-material regions listed in `alignment.fixed_eps_regions`.

**Parameters:**

| Parameter | Type | Description |
|---|---|---|
| `field` | `CarrierField` | The carrier-solve result (Stage 1 output). |
| `alignment` | `GeometryAlignment` | Coordinate/identity contract between the carrier solver and the optical mesh. |
| `n_to_eps` | `NToEpsMap` | Response map (see above). |
| `lift` | `FieldLift` | 2-D → 3-D reconstruction strategy. |
| `lambda_m` | `float` | Free-space wavelength in SI metres. |
| `mesh_regions` | `list[str] or None` | If provided, the full list of optical mesh region names; triggers `validate_coverage` to catch unmapped or double-mapped regions. |
| `density_field` | `str` | Field key to read from `region.grid_fields`; default `"electron_density_m3"`. |
| `extra_fields` | `dict or None` | Additional field values (e.g. `{"E": E_grid, "T": 300.0}`) merged into the per-region `fields` dict alongside `"n"`. Grid values are broadcast point-wise; uniform scalars/vectors emit a uniform `EpsField`. `None` leaves the carrier-only path byte-identical. |

**Time-convention lock:** if `field.time_convention != "exp(-iwt)"` the function raises immediately with a diagnostic message. The entire library — Drude Im(ε) sign and the NGSolve PML — assumes exp(−iωt). See [[Physics V The Drude Bridge]].

**3-D vs 2-D carrier fields:** when the carrier grid has ndim 3 (keys `"x"`, `"y"`, `"z"` in `region.grid_axes_m`) the bridge bypasses the lift and maps directly. `stack_axis` in `RegionAlignment` is ignored for 3-D fields. For 2-D fields the lift synthesises the missing lateral axis.

**Affine z-placement:** the carrier's vertical axis is affine-remapped onto `[zlo, zhi]` from `RegionAlignment.bbox_m`. The lateral axes scale directly (the carrier solve already spans the lateral cell).

**`extra_fields` and C7:** a uniform extra field (e.g. a gate electric field `E` for Pockels) produces a uniform `EpsField` for that region rather than a voxel grid, which the NGSolve adapter converts to a constant `CoefficientFunction`. See [[Pluggable Seams]].

---

## The carrier-field lift

**Module:** `dynameta.core.lift`

Reconstructs a 3-D carrier density `n(x, y, z)` from a 2-D DEVSIM solve. All lifts implement:

```python
class FieldLift:
    def apply(self, n_2d, x_m, v_m, *, n_bg) -> Tuple[ndarray, ndarray, ndarray, ndarray]:
        """Return (n_3d (Nx,Ny,Nz), x_m (Nx,), y_m (Ny,), z_m (Nz,))."""
```

### IdentityLift

```python
@dataclass
class IdentityLift(FieldLift):
    def apply(self, n_3d, x_m, v_m, *, n_bg)
```

Pass-through for a native 3-D carrier array already shaped `(Nx, Ny, Nz)`. `n_2d` here is actually the 3-D array; axes are forwarded unchanged (a synthetic unit y-axis is generated if `v_m` carries no y-grid).

### ExtrudeLift

```python
@dataclass
class ExtrudeLift(FieldLift):
    period_y_m: float

    def apply(self, n_2d, x_m, v_m, *, n_bg)
```

Extrudes the 2-D profile along the y-axis by repeating it into two y-slices at `y = 0` and `y = period_y_m`. Honest only for a y-translationally-invariant device (e.g. a 1-D grating).

### SeparableXYLift

```python
@dataclass
class SeparableXYLift(FieldLift):
    period_y_m: float
    ny: int = 256

    def apply(self, n_2d, x_m, v_m, *, n_bg)
```

xy-product reconstruction: the 3-D deviation is formed as an outer product of the x-profile deviation and the y-profile deviation (interpolated from the x-profile). Valid only when **two preconditions** both hold; `apply` enforces them and raises with a diagnostic on violation:

1. **Square cell:** the carrier x-span must match `period_y_m` within 2 %. A non-square cell means the x-profile is reused for a y-axis of different scale.
2. **Single-sign lateral deviation:** if `dn = n_2d − n_bg` has both positive and negative values (peak/trough each exceeding 0.1 % of the absolute peak), the outer product injects a spurious positive quadrant where `(neg) × (neg)` evaluates. Use a 3-D carrier solve instead.

### choose_lift

```python
def choose_lift(device_symmetry: str, setting: str, *,
                  period_y_m: float, ny: int = 256) -> FieldLift
```

Factory that validates and constructs the correct lift.

| `setting` | Behaviour |
|---|---|
| `"identity"` | Returns `IdentityLift()` unconditionally. |
| `"separable_xy"` or `"auto"` + `device_symmetry == "c4v"` | Returns `SeparableXYLift`; raises if `device_symmetry != "c4v"`. |
| `"extrude"` or `"auto"` (non-c4v) | Returns `ExtrudeLift(period_y_m=period_y_m)`. |
| Anything else | Raises `ValueError`. |

The **c4v gate**: `SeparableXYLift` is only chosen under `"auto"` when the design declares 4-fold symmetry. Direct construction is available for testing but `apply` enforces the preconditions regardless.

---

## Alignment

**Module:** `dynameta.core.alignment`

The keystone of the bridge: the coordinate and identity contract between the carrier solver and the optical geometry. Neither solver holds a reference to the other — only string keys and bounding boxes.

### RegionAlignment

```python
@dataclass(frozen=True)
class RegionAlignment:
    mesh_region:   str
    source_region: str
    bbox_m: Tuple[float, float, float, float, float, float]  # xlo,xhi,ylo,yhi,zlo,zhi SI metres
    stack_axis: Literal["x", "y", "z"] = "y"
```

| Field | Type | Description |
|---|---|---|
| `mesh_region` | `str` | Optical mesh material name (the key in the NGSolve geometry). |
| `source_region` | `str` | `CarrierField.regions` key. |
| `bbox_m` | `6-tuple of float` | Bounding box `(xlo, xhi, ylo, yhi, zlo, zhi)` of this optical region in SI metres. Used for affine z-placement of the carrier grid. |
| `stack_axis` | `"x"`, `"y"`, or `"z"` | Which carrier-grid axis is the through-stack (vertical) axis. Default `"y"`. Ignored for 3-D carrier fields. |

### GeometryAlignment

```python
@dataclass
class GeometryAlignment:
    unit_scale:         UnitScale
    region_alignments:  List[RegionAlignment]
    fixed_eps_regions:  Dict[str, str]           # mesh_region -> material name
```

| Field | Type | Description |
|---|---|---|
| `unit_scale` | `UnitScale` | Length unit of the optical mesh (e.g. `NM` for NGSolve/OCC). Used by the bridge to convert carrier SI axes to mesh units. |
| `region_alignments` | `list[RegionAlignment]` | One entry per carrier-derived (spatial-eps) mesh region. |
| `fixed_eps_regions` | `dict[str, str]` | All other mesh regions → material name; bridge fills these with `n_to_eps.scalar_eps(material, lambda_m)`. |

An `OpticalGeometryBuilder` implementing the [[Pluggable Seams]] interface returns a `GeometryAlignment` from its `alignment()` method. A custom DEVSIM user just names their regions to match the `source_region` keys.

### validate_coverage

```python
def validate_coverage(self, mesh_regions: List[str]) -> None
```

Enforces the exactly-once coverage invariant: every mesh region must appear in exactly one of `region_alignments` or `fixed_eps_regions`, with no overlaps. Raises `ValueError` with sorted region lists on:

- Regions present in both (`"Regions mapped both spatial and fixed: ..."`).
- Mesh regions with no mapping (`"Mesh regions with no eps mapping: ..."`).
- Alignment naming a region absent from the mesh (`"Alignment names regions not in the mesh: ..."`).

The old code silently defaulted unmapped regions to vacuum. `validate_coverage` is called by `assemble_eps` when `mesh_regions` is provided.

---

## Backend dispatch

**Module:** `dynameta.core.backend`

Scoped adoption of the Python Array API standard dispatch pattern, applied only to the pure-array constitutive material-response maps (`EffectModel` subclasses in `core.effects` and the graphene surface conductivity). The heavy solvers (NGSolve FEM, DEVSIM carriers, SciPy specialisations) are C++ / host-only and stay on NumPy.

A constitutive map `eps(fields, lambda_m)` written against `xp = array_namespace(...)` runs unmodified on NumPy, CuPy, or JAX — and inside a JAX trace, making `eps(E)`, `eps(T)`, `eps(f)` differentiable for inverse-design gradient flow.

**`jax_enable_x64` note:** JAX defaults to float32. This module calls `jax.config.update("jax_enable_x64", True)` on first JAX import and raises `RuntimeError` if the switch does not take effect. The NumPy default path is always float64. If user code creates JAX float32 arrays *before* importing dynameta, those arrays remain 32-bit — pass float64 inputs or set `JAX_ENABLE_X64=1` at program start.

### array_namespace

```python
def array_namespace(*arrays: Any) -> Any
```

Returns the array namespace (one of `numpy`, `cupy`, `jax.numpy`) pinned by the type of the input arrays. Python scalars, lists, tuples, and `None` do not pin a backend. If nothing pins one, returns `numpy`. Raises `TypeError` if arrays from more than one backend are passed — convert at the call site.

### to_numpy

```python
def to_numpy(x: Any) -> np.ndarray
```

Materialises `x` as a host NumPy ndarray. Used at the NGSolve / DEVSIM boundary and for I/O and plotting. CuPy arrays use `cupy.asnumpy`; JAX arrays use `numpy.asarray`.

### to_backend

```python
def to_backend(x: Any, xp: Any) -> Any
```

Converts `x` to namespace `xp` (numpy / cupy / jax.numpy). Cheap if already on the target backend; cross-backend materialises through the host. Used to lift stored NumPy model parameters to the runtime field-array backend so `array_namespace` never sees a mixed-backend call.

### Predicates

```python
def is_numpy_array(x: Any) -> bool
def is_cupy_array(x: Any) -> bool
def is_jax_array(x: Any) -> bool
```

Type predicates that import their respective libraries only on first use. `is_numpy_array` uses `isinstance(x, np.ndarray)` rather than duck-typing (NumPy 2.x exposes `.device`, which would collide with CuPy/JAX).

### Availability flags

```python
CUPY_AVAILABLE: bool   # True if cupy is importable at startup
JAX_AVAILABLE:  bool   # True if jax is importable at startup
```

Detected via `importlib.util.find_spec` — no import cost.

---

## Units

**Module:** `dynameta.core.units`

Eliminates the hardcoded `1e9` factors that formerly lived in `stage3_optical/ngsolve_build.py` and `eps_loader.py`. SI metres are the canonical unit throughout the data model; each solver records its own unit via a `UnitScale`.

### UnitScale

```python
@dataclass(frozen=True)
class UnitScale:
    metres_per_unit: float = 1.0
```

Records the length unit of a solver's coordinate system as the number of SI metres per one unit.

```python
def to_units(self, x_m: float) -> float
```
Convert an SI-metre length to this solver's coordinate units: `x_m / metres_per_unit`.

```python
def to_metres(self, x_units: float) -> float
```
Convert a length in solver units back to SI metres: `x_units * metres_per_unit`.

### Convenience singletons

| Name | Value | Used by |
|---|---|---|
| `SI` | `UnitScale(1.0)` | DEVSIM; the canonical data model (CarrierField, alignment bboxes). |
| `NM` | `UnitScale(1e-9)` | OCC / NGSolve geometry coordinates. |
| `NM_PER_M` | `1e9` | The exact literal metre-to-nanometre factor. Kept as `1e9` (not `1.0/NM.metres_per_unit`) so coordinates remain byte-identical to the old hardcoded `* 1e9`. |

---

## Resampling

**Module:** `dynameta.core.resample`

Pure NumPy + SciPy; no solver imports. Generalises the old `stage1_carriers/io.py:_resample_region_to_grid`, which was 2-D-only and baked into Stage 1. The bridge now owns resampling, so a bring-your-own carrier solver can hand over raw nodes and let the bridge grid them.

### resample_to_grid

```python
def resample_to_grid(nodes_m: np.ndarray,
                       fields: Dict[str, np.ndarray],
                       n_per_axis: Sequence[int]) -> Dict[str, np.ndarray]
```

Interpolates scalar node fields onto a regular grid spanning the node bounding box.

**Parameters:**

| Parameter | Type | Description |
|---|---|---|
| `nodes_m` | `ndarray (N, ndim)` | Node coordinates in SI metres; `ndim` in {2, 3}. |
| `fields` | `dict[str, ndarray (N,)]` | Scalar values at the nodes for each named field. |
| `n_per_axis` | `sequence[int]` | Grid resolution per axis; length must equal `ndim`. |

**Returns:** a dict containing:
- `"axis_0"` … `"axis_{ndim-1}"`: 1-D coordinate arrays (SI metres) for each axis.
- One key per input field: gridded array of shape `tuple(n_per_axis)`.

**Interpolation:** `LinearNDInterpolator` (Delaunay triangulation built once and reused for all fields); NaN points outside the convex hull are filled with `NearestNDInterpolator`. Matches the old per-field behaviour exactly.

---

## See also

- [[Physics V The Drude Bridge]] — derivation of the Drude permittivity, Im(ε) sign convention, the exp(−iωt) lock, and EpsField axis-order rationale.
- [[Pluggable Seams]] — how to register a custom `NToEpsMap`, `EffectModel`, `FieldLift`, and `OpticalGeometryBuilder`.
- [[Function Reference Modulation Effects]] — the `EffectModel` protocol and the built-in modulation effects (Pockels, ThermoOptic, LiquidCrystal, …) that plug into `EffectEpsMap`.
