# Function Reference — Geometry

The `dynameta.geometry` package contains the declarative device objects consumed by every DynaMeta solver back-end. All classes are solver-agnostic dataclasses (or frozen dataclasses): they carry geometry, material names, and solver-configuration scalars, but no solver state, mesh objects, or computed fields. The pipeline and the default builders import these objects directly from `dynameta.geometry`.

> All lengths SI metres. The unit cell spans [0,Px]×[0,Py], origin (0,0). Stack layers are bottom-to-top. See [[Theory and Conventions]] and [[The Declarative Data Model]].

---

## Unit cell

### `UnitCell`

```python
@dataclass(frozen=True)
class UnitCell:
    period_x_m: float
    period_y_m: float
```

| Field | Type | Default | Units | Meaning |
|---|---|---|---|---|
| `period_x_m` | `float` | — | m | Lattice period along x |
| `period_y_m` | `float` | — | m | Lattice period along y |

Both periods must be strictly positive; `__post_init__` raises `ValueError` otherwise.

**Properties and methods**

| Signature | Returns | Notes |
|---|---|---|
| `is_square` (property) | `bool` | True when `|Px − Py| < 1e-15 * Px` |
| `center_m` (property) | `tuple[float, float]` | `(0.5*Px, 0.5*Py)` — cell centre used by convenience constructors and `device_symmetry()` |
| `lattice_symmetry() -> str` | `'c4v'` or `'c2v'` | Coarse lattice point-group tag; `'c4v'` for a square cell, `'c2v'` for rectangular. The device-level symmetry (used to gate the carrier-field lift) is the intersection of this with all inclusion shapes, computed by `Design.device_symmetry()`. |

**Convenience constructor**

```python
@classmethod
def square(cls, period_m: float) -> UnitCell
```

Creates a square `UnitCell` with `period_x_m = period_y_m = period_m`.

---

## Cross-sections

Cross-sections describe the lateral (x, y) shape of an inclusion within a layer. They are pure geometry — no solver code. All coordinates are SI metres, absolute within the unit cell.

Design philosophy: a layer's full-cell fill is its *background* material and is **not** a `CrossSection`. Inclusions are sub-cell shapes placed on top of the background. For example:

- patch / pillar = background air + one metal/dielectric `Rectangle` or `Circle`
- hole array = background metal + an air `Circle`
- grating = background + one or more `Rectangle` stripes

### `CrossSection` (abstract base)

```python
class CrossSection:
    kind: str = "abstract"

    def center_m(self) -> tuple[float, float]: ...
    def bbox_m(self) -> tuple[float, float, float, float]: ...
    def intrinsic_symmetry(self) -> str: ...
    def contains_m(self, x, y): ...
```

| Method | Signature | Returns | Notes |
|---|---|---|---|
| `center_m` | `() -> tuple[float, float]` | Shape centroid | Used by `Design.device_symmetry()` to test whether the shape is centred in the cell |
| `bbox_m` | `() -> tuple[float, float, float, float]` | `(xlo, xhi, ylo, yhi)` | Lateral bounding box; read by the DEVSIM builder to place mesh-refinement lines |
| `intrinsic_symmetry` | `() -> str` | `'c4v'`, `'c2v'`, or `'none'` | Point-group symmetry about the shape's own centre; gates `SeparableXYLift` (requires `'c4v'`) |
| `contains_m` | `(x, y) -> ndarray[bool]` | Boolean point-in-shape mask | Array-broadcasting; read by NGSolve builder to rasterize inclusions |

---

### `Rectangle`

```python
@dataclass
class Rectangle(CrossSection):
    cx_m:     float
    cy_m:     float
    width_m:  float
    height_m: float
    kind: str = field(default="rectangle", init=False)
```

| Field | Type | Units | Meaning |
|---|---|---|---|
| `cx_m` | `float` | m | Centre x |
| `cy_m` | `float` | m | Centre y |
| `width_m` | `float` | m | Full width along x; must be > 0 |
| `height_m` | `float` | m | Full height along y; must be > 0 |

`intrinsic_symmetry()` returns `'c4v'` when `width_m == height_m` (square), else `'c2v'`.

---

### `Circle`

```python
@dataclass
class Circle(CrossSection):
    cx_m:     float
    cy_m:     float
    radius_m: float
    kind: str = field(default="circle", init=False)
```

| Field | Type | Units | Meaning |
|---|---|---|---|
| `cx_m` | `float` | m | Centre x |
| `cy_m` | `float` | m | Centre y |
| `radius_m` | `float` | m | Radius; must be > 0 |

`intrinsic_symmetry()` always returns `'c4v'` (a circle is C∞v, a superset of C4v).

---

### `Ellipse`

```python
@dataclass
class Ellipse(CrossSection):
    cx_m: float
    cy_m: float
    rx_m: float
    ry_m: float
    kind: str = field(default="ellipse", init=False)
```

| Field | Type | Units | Meaning |
|---|---|---|---|
| `cx_m` | `float` | m | Centre x |
| `cy_m` | `float` | m | Centre y |
| `rx_m` | `float` | m | Semi-axis along x; must be > 0 |
| `ry_m` | `float` | m | Semi-axis along y; must be > 0 |

`intrinsic_symmetry()` returns `'c4v'` when `rx_m == ry_m`, else `'c2v'`.

---

### `RegularPolygon`

```python
@dataclass
class RegularPolygon(CrossSection):
    cx_m:         float
    cy_m:         float
    radius_m:     float        # circumradius
    n_sides:      int
    rotation_deg: float = 0.0
    kind: str = field(default="regular_polygon", init=False)
```

| Field | Type | Default | Units | Meaning |
|---|---|---|---|---|
| `cx_m` | `float` | — | m | Centre x |
| `cy_m` | `float` | — | m | Centre y |
| `radius_m` | `float` | — | m | Circumradius; must be > 0 |
| `n_sides` | `int` | — | — | Number of sides; must be ≥ 3 |
| `rotation_deg` | `float` | `0.0` | deg | Rotation of first vertex from +x axis |

`intrinsic_symmetry()` returns `'c4v'` if `n_sides % 4 == 0`, `'c2v'` if `n_sides % 2 == 0`, else `'none'`.

Additional method:

```python
def vertices_m(self) -> np.ndarray   # shape (n_sides, 2)
```

---

### `Polygon`

```python
@dataclass
class Polygon(CrossSection):
    points_m: List[Tuple[float, float]]
    kind: str = field(default="polygon", init=False)
```

| Field | Type | Units | Meaning |
|---|---|---|---|
| `points_m` | `List[Tuple[float, float]]` | m | Ordered list of (x, y) vertex coordinates; must have ≥ 3 non-collinear vertices enclosing non-zero area |

`intrinsic_symmetry()` always returns `'none'` (arbitrary polygons are not auto-classified).

Additional method:

```python
def vertices_m(self) -> np.ndarray   # shape (N, 2)
```

---

### Centered-in-cell convenience constructors

These module-level functions place a shape at the unit-cell centre (`cell.center_m`):

```python
def centered_rectangle(cell: UnitCell, width_m: float, height_m: float) -> Rectangle

def centered_square(cell: UnitCell, side_m: float) -> Rectangle

def centered_circle(cell: UnitCell, radius_m: float) -> Circle
```

---

## Layers, inclusions, features, stack

### `Inclusion`

```python
@dataclass
class Inclusion:
    shape:    CrossSection
    material: str
    priority: int = 0          # higher priority wins where inclusions overlap
```

| Field | Type | Default | Meaning |
|---|---|---|---|
| `shape` | `CrossSection` | — | Lateral footprint of the inclusion |
| `material` | `str` | — | Material key; must be registered in `Design.materials` |
| `priority` | `int` | `0` | Tie-break for overlapping inclusions; higher value wins |

---

### `Layer`

```python
@dataclass
class Layer:
    name:                str
    thickness_m:         float
    background_material: str
    inclusions:          List[Inclusion] = field(default_factory=list)
```

| Field | Type | Default | Units | Meaning |
|---|---|---|---|---|
| `name` | `str` | — | — | Unique layer identifier within the `Stack` |
| `thickness_m` | `float` | — | m | Layer thickness; must be > 0 |
| `background_material` | `str` | — | — | Material filling the full cell where no inclusion is present |
| `inclusions` | `List[Inclusion]` | `[]` | — | Sub-cell inclusions; resolved by descending priority |

**Method:**

```python
def materials_used(self) -> List[str]
```

Returns `[background_material] + [inc.material for inc in inclusions]`. Used by `Design.__post_init__` to verify all materials are registered.

---

### `Feature`

A solid that spans an explicit z-range and may cross layer boundaries (e.g. a via or T-shaped patch stem + cap). Resolved after layers are laid down. Full builder support is forward-looking; the data model supports `Feature` now.

```python
@dataclass
class Feature:
    name:     str
    shape:    CrossSection
    material: str
    z_lo_m:   float
    z_hi_m:   float
    priority: int = 10       # features sit above layer inclusions by default
```

| Field | Type | Default | Units | Meaning |
|---|---|---|---|---|
| `name` | `str` | — | — | Unique feature identifier |
| `shape` | `CrossSection` | — | — | Lateral footprint |
| `material` | `str` | — | — | Material key |
| `z_lo_m` | `float` | — | m | Bottom of the feature; measured from stack base (z=0) |
| `z_hi_m` | `float` | — | m | Top of the feature; must satisfy `z_lo_m < z_hi_m` |
| `priority` | `int` | `10` | — | Resolves against layer inclusions; default sits above layer-level priorities |

---

### `Stack`

```python
@dataclass
class Stack:
    layers:               List[Layer]    # bottom-to-top
    superstrate_material: str            # semi-infinite medium above the stack
    substrate_material:   str            # semi-infinite medium below the stack
    features:             List[Feature] = field(default_factory=list)
```

| Field | Type | Default | Meaning |
|---|---|---|---|
| `layers` | `List[Layer]` | — | Ordered bottom-to-top; at least one layer required; names must be unique |
| `superstrate_material` | `str` | — | Semi-infinite medium above the top layer (incident side for `incidence_side='top'`) |
| `substrate_material` | `str` | — | Semi-infinite medium below the bottom layer |
| `features` | `List[Feature]` | `[]` | Optional cross-layer solids (vias, T-patches) |

**Methods:**

```python
def z_intervals(self) -> Dict[str, Tuple[float, float]]
```

Returns `{layer_name: (z_lo_m, z_hi_m)}` accumulating thickness bottom-to-top with the stack base at z = 0.

```python
def total_thickness_m(self) -> float
```

Sum of all layer thicknesses.

---

## Electrodes

### `Electrode`

```python
@dataclass
class Electrode:
    name:            str
    layer:           str                 # attached layer name
    footprint:       Footprint           # CrossSection | "x_lo"/"x_hi"/"y_lo"/"y_hi" | "full"
    role:            ElectrodeRole = "biased"
    fixed_voltage_V: float = 0.0         # used when role == "ground"
```

Type aliases defined in `electrode.py`:

```python
EdgeSelector = Literal["x_lo", "x_hi", "y_lo", "y_hi"]
ElectrodeRole = Literal["biased", "ground"]
Footprint = Union[CrossSection, str]   # CrossSection | EdgeSelector | "full"
```

| Field | Type | Default | Units | Meaning |
|---|---|---|---|---|
| `name` | `str` | — | — | Unique electrode identifier |
| `layer` | `str` | — | — | Name of the `Layer` this contact is attached to; must exist in the `Stack` |
| `footprint` | `Footprint` | — | — | Either a `CrossSection` shape, one of the edge strings (`"x_lo"`, `"x_hi"`, `"y_lo"`, `"y_hi"`), or `"full"` for the entire layer face |
| `role` | `ElectrodeRole` | `"biased"` | — | `"biased"` = voltage is swept by the pipeline; `"ground"` = fixed at `fixed_voltage_V` |
| `fixed_voltage_V` | `float` | `0.0` | V | Applied voltage when `role == "ground"` |

**Property:**

```python
@property
def is_edge(self) -> bool
```

`True` when `footprint` is one of the four edge-selector strings (not `"full"` and not a `CrossSection`). The DEVSIM builder maps edge selectors to thin strips on cell boundaries for peripheral ground contacts.

---

## Mesh & optical specs

### `Mesh2DSpec`

Stage-1 DEVSIM (x, z) mesh refinement. All lengths in metres.

```python
@dataclass
class Mesh2DSpec:
    x_spacing_edge_m:         float = 30e-9
    x_spacing_feature_edge_m: float = 1e-9
    x_spacing_feature_mid_m:  float = 2.5e-9
    coarse_ps_m:              float = 5e-10
    interface_ps_m:           float = 5e-11
    interface_zone_m:         float = 8e-10
    dc_method:                str   = "newton"
```

| Field | Default | Units | Meaning |
|---|---|---|---|
| `x_spacing_edge_m` | `30e-9` | m | Lateral spacing near cell edges (peripheral grounds) |
| `x_spacing_feature_edge_m` | `1e-9` | m | Lateral spacing near inclusion lateral edges |
| `x_spacing_feature_mid_m` | `2.5e-9` | m | Lateral spacing inside an inclusion footprint |
| `coarse_ps_m` | `5e-10` | m | 0.5 nm bulk point spacing inside layers |
| `interface_ps_m` | `5e-11` | m | 0.05 nm point spacing at semiconductor interfaces |
| `interface_zone_m` | `8e-10` | m | 0.8 nm refinement zone extent on each side of a semiconductor interface |
| `dc_method` | `"newton"` | — | DC solve method: `"newton"` (coupled, default) or `"gummel"` (decoupled outer iteration — more robust for stiff degenerate gated accumulation that diverges under coupled Newton) |

---

### `Mesh3DSpec`

Stage-3 NGSolve OCC mesh. Superstrate/substrate materials come from the `Stack`; these fields are buffer thicknesses and element sizes only.

```python
@dataclass
class Mesh3DSpec:
    pml_thk_m:            float = 400e-9
    superstrate_buffer_m: float = 300e-9
    substrate_buffer_m:   float = 100e-9
    maxh_superstrate_m:   float = 120e-9
    maxh_substrate_m:     float = 80e-9
    maxh_pml_m:           float = 200e-9
    maxh_metal_m:         float = 30e-9
    metal_skin_thk_m:     float = 0.0
    maxh_metal_skin_m:    Optional[float] = None
    maxh_metal_bulk_m:    float = 35e-9
    maxh_inclusion_m:     float = 5e-9
    maxh_background_m:    float = 30e-9
    fem_order:            int   = 2
    semi_prism_thk_m:     Optional[List[float]] = None
```

| Field | Default | Units | Meaning |
|---|---|---|---|
| `pml_thk_m` | `400e-9` | m | PML layer thickness (top and bottom) |
| `superstrate_buffer_m` | `300e-9` | m | Air/medium buffer above the stack before the top PML |
| `substrate_buffer_m` | `100e-9` | m | Air/medium buffer below the stack before the bottom PML |
| `maxh_superstrate_m` | `120e-9` | m | Max element size in the superstrate buffer |
| `maxh_substrate_m` | `80e-9` | m | Max element size in the substrate buffer |
| `maxh_pml_m` | `200e-9` | m | Max element size inside PML layers |
| `maxh_metal_m` | `30e-9` | m | Max element size in metal layers (coarse, no skin split) |
| `metal_skin_thk_m` | `0.0` | m | Skin-depth split thickness for the first/last metal film; `0.0` disables the split |
| `maxh_metal_skin_m` | `None` | m | Max element size in the skin region; `None` uses `maxh_metal_m` |
| `maxh_metal_bulk_m` | `35e-9` | m | Max element size in the bulk region of a split metal film |
| `maxh_inclusion_m` | `5e-9` | m | Max element size inside inclusion (cavity) regions |
| `maxh_background_m` | `30e-9` | m | Max element size in background (non-inclusion) cavity regions |
| `fem_order` | `2` | — | Nédélec element order for the NGSolve FEM solve |
| `semi_prism_thk_m` | `None` | m | Optional list of prismatic boundary-layer thicknesses grown into semiconductor interfaces; `None` disables |

---

### `OpticalSpec`

Incidence configuration, polarization, linear solver selection, and carrier-field lift control.

```python
@dataclass
class OpticalSpec:
    polarization:        Literal["x", "y", "p"] = "x"
    incidence_angle_deg: float = 0.0
    azimuth_deg:         float = 0.0
    incidence_side:      Literal["top", "bottom"] = "top"
    lift:                Literal["auto", "separable_xy", "extrude", "identity"] = "auto"
    ny_sym:              int   = 256
    linear_solver:       Literal["umfpack", "bddc_cg", "bddc_gmres", "ams", "hypre"] = "bddc_gmres"
    gmres_rtol:          float = 1e-6
    gmres_max_iter:      int   = 800
```

| Field | Default | Meaning |
|---|---|---|
| `polarization` | `"x"` | Incident polarization: `"x"` (E along x, normal incidence only), `"y"` (s-pol, E along y), `"p"` (p-pol, E in the x-z plane) |
| `incidence_angle_deg` | `0.0` | Polar angle θ from the surface normal; range `|θ| ≤ 60°` |
| `azimuth_deg` | `0.0` | In-plane azimuth φ (0 = x-z plane of incidence); non-zero gives conical incidence |
| `incidence_side` | `"top"` | Which semi-infinite half-space the wave is incident from |
| `lift` | `"auto"` | Carrier-field lift strategy: `"auto"` selects `SeparableXYLift` for a square centred C4v device, else `ExtrudeLift`; explicit values force a choice and are validated against `Design.device_symmetry()` |
| `ny_sym` | `256` | Number of y-samples used by the separable-xy lift |
| `linear_solver` | `"bddc_gmres"` | NGSolve linear solver: `"umfpack"` (direct, small problems), `"bddc_cg"`, `"bddc_gmres"` (BDDC preconditioned iterative), `"ams"`/`"hypre"` (HYPRE AMS, requires NGSolve built with HYPRE — see `docs/installing_hypre_windows.md`) |
| `gmres_rtol` | `1e-6` | Relative residual tolerance for GMRES solvers |
| `gmres_max_iter` | `800` | Maximum GMRES iterations |

**Validation rules enforced by `__post_init__`:**

- `polarization` must be one of `"x"`, `"y"`, `"p"`.
- `polarization="x"` is forbidden at oblique incidence (`incidence_angle_deg != 0`) — E along x is not transverse to an oblique x-z-plane wavevector. Use `"y"` (s-pol) or `"p"` (p-pol).
- `polarization="x"` is also forbidden for conical incidence (`azimuth_deg != 0`).
- `|incidence_angle_deg| > 60` raises `NotImplementedError` — the fixed-α HalfSpace PML is validated to ~1% accuracy only through 30° and degrades badly toward grazing.
- `incidence_side` must be `"top"` or `"bottom"`.
- `ny_sym` must be ≥ 4.

---

## Design

`Design` is the top-level declarative device object consumed by the pipeline and all default builders. It carries no solver state.

```python
@dataclass
class Design:
    name:        str
    unit_cell:   UnitCell
    stack:       Stack
    electrodes:  List[Electrode]
    materials:   MaterialRegistry
    mesh_2d:     Mesh2DSpec  = field(default_factory=Mesh2DSpec)
    mesh_3d:     Mesh3DSpec  = field(default_factory=Mesh3DSpec)
    optical:     OpticalSpec = field(default_factory=OpticalSpec)
    pretty_name: str = ""
```

| Field | Type | Default | Meaning |
|---|---|---|---|
| `name` | `str` | — | Internal identifier (also used as `pretty_name` if the latter is empty) |
| `unit_cell` | `UnitCell` | — | Lateral periodicity |
| `stack` | `Stack` | — | Vertical layer structure |
| `electrodes` | `List[Electrode]` | — | DEVSIM contacts; names must be unique; each must reference an existing layer |
| `materials` | `MaterialRegistry` | — | Registry of all materials referenced anywhere in the stack |
| `mesh_2d` | `Mesh2DSpec` | `Mesh2DSpec()` | Stage-1 DEVSIM mesh refinement parameters |
| `mesh_3d` | `Mesh3DSpec` | `Mesh3DSpec()` | Stage-3 NGSolve mesh parameters |
| `optical` | `OpticalSpec` | `OpticalSpec()` | Incidence and solver configuration |
| `pretty_name` | `str` | `""` | Human-readable label (falls back to `name`) |

`__post_init__` validates that every material key referenced in the stack and features is registered in `materials`, that every electrode references an existing layer, and that electrode names are unique.

**Design philosophy.** Physics role (`"metal"` / `"semiconductor"` / `"dielectric"`) is **derived** at query time via `Design.material_role()` — it is **never stored** on a layer. This keeps the data model solver-agnostic and allows a single layer to host regions of mixed role. See [[The Declarative Data Model]] for the narrative rationale.

**Helper methods:**

```python
def z_intervals(self) -> Dict[str, Tuple[float, float]]
```

Delegates to `Stack.z_intervals()`. Returns `{layer_name: (z_lo_m, z_hi_m)}` with the stack base at z = 0, accumulating thickness bottom-to-top.

```python
def material_role(self, material_name: str) -> Literal["metal", "semiconductor", "dielectric"]
```

Looks up `material_name` in `self.materials` and returns its physics role. Called by the DEVSIM and NGSolve builders to route meshing and boundary conditions. Never stored.

```python
def semiconductor_layers(self) -> List[Layer]
```

Returns every `Layer` whose background material or any inclusion material has role `"semiconductor"`. Used by the Stage-1 builder to identify where drift-diffusion equations are needed.

```python
def device_symmetry(self) -> str   # 'c4v' | 'c2v' | 'none'
```

Computes the coarse device point-group as the intersection of `unit_cell.lattice_symmetry()` with the `intrinsic_symmetry()` of every inclusion in every layer (after checking each inclusion is centred in the cell). Returns `"none"` as soon as any inclusion is off-centre. This value gates the carrier-field lift: `OpticalSpec(lift="auto")` selects `SeparableXYLift` only when `device_symmetry()` returns `"c4v"`. See [[Physics V The Drude Bridge]] for full details on the lift gate.

---

## See also

- [[The Declarative Data Model]] — narrative walkthrough of how `UnitCell`, `Stack`, `Layer`, `Inclusion`, `Electrode`, and `Design` fit together, and the design-philosophy rationale for derived roles
- [[Function Reference — Materials]] — `MaterialRegistry`, `Material`, `DrudeParams`, dispersion models
- [[Function Reference — Pipeline, Sweep, and Results]] — `run_pipeline`, `SweepSpec`, `DesignResult`, and the stage drivers that consume a `Design`
