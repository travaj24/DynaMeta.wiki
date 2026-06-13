# Function Reference — Optical FEM & Layered Solvers

This page documents the NGSolve finite-element Maxwell solver (Stage 3) and the
shared layered data spine that the TMM oracle and any future RCWA adapter consume.
Together they cover three source files — `dynameta/optics/solver.py`,
`dynameta/optics/ngsolve_layered.py`, `dynameta/optics/eps_assembler.py` — plus the
layered data types in `dynameta/core/layered.py` and the result type in
`dynameta/core/interfaces.py`.

> exp(-iωt), Im(ε) > 0 = loss.  Oblique incidence needs a vacuum superstrate and θ ≤ 60°.
> See [[Theory and Conventions]]; physics in [[Physics VI Optical Finite-Element Maxwell]].

---

## The FEM solver

### `solve_fem`

```python
from dynameta.optics.solver import solve_fem

def solve_fem(
    geo: OpticalGeometry,
    lambda_m: float,
    eps_cf: ng.CoefficientFunction,
    optical: OpticalSpec,
    *,
    order: int = 2,
    n_super: complex = 1.0 + 0j,
    n_sub: complex = 1.0 + 0j,
    verbose: bool = False,
    sheet_bcs: dict | None = None,
) -> OpticalResult:
```

Scattered-field HCurl solve on the periodic 3-D unit cell.  Returns an
`OpticalResult` with complex reflection `r`, reflectance `R`, transmission `t`/`T`,
and absorption diagnostics.

**Positional arguments**

| Argument | Type | Description |
|---|---|---|
| `geo` | `OpticalGeometry` | Meshed unit cell, produced by `LayeredOpticalBuilder.build()`. |
| `lambda_m` | `float` | Free-space wavelength **in metres**. Internally converted to nm (`lambda_m * NM_PER_M`). |
| `eps_cf` | `ng.CoefficientFunction` | Domain-wise permittivity CF, produced by `assemble_eps_cf`. Scalar (shape `()`) or full 3×3 tensor (shape `(3,3)`); the solver detects the rank automatically. |
| `optical` | `OpticalSpec` | Incidence/polarisation spec — `incidence_angle_deg`, `azimuth_deg`, `polarization` (`'y'` s-pol, `'p'` p-pol, `'x'` tangential-x), `linear_solver`, `gmres_rtol`, `gmres_max_iter`. See [[Function Reference Geometry]] for the full `OpticalSpec` field list. |

**Keyword arguments**

| Argument | Default | Description |
|---|---|---|
| `order` | `2` | HCurl element order (Nédélec). Order 2 is recommended; raise to 3 for high-accuracy convergence studies. |
| `n_super` | `1+0j` | Complex refractive index of the semi-infinite superstrate. **Must be real** (Im = 0) for a valid energy budget. Must equal 1 for oblique incidence (vacuum dispersion assumed). |
| `n_sub` | `1+0j` | Complex refractive index of the semi-infinite substrate. Must be real for a valid energy budget. |
| `verbose` | `False` | If `True`, prints GMRes iteration rates. |
| `sheet_bcs` | `None` | Conductive-sheet (e.g. graphene) surface-current BCs on named interior interfaces: `{"iface_z<nm>": sigma_S}` where `sigma_S` is the sheet conductivity in siemens. Applies the Robin term `−i k₀ Z₀ σ (E_tan · v_tan)` on the named boundary. Interior interface names are auto-labelled `iface_z<int(z_nm)>` by the builder for full-cell horizontal interfaces. |

**Returns** `OpticalResult` — see the next section.

**Raises**

- `NotImplementedError` if `Im(n_super) ≠ 0` (lossy incidence medium).
- `NotImplementedError` if oblique and `polarization='x'`.
- `NotImplementedError` if oblique and `n_super ≠ 1`.
- `NotImplementedError` if `incidence_side ≠ 'top'`.
- `NotImplementedError` if the substrate 0-order is at the grazing cutoff (`|kz_sub| ≈ 0`).

**Warnings emitted at runtime**

- Oblique incidence: the fixed-alpha HalfSpace z-PML is not angle-aware (~1% error
  through 30°, ~3% at 45°, energy non-conservation above ~50°).
- Iterative solver non-convergence (relative residual > 1e-3 after `gmres_max_iter` steps).
- Two-wave least-squares fit residual > 5e-2 (buffer too thin or PML leak-back).
- Unphysical R or T outside [0, 1] by more than 5e-2.
- Energy-closure mismatch: `|A − A_independent| > 5e-2`.
- `linear_solver='ams'`/`'hypre'` without `DYNAMETA_AMG_OK=1` (falls back to `bddc_gmres`).

**Linear solver options** (`optical.linear_solver`)

| Value | Description |
|---|---|
| `'bddc_gmres'` (default) | BDDC-preconditioned GMRes. Robust for most geometries. |
| `'bddc_cg'` | BDDC-preconditioned CG. Faster for symmetric (non-gyrotropic) problems. |
| `'umfpack'` | Direct sparse LU. Slow for large meshes but always converges; recommended for ENZ / lossy-metal regimes. |
| `'ams'` / `'hypre'` | HYPRE auxiliary-space-Maxwell preconditioner. Requires an NGSolve build with HYPRE and `DYNAMETA_AMG_OK=1`. Falls back to `bddc_gmres` otherwise. |

**PML** The solver uses NGSolve's `HalfSpace` z-stretch PML (`alpha=1j`) for scalar
eps, and an explicit anisotropic UPML (material tensor
`Λ = diag(s_z, s_z, 1/s_z)`, folded directly into the weak form) for tensor eps.
The UPML is required because `mesh.SetPML`'s coordinate stretch mis-handles
off-diagonal anisotropic media.

**Oblique/conical incidence formulation** The production path is `"phase_in_space"`:
the physical field `E` is solved on a quasi-periodic HCurl space with Bloch phase
`exp(+i kx Px)` on x-identifications and `exp(+i ky Py)` on y-identifications,
keyed per identification in idnr order (automatically detected and verified by
`_detect_bloch_dirs`). R/T are demodulated by `exp(−i(kx x + ky y))`.

---

## OpticalResult

```python
from dynameta.core.interfaces import OpticalResult

@dataclass
class OpticalResult:
    r:                     complex
    R:                     float
    phase_deg:             float
    solve_time_s:          float
    t:                     Optional[complex]         = None
    T:                     Optional[float]           = None
    A:                     Optional[float]           = None
    A_independent:         Optional[float]           = None
    R_flux:                Optional[float]           = None
    T_flux:                Optional[float]           = None
    per_region_absorption: Optional[Dict[str, float]] = None
```

**Field reference**

| Field | Type | Description |
|---|---|---|
| `r` | `complex` | Complex reflection amplitude (total, including the Fresnel background R₀). |
| `R` | `float` | Reflectance: `abs(r)**2`. |
| `phase_deg` | `float` | Phase of `r` in degrees: `np.degrees(np.angle(r))`. |
| `solve_time_s` | `float` | Wall-clock time for the FEM assemble + linear solve, in seconds. |
| `t` | `complex \| None` | Complex transmission amplitude. `None` when there is no substrate buffer in the geometry. |
| `T` | `float \| None` | Transmittance. Corrected for the superstrate/substrate impedance mismatch: `abs(t)**2 * Re(kz_sub) / Re(kz_super_med)`. `None` with no substrate. |
| `A` | `float \| None` | **Energy-budget closure**: `1 − R − T`. This is an identity, not an independent measurement. `None` with no substrate. |
| `A_independent` | `float \| None` | **Independently measured absorbed fraction**: the normalized volumetric loss integral `k₀ ∫ Im(ε)|E|² dV / (cos θ · cell_area)` over the physical (non-PML) domain. Compare `\|A − A_independent\|` to diagnose energy/numerics errors. `None` when the integral fails (warning emitted). |
| `R_flux` | `float \| None` | Fit-independent reflectance from the time-averaged z-Poynting flux `Sz = 0.5 Re(Ex Hy* − Ey Hx*)` of the total reconstructed field. Bypasses the up/down least-squares amplitude fit; for a clean propagating 0-order agrees with `R`. The trustworthy R for off-diagonal/gyrotropic tensor eps where the transmitted field is elliptical. `None` for the envelope formulation or a lossy cladding. |
| `T_flux` | `float \| None` | Fit-independent transmittance from the same Poynting-flux integral in the substrate buffer. `None` when `R_flux` is `None` or there is no substrate. |
| `per_region_absorption` | `dict[str, float] \| None` | Per-region absorbed-power map: `{region_name: fraction_of_incident_power}`. The same normalized loss integral as `A_independent`, restricted to each non-PML mesh material; `sum(values) == A_independent` by domain additivity. Used by the reliability (LIDT) and electro-thermal Joule-heating drivers. `None` when not computed. |

**A vs A_independent**

`A = 1 − R − T` is tautological: if the R/T extraction is wrong, `A` is wrong in
exactly the same way.  `A_independent` is a completely separate measurement of the
power dissipated in the structure (volumetric field integral).  For a lossless
cladding and a correct solve they must agree: `|A − A_independent| < ~1e-2` for
the validated test cases.  A large gap (`> 5e-2`) triggers a warning and means the
R/T extraction or the field itself is suspect.  For a lossy super/substrate
`A_independent` integrates the cladding loss too, making it only qualitative.

---

## Geometry builder

### `OpticalGeometry`

```python
from dynameta.optics.ngsolve_layered import OpticalGeometry

@dataclass
class OpticalGeometry:
    mesh:                 ng.Mesh
    z_intervals_nm:       Dict[str, Tuple[float, float]]
    period_x_nm:          float
    period_y_nm:          float
    z_super_interface_nm: float
    z_sub_interface_nm:   float
    material_by_region:   Dict[str, str]   # region name -> material name
    source_by_region:     Dict[str, str]   # semiconductor region -> carrier source region
    n_px:                 int              # number of x-periodic Bloch identifications
    n_py:                 int              # number of y-periodic Bloch identifications
```

`z_super_interface_nm` is the device/superstrate-buffer top (where the air/PML
region begins); `z_sub_interface_nm` is the bottom PML/substrate interface.
`z_intervals_nm` keys include `"pml_bot"`, `"substrate"`, the device layer region
names (including inclusion and background sub-regions), `"superstrate"`, and
`"pml_top"`.  Interior full-cell horizontal interfaces are named `"iface_z<int(z)>"`
(in nm, rounded) and are reachable as `sheet_bcs` targets.

`n_px` / `n_py` are the counts of x- and y-periodic Bloch identifications created
by the builder.  The solver's `_bloch_phase_list` maps the `ng.Periodic` phase list
(keyed per idnr) correctly to these counts via `_detect_bloch_dirs`.

### `LayeredOpticalBuilder`

```python
from dynameta.optics.ngsolve_layered import LayeredOpticalBuilder

builder = LayeredOpticalBuilder(design)
geo     = builder.build()                         # -> OpticalGeometry
regions = builder.mesh_regions()                  # -> List[str]
align   = builder.alignment()                     # -> GeometryAlignment
```

Implements the `OpticalGeometryBuilder` protocol.  Builds a 3-D OCC/NGSolve unit
cell from a `Design`:

- **Bands** (bottom to top): `pml_bot` | `substrate` (substrate buffer) | device
  layers | `superstrate` | `pml_top`.  Super/substrate materials come from the
  stack, not hardcoded.
- **Inclusions** are extruded OCC solids (rectangle → Box, circle → Cylinder,
  polygon/regular_polygon/ellipse → prism).  Inclusions are clipped to the unit
  cell and unioned with periodic translates, so boundary-spanning inclusions
  (connected grating stripes) are correctly periodic.
- **Metal skin/bulk splitting**: the first and last metal layers are split into
  `_skin` and `_bulk` sub-regions for local mesh refinement (`spec.metal_skin_thk_m`).
- **Semiconductor alignment**: full-cell semiconductor layers register
  `RegionAlignment` entries; the `alignment()` method returns a `GeometryAlignment`
  that maps each semiconductor subdomain onto its carrier source region.

**`build() -> OpticalGeometry`**
Generates the OCC geometry, runs periodic face identification (`_identify_periodic`),
names horizontal interior interfaces (`iface_z<nm>`), runs `GenerateMesh`, and
returns the assembled `OpticalGeometry`.  Memoised on `self._geo`.

**`mesh_regions() -> List[str]`**
Returns `list(geo.mesh.GetMaterials())`.  Calls `build()` lazily if needed.

**`alignment() -> GeometryAlignment`**
Returns a `GeometryAlignment` with `unit_scale=NM`, the semiconductor
`RegionAlignment` list, and a `fixed_eps_regions` dict for non-semiconductor
subdomains.

**Mesh-size heuristics** (`spec.mesh_3d` fields used)

| Region type | `spec` attribute |
|---|---|
| PML layers | `maxh_pml_m` |
| Substrate buffer | `maxh_substrate_m` |
| Superstrate buffer | `maxh_superstrate_m` |
| Metal skin (`_skin`) | `maxh_metal_skin_m` (fallback `maxh_metal_m`) |
| Metal bulk (`_bulk`) | `maxh_metal_bulk_m` |
| Inclusion / `_inpatch` | `maxh_inclusion_m` |
| Background / `_outside` | `maxh_background_m` |

---

## Permittivity assembler

### `assemble_eps_cf`

```python
from dynameta.optics.eps_assembler import assemble_eps_cf

def assemble_eps_cf(
    geo: OpticalGeometry,
    eps_by_region: Dict[str, EpsField],
) -> ng.CoefficientFunction:
```

Turns the bridge's per-region `EpsField` dict into a single domain-wise NGSolve
`CoefficientFunction` over the mesh.

- **Scalar path** (all regions isotropic): returns one domain-wise list CF keyed
  by material ordinal.  Uniform `EpsField` → `ng.CoefficientFunction(scalar)`;
  gridded → `ng.VoxelCoefficient` (axes in nm, values in `(Nz, Ny, Nx)` order).
- **Tensor path** (any region has a 3×3 eps): returns a domain-wise list of
  self-contained 3×3 matrix CFs.  Scalar regions are promoted to `scalar * I₃`.
  Off-diagonal entries below `_OFFDIAG_TOL = 1e-9 × max(|diag|)` are snapped to
  the literal integer `0` (not `0j`) to stay on the sparse matrix-CF expression
  path; genuine off-diagonal entries (magneto-optic, tilted LC) are preserved and
  handled by the UPML tensor path in the solver.

**Raises**
- `ValueError` if any mesh material has no entry in `eps_by_region` (coverage gap).
- `ValueError` if `eps_by_region` contains a key with no matching mesh material
  (stale region name / bridge–mesh naming drift).

---

## The layered spine

The types in `dynameta/core/layered.py` are the solver-agnostic representation for
Fourier-modal and TMM backends.  They are pure NumPy; no NGSolve or DEVSIM.

### `LayeredSlab`

```python
from dynameta.core.layered import LayeredSlab

@dataclass
class LayeredSlab:
    thickness_m:      float
    eps:              Optional[complex]      = None   # laterally uniform scalar
    eps_cell:         Optional[np.ndarray]   = None   # (Sx, Sy) isotropic patterned grid
    eps_tensor_cell:  Optional[np.ndarray]   = None   # (Sx, Sy, 3, 3) anisotropic patterned
    shapes:           Optional[list]         = None   # analytic-shape factorization
    eps_background:   Optional[complex]      = None   # required when shapes is set
```

Exactly one of `eps`, `eps_cell`, `eps_tensor_cell`, `shapes` must be provided;
`shapes` requires `eps_background`.  `thickness_m` must be positive.

`is_uniform` property: `True` iff `eps is not None` (a pure-TMM slab).

### `LayeredStack`

```python
from dynameta.core.layered import LayeredStack

@dataclass
class LayeredStack:
    n_super:    complex
    n_sub:      complex
    slabs:      List[LayeredSlab]   # superstrate-side slab FIRST (incidence order)
    period_x_m: float = 0.0        # 0 = laterally uniform (TMM)
    period_y_m: float = 0.0
```

`slabs` are in **incidence order**: the slab immediately below the superstrate comes
first.  `period_x_m = period_y_m = 0` signals a laterally uniform stack (exactly
solvable by TMM).

Properties:
- `is_unstructured` — `True` when every slab is laterally uniform.
- `total_thickness_m` — sum of all slab thicknesses.

### `slice_profile`

```python
from dynameta.core.layered import slice_profile

def slice_profile(
    eps_of_z,
    z_m,
    *,
    n_slices: Optional[int] = None,
) -> List[LayeredSlab]:
```

Slices a sampled scalar permittivity profile `eps(z)` into uniform `LayeredSlab`s.
The canonical z-slicer for graded layers (carrier ENZ accumulation, thermo-optic
gradient).

- `eps_of_z` — complex permittivity sampled at `z_m`; same length.
- `z_m` — monotonic z coordinates **in metres**; order from superstrate to substrate
  before calling.
- `n_slices=None` — one slab per native interval `[z[k], z[k+1]]` with eps at the
  slab midpoint (trapezoidal average).  If given, resamples to a uniform staircase
  of `n_slices` slabs over `[z[0], z[-1]]` (midpoint-sampled) for convergence
  studies.

Returns slabs in the same order as `z_m`.

### `slice_eps_field`

```python
from dynameta.core.layered import slice_eps_field

def slice_eps_field(
    eps_field,
    metres_per_unit: float,
    *,
    n_slices: Optional[int] = None,
) -> List[LayeredSlab]:
```

Slices a gridded `EpsField` (`values_zyx` shape `(Nz, Ny, Nx)` or
`(Nz, Ny, Nx, 3, 3)`, axes in the solver's native units) into `LayeredSlab`s.

- `metres_per_unit` — unit conversion factor for the EpsField axes (e.g. `1e-9` if
  axes are in nm).
- Laterally uniform fields → scalar slabs via `slice_profile`.
- Laterally structured scalar fields → one `eps_cell` slab per native z-interval
  (`(Ny, Nx)` → transposed to `(Nx, Ny)` for the RCWA convention).
- Tensor fields (`ndim==5`, last two dims `(3,3)`) → one `eps_tensor_cell` slab per
  interval (`(Nx, Ny, 3, 3)`).

Raises `ValueError` if `eps_field.is_uniform` (nothing to slice).

### `collapse_regions_to_layers`

```python
from dynameta.core.layered import collapse_regions_to_layers

def collapse_regions_to_layers(design, eps_by_region) -> dict:
```

Collapses a **mesh-region-keyed** `eps_by_region` (what the FEM bridge emits, where
one design layer may be split into `ito_inpatch` / `ito_outside*` lateral
subregions and `grating__incl0` / `grating__bg1` inclusion overlays) into a
**design-layer-keyed** dict that the TMM slicer and Lumenairy RCWA/PMM bridges
consume.

Rules:
- `__incl` overlay entries are dropped (layered rasterizers freeze inclusion eps at
  the material value — the documented contract).
- Remaining subregions of one design layer must carry identical eps content (they
  are full-cell-lifted by construction) and merge to a single entry.
- Subregions that genuinely differ (a laterally split effect modulation no layered
  extractor can represent) raise `ValueError`.
- Already layer-keyed dicts pass through as identity.
- `superstrate`, `substrate`, `pml_*`, and other unmatched keys are ignored.

Longest layer name claims a key first, preventing mis-assignment when layer names
share a prefix.

---

## Incidence and polarisation

The `OpticalSpec` fields controlling incidence — `incidence_angle_deg`,
`azimuth_deg`, `polarization`, `incidence_side` — are documented in full on
[[Function Reference Geometry]].  The short rules for the FEM path:

- `polarization='y'` — s-pol (E along y; the (−sin φ, cos φ, 0) direction for
  conical incidence).
- `polarization='p'` — p-pol (E in the plane of incidence).
- `polarization='x'` — tangential Ex; normal incidence only.
- Oblique/conical incidence requires `polarization='y'` or `'p'`; `'x'` raises.
- Guide: [[Guide Oblique and Conical Incidence]].
- Choosing between FEM, FDTD, TMM, and RCWA/PMM: [[Guide Choosing an Optical Backend]].

---

## See also

- [[Physics VI Optical Finite-Element Maxwell]] — derivation of the scattered-field
  curl-curl equation, HCurl elements, Bloch-Floquet periodicity, HalfSpace PML, and
  the BDDC+GMRes linear solve.
- [[Function Reference FDTD]] — the time-domain (FDTD) optical backend.
- [[Function Reference RCWA PMM and TMM]] — the Fourier-modal (RCWA/PMM) and
  transfer-matrix (TMM) layered backends; also consumes `LayeredStack`.
