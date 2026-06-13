# Function Reference — Analysis, Viz & I/O

Post-processing utilities that turn raw solver output into device metrics, publication-ready plots, and persistent on-disk results. This page covers four modules:

- **`dynameta.analysis`** — extract resonance positions and assemble the electro-optic device spec sheet from spectra + carrier sweeps.
- **`dynameta.viz`** — matplotlib-backed plotting helpers for spectra and 2-D field maps.
- **`dynameta.io.store`** — backend-agnostic array serialization (HDF5 or Zarr).
- **`dynameta.cache`** — content-addressed persistent cache for the optical-solver seam.

> wavelengths in nm; capacitance areal (F/m²). See [[Theory and Conventions]].

---

## Resonance analysis

### `resonance_dip`

```python
def resonance_dip(
    wavelengths_nm: Sequence[float],
    spectrum: Sequence[float],
) -> Tuple[float, float]:
```

Locate a resonance dip (minimum) in a spectrum with sub-grid accuracy. Fits a parabola to the three points surrounding the discrete minimum and returns the interpolated vertex `(dip_wavelength_nm, dip_value)`. This recovers the dip position to better than the wavelength sampling step, which matters when comparing small bias-induced resonance shifts that are a fraction of the scan spacing.

- Falls back to the discrete minimum if there are fewer than 3 points or the minimum is at an array edge.
- NaN/Inf samples (e.g. a failed solve point) are excluded before fitting; the dip is found among the finite samples only.
- Uses an exact 3-point parabola via `np.polyfit` on the raw (possibly non-uniform) abscissae; the old symmetric-step formula was only exact on a uniform grid.

**Returns** `(dip_wavelength_nm: float, dip_value: float)`.

**Example:**

```python
lam = [1250, 1300, 1350, 1400]
R   = [0.30, 0.05, 0.18, 0.40]
dip_nm, dip_val = resonance_dip(lam, R)   # ~1297 nm, ~0.04
```

---

### `resonance_shift`

```python
def resonance_shift(
    wavelengths_nm: Sequence[float],
    spectrum_ref: Sequence[float],
    spectrum_test: Sequence[float],
) -> float:
```

Spectral shift (nm) of a resonance dip between two spectra on the same wavelength grid: `dip(test) − dip(ref)`. Positive = redshift. Delegates to `resonance_dip` for both spectra.

**Returns** `float` (nm).

---

## Device metrics

### `gate_cv`

```python
def gate_cv(
    carrier_fields: Sequence,
    region: str,
    *,
    voltage_key: str,
    density_field: str = ELECTRON_DENSITY,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
```

DC gate charge Q(Vg) and differential capacitance C = dQ/dVg from a **voltage sweep** of `CarrierField` objects. No new solvers are invoked; it operates on the per-bias fields that `run_pipeline` / a `Sweep` already produces.

For an n-type accumulation gate the mirror sheet charge per unit-cell area is:

```
Q(Vg) = q * ∫ (n(z) − n_bg) dz
```

laterally averaged over x,y. `C(Vg) = dQ/dVg` is the small-signal gate capacitance (central differences, midpoint abscissae). Paired with an access/sheet resistance it sets the RC modulation bandwidth.

**Args:**
- `carrier_fields` — iterable of `CarrierField` at different gate biases (same device).
- `region` — semiconductor region key.
- `voltage_key` — electrode-name key into `CarrierField.voltages` for the gate bias.
- `density_field` — which carrier density to integrate (default `ELECTRON_DENSITY`).

**Returns** `(Vg, Q, Vmid, C)`:
- `Vg` — gate voltages (V, sorted).
- `Q` — excess sheet charge (C/m²) per bias.
- `Vmid` — midpoint voltages (V) for the capacitance.
- `C` — differential capacitance (F/m²) on midpoints (requires ≥ 2 biases).

**Note:** For a Schrödinger–Poisson carrier the hard-wall dead layer makes `Q(0)` slightly negative; only the differential `C = dQ/dVg` is physically meaningful there. A classical/DD carrier gives `Q(0) ≈ 0`.

---

### `sheet_resistance_ohm_sq`

```python
def sheet_resistance_ohm_sq(
    n_m3,
    mobility_m2Vs,
    thickness_m,
) -> np.ndarray:
```

Sheet resistance (Ω/sq) of a conductive layer: `ρ_s = 1 / (q n μ t)`.

A non-conducting layer (zero carriers, mobility, or thickness) returns `inf` rather than dividing by zero, so an undoped or frozen-carrier region does not silently propagate `inf`/`-inf` into RC bandwidth or figure-of-merit calculations downstream.

**Units:** `n_m3` in m⁻³, `mobility_m2Vs` in m²/(V·s), `thickness_m` in m. Returns Ω/sq.

---

### `lumped_rc_bandwidth`

```python
def lumped_rc_bandwidth(
    C_F_per_m2,
    sheet_resistance_ohm_sq,
    *,
    path_length_m: float,
    pad_width_m: float,
    cell_area_m2: float,
) -> Tuple[float, float, float]:
```

Intrinsic single-cell electrical RC 3-dB bandwidth of a gated modulator cell (ported from the Metasurface Modulator Stage-4 lumped model).

The gate charges through the in-plane access resistance `R_access = ρ_sheet × (path_length / pad_width)` into the per-cell capacitance `C_cell = C_per_area × cell_area`, so:

```
f_3dB = 1 / (2π R_access C_cell)
```

Pair with `gate_cv()`'s differential capacitance (which may be an array over bias) to get `f_3dB(Vg)`. The access path geometry is a modelling choice — sweep a few plausible `(path_length, pad_width)` values.

**Returns** `(R_access_ohm, C_cell_F, f_3dB_Hz)`, each broadcasting over `C_F_per_m2`. Non-positive capacitance (depletion branch) emits a `UserWarning` and returns `NaN` there.

See also [[Physics XIV Transient and Small-Signal Dynamics]].

---

### `switching_energy_per_area`

```python
def switching_energy_per_area(
    C_F_per_m2,
    voltage_swing_V: float,
) -> np.ndarray:
```

Dynamic switching energy per unit area of a capacitive gate:

```
E = 0.5 × C × V²   [J/m²]
```

Multiply by `cell_area_m2` to get joules per switching event.

---

### `modulator_figure_of_merit`

```python
def modulator_figure_of_merit(
    *,
    optical_contrast,
    contrast_lambda_nm,
    gate_C_per_area_F_m2,
    voltage_swing_V,
    sheet_resistance_ohm_sq,
    path_length_m,
    pad_width_m,
    cell_area_m2,
) -> dict:
```

Assembles the gated electro-optic modulator's **device spec sheet** by fusing its two validated halves: the optical modulation contrast (peak `|R_on − R_off|` from the FDTD/FEM sweep) and the electrical gate (areal capacitance + in-plane access geometry).

All arguments are SI. Internally calls `lumped_rc_bandwidth` and `switching_energy_per_area`.

**Returns a dict with the following keys:**

| Key | Unit | Description |
|-----|------|-------------|
| `optical_contrast` | — | Peak modulation depth `|ΔR|` (dimensionless) |
| `contrast_lambda_nm` | nm | Wavelength at which contrast was measured |
| `f_3dB_GHz` | GHz | RC 3-dB switching bandwidth |
| `switching_energy_fJ` | fJ | Per-event switching energy `0.5 C V² × A_cell` |
| `gate_C_fF` | fF | Per-cell gate capacitance |
| `R_access_ohm` | Ω | In-plane access resistance |
| `contrast_per_fJ` | fJ⁻¹ | Optical contrast per femtojoule switched (primary FOM) |

See also [[Physics I The Tunable Metasurface Modulator]] and [[Physics XIV Transient and Small-Signal Dynamics]].

---

## Visualization

> matplotlib is an **optional** dependency. All functions import it lazily and raise a clear `ImportError` with `pip install dynameta[plot]` guidance if it is absent. Every function accepts an optional `ax` (compose into an existing figure) and an optional `save` path (write PNG/PDF/SVG, headless-safe).

### `plot_spectra`

```python
def plot_spectra(
    sweep,
    metric: str = "R",
    *,
    biases: Optional[Sequence[str]] = None,
    ax=None,
    save: Optional[str] = None,
) -> Axes:
```

Plot `metric(λ)` as one line per bias. `metric` is any key in `sweep.fields` (e.g. `"R"`, `"T"`, `"A"`, `"R_flux"`). `biases` subsets the bias labels to plot; defaults to all. Returns the `Axes`.

---

### `plot_contrast`

```python
def plot_contrast(
    sweep,
    metric: str = "R",
    *,
    ref: Optional[str] = None,
    ax=None,
    save: Optional[str] = None,
) -> Axes:
```

Modulation-contrast spectrum `|metric(bias) − metric(ref)|(λ)`, one line per non-reference bias — the OFF/ON modulation depth vs wavelength. `ref` defaults to the first bias label. Returns the `Axes`.

---

### `plot_map`

```python
def plot_map(
    array2d,
    *,
    x: Optional[np.ndarray] = None,
    y: Optional[np.ndarray] = None,
    ax=None,
    save: Optional[str] = None,
    cmap: str = "viridis",
    title: str = "",
    cbar_label: str = "",
) -> Axes:
```

Generic 2-D heatmap for an ε / carrier-density / field map. `array2d` is `(ny, nx)`; `x` and `y` are axis coordinate arrays (else pixel indices are used). Uses `pcolormesh` when coordinates are supplied, `imshow` otherwise. Returns the `Axes`.

---

### `plot_sweep_summary`

```python
def plot_sweep_summary(
    sweep,
    *,
    metric: str = "R",
    ref: Optional[str] = None,
    save: Optional[str] = None,
) -> Figure:
```

Two-panel figure: the metric spectrum per bias (left) + the modulation-contrast spectrum (right). The at-a-glance view of a bias × wavelength sweep. Returns the `Figure`.

---

## I/O store

`dynameta.io.store` is the on-disk substrate shared by `SweepResults` serialization and the solver cache. The same file is portable between HDF5 and Zarr and readable by any compatible tool (xarray, h5py, zarr, MATLAB, etc.).

**Backend selection by extension:**
- `.h5` / `.hdf5` / `.he5` → HDF5 (requires `h5py`)
- `.zarr` → Zarr directory store (requires `zarr`)
- Any other extension with `fmt="auto"` raises `ValueError`; pass `fmt="hdf5"` or `fmt="zarr"` explicitly.

Complex arrays are **not** stored directly; callers split them into `<name>_real` / `<name>_imag` pairs. Metadata is serialized as a single JSON attribute `"_meta"` so attribute typing is identical across both backends.

---

### `available_formats`

```python
def available_formats() -> list:
```

Returns a list of the serialization backends available in the current environment: `'hdf5'` if `h5py` is importable, `'zarr'` if `zarr` is.

---

### `save_arrays`

```python
def save_arrays(
    path: str,
    arrays: Dict[str, np.ndarray],
    attrs: Dict[str, Any] = None,
    *,
    fmt: str = "auto",
) -> str:
```

Write `arrays` (name → real NumPy array) and the JSON-serializable `attrs` dict to `path` on the backend chosen by extension (or `fmt`). Parent directories are created automatically. Returns `path`.

For Zarr, a prior directory store at `path` is deleted and replaced on each write.

---

### `load_arrays`

```python
def load_arrays(
    path: str,
    *,
    fmt: str = "auto",
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
```

Read back `(arrays, attrs)` written by `save_arrays`. `arrays` is a `{name: np.ndarray}` dict; `attrs` is the metadata dict.

---

## Optical-solver cache

`dynameta.cache` provides a persistent, content-addressed cache for the optical-solver seam. Wrapping the inner solver means that a repeated (design, bias-ε, wavelength, end-media) solve is served from disk instead of recomputed — add a wavelength, tweak a bias, restart a notebook, and unchanged points are free.

### Cache key fingerprint

The cache key is a SHA-1 hash over:

1. **Design geometry** — `period_x_m`, `period_y_m`; per-layer `name`, `thickness_m`, `background_material`, per-inclusion `shape`/`material`/`priority`; per-feature `shape`, `material`, `z_lo_m`, `z_hi_m`; `superstrate_material`; `substrate_material`; `optical` incidence spec; `mesh_3d` config.
2. **Bias-modulated ε** — for uniform `EpsField`: packed `(real, imag)` of the scalar; for gridded: SHA-1 of the raw array bytes.
3. **Wavelength** — `lambda_m` as a packed `double`.
4. **End media** — `n_super`, `n_sub` as packed `(real, imag)` doubles.
5. **Tag** — a string namespace (e.g. solver/resolution config) to prevent collisions between different solver settings.

> **Note:** `OpticalResult.per_region_absorption` is deliberately **not cached**. It is a variable-length per-design diagnostic dict, not a scalar solver output. A cache hit returns it as `None`.

---

### `OpticalSolverCache`

```python
class OpticalSolverCache:
    def __init__(
        self,
        inner_solver,
        path: str,
        *,
        tag: str = "",
        fmt: str = "auto",
        autosave: bool = True,
        verbose: bool = False,
    ): ...
```

A drop-in `optical_solver` that memoizes `inner_solver` to a HDF5/Zarr file at `path`. Pass it directly as the `optical_solver` argument to `run_pipeline`.

- `tag` — namespaces the cache so different solver settings do not collide (e.g. `tag="fdtd_dx50nm"`).
- `autosave=True` — persists on every cache miss (cheap, crash-safe). Set `False` and call `flush()` once for a faster large sweep.
- An existing file at `path` is loaded on construction; a corrupt or foreign file is silently ignored (empty cache).

**`__call__`:**

```python
def __call__(
    self,
    design,
    geometry,
    eps_by_region,
    lambda_m,
    n_super,
    n_sub,
) -> OpticalResult:
```

Look up the cache key; return the cached `OpticalResult` on a hit, otherwise call `inner_solver`, store and (if `autosave`) persist the result.

**`flush`:**

```python
def flush(self) -> str:
```

Write the in-memory cache to disk (HDF5/Zarr). Returns `path`. Called automatically on every miss when `autosave=True`.

**`stats`:**

```python
def stats(self) -> dict:
```

Returns `{"hits": int, "misses": int, "entries": int, "hit_rate": float}` for the lifetime of this instance.

---

### `cached_optical_solver`

```python
def cached_optical_solver(
    inner_solver,
    path: str,
    **kw,
) -> OpticalSolverCache:
```

Convenience builder: wrap `inner_solver` in a persistent `OpticalSolverCache` at `path`. Keyword arguments are forwarded to `OpticalSolverCache.__init__` (`tag`, `fmt`, `autosave`, `verbose`).

**Example:**

```python
from dynameta.cache import cached_optical_solver

solver = cached_optical_solver(my_fdtd_solver, "cache/sweep.h5", tag="dx50nm")
results = run_pipeline(design, carrier_field, solver)   # misses populate cache
results2 = run_pipeline(design, carrier_field, solver)  # all hits — free
print(solver.stats())
# {'hits': 120, 'misses': 120, 'entries': 120, 'hit_rate': 0.5}
```

---

## See also

- [[Function Reference Pipeline Sweep and Results]]
- [[Physics I The Tunable Metasurface Modulator]]
