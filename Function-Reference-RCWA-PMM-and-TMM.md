# Function Reference — RCWA, PMM & TMM

This page documents the three coherent optical backends available in DynaMeta:

- **TMM oracle** (`dynameta/optics/tmm_reference.py`) — exact coherent transfer-matrix
  R/T/A for laterally-uniform layered stacks via the `tmm` library.  Fast (microseconds),
  numpy-only, no mesh.  Serves as both a direct solver (when the unit cell has no lateral
  structure) and an oracle for validating FEM/RCWA output on the uniform limit.
- **Lumenairy RCWA bridge** (`dynameta/optics/lumenairy_bridge/rcwa_backend.py`) — wraps
  Lumenairy's `RCWAStack` as a `run_pipeline`-compatible `optical_solver`.  Handles 1-D
  lamellar, 2-D patterned, rasterized-inclusion, graded, and full-tensor layers.
- **Lumenairy PMM bridge** (`dynameta/optics/lumenairy_bridge/pmm_backend.py`) — wraps
  Lumenairy's `PMMStack` (subsectional spectral-element, no Fourier-factorization floor) as
  an `optical_solver`.  Serves as the convergence referee for RCWA on hard metallic TM cells
  and as a tensor specialist for gyrotropic/slanted-LC devices.  1-D lamellar scope only.
- **Translation utilities** (`dynameta/optics/lumenairy_bridge/translate.py`) — bidirectional
  DynaMeta ↔ Lumenairy conversion of materials and stacks.

The RCWA and PMM bridges require **lumenairy ≥ 5.14.2**; importing this module (and base
DynaMeta) stays fast — Lumenairy is loaded lazily inside each function.

> exp(-iωt), Im(ε) > 0 = loss. Slabs are superstrate-first. See [[Theory and Conventions]];
> physics in [[Physics VIII RCWA PMM and TMM Backends]].

---

## TMM oracle

Source: `dynameta/optics/tmm_reference.py`

### `stack_rta`

```python
from dynameta.optics.tmm_reference import stack_rta

def stack_rta(
    n_super: complex,
    layers: Sequence[Tuple[complex, float]],
    n_sub: complex,
    lambda_m: float,
    *,
    theta_deg: float = 0.0,
    pol: str = "s",
) -> Tuple[float, float, float]:
```

Coherent TMM (R, T, A) for a super | layers | sub stack at a single wavelength.

| Argument | Units | Description |
|---|---|---|
| `n_super`, `n_sub` | — | Complex refractive indices (√ε) of the semi-infinite incidence and exit media.  `Im(n_super)` must be zero (lossless incidence). |
| `layers` | — | Ordered `[(n, thickness_m), ...]` from the superstrate side to the substrate side. |
| `lambda_m` | m | Free-space vacuum wavelength. |
| `theta_deg` | deg | Incidence angle in the superstrate.  Must be in `[0, 90)`. |
| `pol` | — | `'s'` or `'p'`. |

Returns `(R, T, A)` where `A = 1 − R − T`.  T already carries the correct
angle/index power factor (tmm handles it).

**Raises** `ValueError` if `Im(n_super) ≠ 0`, if `theta_deg ∉ [0, 90)`, or if the
energy budget is violated (`R < 0`, `T < 0`, `A < 0`, or any non-finite value — signals
an interior layer with `Im(ε) < 0`, i.e. gain, which is a sign/convention mistake under
the `exp(−iωt)` convention).

---

### `layered_rta`

```python
from dynameta.optics.tmm_reference import layered_rta

def layered_rta(
    stack,          # LayeredStack
    lambda_m,
    *,
    theta_deg: float = 0.0,
    pol: str = "s",
) -> Tuple[float, float, float]:
```

`(R, T, A)` for a `LayeredStack` of scalar slabs via coherent TMM — the graded-TMM
oracle.  Slice a graded `eps(z)` profile with `core.layered.slice_profile`, then call this.

**Raises** if `stack.is_unstructured` is `False` (laterally-structured slab → use FEM or
RCWA bridge), or on energy-budget violation.

---

### `layered_per_layer_absorption`

```python
from dynameta.optics.tmm_reference import layered_per_layer_absorption

def layered_per_layer_absorption(
    stack,          # LayeredStack
    lambda_m,
    *,
    theta_deg: float = 0.0,
    pol: str = "s",
) -> Tuple[Dict[str, float], float]:
```

Returns `(per_slab_dict, A_total)` for a `LayeredStack`.  The dict is keyed
`'slab_<i>'` (top-first index) and sums to `A_total`.  Backed by
`tmm.absorp_in_each_layer`; the two semi-infinite end entries are stripped (they are R and
T, not absorption, for a lossless incidence medium).

---

### `TmmLayeredSolver`

```python
from dynameta.optics.tmm_reference import TmmLayeredSolver

class TmmLayeredSolver:
    def solve(
        self,
        stack,          # LayeredStack
        lambda_m: float,
        optical,        # OpticalSpec
    ) -> OpticalResult: ...
```

A `LayeredStackSolver` backed by `tmm` — the first concrete implementation of the layered
seam (`LumenairyStackSolver` is the second).  Exact for unstructured/graded stacks; raises
on a laterally-structured slab.  Maps zeroth-order complex r/t to a full `OpticalResult`
including `per_region_absorption` keyed `'slab_<i>'`.

---

### `design_layer_stack`

```python
from dynameta.optics.tmm_reference import design_layer_stack

def design_layer_stack(
    design,
    lambda_m: float,
) -> Tuple[complex, List[Tuple[complex, float]], complex]:
```

Extract `(n_super, [(n, thk_m), ...], n_sub)` from a `Design` whose layers are all
laterally uniform (no inclusions).  The per-layer index is `√(ε(material, λ))` at zero
bias.  **Raises** if any layer has inclusions (laterally structured → use FEM/RCWA).

---

### `layered_stack_from_design`

```python
from dynameta.optics.tmm_reference import layered_stack_from_design

def layered_stack_from_design(
    design,
    lambda_m: float,
    *,
    eps_by_region=None,
    n_slices=None,
) -> LayeredStack:
```

Build a `LayeredStack` from a `Design`, optionally incorporating the bridge's
`eps_by_region` for carrier-modulated or effect-modulated layers.

| Argument | Description |
|---|---|
| `eps_by_region` | Dict mapping layer name → `EpsField`.  A gridded (non-uniform) `EpsField` is sliced via `slice_eps_field`; a uniform scalar `EpsField` → one slab at that value (covers PCM/LC/thermo uniform-modulation paths); a tensor `EpsField` raises (scalar TMM cannot represent anisotropy → use FEM). |
| `n_slices` | Maximum number of slices for graded z-profiles.  `None` uses the `slice_eps_field` default. |

Slabs are ordered superstrate-first (the `Stack` lists bottom → top; this function
reverses).  **Raises** on tensor `EpsField` or inclusions.

---

### `make_layered_tmm_solver`

```python
from dynameta.optics.tmm_reference import make_layered_tmm_solver

def make_layered_tmm_solver(
    *,
    n_slices=None,
) -> Callable:
```

Build an **`optical_solver`** callable for `run_pipeline(optical_solver=...)` backed by
the layered TMM.  Returns a closure with the exact seam signature:

```python
fn(design, geo, eps_by_region, lambda_m, n_super, n_sub) -> OpticalResult
```

`geo`, `n_super`, and `n_sub` are accepted for seam compatibility but are unused (the
`LayeredStack` re-derives end media from the Design's super/substrate materials at each
wavelength).  Laterally-uniform stacks only — inclusions or a laterally-structured
`eps_by_region` raise.

---

### `end_media_indices`

```python
from dynameta.optics.tmm_reference import end_media_indices

def end_media_indices(
    design,
    lambda_m: float,
) -> Tuple[complex, complex]:
```

`(n_super, n_sub)` = `√ε` of the Design's semi-infinite superstrate/substrate media at
`lambda_m`.  Uses the passive-branch square root (`Im(n) ≥ 0`).  Shared by
`run_pipeline`, both layered extractors, and all Lumenairy bridge functions; ensures the
complex-sqrt branch is chosen in exactly one place.

---

## RCWA bridge

Source: `dynameta/optics/lumenairy_bridge/rcwa_backend.py`

Requires **lumenairy ≥ 5.14.2**.  Conventions are identical on both sides
(`exp(−iωt)`, `Im(ε) ≥ 0`, metres, radians) — no sign/unit translation.

**Polarization mapping** (`OpticalSpec.polarization` → result row):

| `polarization` | Lumenairy row | Physical meaning |
|---|---|---|
| `'y'` | 1 | E_y (s-pol at φ = 0) |
| `'x'` | 0 | E_x tangential |
| `'p'` | 0 | TM; plane of incidence is x-z at φ = 0 |

`OpticalResult.R`/`T` are the total order-summed Poynting efficiencies; `r`/`t` are the
co-polarized zeroth-order complex amplitudes.  For `'p'`-pol, `r` and `t` are converted
from Lumenairy's lab-basis `E_x` Jones components to the Byrnes-tmm p-hat-basis Fresnel
amplitudes (see `_p_basis_conversion` in the source).

---

### `design_to_rcwa_stack`

```python
from dynameta.optics.lumenairy_bridge.rcwa_backend import design_to_rcwa_stack

def design_to_rcwa_stack(
    design,
    lambda_m: float,
    *,
    eps_by_region=None,
    n_orders: int = 11,
    n_orders_y: Optional[int] = None,
    n_slices: Optional[int] = None,
    cell_samples: Optional[int] = None,
    formulation: str = "laurent",
) -> Tuple[RCWAStack, List[str]]:
```

Translate a DynaMeta `Design` (+ optionally the bridge's `eps_by_region`) into a concrete
Lumenairy `RCWAStack` at one wavelength.  Returns `(stack, layer_names_top_first)` where
`layer_names_top_first` is aligned with the Lumenairy layers (graded fields contribute
several slabs per design layer) and is the key for mapping per-layer absorption back to
design layers.

**Layer dispatch order** (first match wins):

1. Gridded `EpsField` (carrier/effect-graded) → sliced `eps_cell` / `eps_tensor_cell` slabs.
2. Uniform tensor `EpsField` → tiled `eps_tensor_cell`.
3. Uniform scalar `EpsField` (effect-modulated) → `eps=scalar`.
4. Graded laterally-uniform `EpsField` → sliced uniform slabs.
5. Layer with inclusions → rasterized `eps_cell` via the validated fdtd-seam rasterizer
   (background + priority-ordered inclusion overpainting at `lambda_m`).
6. Plain material layer → `eps=material.eps(lambda_m)`.

| Argument | Default | Description |
|---|---|---|
| `n_orders` | `11` | Truncation order in x (Lumenairy doubles this to `2 n_orders + 1` harmonics). |
| `n_orders_y` | `None` | Truncation order in y; if `None`, equals `n_orders`.  Omitting triggers automatic 1-D vs 2-D detection. |
| `n_slices` | `None` | Maximum z-slices for graded fields.  `None` uses `slice_eps_field` default. |
| `cell_samples` | `None` | Minimum pixel count per axis for rasterized cells.  Defaults to `max(4 n_orders + 1, 128)` for structured layers. |
| `formulation` | ``'laurent'`` | Fourier factorization rule for patterned layers (`'laurent'` or `'li'`/`'fff'`; isotropic `eps_cell` only for `'li'`/`'fff'`). |

The stack is built **superstrate-first** (Design layers are bottom → top; this function
reverses them).  `eps_by_region` is first passed through `collapse_regions_to_layers` so
mesh-region-keyed dicts (e.g. `'ito_inpatch'`, `'grating__incl0'`) are remapped to
design-layer keys.

---

### `make_lumenairy_rcwa_solver`

```python
from dynameta.optics.lumenairy_bridge.rcwa_backend import make_lumenairy_rcwa_solver

def make_lumenairy_rcwa_solver(
    *,
    n_orders: int = 11,
    n_orders_y: Optional[int] = None,
    n_slices: Optional[int] = None,
    cell_samples: Optional[int] = None,
    absorption: bool = False,
    stabilize: bool = False,
    formulation: str = "laurent",
) -> Callable:
```

Build an **`optical_solver`** for `run_pipeline(optical_solver=...)` backed by Lumenairy
RCWA.  Returns a closure with the exact seam signature:

```python
fn(design, geo, eps_by_region, lambda_m, n_super, n_sub) -> OpticalResult
```

The returned callable also carries a `solve_sweep` fast-path attribute:

```python
fn.solve_sweep(design, geo, assemble_at, lams, n_super, n_sub) -> List[OpticalResult]
```

End media are re-derived **per wavelength** via `end_media_indices`, fixing the
band-centre freeze of the generic Lumenairy sweep path.  `geo`, `n_super`, and `n_sub`
are accepted for seam compatibility but are unused.

| Argument | Default | Description |
|---|---|---|
| `n_orders` | `11` | Truncation order in x. |
| `n_orders_y` | `None` | Truncation order in y; `None` equals `n_orders`. |
| `n_slices` | `None` | z-slices for graded fields. |
| `cell_samples` | `None` | Minimum rasterization pixels per axis. |
| `absorption` | `False` | If `True`, calls `stack.solve(retain_internal=True)` and populates `OpticalResult.per_region_absorption` (keyed by design layer name; graded-layer slabs are summed) and `A_independent`. |
| `stabilize` | `False` | Passed to `stack.solve(stabilize=...)`.  Trades speed for numerical stability on very thick or near-singular stacks. |
| `formulation` | `'laurent'` | Fourier factorization rule (`'laurent'`, `'li'`, or `'fff'`). |

---

### `LumenairyStackSolver`

```python
from dynameta.optics.lumenairy_bridge.rcwa_backend import LumenairyStackSolver

class LumenairyStackSolver:
    def __init__(
        self,
        *,
        n_orders: int = 11,
        n_orders_y: Optional[int] = None,
        stabilize: bool = False,
    ): ...

    def solve(
        self,
        stack: LayeredStack,
        lambda_m: float,
        optical,        # OpticalSpec
    ) -> OpticalResult: ...
```

A `LayeredStackSolver` backed by Lumenairy RCWA — the second concrete implementation of
the layered seam (`TmmLayeredSolver` is the first) and the first consumer of the
structured `LayeredSlab` specs (`eps_cell` / `eps_tensor_cell`).

`shapes` slabs raise `NotImplementedError` until the analytic-shape payload contract is
pinned (documented follow-on; rasterize to `eps_cell` in the meantime).

---

### `rcwa_result_to_optical_result`

```python
from dynameta.optics.lumenairy_bridge.rcwa_backend import rcwa_result_to_optical_result

def rcwa_result_to_optical_result(
    res,                                    # lumenairy RCWAResult
    row: int,
    *,
    t0: float,
    layer_names: Optional[List[str]] = None,
    absorption: bool = False,
    r_factor: complex = 1.0,
    t_factor: complex = 1.0,
) -> OpticalResult:
```

Map a Lumenairy `RCWAResult` to a DynaMeta `OpticalResult` for one incident polarization
`row` (0 = E_x, 1 = E_y).

| Argument | Description |
|---|---|
| `row` | Which incident polarization row to extract (0 or 1). |
| `t0` | `time.perf_counter()` timestamp at solve start; used to populate `OpticalResult.solve_time_s`. |
| `layer_names` | If given, used to key `per_region_absorption`; slabs of the same design layer are summed.  Required when `absorption=True`. |
| `absorption` | If `True`, calls `res.layer_absorption()` and populates `OpticalResult.per_region_absorption` and `A_independent`. |
| `r_factor`, `t_factor` | p-basis conversion factors from `_p_basis_conversion` (identity for s/x-pol; `r_factor = −1`, `t_factor = cos θ_t / cos θ_i` for p-pol). |

`R`/`T` are total order-summed efficiencies.  `r`/`t` are co-polarized zeroth-order Jones,
scaled by `r_factor`/`t_factor`.  `A = 1 − R − T`.

---

## PMM bridge

Source: `dynameta/optics/lumenairy_bridge/pmm_backend.py`

Requires **lumenairy ≥ 5.14.2**.

**Scope contract (v1, enforced loudly):** 1-D lamellar devices only — every patterned
layer's inclusions must be `Rectangle` shapes spanning the **full** y period (y-invariant
grating lines).  Rasterized (gridded structured) `EpsField`s raise — PMM segments are
analytic; use the RCWA bridge for grids.  In-plane incidence only (azimuth = 0;
`PMMStack` has no conical source — raises `NotImplementedError` if `phi ≠ 0`).

`OpticalResult.t` is `None` (PMM exposes no transmission Jones).  `R`/`T` are total
order-summed efficiencies.  `r` uses the same lab-basis → Byrnes p-hat-basis conversion
as the RCWA bridge.

---

### `layer_to_pmm_segments`

```python
from dynameta.optics.lumenairy_bridge.pmm_backend import layer_to_pmm_segments

def layer_to_pmm_segments(
    layer,
    design,
    lambda_m: float,
    period_x_m: float,
    period_y_m: float,
    *,
    bg_eps=None,
) -> List[Tuple[float, complex]]:
```

Translate a lamellar (1-D) DynaMeta layer into PMM segments `[(width_fraction, eps)]`.

Every inclusion must be a `Rectangle` spanning the full y period; inclusions are sorted
and gapped with the background permittivity.  The returned fractions sum exactly to 1.0
(normalised, as required by `PMMStack`).

| Argument | Description |
|---|---|
| `lambda_m` | m — wavelength at which inclusion material `eps` is evaluated. |
| `period_x_m`, `period_y_m` | m — unit cell periods. |
| `bg_eps` | Override background permittivity (e.g. from `eps_by_region`); if `None`, uses `design.materials.get(layer.background_material).eps(lambda_m)`. |

**Raises** `ValueError` if any inclusion is not a `Rectangle`, does not span the full y
period, extends outside `[0, period_x]`, or if inclusions overlap in x.

---

### `design_to_pmm_stack`

```python
from dynameta.optics.lumenairy_bridge.pmm_backend import design_to_pmm_stack

def design_to_pmm_stack(
    design,
    lambda_m: float,
    *,
    eps_by_region=None,
    degree: int = 16,
    n_orders: int = 21,
    n_slices: Optional[int] = None,
) -> Tuple[PMMStack, List[str]]:
```

Translate a 1-D-compatible DynaMeta `Design` into a concrete Lumenairy `PMMStack` at one
wavelength.  Returns `(stack, layer_names_top_first)`.

Same layer dispatch as the RCWA bridge, with two differences:

- Structured **gridded** `EpsField`s raise (`PMM segments are analytic`; use RCWA for grids).
- Patterned layers go through `layer_to_pmm_segments` instead of rasterization.

| Argument | Default | Description |
|---|---|---|
| `degree` | `16` | PMM polynomial degree per segment (subsectional spectral-element order). |
| `n_orders` | `21` | Number of Fourier orders retained in the PMM solve. |
| `n_slices` | `None` | z-slices for graded laterally-uniform fields. |

`t=None` is set on `PMMStack` — the bridge notes this in `OpticalResult`.

---

### `make_lumenairy_pmm_solver`

```python
from dynameta.optics.lumenairy_bridge.pmm_backend import make_lumenairy_pmm_solver

def make_lumenairy_pmm_solver(
    *,
    degree: int = 16,
    n_orders: int = 21,
    n_slices: Optional[int] = None,
    stabilize=None,
) -> Callable:
```

Build an **`optical_solver`** for `run_pipeline(optical_solver=...)` backed by Lumenairy
PMM.  Returns a closure with the same seam signature and `solve_sweep` fast-path as the
RCWA bridge.

1-D lamellar devices only; in-plane incidence only (azimuth != 0 raises
`NotImplementedError`).  `OpticalResult.t` is `None` on every result.

| Argument | Default | Description |
|---|---|---|
| `degree` | `16` | PMM polynomial degree. |
| `n_orders` | `21` | Fourier truncation order. |
| `n_slices` | `None` | z-slices for graded uniform fields. |
| `stabilize` | `None` | Passed directly to `PMMStack.solve(stabilize=...)`; `None` uses Lumenairy's default. |

The `solve_sweep` fast-path rebuilds a fresh `PMMStack` per wavelength with per-wavelength
end media (same policy as the RCWA bridge).

---

## Translation utilities

Source: `dynameta/optics/lumenairy_bridge/translate.py`

The **mapping trap** for this module: Lumenairy region media (`n_superstrate`,
`n_substrate`) are refractive **indices**, while every layer spec is a **permittivity**.
Both cases are handled explicitly here.

---

### `CallableOptical`

```python
from dynameta.optics.lumenairy_bridge.translate import CallableOptical

class CallableOptical:
    def __init__(self, eps_of_wl: Callable[[float], complex]): ...
    def eps(self, lambda_m: float, *, n_m3=None) -> complex: ...
```

`OpticalModel` adapter around a `wavelength → permittivity` callable (the Lumenairy
dispersive-spec shape).  Satisfies DynaMeta's `OpticalModel` duck type:
`eps(lambda_m, n_m3=None) → complex`.  `n_m3` is accepted for compatibility but ignored
(density-independent).

---

### `optical_model_to_lumenairy_eps`

```python
from dynameta.optics.lumenairy_bridge.translate import optical_model_to_lumenairy_eps

def optical_model_to_lumenairy_eps(
    model,
    *,
    n_m3: Optional[float] = None,
) -> Callable[[float], complex]:
```

A DynaMeta `OpticalModel` (or `Material`) as a Lumenairy dispersive spec — a
`wavelength → permittivity` callable accepted by every `RCWAStack` layer slot.

For free-carrier models (`DrudeOptical`), pass `n_m3` explicitly (raises otherwise,
same contract as `model.eps` itself).

For Lumenairy **region-index** slots (`n_superstrate` / `n_substrate`), take the square
root: `lambda wl: np.sqrt(fn(wl))` — region media are indices, not permittivities.

---

### `lumenairy_eps_to_optical_model`

```python
from dynameta.optics.lumenairy_bridge.translate import lumenairy_eps_to_optical_model

def lumenairy_eps_to_optical_model(spec) -> object:
```

A Lumenairy layer **permittivity** spec (complex scalar or `wl → eps` callable) as a
DynaMeta `OpticalModel` (`ConstantOptical` / `CallableOptical`).

A `lumenairy.Material` instance is a `wl → eps` callable (`__call__` returns `(n+ik)²`),
so it passes through the callable branch unchanged — but it raises outside its tabulated
wavelength range (no extrapolation), which the resulting model inherits.

---

### `rcwa_stack_to_design`

```python
from dynameta.optics.lumenairy_bridge.translate import rcwa_stack_to_design

def rcwa_stack_to_design(
    stack,                              # lumenairy RCWAStack
    *,
    name: str = "lumenairy_import",
    layer_names: Optional[List[str]] = None,
    polarization: str = "y",
) -> Design:
```

Translate a Lumenairy `RCWAStack` into a DynaMeta `Design`, so the same device can run
through DynaMeta's carriers, thermal, reliability, and effects axes — and back through the
RCWA bridge for optics (the round-trip is gated in
`validation/lumenairy_translate.py`).

**v1 scope: uniform (scalar or dispersive-callable) layers only.**  Patterned layers
(`'iso'`, `'tensor'`, `'shapes'` kind) raise `NotImplementedError` — a rasterized
`eps_cell` has no faithful inverse into DynaMeta's analytic `Inclusion` vocabulary.

Lumenairy stacks are built superstrate-first; DynaMeta `Stack`s are bottom-to-top — the
layer list is reversed.  `layer_names` follows the Lumenairy (top-first) order.

Identical non-dispersive layer eps values share one `Material` in the returned registry;
dispersive layers (callable `rec.data`) get one material each (callables are not
comparable).

| Argument | Default | Description |
|---|---|---|
| `name` | `'lumenairy_import'` | `Design.name` for the returned object. |
| `layer_names` | `None` | Optional list of layer names in Lumenairy (top-first) order.  Must match the stack's layer count if given. |
| `polarization` | `'y'` | `OpticalSpec.polarization` set on the returned `Design`. |

**Raises** `NotImplementedError` for patterned layers, `ValueError` if `layer_names`
length mismatches.

---

## See also

- [[Physics VIII RCWA PMM and TMM Backends]] — derivation, Fourier-factorization rules,
  PMM spectral-element formulation, boundary conditions, and cross-backend comparison.
- [[Function Reference Optical FEM and Layered Solvers]] — NGSolve FEM solver,
  `LayeredStack` data model, `OpticalResult`, `solve_fem`, `run_pipeline`.
- [[Guide Choosing an Optical Backend]] — decision tree: TMM vs RCWA vs PMM vs FEM,
  truncation-order guidelines, when to use `absorption=True`, PMM as RCWA referee.
- [[Physics XIV Transient and Small-Signal Dynamics]] — the TMM oracle as the transient
  optical engine (layered R/T/A at each bias step, small-signal modulation depth).
