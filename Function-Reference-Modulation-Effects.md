# Function Reference — Modulation Effects

The **EffectModel** family provides every field-driven permittivity response in DynaMeta.
An EffectModel is any object that implements

```python
def eps(self, fields: dict, lambda_m: float): ...
```

and returns either a scalar (or scalar grid) or a `(..., 3, 3)` tensor permittivity.
The `fields` dict is the **field bundle**: a runtime snapshot of every physical quantity on the spatial
grid, passed down from the optics bridge.  Effects compose via `ComposedEffect` / `DeltaEffect` so that
a single region can carry a background Drude response, a thermo-optic shift, and a Pockels
birefringence simultaneously.

> **Convention.** `exp(-iωt)`, `Im(ε) > 0` = loss.
> Fields: `E` in V/m, `T` in K, densities in m⁻³.
> See [[Theory and Conventions]]; underlying physics in [[Physics IX Modulation Mechanisms]].

---

## The interface and composition

### `EffectModel` protocol

```python
@runtime_checkable
class EffectModel(Protocol):
    def eps(self, fields: dict, lambda_m: float): ...
    # returns scalar (...,) OR tensor (..., 3, 3)
```

Any dataclass that provides `eps(fields, lambda_m)` satisfies this protocol at runtime.  The
return type may be scalar (isotropic) or `(..., 3, 3)` (anisotropic); the composition helpers
promote scalars automatically.

---

### `OpticalModelEffect`

```python
@dataclass
class OpticalModelEffect:
    optical: object   # any object exposing eps(lambda_m, *, n_m3=None)
```

Adapts a legacy scalar `OpticalModel` (Drude, Constant, Tabulated) to the field-bundle interface.
Reads `fields.get('n')` and forwards it to `optical.eps(lambda_m, n_m3=...)`.  This is the default
response for every region until a richer EffectModel is attached.

| Field read | Notes |
|---|---|
| `n` (optional) | carrier density m⁻³; `None` → density-independent model |

Returns: scalar.

---

### `as_tensor(eps)`

```python
def as_tensor(eps):
    ...
```

Promotes a scalar eps (or scalar grid `(...)`) to an isotropic `(..., 3, 3)` tensor `eps * I`.
A value already shaped `(..., 3, 3)` is returned unchanged.  Backend-agnostic (numpy / cupy / JAX).

---

### `ComposedEffect`

```python
@dataclass
class ComposedEffect:
    background: EffectModel
    deltas: List[EffectModel]
```

Computes `eps = as_tensor(background.eps) + sum(as_tensor(d.eps) for d in deltas)`.
All contributions are promoted to `(..., 3, 3)` before summing so a scalar background and tensor
deltas add consistently.

**Important:** every entry in `deltas` must be a **true delta-eps model** — one that returns ~0 at
zero drive.  The bundled field-effect dataclasses (`PockelsEffect`, `KerrEffect`,
`ThermoOpticModel`, …) each return the **full** permittivity (their own background + the
field-induced shift), so composing them directly would add a background once per model (double-
counting).  Wrap each such model in `DeltaEffect` before adding it to `deltas`.

After assembly the method performs a passivity check on NumPy arrays: if any imaginary eigenvalue
of the composed tensor is negative (gain) a `RuntimeWarning` is emitted at the constitutive seam
rather than allowing it to surface three layers down at the FEM energy tripwire.

---

### `DeltaEffect`

```python
@dataclass
class DeltaEffect:
    effect: EffectModel
    baseline_fields: dict
```

Converts an absolute-eps `EffectModel` into a delta-eps contribution:

```
delta_eps(fields) = as_tensor(effect.eps(fields)) - as_tensor(effect.eps(baseline_fields))
```

Use `baseline_fields` as the zero-drive reference for that specific effect, e.g.
`{'E': np.zeros(3)}` for Pockels/Kerr, `{'T': T_ref}` for a thermo-optic model.

Returns: `(..., 3, 3)` tensor (the shift only; zero at zero drive by construction).

---

### `kramers_kronig_dn(e_grid_J, dalpha_per_m)`

```python
def kramers_kronig_dn(e_grid_J: np.ndarray, dalpha_per_m: np.ndarray) -> np.ndarray:
```

Refractive-index change dn(E) from an absorption-change spectrum Δα(E) via the one-sided
Kramers–Kronig relation:

```
dn(E) = (ℏc/π) P ∫₀^∞ Δα(E') / (E'² − E²) dE'
```

Evaluated at every grid point by the Maclaurin (alternate-point) method on a **uniform** grid;
the principal value is approximated by summing only grid points of opposite parity to the
evaluation index (O(h²), no explicit pole handling).

| Parameter | Type | Units |
|---|---|---|
| `e_grid_J` | 1-D `ndarray`, uniform | J (photon energy) |
| `dalpha_per_m` | 1-D `ndarray`, same shape | m⁻¹ |

Returns: `ndarray` dn (dimensionless), same shape.  Pure NumPy; not JAX-traceable.

Used internally by `ElectroAbsorptionModel` and `BursteinMossEdge`.  See [[Physics IX Modulation
Mechanisms]] for the KK sign convention and grid-coverage requirements.

---

## Electro-optic

### `PockelsEffect`

Linear (first-order) electro-optic response in the impermeability representation.

```python
@dataclass
class PockelsEffect:
    eps_bg: np.ndarray   # (3,3) zero-field permittivity
    r_voigt: np.ndarray  # (6,3) electro-optic tensor [m/V]
```

The impermeability **B** = ε⁻¹ shifts linearly with the applied field, `dB_I = Σ_k r_Ik E_k`
(Voigt index I = 0…5, k = x, y, z), so

```
ε(E) = (B₀ + dB)⁻¹,   B₀ = ε_bg⁻¹
```

At `E = 0` (or `r_voigt = 0`) the model returns `eps_bg` exactly.  Crystal principal axes are
assumed aligned with the lab x, y, z.  Backend-agnostic; dispatches on the runtime backend of
`fields['E']`.

| Field | Type | Default | Units |
|---|---|---|---|
| `eps_bg` | `(3,3)` complex array | — | dimensionless |
| `r_voigt` | `(6,3)` real array | — | m/V |

| Bundle key read | Notes |
|---|---|
| `E` | required; `(3,)` uniform or `(..., 3)` grid |

Returns: `(..., 3, 3)` tensor.

See [[Physics IX Modulation Mechanisms]] §Pockels effect.

---

### `KerrEffect`

Quadratic (DC-Kerr) electro-optic response, isotropic scalar approximation.

```python
@dataclass
class KerrEffect:
    eps_bg: np.ndarray   # (3,3) zero-field permittivity
    s_kerr: float        # scalar quadratic EO coefficient [m^2/V^2]
```

The impermeability shifts as `dB = s_kerr |E|² I`, so

```
ε(E) = (ε_bg⁻¹ + s_kerr |E|² I)⁻¹
```

A full Kerr uses the rank-4 s_ijkl tensor; this isotropic form is the common scalar-Kerr
approximation, adequate for centrosymmetric media without an in-plane preferred axis.
At `E = 0` or `s_kerr = 0` the model returns `eps_bg` exactly.  Backend-agnostic.

| Field | Type | Default | Units |
|---|---|---|---|
| `eps_bg` | `(3,3)` complex array | — | dimensionless |
| `s_kerr` | `float` | — | m²/V² |

| Bundle key read | Notes |
|---|---|
| `E` | required |

Returns: `(..., 3, 3)` tensor.

See [[Physics IX Modulation Mechanisms]] §Kerr effect.

---

### `FranzKeldyshEffect`

Simplified phenomenological Franz-Keldysh electro-absorption model.

```python
@dataclass
class FranzKeldyshEffect:
    eps_bg: complex      # zero-field scalar permittivity
    beta: float          # electro-absorption coefficient, Im(eps) per (V/m)
```

The applied field opens a sub-bandgap absorption that grows linearly with `|E|`:

```
ε(E) = ε_bg + i β |E|
```

A rigorous FK model uses the Airy-function below-gap absorption plus its Kramers–Kronig Re(ε)
shift; this captures the field-on → loss-up trend for a first electro-absorption modulator and
reduces to `eps_bg` at `E = 0`.

| Field | Type | Default | Units |
|---|---|---|---|
| `eps_bg` | `complex` | — | dimensionless |
| `beta` | `float` | — | (ε units) / (V/m) |

| Bundle key read | Notes |
|---|---|
| `E` | required |

Returns: scalar `(...)`.

See [[Physics IX Modulation Mechanisms]] §Franz-Keldysh effect.

---

## Electro-absorption / quantum

### `ElectroAbsorptionModel`

Full QCSE / MQW electro-absorption model reading a `QuantumWell`-like Stark driver.

```python
@dataclass
class ElectroAbsorptionModel:
    qw: object                          # QuantumWell-like: .solve(F) -> StarkState
    eps_bg: complex                     # zero-field permittivity at the operating wavelength
    alpha0_per_m: float                 # zero-field peak excitonic absorption [1/m]
    broadening_J: float                 # exciton-line Gaussian sigma [J]
    e_grid_J: tuple                     # (E_lo_J, E_hi_J, N) photon-energy KK grid
    field_axis: int = 2                 # component of fields['E'] taken as the well field (z by default)
    continuum_alpha0_per_m: float = 0.0 # Elliott band-to-band continuum step strength (0 → off)
    continuum_binding_J: float = 0.0    # 2-D exciton binding = continuum onset above E_T (0 → off)
    lineshape: str = "gaussian"         # "gaussian" | "voigt"
    Gamma0_J: float = 0.0               # Lorentzian HWHM [J] (voigt only)
    Gamma_F_func: object = None         # F [V/m] -> additional Lorentzian HWHM [J] (voigt only)
    bgr_coeff_J_m: float = 0.0          # bandgap-renormalization coefficient [J·m]; 0 → off
    screening_density_m3: float = 0.0   # static exciton screening density [m⁻³]; 0 → off
    exciton_binding_J: float = 0.0      # E_b0 [J]; required > 0 when screening is on
    screening_exponent: float = 1.0     # f ~ E_b^p (2-D: 1, 3-D: 1.5)
    mott_density_m3: float = 0.0        # Mott transition density [m⁻³]; 0 → no cutoff
```

Builds a Gaussian (or Voigt) excitonic absorption edge at the field-redshifted transition energy
`E_T(F)` and reduced e-h overlap, forms the differential `Δα = α(F) − α(0)` on a photon-energy
grid, and returns a complex scalar permittivity via the Kramers–Kronig transform:

```
kappa(F) = max(kappa_bg + Δα ℏc / (2 E_ph), 0)   (passivity floor)
n(F)     = n_bg + dn_KK
ε        = (n + i kappa)²
```

**Grid coverage requirement:** `e_grid_J` must span at least `6 × broadening_J` beyond both
`E_T(0)` and `E_T(F)` on each side, and must contain the probe photon energy `hc/lambda_m`.
When the Elliott continuum is on, the grid must also reach `E_T + continuum_binding_J + 6σ`.

**Simplified model caveats:**

- Returns a **scalar** eps even when `fields['E']` is a spatial grid (the QCSE is solved at the
  peak `|E_z|` over the bundle; do not compose it where a pointwise grid is required).
- Only the `field_axis` component of `fields['E']` drives the QCSE; a purely transverse field
  produces no modulation and triggers a `RuntimeWarning`.
- NumPy-only (wraps scipy eigensolver + `np.interp`); JAX-traced `E` fields raise `TypeError`.

**R18 many-body corrections** (all default off, byte-identical at default values):

| Parameter | Physics |
|---|---|
| `bgr_coeff_J_m` | Bandgap renormalization: `dE_BGR = −C n^(1/3)` (edge redshift) |
| `screening_density_m3` + `exciton_binding_J` | Static exciton screening: `E_b(n) = E_b0 / (1 + n/n_s)`; weaker binding blueshifts and bleaches the line |
| `screening_exponent` | `f ~ E_b^p` (2-D: p = 1; 3-D: p = 1.5) |
| `mott_density_m3` | Line amplitude forced to 0 at `n ≥ n_Mott` (exciton unbinds) |

**R17 Voigt lineshape:** set `lineshape="voigt"` for lifetime-broadened lines; `Gamma0_J` sets
the homogeneous Lorentzian HWHM; `Gamma_F_func(F)` adds field-ionization broadening.  The Voigt
is area-conserving (unit-peak at `Gamma = 0`), so `alpha0_per_m` retains its peak-absorption
meaning at all broadening values.

| Bundle key read | Notes |
|---|---|
| `E` | required; peak `|E[field_axis]|` over grid used |
| `n` | optional; peak density for R18 corrections |

Returns: complex scalar.

Extra method:

```python
def delta_alpha_per_m(self, fields: dict, lambda_m: float) -> float:
```

Returns `Δα = α(F) − α(0)` [m⁻¹] at the probe photon energy — the EAM extinction signal.

See [[Physics IV Quantum Carrier Models]] and [[Physics IX Modulation Mechanisms]] §QCSE.

---

### `BursteinMossEdge`

Carrier-density-dependent interband absorption edge (Burstein–Moss blueshift + bandgap
renormalization) for degenerate semiconductors such as ITO.

```python
@dataclass
class BursteinMossEdge:
    eps_inf: float
    Eg0_J: float                  # undoped optical gap [J]
    m_vc_kg: float                # reduced joint conduction-valence mass [kg]
    alpha_edge: float             # dimensionless interband edge amplitude (O(1))
    bgr_coeff_J_m: float = 0.0    # renormalization coefficient C: dE_BGR = C n^(1/3) [J·m]; 0 → off
    tauc_exponent: float = 0.5    # 0.5 = direct-allowed sqrt(E−Eg) edge
    e_grid_J: tuple = None        # (E_lo, E_hi, N) KK grid override; None → auto
    enabled: bool = True          # master off-switch: False → eps_inf everywhere (delta 0)
```

Computes the doping-shifted optical gap:

```
E_g_opt(n) = E_g0 − C n^(1/3)  +  (ℏ²/2)(1/m_vc)(3π²n)^(2/3)
              \___ BGR ___/          \________ BM blueshift ________/
```

Builds a Tauc/parabolic Im(ε) edge above `E_g_opt(n)` and its Kramers–Kronig Re(ε) partner;
returns `ε = (√ε_∞ + dn + i κ)²`.

This model is a **pure interband delta** intended to be composed through `DeltaEffect` on top of a
bare Drude background:

```python
ComposedEffect(
    background=OpticalModelEffect(DrudeOptical(...)),
    deltas=[DeltaEffect(BursteinMossEdge(eps_inf=<same_eps_inf>, ...), {"n": n_ref})],
)
```

Only the doping-induced change relative to `n_ref` survives (no `eps_inf` double-count).  Set
`n_ref = n_bg` (the doping at which the Drude `eps_inf` was fitted).

Helper methods:

```python
def gap_shift_J(self, n_m3) -> ndarray:
    """Burstein-Moss blueshift dE_BM(n) [J]."""

def optical_gap_J(self, n_m3) -> ndarray:
    """Doping-shifted optical gap Eg_opt(n) [J]."""
```

| Bundle key read | Notes |
|---|---|
| `n` | required; carrier density m⁻³ |

Returns: scalar grid `(...)` (complex).  NumPy-only; JAX-traced `n` raises `TypeError`.

See [[Physics IX Modulation Mechanisms]] §Burstein-Moss and [[Physics IV Quantum Carrier Models]].

---

### `IntersubbandEffect`

Diagonal-anisotropic permittivity from a `SubbandResult`, combining an in-plane intraband Drude
with a growth-axis (z) intersubband Lorentz sum.

```python
@dataclass
class IntersubbandEffect:
    eps_inf: float
    m_opt_kg: float           # sub-band-averaged Kane optical mass (intraband Drude only)
    gamma_intra_rad_s: float  # intraband (Drude) damping [rad/s]
    gamma_inter_rad_s: float  # intersubband dephasing (scalar) [rad/s]
    occ_floor_m2: float = 0.0 # min sheet density to count a sub-band as occupied [m⁻²]
```

The permittivity tensor is:

```
ε_xx = ε_yy = ε_inf − ω_p² / (ω² + iω γ_intra)                 (intraband Drude)
ε_zz = ε_xx + Σ_{i<j}  S_ij / (ε₀ (ω_ij² − ω² − iω γ_inter))   (+ ISB Lorentz sum)
```

where `S_ij = N_ij q² |z_ij|² (2 ω_ij)/ℏ` and `z_ij = ⟨ψ_i|z|ψ_j⟩`.  The free mass cancels
exactly in `S_ij` (the TRK f-sum rule); `m_opt_kg` enters only the intraband term.  Inverted
population in any pair (`n_s[i] < n_s[j]`) clamps `N_ij` to 0 with a warning.

Reduces to a scalar Drude × I when fewer than two sub-bands are occupied.

| Bundle key read | Notes |
|---|---|
| `subband` | required; a `SubbandResult` with `energies_J`, `psi`, `z_m`, `sheet_density_m2` |

Returns: `(3, 3)` tensor (uniform slab response; z-graded eps_zz is a documented follow-on).
Pure NumPy.

See [[Physics IV Quantum Carrier Models]] §Intersubband transitions and [[Physics IX Modulation
Mechanisms]].

---

### `StarkState`

Result dataclass returned by `QuantumWell.solve(F)`.

```python
@dataclass
class StarkState:
    field_V_per_m: float    # applied field [V/m]
    E_e1_J: float           # electron ground confinement energy (above E_c) [J]
    E_hh1_J: float          # heavy-hole ground confinement energy (below E_v, into the gap) [J]
    E_transition_J: float   # E_g + E_e1 + E_hh1 − E_exciton [J]
    overlap: float          # |⟨ψ_e|ψ_hh⟩|² in [0, 1] (oscillator-strength factor)
    z_m: np.ndarray         # interior z nodes
    psi_e: np.ndarray       # electron ground envelope (interior, normalised)
    psi_h: np.ndarray       # hole ground envelope (interior, normalised)
    ionized: bool = False   # True if a carrier field-ionized (in-well prob < 0.5)
    p_in_min: float = 1.0   # smaller of the two carriers' in-well probabilities
```

When `ionized=True` a `RuntimeWarning` was already emitted by `solve()`; `E_transition_J` and
`overlap` are Dirichlet-box artifacts (n_pad-dependent) and should not be used.

---

### `QuantumWell`

Finite square quantum-well Stark driver for `ElectroAbsorptionModel`.

```python
@dataclass
class QuantumWell:
    well_width_m: float
    barrier_e_J: float           # conduction-band offset (electron barrier height) [J]
    barrier_h_J: float           # valence-band offset (heavy-hole barrier height) [J]
    m_e_kg: float                # electron effective mass [kg]
    m_h_kg: float                # heavy-hole effective mass [kg]
    E_g_J: float                 # well-material bandgap [J]
    exciton_binding_J: float = 0.0
    n_pad: float = 2.5           # barrier padding each side, in well widths
    nz: int = 1501               # number of grid nodes
    n_solve: int = 40            # eigenstates scanned for in-well ground
```

Key method:

```python
def solve(self, field_V_per_m: float) -> StarkState:
```

Solves the electron + heavy-hole ground subbands under a perpendicular field F using the
BenDaniel–Duke Schrödinger kernel with in-well localisation picker; results are cached by field
value.  The field tilt is `+qFz` for the electron PE and `−qFz` for the hole envelope (opposite-
wall displacement).  The interband transition energy is validated against the analytic infinite-well
second-order Stark coefficient `INFINITE_WELL_STARK_BETA ≈ 2.1944e−3`.

```python
def transition_energy_J(self, field_V_per_m: float) -> float:
    """E_T(F) [J] — the QCSE-redshifted absorption edge."""
```

See [[Physics IV Quantum Carrier Models]] §QuantumWell and [[Physics IX Modulation Mechanisms]].

---

### `MultiQuantumWell`

Extension of `QuantumWell` for an N-well stack.

```python
@dataclass
class MultiQuantumWell(QuantumWell):
    n_wells: int = 1
    barrier_width_m: float = 0.0
```

Identical `solve(F)` interface; the BenDaniel–Duke solver runs on the full N-well potential.
Thick barriers → uncoupled stack (ground ≈ single-well E₁); thin barriers → coupled miniband.
Reduces exactly to `QuantumWell` when `n_wells == 1`.

**Strong-tilt warning:** at high fields the electron and hole may localise in different wells
(spatially indirect exciton); `solve()` emits a `RuntimeWarning` and the returned overlap is a
multi-well artefact.  Model a single `QuantumWell` at the local field in that regime.

---

## Thermo-optic

### `ThermoOpticModel`

Isotropic scalar thermo-optic response.

```python
@dataclass
class ThermoOpticModel:
    eps_ref: complex     # permittivity at T_ref
    dn_dT: float         # dn/dT [1/K]
    T_ref: float = 300.0 # reference temperature [K]
```

```
ε(T) = (n_ref + dn/dT × (T − T_ref))²,   n_ref = √ε_ref
```

At `T = T_ref` (or `dn_dT = 0`) the model returns `eps_ref` exactly.  Backend-agnostic in `T`.

| Bundle key read | Notes |
|---|---|
| `T` | required; scalar or grid [K] |

Returns: scalar `(...)`.

See [[Physics IX Modulation Mechanisms]] §Thermo-optic effect.

---

### `AnisotropicThermoOpticModel`

Principal-axis (diagonal) thermo-optic tensor for birefringent heaters with axis-dependent dn/dT.

```python
@dataclass
class AnisotropicThermoOpticModel:
    eps_ref_diag: tuple   # (eps_xx, eps_yy, eps_zz) at T_ref
    dn_dT_diag: tuple     # (dn/dT_x, dn/dT_y, dn/dT_z) [1/K]
    T_ref: float = 300.0
```

Returns the diagonal permittivity tensor:

```
ε = diag( (n_i + dn/dT_i (T − T_ref))²  ),   i = x, y, z
```

Reduces exactly to `ThermoOpticModel × I` when all three axes are equal.  A tilted principal
frame (off-diagonal ε) flows correctly through the FEM's explicit UPML solver (validated by
`validation/lc_tilted_fem.py`).  Backend-agnostic in `T`; builds trailing `(..., 3, 3)` axes so
a gridded `T` of shape `(...)` yields `(..., 3, 3)`.

| Bundle key read | Notes |
|---|---|
| `T` | required |

Returns: `(..., 3, 3)` diagonal tensor.

---

## Magneto-optic

### `MagnetoOpticModel`

Gyrotropic permittivity for the polar Faraday geometry (magnetisation along z).

```python
@dataclass
class MagnetoOpticModel:
    eps_r: float   # base isotropic permittivity
    g: float       # gyration (off-diagonal magneto-optic coupling)
```

```
ε = [[ ε_r,   ig,   0  ],
     [ −ig,  ε_r,   0  ],
     [  0,    0,   ε_r ]]
```

The two normal modes for z-propagation are circular polarisations with indices
`n_± = √(ε_r ± g)`, so the Faraday rotation angle over thickness L is
`θ_F = (π L / λ) Re(n₊ − n₋)`.

Reads `fields.get('magnetization', 1.0)` ∈ [−1, 1] to scale g (sign = magnetisation direction).
Reduces exactly to the isotropic `ε_r I` when `g` (or `magnetization`) is 0.

For real `ε_r` and real `g` the tensor is Hermitian → lossless (validated against an analytic
circular-eigenmode Faraday-rotation reference in `validation/magneto_optic_faraday.py`).

The gyrotropic tensor has nonzero imaginary off-diagonal entries; the FEM off-diagonal solve is
supported end-to-end via the explicit UPML in `solver.solve_fem` (see source docstring for
history).

| Bundle key read | Notes |
|---|---|
| `magnetization` | optional scalar or `(...)` grid in [−1, 1]; default 1.0 |

Returns: `(..., 3, 3)` tensor.

See [[Physics XI Liquid-Crystal and Magnetization Dynamics]] §Faraday effect and [[Physics IX
Modulation Mechanisms]].

---

### `VectorMagnetoOpticModel`

Full-vector gyrotropic permittivity; the magnetisation may point in any direction.

```python
@dataclass
class VectorMagnetoOpticModel:
    eps_r: float   # base isotropic permittivity
    g_s: float     # gyration magnitude
```

With the gyration vector **g** = g_s **m**:

```
ε_ij = ε_r δ_ij + i ε_ijk g_k
=>  [[ ε_r,  +igz,  −igy],
     [ −igz,  ε_r,  +igx],
     [ +igy,  −igx,  ε_r]]
```

Hermitian (lossless) for real g_s and real **m**.  Rotation-equivariant: `ε(R m) = R ε(m) Rᵀ`.
Reduces exactly to `MagnetoOpticModel(eps_r, g_s)` at `magnetization = 1` when **m** = ẑ.

Reads `fields['m_vector']`: a unit 3-vector or `(..., 3)` per-point direction field (e.g. the R11
LLG trajectory `m(t)` or a domain pattern); builds trailing `(..., 3, 3)` axes.

| Bundle key read | Notes |
|---|---|
| `m_vector` | required; unit `(3,)` or `(..., 3)` |

Returns: `(..., 3, 3)` tensor.

See [[Physics XI Liquid-Crystal and Magnetization Dynamics]] §LLG dynamics and [[Physics IX
Modulation Mechanisms]].

---

## Reconfigurable

### `PCMModel`

Phase-change-material EffectModel (GST, Sb₂S₃, VO₂ two-endpoint blend).

```python
@dataclass
class PCMModel:
    eps_amorphous: complex
    eps_crystalline: complex
```

Blends the two endpoint permittivities via the **Bruggeman effective-medium approximation**:

```
f (ε_c − ε)/(ε_c + 2ε) + (1 − f)(ε_a − ε)/(ε_a + 2ε) = 0
=> 2ε² − b ε − ε_a ε_c = 0,   b = ε_c(3f − 1) + ε_a(2 − 3f)
```

Takes the **passive branch** (Im(ε) ≥ 0 for `exp(-iωt)`).  Exact end states: at `f = 0`, ε → ε_a;
at `f = 1`, ε → ε_c.  JAX-traceable (`f` may be a JAX scalar).

**Note on the state source:** `f` here is a generic two-endpoint mixing fraction.  For GST/Sb₂S₃
it is the JMAK crystalline fraction from `carriers.switching.PCMSwitching`, but VO₂'s
insulator-to-metal transition uses different kinetics; only the optical blend is shared.

| Bundle key read | Notes |
|---|---|
| `crystalline_fraction` | optional scalar in [0, 1]; default 0 (fully amorphous) |

Returns: scalar.

---

### `LiquidCrystalModel`

Uniaxial LC permittivity tensor driven by a director tilt angle.

```python
@dataclass
class LiquidCrystalModel:
    n_o: float   # ordinary refractive index
    n_e: float   # extraordinary refractive index
```

A director tilt angle θ (from the plate plane, rotating in the x-z plane) sets the optic axis
**n̂** = (cos θ, 0, sin θ) and the uniaxial permittivity:

```
ε = n_o² I + (n_e² − n_o²) (n̂ ⊗ n̂)
```

At θ = 0 the extraordinary axis is x (`ε_xx = n_e²`, `ε_yy = ε_zz = n_o²`); at θ = π/2 it is z.
Reduces exactly to `n_o² I` when `n_e = n_o`.

Both principal orientations (planar, homeotropic) and intermediate tilts (off-diagonal ε_xz) flow
correctly through the FEM's explicit UPML solver (validated by `validation/lc_tilted_fem.py`).

**Director source:** `director_angle_rad` is the tilt measured from the plate plane (0 = planar,
π/2 = homeotropic along z).  Compute it from an applied voltage using
`carriers.lc_director.director_profile` / `director_profile_bvp` (two-constant K₁₁/K₃₃, flexo,
Poisson voltage division), or from transient switching with
`carriers.lc_dynamics.LCDynamics` (Erickson–Leslie), then bridge with
`carriers.lc_director.director_to_extra_fields` into the optics field bundle.

| Bundle key read | Notes |
|---|---|
| `director_angle_rad` | optional scalar or `(...)` grid [rad]; default 0 (planar) |

Returns: `(..., 3, 3)` tensor (complex, Im = 0 for lossless LC).

See [[Physics XI Liquid-Crystal and Magnetization Dynamics]] §Freedericksz transition and director
dynamics, and [[Physics IX Modulation Mechanisms]].

---

## Graphene

The graphene module (`dynameta.core.graphene`) provides a 2-D surface-conductivity model rather
than a volume permittivity; a graphene sheet enters Maxwell as a surface-current boundary
condition.

Convention: `exp(-iωt)`, Re(σ) > 0 (passive).  SI units (E_F in J, λ in m, σ in S, τ in s).
All three functions are pure NumPy and do not require the FEM or carrier drivers.

---

### `graphene_sigma`

```python
def graphene_sigma(
    E_F_J,
    lambda_m,
    *,
    tau_s: float = 1.0e-13,
    T_K: float = 300.0,
) -> complex:
```

Complex sheet conductivity σ(E_F, ω) [S] using the finite-temperature Kubo formula
(Falkovsky 2007): intraband Drude + interband universal conductivity σ₀ = e²/(4ℏ).

```
σ_intra = i e² W / (π ℏ² (ω + i/τ))
          W = |E_F| + 2kT ln(1 + exp(−|E_F|/kT))

Re(σ_inter) = σ₀ sinh(ℏω/2kT) / (cosh(E_F/kT) + cosh(ℏω/2kT))
```

The interband term is Pauli-blocked once `2|E_F| > ℏω` (the sheet bleaches to near-transparency
— the gate-tuned graphene electro-absorption modulator).

Backend-agnostic in `E_F_J`: dispatching on the gate-tunable knob keeps σ inside a JAX trace, so
`dσ/dE_F` is available for inverse design.  `lambda_m`, `tau_s`, `T_K` are fixed scalars.

| Parameter | Type | Default | Units |
|---|---|---|---|
| `E_F_J` | scalar or array | — | J (Fermi level from Dirac point) |
| `lambda_m` | `float` | — | m |
| `tau_s` | `float` | `1e-13` | s |
| `T_K` | `float` | `300.0` | K |

Returns: complex scalar or array (same shape as `E_F_J`).

---

### `sheet_rt`

```python
def sheet_rt(
    n1,
    n2,
    sigma,
    *,
    theta_deg: float = 0.0,
) -> tuple[complex, complex, float, float, float]:
```

Analytic reflection and transmission of a conductive sheet between semi-infinite media n₁ | sheet
| n₂ at normal incidence:

```
r = (n₁ − n₂ − Z₀ σ) / (n₁ + n₂ + Z₀ σ)
t = 2 n₁ / (n₁ + n₂ + Z₀ σ)
R = |r|²,   T = (Re n₂ / Re n₁) |t|²,   A = 1 − R − T
```

`sigma → 0` recovers the bare Fresnel result.  Warns if Re(σ) < 0 (active/gain sheet).
Currently only `theta_deg = 0` is supported.

Returns: `(r, t, R, T, A)`.

---

### `gate_tuned_reflection`

```python
def gate_tuned_reflection(
    E_F_J,
    lambda_m,
    n1,
    n2,
    *,
    tau_s: float = 1.0e-13,
    T_K: float = 300.0,
) -> tuple[float, float, float]:
```

Convenience wrapper: `graphene_sigma(E_F_J, lambda_m, ...)` → `sheet_rt(n1, n2, sigma)` → `(R, T, A)`.

Returns: `(R, T, A)` for the gate-tuned graphene modulator at one Fermi level.

---

## See also

- [[Physics IX Modulation Mechanisms]] — derivations for Pockels, Kerr, Franz-Keldysh, QCSE,
  Burstein-Moss, intersubband, thermo-optic, magneto-optic, graphene Kubo formula
- [[Physics V The Drude Bridge]] — how `OpticalModelEffect` links Drude/Constant/Tabulated
  models into the EffectModel interface
- [[Physics IV Quantum Carrier Models]] — BenDaniel-Duke solver, SubbandResult, QCSE oracle
- [[Physics XI Liquid-Crystal and Magnetization Dynamics]] — Freedericksz director, LLG, source
  of `director_angle_rad` and `m_vector` bundle keys
- [[Function Reference Core Bridge and Backend]] — field-bundle assembly, `as_tensor`, backend
  dispatch, the bridge's constitutive seam
