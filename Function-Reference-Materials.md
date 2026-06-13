# Function Reference — Materials

The Materials module is the single source of truth for what every named solid means to each simulation stage. It spans six files: `constants.py` (CODATA 2018 SI constants), `materials/material.py` (the `Material` frozen dataclass and `MaterialRegistry`), `materials/optical_model.py` (wavelength-dependent complex permittivity models), `materials/transport_model.py` (DC/carrier-transport parameters for Stage-1 DEVSIM), `materials/scattering.py` (Kane nonparabolic mass, Matthiessen damping, and the shared `ScatteringModel` bridge), `materials/mechanical.py` (thermo-mechanical property set for reliability post-processors), and `materials/db.py` (auditable static dielectric lookup against JARVIS-DFT or Materials Project).

> Conventions: exp(-iωt), Im(ε) > 0 = loss, SI units, carrier densities in m⁻³. See [[Theory and Conventions]].

---

## Physical constants

All constants live in `dynameta.constants` (CODATA 2018, zero imports — safe to use from any module without circular-import risk). Re-exported by `materials/optical_model.py` for internal use.

| Name | Value | Units | Meaning |
|---|---|---|---|
| `Q_E` | `1.602176634e-19` | C | Elementary charge |
| `EPS0` | `8.8541878128e-12` | F/m | Vacuum permittivity |
| `KB` | `1.380649e-23` | J/K | Boltzmann constant |
| `HBAR` | `1.054571817e-34` | J s | Reduced Planck constant |
| `M_E` | `9.1093837015e-31` | kg | Electron rest mass |
| `C_LIGHT` | `2.99792458e8` | m/s | Speed of light in vacuum |
| `MU0` | `1/(EPS0 * C_LIGHT²)` | H/m | Vacuum permeability |
| `T_REF` | `300.0` | K | Reference temperature |
| `V_T` | `KB * T_REF / Q_E` | V | Thermal voltage at `T_REF` (~0.02585 V) |

---

## Material & registry

### Material

```python
@dataclass(frozen=True)
class Material:
    name:          str
    optical:       OpticalModel
    transport:     Optional[TransportModel] = None
    is_metal:      bool = False
    pretty_name:   str = ""
    eps_static_dc: Optional[float] = None
    scattering:    Optional[ScatteringModel] = None
    mechanical:    Optional[MechanicalProps] = None
```

Frozen dataclass — the shared identity of a named solid across all pipeline stages. Use `dataclasses.replace(mat, ...)` to create variants; do not mutate in place. `DielectricDB.apply` is the one sanctioned exception (back-fills `eps_static_dc` via `object.__setattr__`).

| Field | Type | Default | Units | Meaning |
|---|---|---|---|---|
| `name` | `str` | — | — | Registry key; must be unique within a `MaterialRegistry` |
| `optical` | `OpticalModel` | — | — | Wavelength → complex ε for Stages 2/3 |
| `transport` | `Optional[TransportModel]` | `None` | — | DC carrier parameters for Stage 1 (DEVSIM); presence marks the material as a semiconductor |
| `is_metal` | `bool` | `False` | — | Advisory flag for geometry/mesh logic |
| `pretty_name` | `str` | `""` | — | Display label; defaults to `name` if empty |
| `eps_static_dc` | `Optional[float]` | `None` | — | DC relative permittivity for Stage-1 Poisson on a non-semiconductor dielectric (e.g. HfO2 gate oxide). Optical ε and DC ε differ significantly for high-k oxides. Semiconductors carry their DC ε on `TransportModel.eps_static`. |
| `scattering` | `Optional[ScatteringModel]` | `None` | — | Shared τ(n;T) law that derives both Drude γ(n) and drift mobility μ(n). Requires `transport` (semiconductor) and `DrudeOptical`. Overrides `optical.gamma_rad_s` and `transport.mobility_m2Vs_of_n_m3` on fresh copies. |
| `mechanical` | `Optional[MechanicalProps]` | `None` | — | {E, ν, CTE, σ_crit} for REL6/REL7 post-processors. Pure data; no solver reads it. |

**`__post_init__` constraints:** if `scattering` is set, `transport` must be present and `optical` must be a `DrudeOptical`; otherwise `ValueError` is raised.

**Properties and methods:**

| Signature | Returns | Meaning |
|---|---|---|
| `is_semiconductor` (property) | `bool` | `True` iff `transport is not None` |
| `dc_permittivity() -> Optional[float]` | `float \| None` | Returns `transport.eps_static` (semiconductor) or `eps_static_dc` (gate dielectric), or `None` if unset |
| `eps(lambda_m: float, *, n_m3=None)` | `complex \| ndarray` | Delegates to `optical.eps(lambda_m, n_m3=n_m3)` |

---

### MaterialRegistry

```python
class MaterialRegistry:
    def __init__(self) -> None: ...
```

Name → `Material` mapping. Each `Design` carries its own registry so different designs can reuse names without collision.

| Method | Signature | Meaning |
|---|---|---|
| `add` | `add(material: Material) -> MaterialRegistry` | Register a material; raises `ValueError` on duplicate name |
| `get` | `get(name: str) -> Material` | Look up by name; raises `KeyError` with known-names hint if absent |
| `__contains__` | `name in registry` | Membership test |
| `names` | `names() -> List[str]` | Sorted list of registered names |
| `__len__` | `len(registry)` | Count of registered materials |

---

## Optical models

All models inherit from `OpticalModel` and expose a single method:

```python
def eps(self, lambda_m: float, *, n_m3=None) -> complex | np.ndarray: ...
```

For density-independent models (`ConstantOptical`, `TabulatedOptical`, `RefractiveIndexInfoOptical`) the `n_m3` argument is accepted but ignored. For `DrudeOptical` it is required.

See [[Physics V The Drude Bridge]] for the free-carrier physics.

---

### OpticalModel

```python
class OpticalModel:
    def eps(self, lambda_m: float, *, n_m3=None): ...   # abstract
```

Base class. Subclass and implement `eps`.

---

### ConstantOptical

```python
@dataclass
class ConstantOptical(OpticalModel):
    value: complex
```

Wavelength-independent complex ε. Suitable for a fixed-frequency metal approximation or a simple lossless dielectric.

| Field | Type | Units | Meaning |
|---|---|---|---|
| `value` | `complex` | — | ε = ε₁ + i ε₂; Im > 0 = loss |

---

### TabulatedOptical

```python
@dataclass
class TabulatedOptical(OpticalModel):
    lambda_m:    np.ndarray   # wavelengths, m
    eps_complex: np.ndarray   # complex ε values
```

Linearly interpolates complex ε from a tabulated (λ, ε) dataset (e.g. measured n,k for a metal or substrate). Arrays are sorted on construction. Raises `ValueError` on queries outside the tabulated range — no silent extrapolation.

| Field | Type | Units | Meaning |
|---|---|---|---|
| `lambda_m` | `ndarray[float64]` | m | Wavelength grid (sorted ascending after construction) |
| `eps_complex` | `ndarray[complex128]` | — | ε(λ); Im > 0 = loss |

---

### RefractiveIndexInfoOptical

```python
@dataclass
class RefractiveIndexInfoOptical(OpticalModel):
    shelf: str
    book:  str
    page:  str
```

Looks up a refractiveindex.info entry via the optional `refractiveindex` package (offline — the package bundles the database). Computes ε = (n + ik)² with k ≥ 0, so Im(ε) = 2nk ≥ 0 (passive, exp(-iωt)). The `RefractiveIndexMaterial` is constructed lazily and cached. Raises on queries outside the entry's wavelength range.

| Field | Type | Meaning |
|---|---|---|
| `shelf` | `str` | refractiveindex.info shelf (e.g. `"main"`) |
| `book` | `str` | Material book (e.g. `"Au"`, `"SiO2"`) |
| `page` | `str` | Author/dataset page (e.g. `"Johnson"`, `"Malitson"`) |

**Method:**

| Signature | Returns | Meaning |
|---|---|---|
| `to_tabulated(lambdas_m) -> TabulatedOptical` | `TabulatedOptical` | Snapshot the entry onto a fixed wavelength grid as a portable, offline `TabulatedOptical`; no runtime `refractiveindex` dependency after freezing |

---

### DrudeOptical

```python
@dataclass
class DrudeOptical(OpticalModel):
    eps_inf:     float
    m_opt_kg:    float | Callable[[np.ndarray], np.ndarray]
    gamma_rad_s: float | Callable[[np.ndarray], np.ndarray]
```

Free-carrier Drude dispersion:

```
eps(n, lambda) = eps_inf  -  omega_p^2(n) / (omega^2 + i*omega*gamma(n))
omega_p^2(n)  = n * e^2 / (eps0 * m_opt(n))
omega         = 2*pi*c / lambda
```

`m_opt_kg` is the **optical (conductivity) effective mass** — distinct from the DOS mass in `TransportModel`. Both `m_opt_kg` and `gamma_rad_s` may be scalars or callables of n (spatial variation under bias). Requires `n_m3` at call time; raises `ValueError` if `n_m3 is None`.

**Guards:** `m_opt_kg` must be finite and > 0; `gamma_rad_s` must be finite and ≥ 0 (negative gamma would produce Im(ε) < 0 = gain).

| Field | Type | Units | Meaning |
|---|---|---|---|
| `eps_inf` | `float` | — | High-frequency background permittivity (ε at infinite frequency, no free-carrier contribution) |
| `m_opt_kg` | `float \| Callable` | kg | Optical effective mass, or callable m_opt(n_m3) → kg |
| `gamma_rad_s` | `float \| Callable` | rad/s | Drude damping rate, or callable γ(n_m3) → rad/s |

See [[Physics V The Drude Bridge]] for the derivation and the relationship between γ, τ, and mobility.

---

### fit_drude_params

```python
def fit_drude_params(
    *,
    n_m3:         array-like,
    lambda_m:     array-like,
    eps_re:       array-like,
    eps_im:       array-like,
    eps_inf0:     float = 3.9,
    m_eff_ratio0: float = 0.30,
    gamma0:       float = 1.0e14,
    bounds:       Optional[tuple] = None,
) -> dict:
```

Least-squares fit of constant Drude scalars (`eps_inf`, `m_opt_kg`, `gamma_rad_s`) to measured/published complex permittivity samples at a given carrier density and wavelength. Emits `RuntimeWarning` if `scipy.optimize.least_squares` does not converge, or if any fitted parameter is pinned at a bound.

| Input | Units | Meaning |
|---|---|---|
| `n_m3` | m⁻³ | Carrier density at each sample point |
| `lambda_m` | m | Free-space wavelength at each sample point |
| `eps_re`, `eps_im` | — | Target Re(ε), Im(ε) (Im > 0 passive) |
| `eps_inf0`, `m_eff_ratio0`, `gamma0` | —, —, rad/s | Initial guess |
| `bounds` | — | `([lo×3], [hi×3])` for (eps_inf, m/m_e, gamma); default `([1, 0.05, 1e13], [8, 1, 1e15])` |

**Returns** `dict` with keys: `eps_inf` (float), `m_opt_kg` (kg), `m_eff_ratio` (m*/m_e), `gamma_rad_s` (rad/s), `rms_residual`, `n_points`.

---

## Transport model

Consumed by Stage 1 (DEVSIM). Separate from `OpticalModel` by design: the static Poisson permittivity and DOS effective mass live here; the optical ε∞ and optical mass live in `OpticalModel`.

See [[Physics II Semiconductor Electrostatics]] for Poisson, Fermi-Dirac density, and the drift-diffusion formulation.

---

### TrapSpec

```python
@dataclass
class TrapSpec:
    enabled:            bool  = False
    N_trap_acceptor_m3: float = 1.0e24
    E_trap_depth_eV:    float = 0.30
    g_trap:             float = 1.0
```

Optional deep-level trap states for Stage-1 carrier physics.

| Field | Type | Default | Units | Meaning |
|---|---|---|---|---|
| `enabled` | `bool` | `False` | — | Activate trap model |
| `N_trap_acceptor_m3` | `float` | `1e24` | m⁻³ | Acceptor trap density |
| `E_trap_depth_eV` | `float` | `0.30` | eV | Trap energy depth below conduction band |
| `g_trap` | `float` | `1.0` | — | Trap degeneracy factor |

---

### TransportModel

```python
@dataclass
class TransportModel:
    n_bg_m3:                      float
    eps_static:                   float
    dos_mass_kg_of_n_m3:          Callable[[np.ndarray], np.ndarray]
    band_gap_eV:                  float = 3.6
    chi_eV:                       float = 4.5
    physics:                      Literal["equilibrium", "drift_diffusion", "bipolar_dd"] = "equilibrium"
    mobility_m2Vs_of_n_m3:        Optional[Callable] = None
    hole_mobility_m2Vs_of_n_m3:   Optional[Callable] = None
    tau_srh_s:                    Optional[float] = None
    traps:                        Optional[TrapSpec] = None
    field_dependent_mobility:     bool = False
    v_sat_ms:                     Optional[float] = None
    ct_beta:                      float = 2.0
    n_i_m3:                       Optional[float] = None
    acceptor:                     bool = False
    net_doping_expr:              Optional[str] = None
    dos_mass_p_kg:                Optional[float] = None
```

| Field | Type | Default | Units | Meaning |
|---|---|---|---|---|
| `n_bg_m3` | `float` | required | m⁻³ | Background (donor) carrier density |
| `eps_static` | `float` | required | — | Static relative permittivity for DEVSIM Poisson |
| `dos_mass_kg_of_n_m3` | `Callable` | required | kg | Density-of-states effective mass; callable of n → conduction-band Nc / Fermi level |
| `band_gap_eV` | `float` | `3.6` | eV | Band gap (informational) |
| `chi_eV` | `float` | `4.5` | eV | Electron affinity (informational) |
| `physics` | `Literal[...]` | `"equilibrium"` | — | Stage-1 formulation: `"equilibrium"` (nonlinear Poisson, Fermi-Dirac, no current); `"drift_diffusion"` (electrons+holes, Scharfetter-Gummel, continuity, recombination); `"bipolar_dd"` (full 3-variable Φ/n/p) |
| `mobility_m2Vs_of_n_m3` | `Optional[Callable]` | `None` | m²/Vs | Electron drift mobility; required for DD modes |
| `hole_mobility_m2Vs_of_n_m3` | `Optional[Callable]` | `None` | m²/Vs | Hole drift mobility; required for `"bipolar_dd"` |
| `tau_srh_s` | `Optional[float]` | `None` | s | SRH recombination lifetime; required for `"bipolar_dd"` |
| `traps` | `Optional[TrapSpec]` | `None` | — | Deep-level trap states |
| `field_dependent_mobility` | `bool` | `False` | — | Enable Caughey-Thomas velocity saturation: μ(E) = μ_low / (1+(μ_low|E|/v_sat)^β)^(1/β) |
| `v_sat_ms` | `Optional[float]` | `None` | m/s | Saturation velocity; required when `field_dependent_mobility=True` |
| `ct_beta` | `float` | `2.0` | — | Caughey-Thomas exponent β |
| `n_i_m3` | `Optional[float]` | `None` | m⁻³ | Intrinsic carrier density; required for `"bipolar_dd"` |
| `acceptor` | `bool` | `False` | — | Uniform p-type doping: NetDoping = −n_bg_m3 |
| `net_doping_expr` | `Optional[str]` | `None` | — | DEVSIM node-model expression (signed, m⁻³) for an in-region junction, e.g. `"ifelse(x < 1.5e-7, -1e24, 1e24)"` |
| `dos_mass_p_kg` | `Optional[float]` | `None` | kg | Valence-band DOS mass (→ N_v) for `"bipolar_dd"`; defaults to conduction N_c |

**`__post_init__` constraints:** DD modes require `mobility_m2Vs_of_n_m3`; `"bipolar_dd"` additionally requires `hole_mobility_m2Vs_of_n_m3`, `n_i_m3`, and `tau_srh_s`; `field_dependent_mobility=True` requires `v_sat_ms`.

---

## Scattering

`materials/scattering.py` implements the roadmap R2/R3 closures: a density-dependent Kane nonparabolic optical mass, a Matthiessen multi-channel damping, and the `ScatteringModel` bridge that makes both the optical Drude γ and the transport drift mobility derive from the same τ(n;T) law.

See [[Physics V The Drude Bridge]] for the physical motivation.

---

### KaneOpticalMass

```python
@dataclass(frozen=True)
class KaneOpticalMass:
    m0_kg:    float
    alpha_eV: float = 0.0
    exponent: float = 0.5
```

Density-dependent Kane (nonparabolic) optical/conductivity mass:

```
m_opt(n) = m0 * (1 + 2*alpha_eV * E_F(n) / q)^exponent
E_F(n)   = hbar^2 * (3*pi^2 * n)^(2/3) / (2*m0)
```

Setting `alpha_eV=0` returns exactly `m0` for all n. Callable: `m_opt_instance(n_m3) -> kg`.

| Field | Type | Default | Units | Meaning |
|---|---|---|---|---|
| `m0_kg` | `float` | required | kg | Band-edge optical mass |
| `alpha_eV` | `float` | `0.0` | eV⁻¹ | Kane nonparabolicity parameter; 0 = parabolic |
| `exponent` | `float` | `0.5` | — | Power-law exponent (0.5 = standard Kane) |

---

### MatthiessenGamma

```python
@dataclass(frozen=True)
class MatthiessenGamma:
    gamma_const_rad_s:     float = 0.0
    gamma_phonon_300K_rad_s: float = 0.0
    T_K:                   float = 300.0
    debye_T_K:             float = 0.0
    bh_prefactor_rad_s:    float = 0.0
    bh_n_ref_m3:           float = 1.0e27
    bh_exponent:           float = 1.0
    m_opt:                 Optional[float | KaneOpticalMass] = None
    optical_dc_ratio:      float = 1.0
```

Matthiessen-rule free-carrier damping (callable of n → rad/s):

```
Gamma(n) = optical_dc_ratio * (1/tau_gb + 1/tau_phonon(T) + 1/tau_ii(n))
1/tau_gb         = gamma_const_rad_s
1/tau_phonon     = gamma_phonon_300K_rad_s * f_T
1/tau_ii(n)      = bh_prefactor_rad_s * (n/bh_n_ref_m3)^bh_exponent * (m_ref/m_opt(n))^2
f_T              = T/300               if debye_T_K <= 0  (linear high-T)
                   bose(Td/T)/bose(Td/300)  otherwise     (LO-phonon Bose)
```

`T_K` is mutable model state — use `dataclasses.replace(gamma, T_K=...)` in an electro-thermo loop. All channels are ≥ 0 so Gamma ≥ 0 (passive).

| Field | Type | Default | Units | Meaning |
|---|---|---|---|---|
| `gamma_const_rad_s` | `float` | `0.0` | rad/s | Grain-boundary / T,n-independent floor (1/τ_gb) |
| `gamma_phonon_300K_rad_s` | `float` | `0.0` | rad/s | Phonon damping at 300 K |
| `T_K` | `float` | `300.0` | K | Operating temperature (mutable state via `dataclasses.replace`) |
| `debye_T_K` | `float` | `0.0` | K | Debye temperature; ≤ 0 selects linear (high-T) phonon model |
| `bh_prefactor_rad_s` | `float` | `0.0` | rad/s | Brooks-Herring ionized-impurity prefactor; 0 = off |
| `bh_n_ref_m3` | `float` | `1e27` | m⁻³ | Reference density for Brooks-Herring scaling |
| `bh_exponent` | `float` | `1.0` | — | Power-law exponent p in (n/n_ref)^p |
| `m_opt` | `Optional[float \| KaneOpticalMass]` | `None` | kg | Optical mass for Brooks-Herring (m²) cross-section; defaults to M_E if None |
| `optical_dc_ratio` | `float` | `1.0` | — | Scale factor mapping DC scattering to optical Drude γ; must be > 0 |

---

### ScatteringModel

```python
@dataclass(frozen=True)
class ScatteringModel:
    one_over_tau: float | Callable   # 1/tau(n), rad/s
    m_cond_kg:    float | Callable = M_E   # conductivity (DC) mass, kg
    hall_factor:  float = 1.0
```

Shared τ(n;T) momentum-relaxation law for roadmap R3. Derives both the Drude optical damping and the drift mobility from the single `one_over_tau` callable, removing the hidden inconsistency of independent fits.

```
optical gamma(n)  =  1/tau(n)
drift mobility mu(n) = hall_factor * q / (m_cond(n) * 1/tau(n))   [m^2/Vs]
```

`m_cond_kg` is the **conductivity (DC) effective mass** — distinct from the optical mass (which sets ω_p) and the DOS mass. Attach to a `Material` via `Material(scattering=...)`.

| Field | Type | Default | Units | Meaning |
|---|---|---|---|---|
| `one_over_tau` | `float \| Callable` | required | rad/s | 1/τ(n), typically a `MatthiessenGamma` instance |
| `m_cond_kg` | `float \| Callable` | `M_E` | kg | Conductivity effective mass, or callable m_cond(n) → kg |
| `hall_factor` | `float` | `1.0` | — | Hall-to-drift mobility ratio r_H; set > 1 only if `mu` should represent Hall mobility |

**Methods:**

| Signature | Returns | Meaning |
|---|---|---|
| `inv_tau(n_m3)` | `float \| ndarray` | 1/τ(n) [rad/s] |
| `tau_s(n_m3)` | `float \| ndarray` | τ(n) [s] |
| `gamma_optical_of_n()` | `Callable` | Returns `one_over_tau` as a callable γ(n); wraps scalar in a lambda if needed |
| `mobility_of_n()` | `Callable` | Returns μ(n) = hall_factor · q / (m_cond(n) · 1/τ(n)) [m²/Vs]; raises on non-positive m or 1/τ |

---

## Mechanical

`materials/mechanical.py` promotes the thermo-mechanical property set onto the `Material` schema so the same registry the optical/transport models live in also holds the REL6 fatigue and REL7 stress-migration inputs. See [[Physics XV Reliability Physics]].

---

### MechanicalProps

```python
@dataclass(frozen=True)
class MechanicalProps:
    E_Pa:          float
    nu:            float
    cte_per_K:     float
    sigma_crit_Pa: float = float("inf")
```

Mechanical property set for one film or solid. Attach via `Material(mechanical=MechanicalProps(...))`. Pure data — no solver reads it at runtime; the reliability post-processors (REL6, REL7) pull it from the material registry.

| Field | Type | Default | Units | Meaning |
|---|---|---|---|---|
| `E_Pa` | `float` | required | Pa | Young's modulus; must be > 0 |
| `nu` | `float` | required | — | Poisson ratio; must be in (−1, 0.5) |
| `cte_per_K` | `float` | required | K⁻¹ | Coefficient of thermal expansion |
| `sigma_crit_Pa` | `float` | `inf` | Pa | Critical fracture stress; `inf` = ductile-only (no brittle-fracture branch) |

Typical values: Cu E = 110 GPa, ν = 0.34, CTE = 16.5×10⁻⁶ K⁻¹; SiO₂ E = 70 GPa, ν = 0.17, CTE = 0.5×10⁻⁶ K⁻¹; ITO E = 115 GPa, ν = 0.35, CTE ≈ 6×10⁻⁶ K⁻¹; Si CTE = 2.6×10⁻⁶ K⁻¹.

---

## Dielectric database

`materials/db.py` resolves static (DC) permittivities from open materials databases with full provenance. Backends: **JARVIS-DFT** (via `jarvis-tools`, no API key, first call downloads ~1.6 GB dft_3d dataset once) and **Materials Project** (via `mp-api`, free API key required). Results are JSON-cached under `~/.dynameta/dielectric_cache.json`. Measured overrides always win.

**Caveats:** DFT/DFPT values carry ~10–30% error on high-k oxides, and polymorph dependence is large (HfO₂ monoclinic ~16–18, tetragonal/cubic ~25–70, ALD amorphous ~16–25). Use the `overrides` path for C-V-measured device values.

See [[Physics II Semiconductor Electrostatics]] for the DC/optical ε distinction at a gate oxide.

---

### DielectricRecord

```python
@dataclass(frozen=True)
class DielectricRecord:
    formula:        str
    eps_static:     float
    source:         str           # "measured" | "override" | "jarvis-dft" | "materials-project"
    identifier:     str = ""
    kind:           str = ""      # "measured" | "dft-dfpt"
    eps_electronic: Optional[float] = None
    eps_ionic:      Optional[float] = None
    spacegroup:     Optional[str] = None
    note:           str = ""
```

Resolved static permittivity with full provenance.

| Field | Type | Meaning |
|---|---|---|
| `formula` | `str` | Chemical formula as queried |
| `eps_static` | `float` | Total static relative permittivity (electronic + ionic) |
| `source` | `str` | Provenance tag |
| `identifier` | `str` | JARVIS jid, Materials Project mp-id, or citation string |
| `kind` | `str` | `"measured"` or `"dft-dfpt"` |
| `eps_electronic` | `Optional[float]` | Electronic-only contribution (optical ε) when available |
| `eps_ionic` | `Optional[float]` | Ionic contribution when available |
| `spacegroup` | `Optional[str]` | Space group symbol/number of the DFT structure |
| `note` | `str` | Free-text note |

**Class method:**

| Signature | Meaning |
|---|---|
| `DielectricRecord.measured(formula, eps_static, citation) -> DielectricRecord` | Construct a measured-value record (highest priority in `DielectricDB`); `source="measured"`, `kind="measured"` |

---

### normalize_formula

```python
def normalize_formula(formula: str) -> Tuple[Tuple[str, float], ...]:
```

Parse a chemical formula string (e.g. `"HfO2"`, `"Hf1O2"`, `"O2Hf"`, `"Hf2O4"`) into a canonical sorted element-count tuple so differently written formulas for the same compound compare equal. Counts are normalized by GCD so `"Hf2O4" == "HfO2"`.

---

### DielectricDB

```python
class DielectricDB:
    def __init__(
        self,
        *,
        overrides:   Optional[Dict[str, float | DielectricRecord]] = None,
        backend:     str = "jarvis",
        cache_path:  Optional[str] = None,
        mp_api_key:  Optional[str] = None,
        verbose:     bool = True,
    ) -> None: ...
```

| Parameter | Default | Meaning |
|---|---|---|
| `overrides` | `None` | Dict of formula → float or `DielectricRecord`; measured values always win over any backend |
| `backend` | `"jarvis"` | `"jarvis"` (JARVIS-DFT, needs `jarvis-tools`) or `"mp"` (Materials Project, needs `mp-api` + API key) |
| `cache_path` | `~/.dynameta/dielectric_cache.json` | Path for the JSON result cache |
| `mp_api_key` | `None` | MP API key; falls back to `MP_API_KEY` env var |
| `verbose` | `True` | Print on first download and each resolved record |

**Public methods:**

| Signature | Returns | Meaning |
|---|---|---|
| `eps_static(formula, *, refresh=False) -> DielectricRecord` | `DielectricRecord` | Resolve static ε. Priority: measured/override → cache → backend query. Raises `LookupError` if the backend has no entry. |
| `eps_for(formula, *, refresh=False) -> float` | `float` | Convenience wrapper; returns `eps_static(formula).eps_static` |
| `apply(material, formula=None, *, refresh=False) -> DielectricRecord` | `DielectricRecord` | Set `material.eps_static_dc` from the DB (via sanctioned `object.__setattr__` on the frozen dataclass); stashes the `DielectricRecord` on `material._eps_static_dc_record` for provenance. `formula` defaults to `material.name`. |

---

## See also

- [[Physics V The Drude Bridge]] — free-carrier Drude model, optical/conductivity mass, γ↔τ↔μ unification, Matthiessen channels
- [[The Declarative Data Model]] — how `Material`, `MaterialRegistry`, and the geometry `Stack` fit into the pipeline
- [[Function Reference Geometry]] — geometry builders that consume `Material` objects by name
- [[Physics II Semiconductor Electrostatics]] — Poisson, Fermi-Dirac density, DOS mass, static vs optical ε at gate oxides
- [[Physics XV Reliability Physics]] — fatigue (REL6) and stress-migration (REL7) post-processors that consume `MechanicalProps`
