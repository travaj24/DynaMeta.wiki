# Function Reference — Reliability

Pure-numpy lifetime post-processors for the DynaMeta reliability suite (REL1–REL10 + R16).
Each module is self-contained — import only the mechanisms you need; there is no mandatory
initialization.  The `reliability_glue` driver seam (`dynameta.drivers.reliability_glue`) is the
thin adapter layer that converts rich simulation result objects
(`CarrierField`, `OpticalResult`, `ElectroThermalResult`) into the plain physical quantities the
post-processors expect.

> SI units; oxide field accepted in V/m (converted to MV/cm internally); temperature in K;
> humidity in PERCENT.  Calibration prefactors default to 1.0 — anchor with `.calibrated()`.
> See [[Theory and Conventions]]; physics in [[Physics XV Reliability Physics]].

---

## TDDB — Gate-oxide time-dependent dielectric breakdown

**Module:** `dynameta.reliability.tddb`   **REL1**

The ITO-ENZ modulator's primary catastrophic lifetime limiter.  Joule/optical self-heating
shortens t_BD through the Arrhenius factor.  Two field-acceleration models are provided; the
separable E-model is the industry default.

See [[Physics XV Reliability Physics]] § TDDB, [[Guide Reliability Analysis Workflow]].

### `tbd_e_model`

```python
def tbd_e_model(
    E_ox_V_m,           # oxide field magnitude [V/m], >= 0; broadcasts
    T_K,                # temperature [K], > 0; broadcasts
    *,
    tau0_s: float,      # pre-exponential [s]; calibration-bearing
    gamma_E_per_MV_cm: float,  # field-acceleration coefficient [1/(MV/cm)]; typ. 2.3–4.6
    Ea_eV: float,       # thermal activation energy [eV], >= 0; typ. 0.6–0.9
) -> np.ndarray:
```

Median time-to-breakdown [s] under the separable E-model:
`tBD = tau0 * exp(-gamma_E * E[MV/cm]) * exp(Ea / kB T)`.
E_ox is supplied in V/m and converted internally (1 MV/cm = 1e8 V/m).

### `tbd_one_over_e`

```python
def tbd_one_over_e(
    E_ox_V_m,           # oxide field magnitude [V/m], > 0; broadcasts
    T_K,                # temperature [K], > 0; broadcasts
    *,
    tau0_s: float,      # pre-exponential [s]; calibration-bearing
    G_MV_cm: float,     # anode-hole-injection coefficient [MV/cm], > 0; typ. 300–400
    Ea_eV: float = 0.0, # thermal activation [eV], >= 0
) -> np.ndarray:
```

Median time-to-breakdown [s] under the 1/E (anode-hole-injection) model:
`tBD = tau0 * exp(G / E[MV/cm]) * exp(Ea/kBT)`.  Requires E > 0 (E → 0 is the
immortal limit).  Preferred for high-field / thin-oxide regimes.

### `weibull_area_scale`

```python
def weibull_area_scale(
    t63_ref_s,          # characteristic (63.2%) lifetime at the reference area [s]
    area_ref_m2: float, # reference device area [m^2], > 0
    area_m2: float,     # target device area [m^2], > 0; may be N * A_cell for an array
    beta: float,        # Weibull shape parameter, > 0; typ. 1–2 (thin-oxide percolation)
) -> np.ndarray:
```

Weibull weakest-link area scaling: `t63(A) = t63_ref * (A_ref / A)^(1/beta)`.
A larger device (or an N-element array, A = N × A_cell) fails sooner.

### `TddbParams` dataclass

```python
@dataclass(frozen=True)
class TddbParams:
    tau0_s: float = 1.0
    gamma_E_per_MV_cm: float = 3.0   # [1/(MV/cm)]
    Ea_eV: float = 0.7               # [eV]
    beta: float = 1.5
```

Convenience parameter set.  Methods:
- `.tbd_s(E_ox_V_m, T_K)` — calls `tbd_e_model` with stored params.
- `.calibrated(*, E_ox_V_m, T_K, tbd_s, gamma_E_per_MV_cm=3.0, Ea_eV=0.7, beta=1.5)` —
  class-method; anchors `tau0_s` on one measured/qualified stress point so the model
  extrapolates along the documented acceleration slopes.

### `oxide_stress_from_electrothermal`

```python
def oxide_stress_from_electrothermal(et_result, layer_name: str) -> tuple[float, float]:
```

Adapter: pulls `(|E_ox| [V/m], T [K])` for the named layer out of an
`ElectroThermalResult` (duck-typed; does not import NGSolve).  See also
`tddb_tbd_from_electrothermal` in the driver seam below.

---

## BTI — Bias-temperature instability

**Module:** `dynameta.reliability.bti`   **REL2**

NBTI/PBTI parametric companion to TDDB: sustained gate bias + temperature drifts the
flat-band/threshold voltage, de-tuning the ENZ accumulation point without shorting.

See [[Physics XV Reliability Physics]] § BTI, [[Guide Reliability Analysis Workflow]].

### `dvth_power_law`

```python
def dvth_power_law(
    t_s,                        # stress time [s], >= 0; broadcasts
    E_ox_V_m,                   # oxide field magnitude [V/m], >= 0; broadcasts
    T_K,                        # temperature [K], > 0; broadcasts
    *,
    A_V: float,                 # calibration prefactor [V]; calibration-bearing
    n_exp: float = 1/6,         # time exponent (H2-diffusion limit); typ. 1/6–0.25
    gamma: float = 0.35,        # field-acceleration exponent; typ. 0.3–0.4
    Ea_eV: float = 0.12,        # thermal activation [eV]; NOTE exp(-Ea/kBT): hotter degrades faster
    E_ref_V_m: float = 1.0e8,   # reference field for normalization [V/m]
    duty: float = 1.0,          # AC duty cycle (1 = DC), in (0, 1]
    p_duty: float = 0.5,        # duty-cycle exponent
) -> np.ndarray:
```

Threshold/flat-band drift `dVth(t)` [V]:
`A * D^p_duty * (E/E_ref)^gamma * t^n * exp(-Ea/kBT)`.
t = 0 returns exactly 0.

### `time_to_dvth`

```python
def time_to_dvth(
    dvth_max_V: float,          # spec-limit voltage drift [V], > 0
    E_ox_V_m: float,            # oxide field [V/m], > 0
    T_K: float,                 # temperature [K]
    *,
    A_V: float,
    n_exp: float = 1/6,
    gamma: float = 0.35,
    Ea_eV: float = 0.12,
    E_ref_V_m: float = 1.0e8,
    duty: float = 1.0,
    p_duty: float = 0.5,
) -> float:
```

BTI parametric lifetime [s]: inverts `dvth_power_law` to find the time at which the
drift reaches `dvth_max_V`.

### `BtiParams` dataclass

```python
@dataclass(frozen=True)
class BtiParams:
    A_V: float = 1.0
    n_exp: float = 1/6
    gamma: float = 0.35
    Ea_eV: float = 0.12
    E_ref_V_m: float = 1.0e8
    duty: float = 1.0
    p_duty: float = 0.5
```

Methods:
- `.dvth_V(t_s, E_ox_V_m, T_K)` — drift at time t.
- `.time_to_s(dvth_max_V, E_ox_V_m, T_K)` — parametric lifetime.
- `.calibrated(*, t_s, E_ox_V_m, T_K, dvth_V, **kw)` — class-method; anchors `A_V`
  on one measured stress point.

---

## EM — Electromigration (Black equation + Blech immortality)

**Module:** `dynameta.reliability.em`   **REL3**

Black equation MTTF for current-carrying metal traces (mirror, gate traces, contacts).
Blech immortality short-circuits the calculation for short/wide features.

See [[Physics XV Reliability Physics]] § Electromigration, [[Guide Reliability Analysis Workflow]].

**Driver note:** the operating solve does not yet extract contact current; drive current I [A]
is an external design parameter.  A DEVSIM region-integrated extractor is the documented
follow-on.

### `current_density_A_m2`

```python
def current_density_A_m2(
    I_A: float,         # current magnitude [A], >= 0
    width_m: float,     # trace width [m], > 0
    thickness_m: float, # trace thickness [m], > 0
) -> float:
```

`J = I / (w × t)` [A/m²] for a rectangular trace cross-section.

### `black_mttf_s`

```python
def black_mttf_s(
    J_A_m2,             # current density [A/m²], >= 0; broadcasts
    T_K,                # temperature [K], > 0; broadcasts
    *,
    A_s: float,         # geometry-scaled prefactor [s]; calibration-bearing
    n_exp: float = 2.0, # current exponent (1 = nucleation, 2 = void-growth-limited)
    Ea_eV: float = 0.55, # activation energy [eV]; typ. 0.55 (Cu grain-boundary) – 0.9 (Al)
    J_ref_A_m2: float = 1.0e9,  # reference density [A/m²] (= 1e5 A/cm²)
) -> np.ndarray:
```

Black MTTF [s] = `A * (J/J_ref)^(-n) * exp(Ea/kBT)`.  J = 0 → inf (no current, no EM).

### `blech_immortal`

```python
def blech_immortal(
    J_A_m2: float,               # current density [A/m²], >= 0
    length_m: float,             # interconnect length [m], > 0
    *,
    jl_crit_A_m: float = 2.0e5, # critical J×L product [A/m]; typ. 1e5–3e5 for Cu
) -> bool:
```

Returns `True` when `J × L < (J×L)_crit` — the back-stress gradient suppresses void
nucleation entirely (Blech 1976).

### `EmParams` dataclass

```python
@dataclass(frozen=True)
class EmParams:
    A_s: float = 3.6e6       # ~1000 h at (J_ref, 300 K) before Arrhenius
    n_exp: float = 2.0
    Ea_eV: float = 0.55
    J_ref_A_m2: float = 1.0e9
    jl_crit_A_m: float = 2.0e5
```

Methods:
- `.mttf_s(J_A_m2, T_K, *, length_m=None)` — MTTF with optional Blech check
  (length_m given + immortal → inf).
- `.calibrated(*, J_A_m2, T_K, mttf_s, **kw)` — class-method; anchors `A_s` on one
  qualified (J, T, MTTF) point for the specific geometry class.

### `miner_time_to_failure_s`

```python
def miner_time_to_failure_s(
    t_grid_s,       # 1-D strictly-increasing time grid [s], >= 2 samples
    J_of_t,         # callable J(t) -> float [A/m²]
    T_of_t,         # callable T(t) -> float [K]
    params: EmParams,
) -> float:
```

Miner damage accumulation for a time-varying duty cycle: failure when
`∫ dt / MTTF(J(t), T(t)) = 1`.  Returns inf if accumulated damage never reaches 1
within the grid (treat as censored).  Immortal / Blech intervals contribute zero damage.

---

## HCI — Hot-carrier injection

**Module:** `dynameta.reliability.hci`   **REL8** (REL8 in source numbering)

Interface-trap generation by lucky-electron injection.  Honestly marginal for a vertical
MOS-cap; included for patterned-gate fringing-field layouts.

**Sign quirk:** HCI often worsens at low temperature (less phonon scattering → hotter
carriers), so `Ea_eV` may legitimately be **negative** (~−0.1 to −0.2 eV) — the only
mechanism in the package where a negative activation is physical.

**Driver note:** substrate/impact-ionization current I_sub is an external parameter; a
DEVSIM impact-ionization model is the documented follow-on.

See [[Physics XV Reliability Physics]] § HCI, [[Guide Reliability Analysis Workflow]].

### `trap_generation_rate_per_m2_s`

```python
def trap_generation_rate_per_m2_s(
    I_sub_A: float,     # substrate (impact-ionization) current magnitude [A], >= 0
    width_m: float,     # gate width [m], > 0
    length_m: float,    # gate length [m], > 0
    *,
    A_it: float = 1.0e-3,  # dimensionless generation efficiency [traps/carrier]
) -> float:
```

`dN_it/dt = (A_it / q) × I_sub / (W × L)` [m⁻² s⁻¹].  The `q` factor converts
current to particle flux (audit-corrected dimension).

### `hci_time_to_failure_s`

```python
def hci_time_to_failure_s(
    I_sub_A,            # substrate current magnitude [A], >= 0; broadcasts
    T_K,                # temperature [K], > 0; broadcasts
    *,
    C_s: float,         # prefactor [s], > 0; calibration-bearing
    width_m: float,     # gate width [m], > 0
    m_exp: float = 2/3, # current exponent (Takeda); typ. ~2/3
    Ea_eV: float = -0.1, # activation energy [eV]; MAY BE NEGATIVE (worsens cold)
    I_ref_A_m: float = 1.0e-3,  # reference current density [A/m]
) -> np.ndarray:
```

`t_HCI = C × ((I_sub/W) / I_ref)^(-m) × exp(Ea/kBT)`.  I_sub = 0 → inf.

---

## De-doping — ITO thermal carrier decay and ENZ wavelength drift

**Module:** `dynameta.reliability.dedoping`   **REL4**

ITO oxygen-vacancy re-oxidation/diffusion: carrier density n decays, the Drude plasma
frequency falls, and the ENZ crossing drifts.  The device-specific parametric failure of
a TCO ENZ modulator.

See [[Physics XV Reliability Physics]] § De-doping, [[Guide Reliability Analysis Workflow]].

### `DedopingParams` dataclass

```python
@dataclass(frozen=True)
class DedopingParams:
    lambda0_per_s: float = 0.0   # Arrhenius pre-exponential rate [1/s]; 0 = exact off-switch
    Ea_eV: float = 2.1           # activation energy [eV]; typ. 1.5–2.1 (bulk O diffusion)
    n_min_m3: float = 0.0        # residual (saturation) carrier density [m⁻³]
```

Parameters are empirical — fit from thermal-aging data; cite the dataset.  Method:
- `.rate_per_s(T_K)` — Arrhenius rate `lambda0 × exp(-Ea/kBT)` [1/s]; returns 0 exactly
  when `lambda0_per_s == 0`.

### `carrier_decay`

```python
def carrier_decay(
    t_s,                # time [s], >= 0; broadcasts
    T_K,                # constant temperature [K], > 0
    *,
    n0_m3: float,       # initial carrier density [m⁻³], > 0
    params: DedopingParams,
) -> np.ndarray:
```

`n(t) = n_min + (n0 - n_min) × exp(-lambda(T) × t)` [m⁻³] at constant temperature.
`params.lambda0_per_s == 0` → n(t) == n0 EXACTLY (no float round-trip).

### `enz_wavelength_m`

```python
def enz_wavelength_m(
    drude,              # DrudeOptical model instance (duck-typed; must support .eps(lam, n_m3=))
    n_m3: float,        # carrier density [m⁻³]
    *,
    lam_lo_m: float = 600e-9,   # search window lower bound [m]
    lam_hi_m: float = 4000e-9,  # search window upper bound [m]
    rtol: float = 1e-12,
) -> float:
```

ENZ crossing wavelength [m]: the `Re(eps(lambda; n)) = 0` root of the ACTUAL
`DrudeOptical` model via Brent bisection.  Kane masses and finite damping are handled
exactly.  Raises if no crossing lies in the window.

### `enz_drift_m`

```python
def enz_drift_m(drude, n_t_m3, **kw) -> np.ndarray:
```

`lambda_ENZ(t)` [m] for a carrier-density trajectory `n(t)` (the de-doping parametric
drift); vectorized wrapper around `enz_wavelength_m`.

---

## LIDT — Laser-induced damage threshold and CW thermal runaway

**Module:** `dynameta.reliability.lidt`   **REL5**

Pulsed fluence scaling (Stuart sqrt(tau) law) and CW thermal-runaway bifurcation.
The ENZ absorption peak makes the maximum usable optical intensity a hard reliability
limit.

See [[Physics XV Reliability Physics]] § LIDT, [[Guide Reliability Analysis Workflow]].

**Driver note:** a per-region absorbed-power map is the roadmap follow-on; the lumped
model needs only the total absorbed fraction (already an `OpticalResult` output) or any
caller-supplied `absorbed(T)` callable.

### `lidt_fluence_J_m2`

```python
def lidt_fluence_J_m2(
    tau_pulse_s,        # pulse duration [s], > 0; broadcasts
    *,
    F_ref_J_m2: float,  # damage-threshold fluence at the reference pulse length [J/m²], > 0
    tau_ref_s: float,   # reference pulse length [s], > 0
) -> np.ndarray:
```

Pulsed LIDT fluence: `F_th(tau) = F_ref × sqrt(tau / tau_ref)` (thermal-diffusion
regime, ~ns–ms).  The fs–ps regime departs from sqrt — outside scope.

### `ThermalNode` dataclass

```python
@dataclass(frozen=True)
class ThermalNode:
    R_th_K_W: float     # thermal resistance to the heat sink [K/W], > 0
    C_th_J_K: float     # heat capacity of the illuminated region [J/K], > 0
    area_m2: float      # illuminated area [m²], > 0
    T_sink_K: float = 300.0  # heat-sink temperature [K], > 0
```

0-D thermal lump of the illuminated stack.

### `cw_steady_temperature_K`

```python
def cw_steady_temperature_K(
    absorbed_of_T,      # callable absorbed_of_T(T) -> float in [0, 1]
    I_W_m2: float,      # CW irradiance [W/m²], >= 0
    node: ThermalNode,
    *,
    T_max_K: float = 2000.0,
) -> float:
```

Stable steady temperature [K] under CW irradiance I, or raises `RuntimeError` on
thermal runaway (no balance root below T_max).  I = 0 → T_sink exactly.

### `cw_critical_intensity_W_m2`

```python
def cw_critical_intensity_W_m2(
    absorbed_of_T,      # callable absorbed_of_T(T) -> float
    node: ThermalNode,
    *,
    I_lo: float = 1.0,          # search lower bound [W/m²]
    I_hi: float = 1.0e14,       # search upper bound [W/m²]
    T_max_K: float = 2000.0,
    rel_tol: float = 1e-6,
) -> float:
```

CW runaway threshold [W/m²]: the largest irradiance with a stable steady state
(log bisection).  Raises if `I_lo` already runs away or `I_hi` is still stable.

### `cw_transient_K`

```python
def cw_transient_K(
    times_s,            # 1-D strictly-increasing time grid [s], >= 2 samples
    absorbed_of_T,      # callable absorbed_of_T(T) -> float
    I_W_m2: float,      # CW irradiance [W/m²]
    node: ThermalNode,
    *,
    T0_K: float = None, # initial temperature [K]; defaults to T_sink
) -> np.ndarray:
```

Integrates `C_th dT/dt = absorbed(T) I S - (T - T_sink) / R_th` (LSODA, rtol=atol=1e-9).
Returns T(t) [K] on the supplied time grid.

### `stack_absorbed_of_T`

```python
def stack_absorbed_of_T(
    build_stack_at_T,   # callable build_stack_at_T(T_K) -> LayeredStack
    lambda_m: float,    # wavelength [m]
) -> Callable[[float], float]:
```

Helper: constructs `absorbed_of_T(T)` from the actual coherent TMM
(`layered_rta`), so ITO Drude damping at `MatthiessenGamma(T)` is handled exactly.

---

## Fatigue — Thermal-cycling fatigue from CTE mismatch

**Module:** `dynameta.reliability.fatigue`   **REL6**

Cyclic ΔT strains CTE-mismatched film stacks.  Ductile metals follow Coffin-Manson;
brittle films (ITO, gate oxide) follow a Weibull fracture model.  The two regimes must
not be conflated.

See [[Physics XV Reliability Physics]] § Fatigue, [[Guide Reliability Analysis Workflow]].

### `MechanicalProps` dataclass

Re-exported from `dynameta.materials.mechanical`.

```python
@dataclass(frozen=True)
class MechanicalProps:
    E_Pa: float                      # Young's modulus [Pa], > 0
    nu: float                        # Poisson ratio (-1, 0.5)
    cte_per_K: float                 # CTE [1/K]
    sigma_crit_Pa: float = float('inf')  # fracture stress [Pa]; inf = treat as ductile
```

Typical values: Cu E=110 GPa, nu=0.34, CTE=16.5×10⁻⁶; SiO₂ E=70 GPa, nu=0.17,
CTE=0.5×10⁻⁶, sigma_crit ~0.5–1 GPa; ITO E=115 GPa, nu=0.35, CTE~6×10⁻⁶,
sigma_crit ~0.3–1 GPa; Si substrate CTE=2.6×10⁻⁶.

### `biaxial_stress_Pa`

```python
def biaxial_stress_Pa(
    film: MechanicalProps,
    cte_sub_per_K: float,   # substrate CTE [1/K]
    dT_K,                   # temperature excursion [K]; broadcasts
) -> np.ndarray:
```

Equibiaxial thermal-mismatch film stress [Pa]:
`sigma = E/(1−nu) × (CTE_sub − CTE_film) × dT`.
Positive when the film shrinks less than the substrate on cooling (tensile).

### `plastic_strain_range`

```python
def plastic_strain_range(
    cte_film_per_K: float,
    cte_sub_per_K: float,
    dT_K: float,            # cycle amplitude [K], >= 0
    *,
    eps_elastic_offset: float = 0.0,  # elastic accommodation; 0 = fully plastic (conservative)
) -> float:
```

Per-cycle plastic strain range `d_eps_p = max(|ΔCTE| × dT − eps_elastic, 0)`.

### `coffin_manson_nf`

```python
def coffin_manson_nf(
    d_eps_plastic,          # plastic strain range [dimensionless], >= 0; broadcasts
    *,
    C: float = 0.5,         # ductility coefficient
    c_ductility: float = 0.6,  # ductility exponent; typ. 0.5–0.7
) -> np.ndarray:
```

Ductile low-cycle fatigue life `Nf = C × (d_eps_p)^(−1/c)`.  The exponent on strain
is `1/c` (~1.4–2.0), NOT `c`.  d_eps_p = 0 → inf.

### `norris_landzberg_af`

```python
def norris_landzberg_af(
    *,
    f_use_Hz: float,    f_test_Hz: float,    # cycling frequencies [Hz], > 0
    dT_use_K: float,    dT_test_K: float,    # cycle amplitudes [K], > 0
    Tmax_use_K: float,  Tmax_test_K: float,  # peak temperatures [K], > 0
    m: float = 1/3,     # frequency exponent (SnPb baseline)
    n: float = 2.0,     # temperature-range exponent
    Ea_K: float = 1414.0,  # activation temperature [K] (= Ea/kB; SnPb baseline)
) -> float:
```

Norris-Landzberg acceleration factor `AF = Nf_use / Nf_test` (> 1 when the test cycles
harder/hotter).  Re-fit m, n, Ea_K per materials system.

### `brittle_survival`

```python
def brittle_survival(
    sigma_Pa,               # peak stress magnitude [Pa], >= 0; broadcasts
    *,
    sigma0_Pa: float,       # Weibull scale parameter [Pa], > 0
    m_weibull: float,       # Weibull shape (modulus), > 0
) -> np.ndarray:
```

Weibull fracture survival probability: `P = exp(−(sigma/sigma0)^m)`.
sigma = 0 → 1 exactly.

### `cycles_to_failure`

```python
def cycles_to_failure(
    film: MechanicalProps,
    cte_sub_per_K: float,
    dT_K: float,
    *,
    C: float = 0.5,
    c_ductility: float = 0.6,
    eps_elastic_offset: float = 0.0,
) -> float:
```

Unified cycling life [cycles]: brittle gate first (sigma >= sigma_crit → 0 cycles
on first excursion), else ductile Coffin-Manson on the plastic mismatch strain.

---

## Stress migration — Korhonen back-stress and Soret flux

**Module:** `dynameta.reliability.stress_migration`   **REL7**

Atomic flux driven by mechanical-stress and temperature gradients.  Acts even below the
Blech threshold; the sharp ∇T at the ENZ-absorbing ITO/metal interface drives it.

See [[Physics XV Reliability Physics]] § Stress migration, [[Guide Reliability Analysis Workflow]].

**Driver note:** mechanical residual stress comes from the REL6 reliability-local schema
(`biaxial_stress_Pa`); a full stress-field solver is the roadmap follow-on.

### `korhonen_kappa_m2_s`

```python
def korhonen_kappa_m2_s(
    T_K: float,          # temperature [K], > 0
    *,
    D0_m2_s: float,      # diffusivity pre-exponential [m²/s], > 0
    Q_eV: float,         # migration activation energy [eV], >= 0
    B_Pa: float,         # bulk modulus [Pa], > 0
    Omega_m3: float,     # atomic volume [m³], > 0
) -> float:
```

Korhonen diffusivity `kappa = D_a B Omega / (kB T)` [m²/s] with
`D_a = D0 exp(-Q/kBT)`.

### `korhonen_relax`

```python
def korhonen_relax(
    x_m,                # uniform 1-D spatial grid [m]; strictly increasing, >= 5 nodes
    t_s,                # integration end time [s], > 0
    *,
    sigma0_Pa: float,   # initial uniform residual stress [Pa]
    kappa_m2_s: float,  # stress-migration diffusivity [m²/s], > 0
    n_save: int = 0,    # intermediate save count (0 = return final profile only)
) -> np.ndarray:
```

Evolves the 1-D Korhonen PDE from uniform residual `sigma0` with a stress-free end at
x = 0 (via/surface) and a blocked far end (Neumann at x = L), by LSODA method-of-lines.
Returns `sigma(x)` at t_s.  With `n_save > 0`: returns `(sigma_final, t_saves, sigma_saves)`.
Validation oracle: constant-kappa exact solution `sigma = sigma0 × erf(x / (2 sqrt(kappa t)))`.

### `void_nucleates`

```python
def void_nucleates(
    sigma_Pa,               # stress field array [Pa]
    sigma_crit_Pa: float,   # nucleation threshold [Pa], > 0
) -> bool:
```

`True` when any element of `sigma_Pa >= sigma_crit_Pa` (tensile threshold exceeded).

### `soret_flux_per_m2_s`

```python
def soret_flux_per_m2_s(
    C_per_m3: float,    # atomic concentration [m⁻³], > 0
    T_K: float,         # local temperature [K], > 0
    gradT_K_m: float,   # temperature gradient [K/m]
    *,
    D_a_m2_s: float,    # Arrhenius diffusivity at T [m²/s], > 0
    Qstar_eV: float,    # heat of transport [eV]
) -> float:
```

Soret (thermal-gradient) atomic flux [atoms/(m² s)]:
`J = -(D_a C / (kB T)) × (Q*/T) × ∇T`.  Down the gradient for Q* > 0.

---

## Corrosion — Deal-Grove oxidation and Peck humidity life

**Module:** `dynameta.reliability.corrosion`   **REL9**

Environmental corrosion/oxidation/humidity mechanisms.  Low priority for a hermetically
sealed chip; real for unencapsulated test structures.

**Driver note:** ambient humidity/contamination are external inputs not computable from
the operating solve.

See [[Physics XV Reliability Physics]] § Corrosion, [[Guide Reliability Analysis Workflow]].

### `deal_grove_thickness_m`

```python
def deal_grove_thickness_m(
    t_s,                # time [s], >= 0; broadcasts
    *,
    A_m: float,         # Deal-Grove linear constant [m], > 0
    B_m2_s: float,      # Deal-Grove parabolic constant [m²/s], > 0
    x0_m: float = 0.0,  # initial oxide thickness [m], >= 0
) -> np.ndarray:
```

Oxide thickness [m] from the Deal-Grove closed form
`x² + Ax = B(t + tau)` → `x = (A/2)(sqrt(1 + 4B(t+tau)/A²) − 1)`.
t = 0 → x0 exactly.  Thin limit: `x ~ (B/A)t`; thick limit: `x ~ sqrt(Bt)`.

### `deal_grove_rate_arrhenius`

```python
def deal_grove_rate_arrhenius(
    T_K: float,
    *,
    B0_m2_s: float,     # parabolic rate pre-exponential [m²/s], > 0
    Ea_B_eV: float,     # parabolic activation energy [eV]; Si/SiO₂ dry ~1.23 eV
    BA0_m_s: float,     # linear rate pre-exponential [m/s], > 0
    Ea_BA_eV: float,    # linear activation energy [eV]; Si/SiO₂ dry ~2.0 eV
) -> tuple[float, float]:
```

Returns `(B, B/A)` at temperature T; derive `A = B / (B/A)` for use in
`deal_grove_thickness_m`.

### `peck_time_to_failure_s`

```python
def peck_time_to_failure_s(
    RH_percent,         # relative humidity [%], in (0, 100]; broadcasts
    T_K,                # temperature [K], > 0; broadcasts
    *,
    A_s: float,         # prefactor [s], > 0; calibration-bearing
    n_exp: float = 2.7, # humidity exponent; typ. 2.5–3
    Ea_eV: float = 0.8, # activation energy [eV]; typ. 0.7–0.9
) -> np.ndarray:
```

Peck humidity life [s]: `t_fail = A × RH^(-n) × exp(Ea/kBT)`.

### `peck_af`

```python
def peck_af(
    *,
    RH_use: float,      RH_stress: float,    # relative humidity [%]
    T_use_K: float,     T_stress_K: float,   # temperatures [K]
    n_exp: float = 2.7,
    Ea_eV: float = 0.8,
) -> float:
```

Peck acceleration factor `AF = t_use / t_stress` (> 1 for a harsher stress chamber,
e.g. 85/85 vs office ambient).

---

## Leakage — Gate-oxide tunneling (Fowler-Nordheim + direct tunneling)

**Module:** `dynameta.reliability.leakage`   **R16**

Gate-oxide tunneling leakage: the static gate-leakage pathway of the biased metasurface
stack and a Joule source for the electro-thermal loop.  Temperature-insensitive by design
(no Arrhenius factor) — contrast TDDB/BTI.

**h-vs-hbar convention:** A_FN uses the full Planck constant `h = 2π ℏ`, not ℏ.
SiO₂ defaults: φ_b = 3.1 eV, m_ox = 0.42 m₀, giving A_FN ≈ 1.18×10⁻⁶ A/V²,
B_FN ≈ 2.42×10¹⁰ V/m (242 MV/cm; literature 230–260 MV/cm).

See [[Physics XV Reliability Physics]] § Leakage, [[Guide Reliability Analysis Workflow]].

### `fn_coefficients`

```python
def fn_coefficients(
    m_ox_over_m0: float,  # tunneling effective mass ratio (SiO₂ = 0.42), > 0
    phi_b_eV: float,      # barrier height [eV] (SiO₂ = 3.1), > 0
) -> tuple[float, float]:
```

Returns `(A_FN [A/V²], B_FN [V/m])` from the WKB triangular-barrier integrals:
`A_FN = q³ m₀ / (8π h m_ox φ_J)`, `B_FN = (4/3) sqrt(2 m_ox) φ_J^(3/2) / (q ℏ)`.

### `fowler_nordheim_current`

```python
def fowler_nordheim_current(
    E_V_m,               # oxide field magnitude [V/m]; broadcasts
    *,
    m_ox_over_m0: float = 0.42,
    phi_b_eV: float = 3.1,
) -> np.ndarray:
```

`J_FN(E) = A_FN E² exp(-B_FN / E)` [A/m²].  E ≤ 0 → 0 exactly.

### `direct_tunneling_current`

```python
def direct_tunneling_current(
    V_ox_V,              # oxide voltage drop magnitude [V]; broadcasts
    t_ox_m: float,       # oxide thickness [m], > 0
    *,
    m_ox_over_m0: float = 0.42,
    phi_b_eV: float = 3.1,
) -> np.ndarray:
```

Trapezoidal-WKB tunneling [A/m²] with the Schuegraf-Hu exponent:
`J_DT = A_FN E² exp(-B_FN g(V/φ_b) / E)`, `g(u) = 1 − (1−min(u,1))^(3/2)`.
At V_ox ≥ φ_b reduces exactly to Fowler-Nordheim.  V ≤ 0 → 0 exactly.

### `OxideLeakageParams` dataclass

```python
@dataclass(frozen=True)
class OxideLeakageParams:
    t_ox_m: float               # oxide thickness [m], > 0
    phi_b_eV: float = 3.1       # barrier height [eV] (SiO₂ default)
    m_ox_over_m0: float = 0.42  # tunneling effective mass ratio (SiO₂ default)
    enabled: bool = False        # off-switch: False -> 0.0 EXACTLY
```

Methods:
- `.leakage_J_A_m2(V_ox_V)` — direct-tunneling current density [A/m²]
  (`direct_tunneling_current`); 0.0 when disabled.
- `.joule_W_m3(V_ox_V)` — volumetric leakage heating `Q = J × E = J × V_ox / t_ox`
  [W/m³]; the electrothermal FEM seam input.

---

## MTTF aggregation — Acceleration factors and system lifetime

**Module:** `dynameta.reliability.mttf`   **REL10**

Umbrella for making per-mechanism lifetimes comparable, extrapolating accelerated-stress
measurements to use conditions, and aggregating them into one device lifetime / FIT.

See [[Physics XV Reliability Physics]] § MTTF aggregation, [[Guide Reliability Analysis Workflow]].

### `arrhenius_af`

```python
def arrhenius_af(
    Ea_eV: float,         # activation energy [eV], >= 0
    T_use_K: float,       # use temperature [K], > 0
    T_stress_K: float,    # stress temperature [K], > 0
) -> float:
```

Arrhenius acceleration factor `AF = exp((Ea/kB)(1/T_use − 1/T_stress))`.
AF > 1 when the stress is hotter than use.  Parenthesization: `(Ea/kB) × (1/Tu − 1/Ts)`,
NOT `Ea / (kB × (1/Tu − 1/Ts))` (the latter overflows).

### `field_af`

```python
def field_af(
    gamma_per_unit: float,  # field/voltage acceleration coefficient [per unit of X], >= 0
    X_use: float,           # use-condition drive value (V, MV/cm, ...)
    X_stress: float,        # stress-condition drive value
) -> float:
```

Exponential field/voltage acceleration: `AF = exp(gamma × (X_stress − X_use))`.
AF > 1 when the stress drive exceeds use.

### `mttf_use_from_stress`

```python
def mttf_use_from_stress(mttf_stress_s: float, af: float) -> float:
```

Extrapolate `MTTF_use = MTTF_stress × AF` [s].

### `system_mttf`

```python
def system_mttf(mttfs_s) -> float:
```

Competing-risks (series / weakest-link) system MTTF for exponential per-mechanism lives:
`1/MTTF_sys = Σ_i 1/MTTF_i`.  Immortal mechanisms (inf) drop out; an all-immortal
system returns inf.

### `fit_per_1e9_hours`

```python
def fit_per_1e9_hours(mttf_s: float) -> float:
```

Failures-in-time: `FIT = 1e9 / MTTF[hours]`.  Returns 0 for an immortal mechanism.

### `weibull_earliest_t63`

```python
def weibull_earliest_t63(
    t63_single_s: float,  # characteristic life of one element [s], > 0
    n_elements: int,      # number of iid elements (e.g. pixel count), >= 1
    beta: float,          # Weibull shape parameter, > 0
) -> float:
```

Characteristic (63.2%) life of the FIRST failure among n iid Weibull(beta, t63_single)
elements: `t63_array = t63_single / n^(1/beta)` — exact order-statistic identity.
An N-pixel metasurface fails at its first pixel.

---

## Driver seam

**Module:** `dynameta.drivers.reliability_glue`

Pure-numpy adapters that convert rich simulation result objects
(`CarrierField`, `OpticalResult`, `ElectroThermalResult`) into the plain physical
quantities the reliability post-processors expect.  All adapters are total functions
(no hidden state) and compose into sweep post-processing loops over
`List[SweepRow]` or `List[CarrierField]`.

### `contact_current_A`

```python
def contact_current_A(carrier_field, contact_name: str) -> Optional[float]:
```

Terminal current [A] from `CarrierField.extras['contact_currents_A']`.  Returns `None`
when the key is absent (equilibrium / Poisson-only solve, or extraction failure) — callers
must treat `None` as "no current available", not zero.

### `contact_current_density_from_field`

```python
def contact_current_density_from_field(
    carrier_field,
    contact_name: str,
    *,
    width_m: float,     # trace width [m]
    thickness_m: float, # trace thickness [m]
) -> Optional[float]:
```

`|J|` [A/m²] through a rectangular trace cross-section for a named contact.
`None` when no current is available.

### `em_mttf_from_carrier_field`

```python
def em_mttf_from_carrier_field(
    carrier_field,
    contact_name: str,
    *,
    width_m: float,
    thickness_m: float,
    T_K: float,           # junction/trace temperature [K]
    params: EmParams,     # anchor with EmParams.calibrated() first
    length_m: Optional[float] = None,  # enables Blech immortality check
) -> Optional[float]:
```

Black-equation MTTF [s] for the interconnect fed by `contact_name` at temperature T_K.
Folds the Blech immortality check when `length_m` is given (inf = immortal).
`None` when no terminal current is available.

### `absorbed_fraction`

```python
def absorbed_fraction(
    optical_result,
    region: Optional[str] = None,  # None = total absorption; str = named layer/region
) -> float:
```

Absorbed FRACTION of incident power from an `OpticalResult`.
`region=None` uses `A_independent` if available, else `A = 1 − R − T`.
Raises (rather than silently returning 0) on a missing region name — a missing name is
layer-name drift, not zero absorption.

### `tmm_absorption_by_layer_name`

```python
def tmm_absorption_by_layer_name(optical_result, design) -> Dict[str, float]:
```

Re-keys a TMM `per_region_absorption` (keyed `'slab_<i>'`, indexed top-first from the
superstrate side) by the design's layer names.  Raises on a non-TMM (already name-keyed
FEM) map and on a slab/layer count mismatch (e.g. graded `n_slices` stacks).

### `cw_damage_threshold_from_stack`

```python
def cw_damage_threshold_from_stack(
    build_stack_at_T: Callable[[float], object],  # T_K -> LayeredStack
    lambda_m: float,       # operating wavelength [m]
    node: ThermalNode,
    *,
    T_max_K: float = 2000.0,
) -> float:
```

Critical CW irradiance [W/m²] (thermal-runaway bifurcation) of a temperature-dependent
stack: `build_stack_at_T(T_K)` → `LayeredStack` (e.g. ITO Drude damping at
`MatthiessenGamma(T)`).  Composed REL5 workflow — absorption from the stack, then the
runaway bisection.

### `oxide_stress_from_electrothermal`

Re-exported from `dynameta.reliability.tddb`; see the TDDB section above.

### `tddb_tbd_from_electrothermal`

```python
def tddb_tbd_from_electrothermal(
    et_result,
    oxide_layer_name: str,
    params: TddbParams,   # anchor with TddbParams.calibrated() first
) -> float:
```

Time-to-breakdown [s] of the named oxide layer under the converged electro-thermal
stress: `(|mean E_z|, mean T)` of that layer via `oxide_stress_from_electrothermal`,
fed into `params.tbd_s` (E-model).

---

## See also

- [[Physics XV Reliability Physics]] — derivations and literature sources for all
  models in this reference
- [[Guide Reliability Analysis Workflow]] — end-to-end worked example: pulling stress
  from a simulation result, anchoring calibration constants, and combining per-mechanism
  lifetimes into a system FIT
- [[Physics X Thermal and Electro-Thermal Physics]] — the Joule heating and
  electro-thermal solver that feeds the TDDB, BTI, and LIDT stress inputs
