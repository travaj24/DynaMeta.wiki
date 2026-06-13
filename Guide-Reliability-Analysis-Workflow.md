# Guide — Reliability Analysis Workflow

This guide shows how to turn a completed DynaMeta simulation into calibrated
lifetime estimates.  The reliability models in `dynameta/reliability/` are
pure-NumPy post-processors: they consume plain physical quantities (oxide field,
temperature, current density, absorbed fraction) and return lifetimes, FIT
numbers, and Weibull statistics.  The `drivers/reliability_glue.py` module is
the seam that extracts those quantities from the richer result objects your
solvers produce (`ElectroThermalResult`, `CarrierField`, `OpticalResult`) and
feeds them directly to the models.

See the end-to-end worked example in
`examples/electrothermal_reliability.py` and the physics background in
[[Physics XV Reliability Physics]].

---

## 1. Run the upstream simulation

Every reliability path starts with a converged physics result.  The three
result types used most often are shown here.

```python
from dynameta.carriers.electrothermal import (
    ElectroThermalLayer, solve_electrothermal_picard
)

LAYERS = [
    ElectroThermalLayer("metal",  100e-9, eps_static=1e4,  k_thermal=180.0, sigma_S_m=0.0),
    ElectroThermalLayer("hfo2",    10e-9, eps_static=20.0, k_thermal=1.1,   sigma_S_m=0.0),
    ElectroThermalLayer("ito",    100e-9, eps_static=9.3,  k_thermal=8.0,
                        sigma_S_m=lambda T: 15.0 * (1.0 + 2.0e-3 * (T - 300.0))),
]

et_result = solve_electrothermal_picard(
    LAYERS, V_bias=2.0, period_x_m=400e-9, period_y_m=400e-9,
    T_sink_K=300.0, max_iter=40, tol_T_K=1e-4
)
# et_result.E_result  -- electrostatic field per layer
# et_result.T_per_layer -- converged temperature [K] per layer
```

For electromigration you need a drift-diffusion or DEVSIM solve that threads
terminal currents into `CarrierField.extras['contact_currents_A']`.  For
optical damage you need an `OpticalResult` (TMM or FEM) that carries
`per_region_absorption` or at minimum `A` / `A_independent`.

---

## 2. Extract stress quantities

Import the glue helpers.  They are all total functions with no hidden state —
safe to call inside a sweep loop over hundreds of bias or temperature points.

```python
from dynameta.drivers import (
    em_mttf_from_carrier_field,
    tddb_tbd_from_electrothermal,
    absorbed_fraction,
    cw_damage_threshold_from_stack,
)
from dynameta.reliability.tddb import oxide_stress_from_electrothermal
```

### Oxide field and temperature (TDDB)

`oxide_stress_from_electrothermal` reads `|mean_Ez|` and `T_per_layer` for
the named layer directly from an `ElectroThermalResult`.  The layer name
must match the `ElectroThermalLayer.name` you passed to the stack — layer-name
drift raises, it does not silently return zero.

```python
E_ox_V_m, T_K = oxide_stress_from_electrothermal(et_result, "hfo2")
# E_ox_V_m  -- magnitude of the mean normal field [V/m]
# T_K       -- mean layer temperature [K]
```

### Current density (electromigration)

Terminal current (in amperes) is stored by the DEVSIM builders in
`carrier_field.extras['contact_currents_A']`.  Pass the contact name and the
trace cross-section geometry.  `contact_current_density_from_field` returns
`None` — not zero — when no current is available (equilibrium or Poisson-only
solves do not carry terminal current).  Always guard on `None`.

```python
from dynameta.drivers.reliability_glue import contact_current_density_from_field

J = contact_current_density_from_field(
    carrier_field, "drain",
    width_m=500e-9, thickness_m=100e-9
)
if J is None:
    print("No terminal current — EM skipped (equilibrium solve?)")
```

### Absorbed fraction (optical damage / thermal load)

`absorbed_fraction` with `region=None` returns total absorption from
`OpticalResult.A_independent` (the loss-integral path, which is the exact sum
of the per-region map) or falls back to `1 - R - T`.  Pass a region name to
address a single layer; TMM keys are `'slab_<i>'` (top-first) — use
`tmm_absorption_by_layer_name` to re-key them by design layer name.

```python
from dynameta.drivers.reliability_glue import (
    absorbed_fraction, tmm_absorption_by_layer_name
)

A_total = absorbed_fraction(optical_result)                   # total, (0, 1)
A_ito   = absorbed_fraction(optical_result, region="ito")     # FEM: region label
# For a TMM result, re-key by design layer name first:
# by_name = tmm_absorption_by_layer_name(optical_result, design)
# A_ito   = by_name["ito"]
```

---

## 3. Feed stress quantities to the reliability models

### TDDB — time-to-breakdown from an electro-thermal result

The high-level glue function combines extraction and model evaluation in one
call.  Calibrate `TddbParams` first (see Section 4).

```python
from dynameta.reliability.tddb import TddbParams
from dynameta.drivers import tddb_tbd_from_electrothermal

params = TddbParams.calibrated(
    E_ox_V_m=5.0e8, T_K=398.0, tbd_s=1.0e4,   # your qualification point
    gamma_E_per_MV_cm=3.0, Ea_eV=0.7, beta=1.5
)

t_bd = tddb_tbd_from_electrothermal(et_result, "hfo2", params)
print(f"t_BD = {t_bd:.3e} s")
```

Internally `tddb_tbd_from_electrothermal` calls `oxide_stress_from_electrothermal`
and then `params.tbd_s(E_ox, T_K)` — the two-step path is available if you
need the intermediate `(E_ox, T_K)` pair for logging or plotting.

### Electromigration — Black MTTF from a carrier field

```python
from dynameta.reliability.em import EmParams
from dynameta.drivers import em_mttf_from_carrier_field

em_params = EmParams.calibrated(
    J_A_m2=1.0e10, T_K=398.0, mttf_s=3.6e9,   # qualification point
    n_exp=2.0, Ea_eV=0.55
)

mttf_em = em_mttf_from_carrier_field(
    carrier_field, "drain",
    width_m=500e-9, thickness_m=100e-9,
    T_K=T_operating,
    params=em_params,
    length_m=5e-6       # optional: enables the Blech immortality check
)
# None  -> no terminal current available (guard before using the value)
# inf   -> Blech-immortal line (J*L < (J*L)_crit)
if mttf_em is not None:
    print(f"EM MTTF = {mttf_em:.3e} s")
```

The Blech criterion `J * L < (J*L)_crit` (default `jl_crit_A_m = 2e5 A/m`)
returns `float('inf')` — the line is immortal.  Pass `length_m` whenever you
have the interconnect length.

### CW laser damage threshold from a temperature-dependent stack

`cw_damage_threshold_from_stack` handles the thermal-runaway case where
absorption itself grows with temperature (e.g. ITO near ENZ): it calls the
`stack_absorbed_of_T` closure and bisects for the critical irradiance.  Passing
a fixed-T absorption removes the bifurcation and the bisection converges to the
linear answer.

```python
from dynameta.core.layered import LayeredStack, LayeredSlab
from dynameta.reliability.lidt import ThermalNode
from dynameta.drivers import cw_damage_threshold_from_stack

def stack_at_T(T_K):
    # rebuild the optical stack at this temperature
    eps = ito_drude_eps(lambda_m=1.31e-6, T_K=T_K)
    return LayeredStack(1.0+0j, 1.45+0j, [LayeredSlab(310e-9, eps=eps)])

node = ThermalNode(R_th_K_W=2.0e4, C_th_J_K=1.0e-9, area_m2=(50e-6)**2)

I_crit = cw_damage_threshold_from_stack(stack_at_T, lambda_m=1.31e-6, node=node)
print(f"CW runaway threshold: {I_crit:.3e} W/m^2")
```

---

## 4. Calibration

> **Every prefactor defaults to 1.0 and MUST be anchored before use.**
>
> `TddbParams.tau0_s = 1.0` and `EmParams.A_s = 3.6e6` are placeholders, not
> process values.  A simulation run with uncalibrated prefactors produces numbers
> that look plausible but are meaningless.  Always call `.calibrated()` on a
> qualified stress-test data point before computing any lifetime.

The `.calibrated()` classmethods invert the model at a single `(stress,
measured-lifetime)` point to find the prefactor, then freeze the object:

```python
# TDDB: anchor tau0 on one accelerated-stress data point
params = TddbParams.calibrated(
    E_ox_V_m=5.0e8,   # oxide field at the stress test [V/m]
    T_K=398.0,         # junction temperature at the stress test [K]
    tbd_s=1.0e4,       # measured median time-to-breakdown [s]
    gamma_E_per_MV_cm=3.0,   # field-acceleration coefficient [/(MV/cm)]
    Ea_eV=0.7,                # thermal activation energy [eV]
    beta=1.5                  # Weibull shape parameter
)

# EM: anchor A_s on one qualification point (geometry-class-specific!)
em_params = EmParams.calibrated(
    J_A_m2=1.0e10,    # current density at the qualification point [A/m^2]
    T_K=398.0,         # temperature at the qualification point [K]
    mttf_s=3.6e9       # measured MTTF [s]
)
```

The returned objects are frozen `dataclass` instances.  The slopes (`gamma_E`,
`Ea_eV`, `n_exp`) extrapolate from the anchor to your operating condition — do
not adjust them without a new multi-point fit.

A_s in `EmParams` is geometry-scaled: a 500 nm contact trace and a 5 µm
redistribution line differ by roughly `1e4–1e5×`.  Calibrate separately for
each geometry class in your process.

---

## 5. Competing-risks aggregation

Independent failure mechanisms compete in series: the device fails at the first
mechanism to trigger.  Under the exponential-lifetime approximation the hazard
rates add:

```
1 / MTTF_sys = 1/MTTF_TDDB + 1/MTTF_EM + 1/MTTF_BTI + ...
```

Immortal mechanisms (`float('inf')`, e.g. a Blech-immortal line) contribute
zero rate and drop out automatically.

```python
from dynameta.reliability.mttf import system_mttf, fit_per_1e9_hours, weibull_earliest_t63

mttf_sys = system_mttf([t_bd, mttf_em, mttf_bti])   # [s]; any inf drops out
fit      = fit_per_1e9_hours(mttf_sys)               # FIT = 1e9 / MTTF[hr]
print(f"System MTTF = {mttf_sys/3600/24/365:.1f} years,  FIT = {fit:.2f}")
```

For a metasurface array of N pixels, the array fails at the first pixel
(Weibull weakest-link, exact — not an approximation):

```python
t63_array = weibull_earliest_t63(t63_single_s=t_bd, n_elements=N_pixels, beta=1.5)
```

Acceleration factors let you extrapolate a short stress test to use conditions:

```python
from dynameta.reliability.mttf import arrhenius_af, field_af, mttf_use_from_stress

af_T   = arrhenius_af(Ea_eV=0.7, T_use_K=333.0, T_stress_K=398.0)
af_E   = field_af(gamma_per_unit=3.0, X_use=3.0e8, X_stress=5.0e8)   # V/m
mttf_use = mttf_use_from_stress(mttf_stress_s=1.0e4, af=af_T * af_E)
```

---

## Unit conventions

> All quantities passed to the reliability models use SI throughout:
>
> - **Oxide field**: V/m (the models convert to MV/cm internally — do not
>   pre-convert).
> - **Temperature**: Kelvin (never Celsius).
> - **Current density**: A/m² (not A/cm²).
> - **Absorbed fraction**: dimensionless (0, 1) — never watts.
> - **Humidity** (Peck/corrosion model): percent RH (not fractional).
> - **Activation energy** `Ea_eV`: eV.  The Norris-Landzberg `E_a_K` parameter
>   is already E_a / k_B in Kelvin — do not divide by k_B again.
>
> Breaking the unit convention silently produces a finite, positive answer that
> is wrong by many orders of magnitude.  Cross-check every new calibration
> point against the literature slope bands in the `TddbParams` and `EmParams`
> docstrings.

---

## No-silent-failure returns

The glue layer enforces DynaMeta's house rule: missing data raises or returns
`None`, never 0.

| Situation | Return |
|---|---|
| `contact_current_A`: key absent from `extras` | `None` |
| `contact_current_density_from_field`: current unavailable | `None` |
| `em_mttf_from_carrier_field`: current unavailable | `None` |
| `em_mttf_from_carrier_field`: Blech-immortal line | `float('inf')` |
| `absorbed_fraction`: `region` not in map | `KeyError` (not 0) |
| `absorbed_fraction`: map or result absent | `ValueError` (not 0) |
| `tmm_absorption_by_layer_name`: FEM map passed | `ValueError` |

Guard `None` returns before passing values into `system_mttf` — the aggregator
requires every MTTF to be `> 0` (or `inf`).

---

## See also

- [[Physics XV Reliability Physics]] — mechanism physics, activation energies,
  Weibull statistics, acceleration factors.
- [[Function Reference Reliability]] — complete API: every model, constant, and
  signature.
- [[Physics X Thermal and Electro-Thermal Physics]] — the electro-thermal Picard
  solver that produces `ElectroThermalResult`.
