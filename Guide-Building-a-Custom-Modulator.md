# Guide — Building a Custom Modulator

This guide walks you through declaring a new metasurface modulator device from
scratch using the DynaMeta declarative data model. It does not assume any prior
device; it builds up each piece of the `Design` one step at a time, shows two
or three concrete variations at each stage, and ends with the complete pipeline
call and how to read the results.

If you are running a Park 2021 replica for the first time, start with
[[Tutorial The Park 2021 Modulator]] instead. This guide is for the moment you
want to change the geometry, the active material, the carrier physics, or the
optical backend.

> **Conventions reminder.** DynaMeta uses SI throughout (metres, kg, rad/s) with
> the sole exception of `wavelengths_nm` in the `Sweep`. The time convention is
> e^{−iωt}; metals have Re(ε) < 0; the carrier Drude bridge expects an
> `exp(−iωt)` optical model. Gate-oxide `eps_static_dc` is the measured thin-film
> DC permittivity, not the crystalline DFPT value. All sign and unit rules are
> catalogued in [[Theory and Conventions]].

---

## 1. Choose your materials and register them

Every material in the device must be in a `MaterialRegistry` before you build
any geometry. The three material *roles* — semiconductor, metal, and dielectric —
are determined by what fields you pass to `Material`, not by position in the
stack.

| Role | How to signal it | Required extra field |
|---|---|---|
| Semiconductor | `transport=TransportModel(...)` | none (the transport carries its own `eps_static`) |
| Metal | `is_metal=True` | none |
| Dielectric (gate oxide) | neither flag | `eps_static_dc=...` if adjacent to a semiconductor |
| Passive dielectric / air | neither flag | none |

**The `eps_static_dc` requirement on gate oxides.** Stage 1 (the carrier solver)
computes the electrostatic potential by solving Poisson's equation. It reads the
DC permittivity of every non-semiconductor layer in the gate stack from
`eps_static_dc`. If you omit it on a gate oxide, DynaMeta raises at Design
construction time. Use measured thin-film values (HfO2 ≈ 18, Al2O3 ≈ 9, SiO2
≈ 3.9); crystalline database numbers are systematically too high.

```python
from dynameta.materials import (
    Material, MaterialRegistry, ConstantOptical, DrudeOptical,
    TabulatedOptical, TransportModel, M_E)
import numpy as np

Q_E = 1.602176634e-19

# Background electron density and optical Drude parameters for the
# active semiconductor (ITO, Park 2021 Fig S2 fit).
ITO_N_BG    = 4.0e20 * 1e6          # m^-3
ITO_M_OPT   = 0.225 * M_E
ITO_GAMMA   = 1.1e14                 # rad/s
ITO_M_LOW   = 0.27  * M_E
ITO_KANE_ALPHA = 0.5

def ito_dos_mass(n_m3):
    """Kane non-parabolic DOS mass — required by TransportModel for the
    Fermi-Dirac fill and the degenerate diffusion correction."""
    n = np.maximum(np.asarray(n_m3, dtype=np.float64), 1e10)
    HBAR = 1.054571817e-34
    KF = (3.0 * np.pi**2 * n) ** (1.0 / 3.0)
    E_F = HBAR**2 * KF**2 / (2.0 * ITO_M_LOW)
    return ITO_M_LOW * np.sqrt(1.0 + 2.0 * ITO_KANE_ALPHA * E_F / Q_E)

def build_materials(physics: str = "equilibrium") -> MaterialRegistry:
    mob = (None if physics == "equilibrium"
           else (lambda n: np.full_like(np.asarray(n, float), 30e-4)))

    reg = MaterialRegistry()
    # Passive dielectrics / superstrate / substrate
    reg.add(Material("air",   ConstantOptical(1.0 + 0j)))
    reg.add(Material("Si",    ConstantOptical(12.0 + 0j)))
    # Gate oxides: optical eps for Stage 3, eps_static_dc for Stage 1
    reg.add(Material("Al2O3", ConstantOptical(2.756 + 0j), eps_static_dc=9.0))
    reg.add(Material("HfO2",  ConstantOptical(4.0 + 0j),   eps_static_dc=18.0))
    # Metals
    reg.add(Material("Al-Nd", ConstantOptical(-180 + 30j), is_metal=True))
    reg.add(Material("Au",    ConstantOptical(-100 +  8j), is_metal=True))
    # Active semiconductor — carries BOTH an optical Drude model and a
    # TransportModel that drives Stage 1.
    reg.add(Material("ITO",
        optical=DrudeOptical(eps_inf=4.25, m_opt_kg=ITO_M_OPT,
                              gamma_rad_s=ITO_GAMMA),
        transport=TransportModel(
            n_bg_m3=ITO_N_BG,
            eps_static=9.5,
            dos_mass_kg_of_n_m3=ito_dos_mass,
            band_gap_eV=3.6, chi_eV=4.5,
            physics=physics,
            mobility_m2Vs_of_n_m3=mob),
        pretty_name="ITO (indium tin oxide)"))
    return reg
```

**Variation — switch to `drift_diffusion`.** Pass `physics="drift_diffusion"` and
supply a `mobility_m2Vs_of_n_m3` callable. The carrier profile is then computed
by the full Scharfetter-Gummel DD solver rather than the equilibrium
Fermi-Dirac model. For an isolated gate-capacitor device the two profiles agree;
the DD path matters when there is a lateral current path, an applied source-drain
bias, or a heterojunction. See [[Guide Choosing a Carrier Solver]].

**Variation — tabulated optical data.** Swap `ConstantOptical` for
`TabulatedOptical` when you have measured ε(λ) data:

```python
import numpy as np
from dynameta.materials import TabulatedOptical

lam_nm = np.array([1200., 1300., 1400., 1500., 1600., 1700., 1800.])
eps_r  = np.array([ 2.10,  2.08,  2.07,  2.06,  2.05,  2.04,  2.04])
eps_i  = np.array([ 0.001, 0.001, 0.002, 0.002, 0.002, 0.003, 0.003])
reg.add(Material("SiN",
    TabulatedOptical(wavelengths_nm=lam_nm, eps=eps_r + 1j * eps_i)))
```

`TabulatedOptical` interpolates within the supplied range and raises on
extrapolation — it will not silently return a boundary value outside your data.

See [The Declarative Data Model § 5](The-Declarative-Data-Model) and [[Function Reference Materials]] for
the full `OpticalModel` family.

---

## 2. Define the unit cell

```python
from dynameta.geometry import UnitCell

cell = UnitCell.square(370e-9)                           # 370 nm square
# cell = UnitCell(period_x_m=600e-9, period_y_m=600e-9) # explicit square
# cell = UnitCell(period_x_m=500e-9, period_y_m=300e-9) # rectangular
```

The cell spans `[0, period_x] × [0, period_y]`. `cell.lattice_symmetry()`
returns `"c4v"` for a square, `"c2v"` for a rectangle. This symmetry, combined
with the inclusion geometry, determines `design.device_symmetry()` — the gate
for the `SeparableXYLift` that reconstructs the 3-D carrier field from the 2-D
DEVSIM solve (see step 5).

---

## 3. Choose inclusion shapes and build the stack

A `Layer` has a *background material* that fills the entire cell and an optional
list of sub-cell `Inclusion`s. The background is always present; a void is
`background_material="air"` with no inclusion.

**Convenience constructors** (take the cell as first argument):

```python
from dynameta.geometry import centered_square, centered_rectangle, centered_circle

centered_square(cell, 175e-9)      # Rectangle at cell centre, side 175 nm
centered_circle(cell, 90e-9)       # Circle at cell centre, radius 90 nm
centered_rectangle(cell, 200e-9, 100e-9)   # width × height
```

For explicit placement, construct a `CrossSection` directly:

```python
from dynameta.geometry.cross_section import Rectangle, Circle

# Off-centre square patch (breaks device symmetry — see step 5)
Rectangle(cx_m=200e-9, cy_m=185e-9, width_m=175e-9, height_m=175e-9)
# y-invariant grating line spanning the full period
Rectangle(cx_m=cell.period_x_m / 2, cy_m=cell.period_y_m / 2,
          width_m=0.5 * cell.period_x_m, height_m=cell.period_y_m)
```

**Variation A — round patch (reflection modulator):**

```python
from dynameta.geometry import Stack, Layer, Inclusion, centered_circle

layers = [
    Layer("mirror",      70e-9, "Al-Nd"),
    Layer("lower_al2o3",  1e-9, "Al2O3"),
    Layer("lower_hfo2",   7e-9, "HfO2"),
    Layer("ito",          5e-9, "ITO"),
    Layer("upper_hfo2",   7e-9, "HfO2"),
    Layer("upper_al2o3",  1e-9, "Al2O3"),
    Layer("patch",       50e-9, "air",
          inclusions=[Inclusion(centered_circle(cell, 90e-9), "Au")]),
]
stack = Stack(layers=layers, superstrate_material="air", substrate_material="Si")
```

Layers are listed **bottom-to-top**. `Stack.z_intervals()` places the bottom of
the first layer at z = 0 and accumulates thickness upward.

**Variation B — square patch (the Park 2021 baseline):**

```python
from dynameta.geometry import centered_square

layers[-1] = Layer("patch", 50e-9, "air",
                   inclusions=[Inclusion(centered_square(cell, 175e-9), "Au")])
```

**Variation C — lamellar grating (y-invariant Au lines, enables RCWA fast
path):**

```python
from dynameta.geometry.cross_section import Rectangle

DUTY = 0.5
lines = Rectangle(cell.period_x_m / 2, cell.period_y_m / 2,
                  DUTY * cell.period_x_m, cell.period_y_m)
layers[-1] = Layer("grating", 50e-9, "air",
                   inclusions=[Inclusion(lines, "Au")])
```

A `Rectangle` that spans the full y period is detected by the RCWA bridge as a
lamellar 1-D structure, which enables the faster Li-1997 factorisation. The same
geometry is also within the PMM analytic-segment scope, making it usable as a
cross-method referee.

**Variation D — transmission device with a substrate channel.** Simply place the
semiconductor channel in a layer above the substrate and choose a transparent
substrate:

```python
layers = [
    Layer("sub_buffer",  200e-9, "Si"),       # thick transparent substrate
    Layer("gate_ox",      10e-9, "HfO2"),
    Layer("channel",       5e-9, "ITO"),
    Layer("spacer",       10e-9, "HfO2"),
    Layer("gate_metal",   30e-9, "air",
          inclusions=[Inclusion(centered_square(cell, 200e-9), "Au")]),
]
stack = Stack(layers=layers, superstrate_material="air", substrate_material="Si")
```

`run_pipeline` returns both `R` and `T` from the `OpticalResult`; for a
transmission device you read `row.result.T`.

---

## 4. Place electrodes

An `Electrode` attaches to a named layer with a footprint and a role:

```python
from dynameta.geometry import Electrode

Electrode("top_contact",  "patch",  centered_square(cell, 175e-9), role="biased")
Electrode("bot_contact",  "mirror", "full",                        role="biased")
Electrode("ito_gnd_left", "ito",    "x_lo", role="ground", fixed_voltage_V=0.0)
Electrode("ito_gnd_right","ito",    "x_hi", role="ground", fixed_voltage_V=0.0)
```

**Footprint options:**

- A `CrossSection` object — the electrode covers that sub-cell shape.
- `"full"` — the electrode covers the entire layer face.
- `"x_lo"`, `"x_hi"`, `"y_lo"`, `"y_hi"` — a thin peripheral strip on the
  named cell edge, for boundary ground contacts. The strip width is derived
  from the mesh refinement spec.

**Role:**

- `"biased"` — the electrode takes its voltage from the `BiasPoint` at solve
  time, keyed by the electrode name.
- `"ground"` — pinned at `fixed_voltage_V` (required for `"ground"` electrodes).

For the round-patch variation, swap the square footprint for the same circle used
in the layer:

```python
patch_cs = centered_circle(cell, 90e-9)
electrodes = [
    Electrode("top_contact",   "patch",  patch_cs, role="biased"),
    Electrode("bot_contact",   "mirror", "full",   role="biased"),
    Electrode("ito_gnd_left",  "ito",    "x_lo",   role="ground", fixed_voltage_V=0.0),
    Electrode("ito_gnd_right", "ito",    "x_hi",   role="ground", fixed_voltage_V=0.0),
]
```

> **Peripheral-ground note.** Edge-selector grounds (`"x_lo"` / `"x_hi"`) pin
> the ITO potential at the cell boundary. Physically the ground pads are
> millimetres away from the optical unit cell, so this over-constrains the
> potential near the edge. It is a documented modelling approximation — see
> [[Physics II Semiconductor Electrostatics]].

---

## 5. Understand `device_symmetry` and the lift

When you call `design.device_symmetry()` you get `"c4v"`, `"c2v"`, or `"none"`.
This matters because Stage 2 (the bridge) must reconstruct a 3-D carrier field
from the 2-D `(x, z)` DEVSIM solve.

- `"c4v"` (square cell + centred symmetric inclusion): the `SeparableXYLift`
  is available and exact — it tiles the 2-D `n(x, z)` profile across the
  transverse plane without further assumptions.
- `"c2v"` (rectangular cell or centred but anisotropic inclusion): a
  separable lift is still valid; the cross-axis independence is lower symmetry.
- `"none"` (off-centre inclusion or asymmetric shape): the bridge falls back to
  a uniform-y lift — the 2-D profile is extruded in y. This is conservative but
  correct; for accurate off-axis structure use a full 3-D carrier solver or
  supply a custom `CarrierSolver` (see step 9).

```python
# Check before you build the Design
print(cell.lattice_symmetry())           # "c4v"
print(centered_circle(cell, 90e-9).intrinsic_symmetry())  # "c4v"
# The Design query
design = Design(...)
print(design.device_symmetry())          # "c4v" if all inclusions centred + symmetric
```

---

## 6. Assemble the Design

```python
from dynameta.geometry import Design
from dynameta.geometry.specs import OpticalSpec

design = Design(
    name="my_round_patch_modulator",
    unit_cell=cell,
    stack=stack,
    electrodes=electrodes,
    materials=build_materials(),
    optical=OpticalSpec(polarization="x", incidence_angle_deg=0.0),
    pretty_name="ITO ENZ round-patch modulator",
)
```

`Design.__post_init__` validates on construction:

- every material name in the stack exists in the registry,
- every electrode points at a real layer,
- every gate-oxide layer adjacent to a semiconductor has `eps_static_dc`,
- electrode names are unique.

Useful derived queries:

```python
design.material_role("ITO")        # -> "semiconductor"
design.material_role("Au")         # -> "metal"
design.semiconductor_layers()      # -> [Layer("ito", ...)]
design.device_symmetry()           # -> "c4v"
design.z_intervals()               # -> {"mirror": (0.0, 70e-9), "lower_al2o3": (...), ...}
```

The `OpticalSpec` fields that matter most for a first build:

| Field | Default | What it controls |
|---|---|---|
| `polarization` | `"x"` | E-field orientation at normal incidence |
| `incidence_angle_deg` | `0.0` | polar angle from normal |
| `lift` | `"auto"` | carrier-field lift strategy; `"auto"` reads `device_symmetry()` |

See [[Function Reference Geometry]] for the full `Mesh2DSpec`, `Mesh3DSpec`, and
`OpticalSpec` field lists.

---

## 7. Declare the sweep

```python
from dynameta.sweep import Sweep, BiasPoint

sweep = Sweep(
    bias_points=[
        BiasPoint({"top_contact": +2.0}, label="patch+2V"),
        BiasPoint({"top_contact": -2.0}, label="patch-2V"),
        BiasPoint({"top_contact":  0.0}, label="patch_0V"),
    ],
    wavelengths_nm=list(range(1200, 1801, 50)),   # 1200–1800 nm in 50 nm steps
)
```

`BiasPoint` voltages are keyed by electrode name. Only `"biased"` electrodes need
to appear; `"ground"` electrodes are always at their `fixed_voltage_V`. If you
omit a biased electrode from the dict its voltage defaults to 0.0 V.

For a quick smoke-check before a full sweep:

```python
sweep_quick = Sweep(
    bias_points=[BiasPoint({"top_contact": +2.0}, "quick+2V")],
    wavelengths_nm=[1300.0, 1500.0, 1700.0])
```

---

## 8. Run the pipeline and read results

```python
from dynameta.pipeline import run_pipeline

rows = run_pipeline(design, sweep, verbose=True)
# rows is a List[SweepRow]; each row has:
#   row.bias_label    str
#   row.lambda_nm     float (nm)
#   row.result        OpticalResult
#     .R              float  reflectance (0–1)
#     .T              float  transmittance (0–1)
#     .A              float  absorptance  (0–1; = 1 − R − T)
#     .r              complex  reflection amplitude
#     .per_region_absorption   dict[str, float] or None

print(f"Completed {len(rows)} (bias, wavelength) solves.")
for row in rows:
    print(f"  {row.bias_label:12s}  λ={row.lambda_nm:.0f} nm"
          f"  R={row.result.R:.4f}  T={row.result.T:.4f}  A={row.result.A:.4f}")
```

**Pivoting to 2-D arrays for analysis:**

```python
from dynameta.results import SweepResults

sr = SweepResults.from_rows(rows)
# sr.R[i_bias, i_lam], sr.T[...], sr.A[...]  — shape (n_bias, n_lam)
# sr.bias_labels, sr.wavelengths_nm
delta_R = sr.R[0, :] - sr.R[1, :]     # modulation depth vs wavelength
```

**Enabling per-layer absorption attribution** (requires the RCWA or PMM optical
backend):

```python
from dynameta.optics.lumenairy_bridge import make_lumenairy_rcwa_solver

rcwa = make_lumenairy_rcwa_solver(n_orders=24, n_slices=12, absorption=True)
rows = run_pipeline(design, sweep, verbose=True, optical_solver=rcwa)

for row in rows:
    pra = row.result.per_region_absorption or {}
    top = sorted(pra.items(), key=lambda kv: -abs(kv[1]))[:4]
    print(f"  {row.bias_label} λ={row.lambda_nm:.0f} nm  A={row.result.A:.4f}"
          f"  top absorbers: {top}")
```

---

## 9. Variations at a glance

### Variation: round patch

Replace `centered_square(cell, 175e-9)` with `centered_circle(cell, 90e-9)` in
the `Layer` inclusions list and in the `Electrode` footprint. All other code is
identical. `design.device_symmetry()` remains `"c4v"` because a `Circle` is
centred and has c4v intrinsic symmetry.

### Variation: switch to drift-diffusion carrier solver

```python
design_dd = Design(
    name="my_modulator_dd",
    unit_cell=cell, stack=stack, electrodes=electrodes,
    materials=build_materials(physics="drift_diffusion"),
    optical=OpticalSpec(polarization="x"),
)
rows = run_pipeline(design_dd, sweep, verbose=True)
```

The only change is passing `physics="drift_diffusion"` to `build_materials`. The
rest of the pipeline is unchanged. For this capacitor geometry the DD profile
agrees with the equilibrium one; the DD path matters for devices with lateral
current paths or source-drain bias.

### Variation: transmission device with substrate channel

Arrange the layer stack so the semiconductor channel sits above the substrate
semi-infinite medium (rather than above a mirror), and ensure the substrate
material is transparent at the wavelengths of interest. `row.result.T` is then
the primary figure of merit.

---

## 10. Advanced: bring-your-own carrier solver or optical geometry

The three pipeline stages communicate through four `runtime_checkable` protocols
(see [Architecture Overview § 3](Architecture-Overview)). You can replace Stage 1 (the carrier
solver) or Stage 3 (the optical geometry and solver) independently.

**Custom carrier solver.** Any object satisfying the `CarrierSolver` protocol
(`regions()` + `solve(bias) -> CarrierField`) can be passed as
`carrier_solver=` to `run_pipeline`. The solver need not involve DEVSIM at all —
it can be a closed-form accumulation model, an ML surrogate, or another TCAD
tool. The only contract is that `CarrierField.regions[name].grid_fields` must
contain `ELECTRON_DENSITY` on a `(x, y)` grid where `"y"` is the through-stack
axis, matching the region name declared by `regions()`:

```python
from dynameta.pipeline import run_pipeline
from examples.byo_carrier_solver import AnalyticAccumulationSolver

solver = AnalyticAccumulationSolver(design)
rows = run_pipeline(design, sweep, carrier_solver=solver)
```

See `examples/byo_carrier_solver.py` and [[Guide Choosing a Carrier Solver]] for
a full walkthrough.

**Custom optical geometry.** Any object satisfying the `OpticalGeometryBuilder`
protocol (`build()`, `mesh_regions()`, `alignment()`) can be passed as
`optical_geometry_builder=` to `run_pipeline`. The critical constraint: periodic
face identifications on the OCC shape must be applied *before* meshing (the
`face.Identify(..., IdentificationType.PERIODIC, transform)` call). They cannot
be retrofitted onto a bare NGSolve mesh; without them `ng.Periodic()` silently
does nothing:

```python
from examples.byo_optical_geometry import CustomSlabBuilder
from dynameta.pipeline import run_pipeline

rows = run_pipeline(design, sweep,
                    optical_geometry_builder=CustomSlabBuilder(period_nm=370.0))
```

See `examples/byo_optical_geometry.py` and [[Guide Choosing an Optical Backend]]
and [[Pluggable Seams]] for the full protocol contracts and alignment coverage
validation.

---

## See also

- [[The Declarative Data Model]] — reference for every field in `UnitCell`,
  `Layer`, `Stack`, `Electrode`, `Material`, and `Design`.
- [[Quickstart]] — minimum viable device in under 20 lines.
- [[Tutorial The Park 2021 Modulator]] — the canonical worked example this guide
  generalises from.
- [[Architecture Overview]] — how the three pipeline stages fit together.
- [[Guide Choosing a Carrier Solver]] — equilibrium vs drift-diffusion vs
  Schrödinger-Poisson vs custom.
- [[Guide Choosing an Optical Backend]] — NGSolve FEM vs RCWA vs PMM vs TMM vs
  FDTD, and when each applies.
- [[Pluggable Seams]] — the four protocols and how to implement each one.
- [[Theory and Conventions]] — sign conventions, unit system, time convention,
  and the DC-vs-optical permittivity split.
- [[Function Reference Geometry]] / [[Function Reference Materials]] — every
  constructor field and default.
- [[Function Reference Pipeline Sweep and Results]] — `run_pipeline`, `SweepRow`,
  `OpticalResult`, `SweepResults`.
