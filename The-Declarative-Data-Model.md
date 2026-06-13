# The Declarative Data Model

DynaMeta is *declarative*: you describe **what the device is**, not how to mesh
or solve it. A complete device is a `Design` — a `UnitCell`, a `Stack` of
`Layer`s, a list of `Electrode`s, and a `MaterialRegistry`. Every object is a
frozen-ish dataclass that carries only geometry and material *names*; the
physics role and the meshing strategy are derived later. This page is the
vocabulary reference; the API signatures are in
[[Function Reference Geometry]] and [[Function Reference Materials]].

The guiding principle, restated from [[Theory and Conventions]]: **materials
carry physics roles; geometry does not.** A `Layer` names a material; whether
that material is a semiconductor, a metal, or a dielectric is read from the
registry at build time.

---

## 1. The unit cell

```python
from dynameta.geometry import UnitCell
cell = UnitCell.square(370e-9)                 # 370 nm square
cell = UnitCell(period_x_m=400e-9, period_y_m=300e-9)   # rectangular
```

The cell spans `[0, period_x] × [0, period_y]` with origin at (0, 0); the centre
is `(period_x/2, period_y/2)`. `cell.lattice_symmetry()` returns `"c4v"` for a
square cell, `"c2v"` for a rectangle — this symmetry gates the choice of
[[Physics V The Drude Bridge|carrier-field lift]].

---

## 2. Cross-sections: the sub-cell shapes

An inclusion or a patterned electrode footprint is a `CrossSection` in absolute
unit-cell coordinates (SI metres). The concrete types:

| Class | Fields | Symmetry |
|---|---|---|
| `Rectangle` | `cx_m, cy_m, width_m, height_m` | c4v if square, else c2v |
| `Circle` | `cx_m, cy_m, radius_m` | c4v (a circle is a superset) |
| `Ellipse` | `cx_m, cy_m, rx_m, ry_m` | c4v if circular, else c2v |
| `RegularPolygon` | `cx_m, cy_m, radius_m, n_sides, rotation_deg` | c4v if `n_sides % 4 == 0` |
| `Polygon` | `points_m` (≥3 vertices) | none (conservative) |

Centred-in-cell convenience constructors take the cell as their first argument:

```python
from dynameta.geometry import centered_square, centered_rectangle, centered_circle
centered_square(cell, 175e-9)         # Rectangle at cell centre, side 175 nm
centered_circle(cell, 90e-9)          # Circle at cell centre, radius 90 nm
```

A cross-section's `intrinsic_symmetry()` matters because the **device symmetry**
— and hence the carrier-lift choice — is the intersection of the lattice
symmetry with every inclusion's symmetry, **and only if the inclusion is
centred**. Any off-centre inclusion drops the device symmetry to `"none"`.

---

## 3. Layers, inclusions, and the stack

A `Layer` is **a background material that fills the whole cell, plus optional
sub-cell `Inclusion`s on top of it**:

```python
from dynameta.geometry import Stack, Layer, Inclusion

Layer("patch", 50e-9, "air",
      inclusions=[Inclusion(centered_square(cell, 175e-9), "Au")])
```

This "background + inclusions" model is more expressive than it looks:

| Device feature | How to express it |
|---|---|
| Uniform film | background only, no inclusions |
| Metal patch / pillar | background `"air"` + a metal inclusion |
| Hole array | background metal + an `"air"`/dielectric inclusion |
| 1-D grating | background + `Rectangle`-stripe inclusions |
| Dimer / multi-element | several inclusions, resolved by descending `priority` |

A `Stack` assembles layers **bottom-to-top** and names the two semi-infinite
media:

```python
Stack(layers=[...], superstrate_material="air", substrate_material="Si")
```

`Stack.z_intervals()` places the bottom of the bottommost layer at z = 0 and
accumulates thickness upward. There is no "vacuum layer shaped like a circle" —
the background always fills the cell; a void is `background_material="air"` with
no inclusion.

A `Feature` (forward-looking) spans an explicit z-range and may cross layer
boundaries — a via, or the stem-and-cap of a T-shaped patch. Features sit above
layer inclusions by default (`priority=10`).

---

## 4. Electrodes

An `Electrode` attaches to a layer with a *footprint* and a *role*:

```python
from dynameta.geometry import Electrode

Electrode("top_contact", "patch", centered_square(cell, 175e-9), role="biased")
Electrode("bot_contact", "mirror", "full", role="biased")
Electrode("ito_gnd", "ito", "x_lo", role="ground", fixed_voltage_V=0.0)
```

- **Footprint** is a `CrossSection`, an edge selector
  (`"x_lo"`, `"x_hi"`, `"y_lo"`, `"y_hi"` — a thin strip on the named cell edge,
  for peripheral ground contacts), or `"full"` (the entire layer face).
- **Role** is `"biased"` or `"ground"`. A `"biased"` electrode takes its voltage
  from the `BiasPoint` at solve time (keyed by the electrode *name*); a
  `"ground"` electrode is pinned at `fixed_voltage_V`.

> **A note on peripheral grounds.** Edge-selector grounds (`"x_lo"`/`"x_hi"`)
> over-pin the ITO potential at the cell boundary, because physically the ground
> pads are millimetres away. This is a documented modelling approximation — see
> [[Physics II Semiconductor Electrostatics]].

---

## 5. The material registry

Materials live in a `MaterialRegistry` and are referenced by name everywhere in
the geometry. The `OpticalModel` (always present) sets the Stage-2/3 optical
permittivity; the optional `TransportModel` makes the material a semiconductor;
`is_metal=True` tags a metal; `eps_static_dc` carries a dielectric's DC
permittivity for Stage 1.

```python
from dynameta.materials import (
    Material, MaterialRegistry, ConstantOptical, DrudeOptical, TransportModel, M_E)

reg = MaterialRegistry()
reg.add(Material("air",   ConstantOptical(1.0 + 0j)))                       # dielectric
reg.add(Material("Au",    ConstantOptical(-100 + 8j), is_metal=True))       # metal
reg.add(Material("HfO2",  ConstantOptical(4.0 + 0j), eps_static_dc=18.0))   # gate oxide
reg.add(Material("ITO",                                                     # semiconductor
    optical=DrudeOptical(eps_inf=4.25, m_opt_kg=0.225 * M_E, gamma_rad_s=1.1e14),
    transport=TransportModel(n_bg_m3=4.0e26, eps_static=9.5,
                             dos_mass_kg_of_n_m3=lambda n: ...)))
```

The `OpticalModel` flavours are `ConstantOptical` (a fixed complex ε),
`TabulatedOptical` (interpolated ε(λ) data, no silent extrapolation),
`RefractiveIndexInfoOptical` (a refractiveindex.info lookup), and `DrudeOptical`
(the density-dependent free-carrier model — the heart of Stage 2). The full set,
plus `ScatteringModel`, `MechanicalProps`, and the `DielectricDB`, is in
[[Function Reference Materials]] and [[Physics V The Drude Bridge]].

---

## 6. Assembling the Design

```python
from dynameta.geometry import Design, Mesh2DSpec, Mesh3DSpec, OpticalSpec

design = Design(
    name="my_modulator",
    unit_cell=cell, stack=stack, electrodes=electrodes, materials=reg,
    # all three specs have sensible defaults; override only what you need:
    mesh_2d=Mesh2DSpec(),                       # Stage-1 DEVSIM (x,z) refinement
    mesh_3d=Mesh3DSpec(),                       # Stage-3 NGSolve OCC mesh
    optical=OpticalSpec(polarization="x", lift="auto"),  # incidence + lift
)
```

`Design.__post_init__` validates the device on construction: every material name
referenced in the stack exists in the registry, every electrode points at a real
layer, and electrode names are unique. Useful derived queries:

- `design.material_role(name)` → `"metal"` / `"semiconductor"` / `"dielectric"`.
- `design.semiconductor_layers()` → the layers Stage 1 will solve.
- `design.device_symmetry()` → `"c4v"` / `"c2v"` / `"none"`, the gate for
  `SeparableXYLift`.

The three spec dataclasses configure the meshing and incidence without touching
the physics; their fields (mesh refinement zones, PML/buffer thicknesses,
incidence angle/azimuth/polarization, the carrier-lift selector, the linear
solver) are documented in [[Function Reference Geometry]].

---

## 7. The sweep

A `Sweep` is the operating-point grid: a list of `BiasPoint`s × a list of
wavelengths (in **nm**, the one nm exception):

```python
from dynameta.sweep import Sweep, BiasPoint

sweep = Sweep(
    bias_points=[
        BiasPoint({"top_contact": +2.0}, "patch+2V"),   # voltages keyed by electrode name
        BiasPoint({"top_contact": -2.0}, "patch-2V"),
    ],
    wavelengths_nm=[1300, 1400, 1500, 1600])
```

`run_pipeline(design, sweep)` returns one `SweepRow` per `(bias, wavelength)`.
See [[Function Reference Pipeline Sweep and Results]].

---

## See also

- [[Architecture Overview]] — how the data model feeds the three stages.
- [[Function Reference Geometry]] / [[Function Reference Materials]] — every
  field and default.
- [[Pluggable Seams]] — replacing the default builders the data model drives.
