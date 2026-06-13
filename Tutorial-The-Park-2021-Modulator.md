# Tutorial: The Park 2021 Modulator

This is the flagship end-to-end walk-through. We build the **Park 2021 ITO
nanopatch metasurface modulator** — the validated reference device in
`examples/park_2021.py` — one layer at a time, explaining the physics each
stage solves and why each material parameter is what it is. By the end you will
understand not just *how* to drive the pipeline but *what each number means*.

If you just want the code, it is [`examples/park_2021.py`](https://github.com/travaj24/DynaMeta/blob/main/examples/park_2021.py).
This page is the annotated version. The condensed form is the [[Quickstart]].

---

## 1. What the device is

The device is a **reflection modulator**: light comes in from the top, and the
fraction reflected (and its phase) changes with an applied gate voltage. Its
cross-section, bottom to top:

```
            air  (superstrate)
   ┌──────[ Au patch ]──────┐   50 nm  "patch" layer (air background + Au inclusion)
   │     upper Al2O3 1 nm    │
   │     upper HfO2  7 nm    │   gate oxide (top half)
   │ ─────── ITO 5 nm ────── │   the active semiconductor — carriers live here
   │     lower HfO2  7 nm    │   gate oxide (bottom half)
   │     lower Al2O3 1 nm    │
   └──── Al-Nd mirror 70 nm ─┘
            Si   (substrate)
```

The physics, told as a story:

1. A gold nanopatch sitting over a metal mirror forms a **gap-plasmon
   resonator** — a tiny optical cavity in the oxide gap. At a particular
   wavelength the cavity resonates and the device reflects very little (a dip in
   R). The resonance wavelength depends sensitively on the dielectric filling the
   gap.
2. Buried in that gap is a 5 nm **ITO** film. ITO is a *transparent conducting
   oxide* — a degenerate semiconductor with a metal-like free-electron sea. Its
   permittivity is governed by the Drude model and, crucially, crosses through
   **zero** (epsilon-near-zero, ENZ) somewhere in the near-IR.
3. The patch and the mirror are also the two plates of a **capacitor**, with the
   HfO₂/Al₂O₃ oxides as the dielectric. Apply a voltage and electrons
   accumulate in (or deplete from) the ITO at the oxide interface. More
   electrons → higher plasma frequency → the ENZ wavelength moves.
4. Moving the ITO's ENZ point retunes the gap-plasmon cavity, which shifts the
   reflection dip. **That shift, induced by a few volts, is the modulation.**

DynaMeta computes the whole chain. Stage 1 finds how many electrons accumulate;
Stage 2 turns that into the ITO's permittivity through ENZ; Stage 3 solves the
gap-plasmon resonance and reports R and phase.

---

## 2. The materials

```python
import numpy as np
from dynameta.materials import (
    Material, MaterialRegistry, DrudeOptical, ConstantOptical, TransportModel, M_E)

Q_E = 1.602176634e-19
ITO_N_BG  = 4.0e20 * 1e6     # 4e20 cm^-3 background donor density -> 4e26 m^-3
ITO_M_OPT = 0.225 * M_E      # optical (conductivity) mass — Park Fig. S2 Drude fit
ITO_GAMMA = 1.1e14           # Drude damping [rad/s]
ITO_M_LOW = 0.27 * M_E       # band-edge mass for the Kane DOS mass
ITO_KANE_ALPHA = 0.5         # Kane non-parabolicity [eV^-1]

def ito_dos_mass(n_m3):
    # Density-dependent DOS effective mass (Kane non-parabolic band). The DOS
    # mass is heavier than the optical mass and rises with n as the Fermi level
    # climbs into the non-parabolic part of the band.
    n = np.maximum(np.asarray(n_m3, np.float64), 1e10)
    HBAR = 1.054571817e-34
    KF = (3.0 * np.pi**2 * n) ** (1.0/3.0)         # degenerate Fermi wavevector
    E_F = HBAR**2 * KF**2 / (2.0 * ITO_M_LOW)
    return ITO_M_LOW * np.sqrt(1.0 + 2.0 * ITO_KANE_ALPHA * E_F / Q_E)
```

Two of the [[Theory and Conventions#5-the-three-effective-masses|three effective
masses]] appear already: `m_opt = 0.225 mₑ` (lighter, sets the Drude plasma
frequency for the optics) and the heavier Kane `dos_mass` (sets the
density-of-states and hence how the Fermi level fills under bias). Conflating
them is a classic error.

Now the registry. Note the **DC-vs-optical** split on the oxides:

```python
reg = MaterialRegistry()
reg.add(Material("air",   ConstantOptical(1.0 + 0j)))
reg.add(Material("Si",    ConstantOptical(12.0 + 0j)))
# Gate oxides: optical eps (4.0 / 2.756) feeds the optics; eps_static_dc (18 / 9,
# ALD-thin-film values) feeds the Stage-1 gate capacitance. Using the optical eps
# for Stage 1 would under-predict the accumulation by ~4x.
reg.add(Material("Al2O3", ConstantOptical(2.756 + 0j), eps_static_dc=9.0))
reg.add(Material("HfO2",  ConstantOptical(4.0 + 0j),   eps_static_dc=18.0))
reg.add(Material("Al-Nd", ConstantOptical(-180 + 30j), is_metal=True))
reg.add(Material("Au",    ConstantOptical(-100 + 8j),  is_metal=True))
reg.add(Material("ITO",
    optical=DrudeOptical(eps_inf=4.25, m_opt_kg=ITO_M_OPT, gamma_rad_s=ITO_GAMMA),
    transport=TransportModel(n_bg_m3=ITO_N_BG, eps_static=9.5,
                             dos_mass_kg_of_n_m3=ito_dos_mass,
                             band_gap_eV=3.6, chi_eV=4.5,
                             physics="equilibrium"),
    pretty_name="ITO (indium tin oxide)"))
```

The role of each material is *derived*: ITO is a semiconductor (it has a
`TransportModel`), Au and Al-Nd are metals (`is_metal=True`), the rest are
dielectrics. The oxides' `eps_static_dc` (18 and 9, the measured ALD-film values
— **not** the higher crystalline-DFPT numbers a database returns) is what makes
the gate-capacitance calculation correct. The full measured-vs-DFPT story is in
[[Physics II Semiconductor Electrostatics]].

---

## 3. The geometry

```python
from dynameta.geometry import (
    UnitCell, Stack, Layer, Inclusion, Electrode, Design, centered_square)

cell = UnitCell.square(370e-9)
stack = Stack(
    layers=[
        Layer("mirror",      70e-9, "Al-Nd"),
        Layer("lower_al2o3",  1e-9, "Al2O3"),
        Layer("lower_hfo2",   7e-9, "HfO2"),
        Layer("ito",          5e-9, "ITO"),
        Layer("upper_hfo2",   7e-9, "HfO2"),
        Layer("upper_al2o3",  1e-9, "Al2O3"),
        Layer("patch",       50e-9, "air",
              inclusions=[Inclusion(centered_square(cell, 175e-9), "Au")]),
    ],
    superstrate_material="air", substrate_material="Si")
```

The patch layer is the only patterned one: a 50 nm "air" background carrying a
single 175 nm centred-square gold inclusion. Because the cell is square and the
inclusion is centred and 4-fold symmetric, `design.device_symmetry()` returns
`"c4v"` — which lets the bridge use the efficient
[[Physics V The Drude Bridge|separable-xy carrier lift]].

---

## 4. The electrodes

```python
electrodes = [
    Electrode("bot_contact", "mirror", "full", role="biased"),
    Electrode("top_contact", "patch", centered_square(cell, 175e-9), role="biased"),
    Electrode("ito_gnd_left",  "ito", "x_lo", role="ground", fixed_voltage_V=0.0),
    Electrode("ito_gnd_right", "ito", "x_hi", role="ground", fixed_voltage_V=0.0),
]
```

The gold patch (top) and the Al-Nd mirror (bottom) are the gate plates; the ITO
is grounded at the cell edges. The two `"x_lo"`/`"x_hi"` ground strips are a
modelling approximation — physically the ground pads are far away, so pinning the
ITO potential at the unit-cell edge slightly over-constrains it (documented in
[[Physics II Semiconductor Electrostatics]]).

```python
design = Design(name="park_2021", unit_cell=cell, stack=stack,
                electrodes=electrodes, materials=reg,
                pretty_name="Park 2021 ITO nanopatch metasurface modulator")
```

---

## 5. The sweep and the run

```python
from dynameta.sweep import Sweep, BiasPoint
from dynameta.pipeline import run_pipeline

sweep = Sweep(
    bias_points=[
        BiasPoint({"top_contact": +2.0}, "patch+2V"),
        BiasPoint({"top_contact": -2.0}, "patch-2V"),
    ],
    wavelengths_nm=list(np.arange(1200.0, 2001.0, 100.0)))

print("device symmetry:", design.device_symmetry())     # c4v
rows = run_pipeline(design, sweep, verbose=True)
```

At each of the two bias points, Stage 1 solves the gated capacitor: at +2 V on
the patch, electrons pile up at the top ITO/oxide interface (accumulation); at
−2 V they deplete. Stage 2 maps that density profile to ε(z) through the Drude
model — and the accumulation layer is exactly where ε crosses zero, the ENZ
sheet. Stage 3 solves the gap-plasmon cavity with that ε map at each wavelength.

---

## 6. Reading the result

```python
from dynameta.results import SweepResults
from dynameta.analysis import resonance_shift

res = SweepResults.from_rows(rows)
lam = res.wavelengths_nm

shift = resonance_shift(lam, res.spectrum("patch-2V", "R"),
                             res.spectrum("patch+2V", "R"))
print(f"resonance shift, +2V vs -2V: {shift:+.1f} nm")
print(f"peak reflectance contrast:   {res.max_contrast(metric='R'):.3f}")
```

The bias-induced resonance shift and the reflectance contrast are the figures of
merit. `dynameta.analysis.modulator_figure_of_merit` rolls these together with
the gate capacitance, sheet-resistance-limited RC bandwidth, and switching
energy into one report (see [[Function Reference Analysis Viz and IO]]).

---

## 7. Things to try next

Because the device is *declared*, each variation below is a one- or two-line
edit:

- **Drift-diffusion Stage 1.** Add `physics="drift_diffusion"` and a mobility to
  the `TransportModel`. For this gated capacitor (no DC current path) it reduces
  to the same accumulation — which is itself a validation of the DD solver. See
  [[Physics III Drift-Diffusion Transport]].
- **A different optical backend.** Pass `make_fdtd_sweep_optical_solver(dim=3)`
  or `make_lumenairy_rcwa_solver(...)` as `optical_solver=` to swap the Stage-3
  method. See [[Guide Choosing an Optical Backend]].
- **A round patch.** Replace `centered_square(cell, 175e-9)` with
  `centered_circle(cell, 90e-9)`.
- **Quantum carriers.** Pass `carrier_solver=SchrodingerPoissonCarrier(...)` to
  resolve the sub-band quantization and the quantum dead layer. See
  [[Physics IV Quantum Carrier Models]].

## See also

- [[Physics I The Tunable Metasurface Modulator]] — the device physics in depth.
- [[Architecture Overview]] — what each stage does under the hood.
- [[Validation and Accuracy]] — how this device is validated end to end.
