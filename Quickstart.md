# Quickstart

A minimal end-to-end run: declare a gated-ITO reflection modulator, sweep two
bias points across a handful of wavelengths, and read out the reflectance and
phase at each operating point. This is the Park 2021 device condensed; the
longer walk-through is [[Tutorial The Park 2021 Modulator]].

> This needs the `[solvers]` extra (DEVSIM + NGSolve). See [[Installation]].
> Conventions in one line: `exp(-iωt)`, SI units, **carrier densities in m⁻³**,
> wavelengths in nm only in the sweep API. See [[Theory and Conventions]].

```python
import numpy as np

from dynameta.materials import (
    Material, MaterialRegistry, ConstantOptical, DrudeOptical, TransportModel, M_E)
from dynameta.geometry import (
    UnitCell, Stack, Layer, Inclusion, Electrode, Design, centered_square)
from dynameta.sweep import Sweep, BiasPoint
from dynameta.pipeline import run_pipeline

# 1. Materials. A material's physics ROLE is derived here, per material:
#    semiconductor iff it has a TransportModel, metal iff is_metal=True, else
#    dielectric. Gate oxides carry BOTH an optical eps and a DC eps
#    (eps_static_dc) -- the DC value drives the gate accumulation.
reg = MaterialRegistry()
reg.add(Material("air",   ConstantOptical(1.0 + 0j)))
reg.add(Material("Si",    ConstantOptical(12.0 + 0j)))
reg.add(Material("Al2O3", ConstantOptical(2.756 + 0j), eps_static_dc=9.0))
reg.add(Material("HfO2",  ConstantOptical(4.0 + 0j),   eps_static_dc=18.0))
reg.add(Material("Al-Nd", ConstantOptical(-180 + 30j), is_metal=True))
reg.add(Material("Au",    ConstantOptical(-100 + 8j),  is_metal=True))
reg.add(Material("ITO",
    optical=DrudeOptical(eps_inf=4.25, m_opt_kg=0.225 * M_E, gamma_rad_s=1.1e14),
    transport=TransportModel(
        n_bg_m3=4.0e20 * 1e6,        # 4e20 cm^-3 -> 4e26 m^-3
        eps_static=9.5,
        dos_mass_kg_of_n_m3=lambda n: np.full_like(np.asarray(n, float), 0.35 * M_E),
        band_gap_eV=3.6, chi_eV=4.5)))   # physics defaults to "equilibrium"

# 2. Geometry: a square unit cell + a bottom-to-top stack of layers. A Layer is a
#    background material plus optional sub-cell Inclusions. The Au nanopatch is an
#    air layer carrying one centred-square Au inclusion.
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

# 3. Electrodes attach to a layer with a footprint that is a CrossSection, an
#    edge selector ("x_lo"/"x_hi"/...), or "full" (the whole face).
electrodes = [
    Electrode("bot_contact", "mirror", "full", role="biased"),
    Electrode("top_contact", "patch", centered_square(cell, 175e-9), role="biased"),
    Electrode("ito_gnd_left",  "ito", "x_lo", role="ground", fixed_voltage_V=0.0),
    Electrode("ito_gnd_right", "ito", "x_hi", role="ground", fixed_voltage_V=0.0),
]

design = Design(name="quickstart", unit_cell=cell, stack=stack,
                electrodes=electrodes, materials=reg)

# 4. The (bias, wavelength) grid.
sweep = Sweep(
    bias_points=[
        BiasPoint({"top_contact": +2.0}, "patch+2V"),
        BiasPoint({"top_contact": -2.0}, "patch-2V"),
    ],
    wavelengths_nm=[1300, 1400, 1500, 1600])

# 5. Run carriers -> Drude bridge -> optics. Returns a list of SweepRows held in
#    memory (the pipeline writes nothing to disk; persistence is up to you).
rows = run_pipeline(design, sweep, verbose=True)
for r in rows:
    print("{:9s}  lam={:.0f} nm   R={:.4f}   phase={:+.1f} deg".format(
        r.bias_label, r.lambda_nm, r.result.R, r.result.phase_deg))
```

Every `SweepRow` carries `bias_label`, `lambda_nm`, and an `OpticalResult`
exposing `r` (complex reflection), `R`, `phase_deg`, and — when a substrate
transmission channel is solved — `t`, `T`, `A`. See
[[Function Reference Optical FEM and Layered Solvers|the OpticalResult reference]].

## Post-process the spectra

The `dynameta.analysis` helpers turn the flat rows into device metrics — the
resonance position, the bias-induced resonance shift, the modulation contrast:

```python
from dynameta.analysis import resonance_shift

lam = sorted({r.lambda_nm for r in rows})
def spectrum(label):
    by_lambda = {r.lambda_nm: r.result.R for r in rows if r.bias_label == label}
    return [by_lambda[L] for L in lam]

shift_nm = resonance_shift(lam, spectrum("patch-2V"), spectrum("patch+2V"))
print("resonance shift, +2V vs -2V: {:+.1f} nm".format(shift_nm))
```

Or pivot the whole sweep into bias × wavelength arrays:

```python
from dynameta.results import SweepResults

res = SweepResults.from_rows(rows)
print(res.R)                       # (n_bias, n_wl) reflectance array
print(res.max_contrast(metric="R"))   # peak |R(bias) - R(ref)| over the grid
res.save("quickstart.h5")          # HDF5 or .zarr
```

## Swapping a single field

Because the device is *declared*, exploring variants is one-field edits:

```python
from dynameta.geometry import centered_circle

# Round the patch:
Layer("patch", 50e-9, "air",
      inclusions=[Inclusion(centered_circle(cell, 90e-9), "Au")])

# Solve Stage 1 with full drift-diffusion instead of equilibrium:
TransportModel(..., physics="drift_diffusion",
               mobility_m2Vs_of_n_m3=lambda n: np.full_like(np.asarray(n, float), 30e-4))
```

## What to read next

- **[[Tutorial The Park 2021 Modulator]]** — the same device, explained
  layer-by-layer, with the physics of each stage.
- **[[The Declarative Data Model]]** — the full `UnitCell` / `Stack` /
  `Electrode` / `Design` vocabulary.
- **[[Theory and Conventions]]** — the sign, unit, and effective-mass rules.
- **[[Guide Choosing an Optical Backend]]** — when to use FEM vs FDTD vs
  RCWA/PMM/TMM for Stage 3.
