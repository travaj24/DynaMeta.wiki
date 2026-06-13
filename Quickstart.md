# Quickstart

DynaMeta turns a *declared* device plus a *sweep* into the complex reflection,
transmission, and absorption at every operating point. This page shows the
**shape** of a run; for a complete, runnable device build see
[[Guide Building a Custom Modulator]].

> This needs the `[solvers]` extra (DEVSIM + NGSolve) for the default pipeline.
> See [[Installation]]. Conventions in one line: `exp(-iωt)` (Im(ε) > 0 = loss),
> SI units, **carrier densities in m⁻³**, wavelengths in nm only in the sweep
> API. See [[Theory and Conventions]].

## The pipeline in one call

Once you have a `Design` (a unit cell + a material stack + electrodes — see
[[The Declarative Data Model]] and the step-by-step
[[Guide Building a Custom Modulator]]) and a `Sweep` (bias points × wavelengths),
the whole carriers → permittivity → optics chain is a single call:

```python
from dynameta.sweep import Sweep, BiasPoint
from dynameta.pipeline import run_pipeline          # pulls in devsim + ngsolve lazily

# `design` is built in the Guide; electrode names (here "top_gate") come from it.
sweep = Sweep(
    bias_points=[BiasPoint({"top_gate": +2.0}, "on"),
                 BiasPoint({"top_gate": -2.0}, "off")],
    wavelengths_nm=[1300, 1400, 1500, 1600])

rows = run_pipeline(design, sweep, verbose=True)     # -> list[SweepRow]
for r in rows:
    print("{:4s}  lam={:.0f} nm   R={:.4f}   phase={:+.1f} deg".format(
        r.bias_label, r.lambda_nm, r.result.R, r.result.phase_deg))
```

Each `SweepRow` carries `bias_label`, `lambda_nm`, and an `OpticalResult`
exposing `r` (complex reflection), `R`, `phase_deg`, and — when a substrate
transmission channel is solved — `t`, `T`, `A`. See
[[Function Reference Optical FEM and Layered Solvers]].

## Read out the device metrics

The `dynameta.analysis` helpers and `SweepResults` turn the flat rows into device
figures of merit:

```python
from dynameta.results import SweepResults
from dynameta.analysis import resonance_shift

res = SweepResults.from_rows(rows)
lam = res.wavelengths_nm
shift_nm = resonance_shift(lam, res.spectrum("off", "R"), res.spectrum("on", "R"))
print("bias-induced resonance shift: {:+.1f} nm".format(shift_nm))
print("peak reflectance contrast:    {:.3f}".format(res.max_contrast(metric="R")))
res.save("sweep.h5")                                 # HDF5 or .zarr
```

`modulator_figure_of_merit` rolls the contrast, gate capacitance,
RC-limited bandwidth, and switching energy into one report — see
[[Function Reference Analysis Viz and IO]].

## Swapping the backends

The pipeline is built from interchangeable stages
([[Architecture Overview]]):

- **Stage 1 (carriers):** equilibrium Fermi-Dirac Poisson by default;
  drift-diffusion, bipolar, or Schrödinger-Poisson on demand —
  [[Guide Choosing a Carrier Solver]].
- **Stage 3 (optics):** finite-element by default; FDTD, RCWA, PMM, or the TMM
  oracle via the `optical_solver=` override — [[Guide Choosing an Optical Backend]].

```python
from dynameta.optics.tmm_reference import make_layered_tmm_solver
rows = run_pipeline(design, sweep, optical_solver=make_layered_tmm_solver())  # fast planar oracle
```

## What to read next

- **[[Guide Building a Custom Modulator]]** — construct a `Design` from scratch.
- **[[The Declarative Data Model]]** — the `UnitCell` / `Stack` / `Electrode`
  vocabulary.
- **[[Theory and Conventions]]** — the sign, unit, and effective-mass rules.
- **[[Architecture Overview]]** — what each stage does under the hood.
- **[[Validation and Accuracy]]** — the validation suite and reference tolerances.
