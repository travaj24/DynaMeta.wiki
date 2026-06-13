# Guide — GPU and JAX Acceleration

DynaMeta supports five interchangeable compute backends. This guide explains which
parts of the library dispatch across them, how to choose one, what restrictions
apply, and why the JAX path carries a strict float64 requirement.

---

## What is accelerated

Two independent seams route work to non-NumPy backends.

### The FDTD engine (`fdtd_nd/`)

The n-D FDTD solver (`dynameta/optics/fdtd_nd/`) dispatches its leapfrog
time-stepping kernels to one of five backends:

| Backend | What it does |
|---|---|
| `numpy` | Reference implementation; dependency-free; the byte-exact oracle every other backend is validated against |
| `numba` | JIT-compiled, prange-threaded fused CPU kernel; fastest for cache-resident grids (~500–1900 Mcell/s) |
| `cupy` | Vectorised NVIDIA GPU loop via the CuPy array API; wins on large 3-D volumes that fill device memory |
| `jax` | XLA scan-loop; **the only backend that is differentiable** — required for gradient-based inverse design |
| `numba-cuda` | Fused cooperative-groups GPU kernel (2-D TE so far); wins ~3× on small/unit-cell grids vs CuPy; occupancy-capped on very large volumes |

All five produce the same physics; the choice is purely about speed or
differentiability.

### Constitutive maps via `core.backend.array_namespace`

`dynameta/core/backend.py` implements a scoped array-API dispatch for the **pure
constitutive response maps**: the `EffectModel` implementations in `core.effects`
and the graphene surface conductivity `sigma(E_F)`. Any function that obtains its
array namespace via `xp = array_namespace(*arrays)` runs unmodified on NumPy,
CuPy, or JAX — and when fed JAX arrays it stays inside the JAX trace, making
`eps(E)`, `eps(T)`, `eps(f)`, `eps(theta)`, and `sigma(E_F)` fully differentiable.

The backend is **pinned by the input array type**, not a global flag. Mixing arrays
from different backends in one call raises `TypeError`; convert explicitly at the
call site.

**What stays on host NumPy.** The heavy solvers — NGSolve FEM and DEVSIM
carrier transport — are C++ and consume host NumPy exclusively. The SciPy
specialisations (`eigh_tridiagonal`, `LinearNDInterpolator`, `least_squares`, the
`tmm` library) have no CuPy or JAX equivalent and are similarly host-only. These
do not appear in `array_namespace` dispatch.

---

## Selecting a backend

### Querying what is available

```python
from dynameta.optics.fdtd_nd.backends import available_backends

print(available_backends())
# e.g. ['numba', 'numpy', 'cupy', 'jax', 'numba-cuda']
```

`available_backends()` probes lazily (importing CuPy/JAX is slow; the probe
happens once and is cached). `'numpy'` is always present.

### Passing the `backend=` keyword

Every n-D FDTD solver accepts a `backend=` keyword:

```python
from dynameta.optics.fdtd_nd import solve_fdtd_2d

# Default: auto picks the fastest CPU backend (numba if available, else numpy).
result = solve_fdtd_2d(layers, ..., backend='auto')

# Explicit CPU choices:
result = solve_fdtd_2d(layers, ..., backend='numpy')   # reference
result = solve_fdtd_2d(layers, ..., backend='numba')   # fused threaded CPU

# GPU:
result = solve_fdtd_2d(layers, ..., backend='gpu')     # alias for 'cupy'
result = solve_fdtd_2d(layers, ..., backend='cuda')    # alias for 'numba-cuda'
result = solve_fdtd_2d(layers, ..., backend='cupy')    # explicit

# Differentiable (inverse design):
result = solve_fdtd_2d(layers, ..., backend='jax')
```

### `'auto'` never silently picks the GPU

`'auto'` (and its synonym `'cpu'`) always resolves to `'numba'` if Numba is
installed, else `'numpy'`. It **never** silently selects a GPU backend.

The reason is empirical: on cache-resident metasurface unit-cell grids, the Numba
fused kernel achieves 561–1882 Mcell/s whereas the CuPy vectorised loop yields
only 20–120 Mcell/s (kernel/launch overhead dominates when the grid fits in CPU
cache). GPU opt-in is intentional; use `'gpu'` or `'cupy'` explicitly when you
know your grid is large.

### Requesting an unavailable backend

If the requested backend is not available, `_resolve_backend` raises a clear
`RuntimeError` listing the available backends and the relevant install command (for
example, `pip install cupy-cuda12x` for `'cupy'`).

---

## The JAX float64 rule

### The requirement

Before doing anything with the JAX backend, set the environment variable:

```bash
JAX_ENABLE_X64=1 python my_script.py
```

or, at program start *before any JAX import*:

```python
import jax
jax.config.update("jax_enable_x64", True)
```

`Fdtd2dDesignProblem` (the inverse-design entry point) calls this automatically at
construction, but it can only affect arrays created **after** the switch. If you
build JAX arrays before the switch takes effect, those arrays remain 32-bit. The
safest habit is the environment variable.

### Why it is mandatory, not optional

JAX defaults to float32. The constitutive maps and the FDTD leapfrog accumulate
small numerical errors over tens of thousands of time steps. In float32 (~7 decimal
digits), those errors are not small — they accumulate into O(1) differences in
field amplitudes relative to the float64 reference. This does not merely reduce
accuracy; it **silently diverges the optimization**: the gradient computed by
`jax.grad` is consistent with the float32 forward model but describes a different
physical problem than the float64 NumPy oracle.

`core.backend._ensure_jax_x64()` enforces the switch and **fails fast** with a
descriptive error if new JAX arrays are still 32-bit after the update, rather than
allowing silent precision loss to corrupt a long optimization run.

The NumPy default path is always float64 and bit-identical to the pre-seam code.

---

## Performance and restrictions

### When to use each backend

| Situation | Recommended backend |
|---|---|
| Default / unknown grid size | `'auto'` (→ `'numba'` or `'numpy'`) |
| Large 3-D volume (fills GPU) | `'cupy'` |
| Small / unit-cell 2-D grid on GPU | `'numba-cuda'` |
| Gradient-based inverse design | `'jax'` |
| Reproducible reference / debugging | `'numpy'` |

### 3-D nonlinear media restriction

The 3-D nonlinear extensions (Kerr χ³, second-harmonic generation χ², Raman) are
supported on `'numpy'` and `'cupy'` only. The JAX and Numba backends do not
currently implement the nonlinear auxiliary-field ADEs in 3-D. Attempting to use a
nonlinear 3-D layer with an unsupported backend raises an explicit error.

### Numba performance numbers

The Numba fused single-pass kernel — which JIT-compiles the entire leapfrog
timestep into one function with `prange`-threaded outer loop — reaches
approximately **500–1900 Mcell/s** on typical CPU hardware. The wide range reflects
grid-size-dependent cache residency: larger grids that spill out of L3 cache see
throughput closer to the lower end.

### GPU wins on large 3-D

For 3-D grids large enough that the working set no longer fits in CPU cache,
`'cupy'` consistently outperforms `'numba'`. The crossover point is
hardware-dependent; a practical rule of thumb is to benchmark both when grid
dimensions exceed roughly 256³ cells.

### Installation

```bash
# Numba (fused threaded CPU):
pip install numba

# CuPy (NVIDIA GPU — choose the variant matching your CUDA toolkit):
pip install cupy-cuda12x

# JAX (differentiable / XLA; CPU-only on Windows outside WSL2):
pip install jax

# Numba-CUDA (fused GPU kernel):
pip install numba-cuda nvidia-cuda-runtime-cu12
```

Note: on Windows, JAX GPU support requires WSL2. The JAX CPU path works natively
on Windows and is sufficient for inverse design on moderate problem sizes.

See [[Installation]] for the full environment and dependency matrix.

---

## Validation

All backends are validated byte-exact against the NumPy reference before any
release.

### FDTD kernel validation (≤ 1e-12 vs NumPy)

`validation/fdtd_2d_autodiff.py` and `validation/fdtd_3d_autodiff.py` run the same
FDTD problem on `numpy`, `numba`, `cupy` (if available), and `jax`, and assert
that the maximum absolute difference in any field component relative to the NumPy
result does not exceed **10⁻¹²**. This threshold is chosen to be consistent with
float64 accumulation over the time-step count used in the validation runs; it is
not a weaker tolerance.

### JAX autodiff validation (< 1e-3 vs finite differences)

The same validation scripts confirm that the reverse-mode gradient from `jax.grad`
matches a central finite-difference estimate of the transmitted-energy objective
to better than **10⁻³**, and is non-trivially nonzero — ruling out a silent
all-zeros gradient from a trace failure.

### Constitutive-map validation

The `core.backend.array_namespace` dispatch is validated for `numpy`/`cupy`/`jax`
on the EffectModel stack: outputs are compared to the NumPy float64 reference at
the same threshold, confirming that the dispatch glue does not introduce any
precision or sign change.

---

## See also

- [[Physics VII The FDTD Engine]] — leapfrog algorithm, CFL stability, dispersive
  ADEs, and the full backend table.
- [[Physics XIII Inverse Design and Topology Optimization]] — the JAX FDTD as a
  differentiable forward model; `jax.grad`, `Fdtd2dDesignProblem`, β-continuation.
- [[Installation]] — full dependency matrix; JAX GPU on Windows / WSL2.
- [[Function Reference FDTD]] — `FDTDLayer`, every solver signature, the result
  objects, and the `backend=` keyword documented per function.
