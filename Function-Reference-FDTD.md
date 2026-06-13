# Function Reference — FDTD

The time-domain Maxwell engine covers 1-D, 2-D (TE periodic), and 3-D (full-vector periodic) Yee-grid simulations with dispersive materials (Drude ADE, Lorentz ADE), magneto-optic gyrotropy (magnetized-Drude cyclotron coupling), instantaneous and dispersive nonlinearities (Kerr chi3, SHG chi2, Raman, clamped-gain), and a pluggable backend layer (numpy / numba / cupy / jax / numba-cuda). A broadband modulated-Gaussian pulse gives the complete R(f)/T(f) spectrum from a single run; the seam layer adapts the engine as a drop-in `optical_solver` for `run_pipeline`.

> SI units; angular frequencies rad/s; `courant` is the dimensionless CFL fraction. exp(-iωt), Im(ε) > 0 = loss. See [[Theory and Conventions]]; physics in [[Physics VII The FDTD Engine]].

---

## Layer descriptors

### `FDTDLayer`

```python
@dataclass
class FDTDLayer:
    thickness_m:          float          # layer thickness [m]
    eps_inf:              float = 1.0    # high-frequency (background) permittivity [dimensionless]

    # Drude free-carrier pole  eps -= wp² / (w² + i γ w)
    drude_wp_rad_s:       float = 0.0   # plasma frequency ωp [rad/s]  (0 = no Drude pole)
    drude_gamma_rad_s:    float = 0.0   # Drude damping γ [rad/s]

    # Instantaneous Kerr  eps += χ₃ |E|²
    chi3_m2_V2:           float = 0.0   # third-order susceptibility χ₃ [m²/V²]  (0 = off)

    # Lorentz bound-electron pole  eps += Δε w₀² / (w₀² − w² − i γ_L w)
    lorentz_w0_rad_s:     float = 0.0   # Lorentz resonance ω₀ [rad/s]  (0 = no Lorentz pole)
    lorentz_gamma_rad_s:  float = 0.0   # Lorentz damping γ_L [rad/s]
    lorentz_delta_eps:    float = 0.0   # Lorentz static strength Δε [dimensionless]

    # SHG  P₂ = ε₀ χ₂ E²  (2D-TE numpy/numba/cupy kernels; R15)
    chi2_m_V:             float = 0.0   # second-order susceptibility χ₂ [m/V]

    # Stimulated Raman  P_R = ε₀ χ_R E Q,  Q″ + γ_R Q′ + Ω_R² Q = Ω_R² E²  (R15)
    raman_chi3_m2_V2:     float = 0.0   # Raman χ₃ strength [m²/V²]
    raman_w_rad_s:        float = 0.0   # Raman vibrational frequency Ω_R [rad/s]
    raman_gamma_rad_s:    float = 0.0   # Raman damping [rad/s]

    # Clamped-inversion gain line  P″ + Δω P′ + ω_a² P = −κ ΔN E  (R20)
    gain_w_rad_s:         float = 0.0   # transition frequency ω_a [rad/s]  (0 = no gain line)
    gain_dw_rad_s:        float = 0.0   # FWHM linewidth Δω_a [rad/s]
    gain_kappa_C2_kg:     float = 0.0   # classical coupling q²/m_eff [C²/kg]
    gain_dN_m3:           float = 0.0   # clamped inversion N₂ − N₁ [m⁻³]  (> 0 = gain, < 0 = loss)
```

All optional terms default off; a plain dielectric is just `FDTDLayer(thickness_m=d, eps_inf=n**2)`. The Drude ADE and Kerr are carried by all solvers; the Lorentz, SHG/Raman (R15), and gain (R20) poles are honored by the 2-D-TE and 3-D kernels (numpy/numba/cupy; see per-solver notes below).

**`eps_at(w_rad_s) -> complex`** — returns ε(ω) = ε_inf − Drude + Lorentz, excluding the intensity-dependent Kerr term.

---

### `MOLayer`

```python
@dataclass
class MOLayer:
    thickness_m:          float          # [m]
    eps_xx:               float = 1.0    # transverse principal permittivity along x [dimensionless]
    eps_yy:               float = 1.0    # transverse principal permittivity along y [dimensionless]
    drude_wp_rad_s:       float = 0.0   # plasma frequency [rad/s]
    drude_gamma_rad_s:    float = 0.0   # Drude damping [rad/s]
    cyclotron_wc_rad_s:   float = 0.0   # cyclotron frequency ω_c = qB₀/m* [rad/s]  (0 = isotropic Drude)
```

Used by `solve_fdtd_mo_1d` and `solve_fdtd_3d_mo`. The magnetized-Drude circular-eigenmode permittivity is ε±(ω) = ε_inf − ω_p² / (ω(ω ∓ ω_c) + iω γ). Setting `eps_xx != eps_yy` gives birefringence; `cyclotron_wc_rad_s > 0` gives gyrotropy (Faraday rotation).

**`eps_circular(w_rad_s, sign) -> complex`** — returns the ±-circular eigenmode permittivity (sign=+1 or −1); uses the isotropic average ½(ε_xx + ε_yy) as the scalar background.

---

## 1-D solvers

### `solve_fdtd_1d`

```python
def solve_fdtd_1d(
    layers: List[FDTDLayer],
    *,
    lambda_min_m: float,        # short-wavelength edge of the band [m]
    lambda_max_m: float,        # long-wavelength edge of the band [m]
    resolution: int   = 40,     # cells per λ_min in the highest-index medium
    courant:    float = 0.5,    # CFL fraction (≤ 1; use ~0.5 for Drude materials)
    n_pad_wave: float = 6.0,    # vacuum padding each side in units of λ_max
    settle:     float = 12.0,   # run length in pulse half-widths (sets nsteps)
    kerr:       bool  = False,  # if True, include chi3 |E|² Kerr nonlinearity
    source_amp: float = 1.0,    # Gaussian-pulse source amplitude [V/m]
) -> FDTD1DResult
```

Broadband R(f)/T(f) of a 1-D layered stack (vacuum superstrate/substrate) at normal incidence. Uses a staggered Ex/Hy leapfrog with 1st-order Mur ABCs and a soft modulated-Gaussian plane-wave source; applies the two-run reference method (vacuum run + structure run) to separate incident, reflected, and transmitted fields. The grid spacing is sized from the band-minimum dispersive |n|(ω) to resolve Drude skin depths automatically. Returns `FDTD1DResult` over the well-excited band.

---

### `solve_fdtd_mo_1d`

```python
def solve_fdtd_mo_1d(
    layers: List[MOLayer],
    *,
    lambda_min_m: float,
    lambda_max_m: float,
    resolution: int   = 60,
    courant:    float = 0.5,
    n_pad_wave: float = 6.0,
    settle:     float = 14.0,
    pol:        str   = "y",    # input linear polarization: 'x' or 'y'
    source_amp: float = 1.0,
    backend:    str   = "numpy",  # 'numpy' | 'numba' | 'auto' | 'cpu'
) -> FDTDMOResult
```

Broadband co/cross-polarized R/T and Faraday rotation of a 1-D anisotropic/magneto-optic stack (vacuum ends). Carries full transverse polarization (Ex, Ey) and Hx, Hy; the per-cell magnetized-Drude ADE is a 2×2 Crank-Nicolson solve. The two-run reference gives the complex co-pol (same axis as `pol`) and cross-pol reflection/transmission coefficients; the Faraday angle is the major-axis rotation of the transmitted polarization ellipse. `backend='numba'` JITs the time loop for ~same results to ~1e-12.

---

## 2-D solvers

### `solve_fdtd_2d`

```python
def solve_fdtd_2d(
    layers: List[FDTDLayer],
    *,
    period_x_m:      float,              # lateral period [m]
    nx:              Optional[int] = None,          # lateral cells (auto from dz if None)
    lateral_eps_inf: Optional[np.ndarray] = None,   # (nx,nz) array or callable(nx,nz,zc,pad,zs)→array
    lateral_wp:      Optional[np.ndarray] = None,   # Drude ωp lateral grid or callable
    lateral_gam:     Optional[np.ndarray] = None,   # Drude γ lateral grid or callable
    lambda_min_m:    float,
    lambda_max_m:    float,
    resolution:      int   = 40,
    courant:         float = 0.5,
    n_pad_wave:      float = 6.0,
    settle:          float = 12.0,
    kerr:            bool  = False,
    source_amp:      float = 1.0,
    npml:            int   = 12,         # CPML cells each end
    n_super:         float = 1.0,        # lossless superstrate index (Im = 0 required)
    n_sub:           float = 1.0,        # lossless substrate index
    backend:         str   = "numpy",    # see available_backends()
    xp              = np,               # array module override (advanced; e.g. xp=cupy)
) -> FDTD2DResult
```

Broadband R(f)/T(f) of a periodic (period `period_x_m`) 2-D-TE unit cell at normal incidence. The 2-D CFL is dt ≤ courant / (c √(1/dx² + 1/dz²)). Supply `lateral_eps_inf` for a laterally-structured grating; otherwise the stack is laterally uniform (reduces to 1-D/TMM). Carries Lorentz, SHG chi2, Raman, and gain ADEs (numpy/numba/cupy kernels); Lorentz is applied to the structure run only.

- `n_super` / `n_sub`: lossless (real) semi-infinite end-media indices; pads filled with n², CPML impedance-matched, reference run in homogeneous superstrate. Both must have Im(n) = 0 (raises `NotImplementedError` otherwise).
- `lateral_wp` / `lateral_gam`: per-cell Drude grids for a bias-modulated lossy/absorbing lateral pattern (e.g. gated-ITO accumulation); default None is byte-identical to the dielectric path.
- All backends are byte-for-byte equivalent on R/T (GATE D). For 3-D chi2/Raman/gain use `backend='numpy'` or `'cupy'`.

---

### `solve_fdtd_2d_oblique`

```python
def solve_fdtd_2d_oblique(
    layers: List[FDTDLayer],
    *,
    period_x_m:   float,
    angle_deg:    float,          # physical angle at the band centre [degrees]
    lambda_min_m: float,
    lambda_max_m: float,
    resolution:   int   = 40,
    courant:      float = 0.5,
    n_pad_wave:   float = 6.0,
    settle:       float = 12.0,
    source_amp:   float = 1.0,
    npml:         int   = 12,
    nx:           int   = 8,
    backend:      str   = "numpy",  # 'numpy' | 'numba' | 'jax'
    pol:          str   = "s",      # 's' (TE: Ey,Hx,Hz) or 'p' (TM: Hy,Ex,Ez)
) -> FDTD2DObliqueResult
```

Broadband reflectance/transmittance of a laterally-uniform stack at oblique incidence via the complex-envelope Bloch method. The transverse wavevector k_par = (2π/λ_c) sin(angle_deg) is fixed at the band-centre angle; the physical angle varies with frequency: θ(f) = arcsin(k_par c / 2πf). The result carries `theta_deg(f)` and a band mask that excludes frequencies below the light line. Vacuum ends only.

**Restrictions:** Drude dispersion only — raises `NotImplementedError` for a Lorentz pole. `angle_deg = 0` reduces to the normal-incidence solver. `backend='numba'` or `'jax'` engages the fused/differentiable oblique kernels for both s- and p-pol.

---

## 3-D solvers

### `solve_fdtd_3d`

```python
def solve_fdtd_3d(
    layers: List[FDTDLayer],
    *,
    period_x_m:      float,
    period_y_m:      float,
    nx:              Optional[int] = None,
    ny:              Optional[int] = None,
    lateral_eps_inf: Optional[np.ndarray] = None,  # (nx,ny,nz) array or callable(nx,ny,nz,zc,pad,zs)
    lambda_min_m:    float,
    lambda_max_m:    float,
    resolution:      int   = 24,
    courant:         float = 0.5,
    n_pad_wave:      float = 4.0,
    settle:          float = 12.0,
    kerr:            bool  = False,
    source_amp:      float = 1.0,
    npml:            int   = 12,
    n_super:         float = 1.0,
    n_sub:           float = 1.0,
    backend:         str   = "numpy",  # 'auto'|'numba'|'numpy'|'jax'|'cupy'|'gpu'|'cpu'
    xp              = np,
) -> FDTD3DResult
```

Broadband R(f)/T(f) of a doubly-periodic (period_x_m × period_y_m) unit cell at normal incidence, y-polarized source. Full-vector six-component Yee engine. The 3-D CFL is dt ≤ courant / (c √(1/dx² + 1/dy² + 1/dz²)). Both specular (0-order, co-pol from x,y-mean field) and total-flux (all (kx,ky) orders, full Poynting S_z = ExHy* − EyHx*) R/T are returned.

- `n_super` / `n_sub`: same lossless end-media support as `solve_fdtd_2d`.
- Lorentz pole: carried by numpy/numba/cupy 3-D kernels (per E-component). The jax 3-D backend does not yet carry the Lorentz ADE and raises if a Lorentz layer is present.
- 3-D chi2/Raman/gain (R15/R20): `backend='numpy'` or `'cupy'` only; numba/jax raise `NotImplementedError`.
- `backend='auto'` selects numba (the fused threaded 3-D kernel = the fast 3-D path) when present.

---

### `solve_fdtd_3d_oblique`

```python
def solve_fdtd_3d_oblique(
    layers: List[FDTDLayer],
    *,
    period_x_m:   float,
    period_y_m:   float,
    angle_deg:    float,          # polar angle at band centre [degrees]
    azimuth_deg:  float = 0.0,   # azimuth φ [degrees]; kx = |k_par| cos φ, ky = |k_par| sin φ
    lambda_min_m: float,
    lambda_max_m: float,
    resolution:   int   = 36,
    courant:      float = 0.5,
    n_pad_wave:   float = 6.0,
    settle:       float = 12.0,
    source_amp:   float = 1.0,
    npml:         int   = 12,
    nx:           int   = 6,
    ny:           int   = 6,
    backend:      str   = "numpy",  # 'numpy' | 'numba' | 'jax'
) -> FDTD2DObliqueResult
```

Broadband s-pol reflectance/transmittance at oblique incidence in the full-vector 3-D engine. Uses a 2-D transverse Bloch envelope (kx AND ky) with the s-pol E-vector (−sin φ, cos φ, 0) injected. For a uniform stack the result equals TMM(θ(f), 's') and is azimuth-invariant. Vacuum ends; Drude dispersion only (raises for Lorentz layers). `angle_deg = 0` reduces to normal incidence.

---

### `solve_fdtd_3d_mo`

```python
def solve_fdtd_3d_mo(
    layers,                       # list of MOLayer (duck-typed: .thickness_m, .eps_xx, .eps_yy,
                                  #   optional .eps_zz, .drude_wp_rad_s, .drude_gamma_rad_s,
                                  #   .cyclotron_wc_rad_s)
    *,
    period_x_m:     float,
    period_y_m:     float,
    lambda_min_m:   float,
    lambda_max_m:   float,
    resolution:     int   = 40,
    courant:        float = 0.5,
    n_pad_wave:     float = 6.0,
    settle:         float = 14.0,
    pol:            str   = "y",   # input polarization: 'x' or 'y'
    source_amp:     float = 1.0,
    nx:             int   = 4,
    ny:             int   = 4,
    npml:           int   = 12,
    lateral_tensor  = None,        # callable(nx,ny,nz,zc,pad,zs) or dict {'exx','eyy','ezz'[,'wp','gam','wc']}
) -> FDTD3DMOResult
```

Broadband co/cross R/T + Faraday rotation of a 3-D anisotropic/magneto-optic stack (full-vector gyrotropic engine, `_run_3d_mo`). For a laterally-uniform stack the result reduces byte-for-byte to `solve_fdtd_mo_1d` (validated vs the circular-eigenmode Jones-TMM). Vacuum ends, convention exp(−iωt).

`lateral_tensor` enables a 3-D patterned anisotropic metasurface: it is either a dict `{'exx','eyy','ezz'[,'wp','gam','wc']}` of (nx,ny,nz) arrays, or a callable returning that dict. Any key present overwrites the corresponding per-layer fill. With `wc = 0` everywhere the engine is a plain diagonal-anisotropic Yee solve; it reduces to the scalar `solve_fdtd_3d` when `exx == eyy == ezz`.

---

## Result objects

### `FDTD1DResult`

| Field | Type | Description |
|---|---|---|
| `freqs_Hz` | `ndarray` | Frequency axis [Hz], rfftfreq spacing |
| `R` | `ndarray` | Reflectance R(f) [dimensionless] |
| `T` | `ndarray` | Transmittance T(f) [dimensionless] |
| `band` | `ndarray` (bool) | True where the band is well-excited (≥ 5 % of peak incident amplitude) |

---

### `FDTD2DResult`

| Field | Type | Description |
|---|---|---|
| `freqs_Hz` | `ndarray` | Frequency axis [Hz] |
| `R0` | `ndarray` | Specular (0-order) reflectance from the x-mean field |
| `T0` | `ndarray` | Specular transmittance (carries n_sub/n_super flux ratio) |
| `R_flux` | `ndarray` | Total reflectance from the Poynting flux (all diffraction orders) |
| `T_flux` | `ndarray` | Total transmittance from the Poynting flux (all diffraction orders) |
| `band` | `ndarray` (bool) | Well-excited frequency mask |
| `r0` | `ndarray` (complex, optional) | 0-order complex reflection coefficient, phase de-embedded to the front face |
| `t0` | `ndarray` (complex, optional) | 0-order complex transmission coefficient, de-embedded across the structure |

---

### `FDTD2DObliqueResult`

| Field | Type | Description |
|---|---|---|
| `freqs_Hz` | `ndarray` | Frequency axis [Hz] |
| `theta_deg` | `ndarray` | Physical angle θ(f) = arcsin(k_par c / 2πf) [degrees] |
| `R0` | `ndarray` | Specular reflectance |
| `T0` | `ndarray` | Specular transmittance (vacuum ends → kz factors cancel) |
| `band` | `ndarray` (bool) | Well-excited AND below the light line (propagating) |

Returned by both `solve_fdtd_2d_oblique` and `solve_fdtd_3d_oblique`.

---

### `FDTD3DResult`

| Field | Type | Description |
|---|---|---|
| `freqs_Hz` | `ndarray` | Frequency axis [Hz] |
| `R0` | `ndarray` | Specular co-pol reflectance (x,y-mean) |
| `T0` | `ndarray` | Specular co-pol transmittance (Snell power-flux ratio) |
| `R_flux` | `ndarray` | Total reflectance, all (kx,ky) orders |
| `T_flux` | `ndarray` | Total transmittance, all (kx,ky) orders |
| `band` | `ndarray` (bool) | Well-excited frequency mask |
| `r0` | `ndarray` (complex, optional) | Complex co-pol 0-order reflection coefficient |
| `t0` | `ndarray` (complex, optional) | Complex co-pol 0-order transmission coefficient |

---

### `FDTD3DMOResult`

| Field | Type | Description |
|---|---|---|
| `freqs_Hz` | `ndarray` | Frequency axis [Hz] |
| `band` | `ndarray` (bool) | Well-excited frequency mask |
| `t_co` | `ndarray` (complex) | Complex co-pol transmission coefficient |
| `t_cross` | `ndarray` (complex) | Complex cross-pol transmission coefficient |
| `r_co` | `ndarray` (complex) | Complex co-pol reflection coefficient |
| `r_cross` | `ndarray` (complex) | Complex cross-pol reflection coefficient |
| `R` | `ndarray` | Total reflectance \|r_co\|² + \|r_cross\|² |
| `T` | `ndarray` | Total transmittance \|t_co\|² + \|t_cross\|² |
| `faraday_deg` | `ndarray` | Polarization-ellipse major-axis rotation of the transmitted wave [degrees] |

Returned by both `solve_fdtd_mo_1d` and `solve_fdtd_3d_mo`.

---

### `FDTDSweepResult`

```python
@dataclass
class FDTDSweepResult:
    lambda_m:      np.ndarray    # wavelength axis [m], sorted ascending, within the well-excited band
    R:             np.ndarray    # 0-order specular reflectance
    T:             np.ndarray    # 0-order specular transmittance
    A:             np.ndarray    # absorptance = 1 − R_flux − T_flux  (all-order flux, not 0-order)
    R_flux:        np.ndarray    # total reflectance (all diffraction orders)
    T_flux:        np.ndarray    # total transmittance (all diffraction orders)
    r:             np.ndarray    # complex 0-order reflection coefficient
    t:             np.ndarray    # complex 0-order transmission coefficient
    solve_time_s:  float         # wall time of the single broadband solve [s]
```

Returned by `fdtd_sweep_spectrum`. All arrays are sorted by ascending wavelength and restricted to the well-excited band.

---

## Backends

### `available_backends() -> list[str]`

Returns the FDTD backends actually runnable on the current machine. Always includes `'numpy'`; the others require optional packages or hardware:

| Backend | Description | Typical throughput |
|---|---|---|
| `'numpy'` | Vectorized reference loop; always available | baseline |
| `'numba'` | Fused prange-threaded JIT kernel; `pip install numba` | ~500–1900 MC/s on unit-cell grids |
| `'cupy'` | NVIDIA GPU via the vectorized loop; `pip install cupy-cuda12x` + GPU | wins on large 3-D volumes |
| `'jax'` | Differentiable XLA `lax.scan` loop; `pip install jax` | grad-through-FDTD for inverse design |
| `'numba-cuda'` | Fused cooperative-groups GPU kernel (2-D-TE only); requires numba + CUDA runtime | ~3× over cupy on small/unit-cell grids; occupancy-capped on large volumes |

### `_resolve_backend(backend: str) -> str`

Maps a requested backend string — including the aliases `'auto'`, `'cpu'`, `'gpu'`, `'cuda'` — to a concrete available backend name, or raises a `RuntimeError` with the available list and an install hint for an unavailable explicit request.

- `'auto'` / `'cpu'` → `'numba'` if present, else `'numpy'` (NEVER silently picks the GPU; unit-cell grids run faster on threaded CPU than launch-bound GPU).
- `'gpu'` → `'cupy'`.
- `'cuda'` → `'numba-cuda'`.

All backends are byte-for-byte equivalent on R/T (GATE D, `validation/fdtd_2d_reduces.py`). See [[Guide GPU and JAX Acceleration]] for performance guidance.

---

## The pipeline seam

### `make_fdtd_optical_solver`

```python
def make_fdtd_optical_solver(
    *,
    dim:         int   = 2,      # 2 = 2D-TE; 3 = full 3D
    resolution:  int   = 32,
    backend:     str   = "auto",
    courant:     float = 0.5,
    settle:      float = 12.0,
    n_pad_wave:  float = 4.0,
    band_frac:   float = 0.06,   # half-width of the narrow band around λ_m as fraction of λ_m
) -> OpticalSolver
```

Builds an `optical_solver` callable wrapping `solve_fdtd_2d` (dim=2) or `solve_fdtd_3d` (dim=3), for use as `run_pipeline(optical_solver=make_fdtd_optical_solver(...))`. Each (bias, wavelength) call freezes materials at λ_m, runs a narrow-band FDTD of half-width `band_frac × λ_m` around λ_m, and returns an `OpticalResult` (r, R, phase_deg, t, T, A, R_flux, T_flux). A laterally-structured cell (layer inclusions) requires `dim=3`. Lossless non-vacuum end media (real n_super/n_sub) are supported; lossy end media raise `NotImplementedError`.

---

### `make_fdtd_sweep_optical_solver`

```python
def make_fdtd_sweep_optical_solver(
    *,
    dim:         int   = 2,
    resolution:  int   = 32,
    backend:     str   = "auto",
    courant:     float = 0.5,
    settle:      float = 12.0,
    n_pad_wave:  float = 4.0,
    n_fit:       int   = 7,      # sample wavelengths for the per-layer Drude fit across the band
    band_pad:    float = 0.08,   # fractional band widening beyond the requested wavelength range
) -> FDTDSweepOpticalSolver
```

Builds a sweep-aware `FDTDSweepOpticalSolver` (see below). Drop-in for `run_pipeline`; the pipeline auto-detects the `solve_sweep` method and uses the single-solve fast path.

---

### `FDTDSweepOpticalSolver`

A sweep-aware optical solver that runs ONE broadband FDTD per bias, serving all wavelengths by interpolation (10–100× fewer settling tails for an N-wavelength dispersive sweep).

```python
FDTDSweepOpticalSolver(
    *, dim, resolution, backend, courant, settle, n_pad_wave, n_fit, band_pad
)
```

- **`__call__(design, geometry, eps_by_region, lambda_m, n_super, n_sub) -> OpticalResult`** — per-(bias, wavelength) fallback; a plain `OpticalSolver` drop-in for any context that calls the seam once per wavelength.
- **`solve_sweep(design, geometry, assemble_eps_at, lambdas_m, n_super, n_sub) -> list[OpticalResult]`** — called by `run_pipeline` when a sweep is detected. Samples `assemble_eps_at(lambda_m)` at `n_fit` band wavelengths to build per-layer dispersion, then delegates to `run_fdtd_sweep` for one broadband solve interpolated to each requested wavelength.

---

### `fdtd_sweep_spectrum`

```python
def fdtd_sweep_spectrum(
    design,
    *,
    lambda_min_m:        float,
    lambda_max_m:        float,
    eps_by_region:       Optional[Dict] = None,
    dim:                 int   = 2,
    resolution:          int   = 32,
    backend:             str   = "auto",
    courant:             float = 0.5,
    settle:              float = 12.0,
    n_pad_wave:          float = 4.0,
    n_super:             complex = 1.0+0j,
    n_sub:               complex = 1.0+0j,
    dispersive:          bool  = True,   # fit one Drude pole per layer across the band
    eps_band_by_region:  Optional[Dict] = None,  # {layer_name -> complex array over n_fit lambdas}
    n_fit:               int   = 7,
) -> FDTDSweepResult
```

ONE broadband FDTD over [lambda_min_m, lambda_max_m] → the whole R/T spectrum. This is FDTD's native strength: one solve serves the entire wavelength sweep. With `dispersive=True` (default), each uniform layer's eps(λ) is sampled across the band and fitted to a single Drude pole the FDTD runs natively. Pass `eps_band_by_region` for bias-modulated carrier regions. Structured cells (lateral inclusions) stay frozen at the band centre. Tip: request a band ~10–20% wider than your target so the pulse-tapered edges fall outside the served range.

---

### `run_fdtd_sweep`

```python
def run_fdtd_sweep(
    design,
    lambdas_m,           # 1-D array of target wavelengths [m]
    *,
    dim:                int   = 2,
    resolution:         int   = 32,
    backend:            str   = "auto",
    eps_band_by_region: Optional[Dict] = None,
    band_pad:           float = 0.12,   # fractional band widening beyond the requested range
    n_super:            complex = 1.0+0j,
    n_sub:              complex = 1.0+0j,
    **kw,               # passed through to fdtd_sweep_spectrum (courant, settle, n_pad_wave, n_fit, …)
) -> list[OpticalResult]
```

Sweep-aware fast path: ONE broadband FDTD over the span of `lambdas_m`, then serves each wavelength by interpolation. Returns a list of `OpticalResult` in the same order as `lambdas_m` — the same per-(bias, wavelength) output `run_pipeline` expects, but from a single solve.

---

### `design_to_fdtd_layers`

```python
def design_to_fdtd_layers(
    design,
    lambda_m: float,
    *,
    eps_by_region: Optional[Dict] = None,
) -> list[FDTDLayer]
```

Maps a `Design`'s through-stack to `FDTDLayer` objects in superstrate-first (incidence) order. Uniform layers use the bias-modulated `eps_by_region` scalar when present, else the material eps(λ). A layer with lateral inclusions raises `NotImplementedError` (use the FEM/RCWA solver, or `make_structured_lateral` for the rasterized 3-D path).

---

### `graded_fdtd_layers`

```python
def graded_fdtd_layers(
    thickness_m: float,
    eps_z,           # complex eps(z) profile, eps_z[0] = front (incidence side)
    lambda_m: float,
    *,
    n_slices: Optional[int] = None,  # resample to n_slices sublayers if < len(eps_z)
) -> list[FDTDLayer]
```

Slices a graded complex eps(z) profile into thin uniform `FDTDLayer` objects (each via the one-Drude inversion). Useful for quantitative graded ITO/ENZ accumulation layers from a `DEVSIM` carrier-density profile (`eps_profile_from_carrier` + `graded_fdtd_layers`). The FDTD grid must resolve the slices.

---

### `fit_drude_to_eps`

```python
def fit_drude_to_eps(
    lambdas_m,       # 1-D array of sample wavelengths [m]
    eps_values,      # 1-D complex array of sampled eps(λ)
    *,
    eps_inf0: Optional[float] = None,  # initial guess for ε_∞
    wp0:      Optional[float] = None,  # initial guess for ωp [rad/s]
    gamma0:   Optional[float] = None,  # initial guess for γ [rad/s]
) -> tuple[float, float, float]        # (eps_inf, wp_rad_s, gamma_rad_s)
```

Least-squares fit of ONE Drude pole eps(ω) = ε_inf − ωp² / (ω² + iω γ) to sampled complex eps(λ). Returns (ε_inf, ωp, γ) ready to plug into `FDTDLayer`. Exact for a lossless dielectric (→ ωp ≈ 0) or a genuine single-Drude metal; a least-squares approximation for multi-resonance media over a modest band.

---

### `fit_drude_lorentz`

```python
def fit_drude_lorentz(
    lambdas_m,       # 1-D array of sample wavelengths [m]
    eps_values,      # 1-D complex array of sampled eps(λ)
    *,
    with_drude: bool = True,  # False = pure Lorentz fit (no free-carrier pole)
) -> dict
```

Least-squares fit of ONE Drude + ONE Lorentz pole:

eps(ω) = ε_inf − ωp² / (ω² + iω γ_D) + Δε ω₀² / (ω₀² − ω² − iω γ_L)

Returns an `FDTDLayer`-ready dict with keys `eps_inf`, `drude_wp_rad_s`, `drude_gamma_rad_s`, `lorentz_w0_rad_s`, `lorentz_gamma_rad_s`, `lorentz_delta_eps`. A multi-start optimizer scans ω₀ across the band to avoid local minima from Lorentz resonance overshoots. `with_drude=False` fits a pure Lorentz (lossy resonant dielectric). Raises `RuntimeError` if all starts fail.

---

## See also

- [[Physics VII The FDTD Engine]] — Yee leapfrog, ADE derivations, two-run reference method, CPML, oblique Bloch, MO cyclotron coupling, nonlinear ADEs
- [[Function Reference Optical FEM and Layered Solvers]] — TMM, FEM, RCWA; the frequency-domain complements to this engine
- [[Function Reference Inverse Design and Optimization]] — JAX backend, grad-through-FDTD, topology optimization pipeline
- [[Physics XIII Inverse Design and Topology Optimization]] — theory for differentiable FDTD
- [[Guide GPU and JAX Acceleration]] — backend selection, numba vs cupy vs jax benchmarks, Windows/WSL notes
