# Physics XV — Reliability Physics

> Series chapter 15 of DynaMeta's physics textbook.
> Companion chapters: [[Physics X Thermal and Electro-Thermal Physics]],
> [[Physics II Semiconductor Electrostatics]], [[Theory and Conventions]].

A modulator that works on day one but detunes, corrodes, or breaks down after a
billion cycles is not a product. This chapter covers DynaMeta's **reliability
axis** — ten degradation mechanisms that turn simulation outputs (oxide field,
temperature, current density, carrier density, optical absorption) into
device-lifetime estimates. These are pure-NumPy *post-processors*: they import no
heavy solver and leave every other code path byte-identical, so they are opt-in by
import. The `drivers/reliability_glue.py` seam adapts the rich result objects
(`CarrierField`, `OpticalResult`, `ElectroThermalResult`) to the plain physical
quantities each model needs.

The simple idea: **almost every way a device dies is a thermally-activated process
— something has to climb an energy barrier to move — so the rate goes as
$e^{-E_a/k_BT}$ and the lifetime as $e^{+E_a/k_BT}$. Stress it hotter or harder and
it dies faster, by a factor you can compute; that factor is how accelerated testing
predicts field life.**

The code is `dynameta/reliability/` (one file per mechanism) and
`drivers/reliability_glue.py`.

---

## 1. Three ideas behind every model

**Arrhenius activation.** A degradation step — an atom hopping, a hole trapping, a
bond breaking — must surmount an energy barrier $E_a$. The fraction of particles
with enough thermal energy is $\propto e^{-E_a/k_BT}$, so the *rate* rises and the
*lifetime* falls with temperature. The leverage is enormous: an $E_a = 0.7$ eV
process speeds up ~$10^7\times$ going from 300 K to 600 K. This is why hot-bias
testing at 125–150 °C stresses a device thousands of times harder than room
temperature.

*Intuition — the Arrhenius exponential is the lever that makes accelerated testing
possible.* Picture every degradation step as a tiny climber trying to scramble over
an energy hill of height $E_a$; only the fraction of attempts carrying enough
thermal kick, $e^{-E_a/k_BT}$, makes it over. Warm the device a little and that
fraction does not creep up — it explodes, because the temperature sits in the
exponent. The acceleration factor the model reports is simply the ratio of those two
exponentials, hot over cold, and that single ratio is why a few weeks baking at
125 °C can faithfully stand in for years of quiet aging at room temperature.

**Weibull statistics.** When a device has many nominally identical weak sites
(oxide percolation paths, grain boundaries, surface pits), the *first* one to fail
kills it — the weakest link. The Weibull distribution
$P_\text{survive}(t) = e^{-(t/t_{63})^\beta}$ describes this, and the weakest-link
property means a larger device fails *sooner*: $t_{63}(A_2) = t_{63}(A_1)(A_1/A_2)^{1/\beta}$.

*Intuition — Weibull is why bigger devices fail sooner, and the post-processor is
doing order statistics, not averaging.* Think of the device as a chain of many
nominally identical links, where the very first one to snap kills the whole part. A
chain's strength is set by its *weakest* link, not its typical one — so the more
links you string together, the more chances you give a freak-weak site to appear
early. Double the area and you double the number of draws, which is why the
characteristic life shrinks as $(A_1/A_2)^{1/\beta}$ rather than staying put. The
model is not asking "how does the average site behave" but "how soon does the worst
of many sites give out" — extreme-value statistics on the weakest link.

**Acceleration factors.** A stress test compresses lifetime by running harsher than
use. The acceleration factor $AF = \text{MTTF}_\text{use}/\text{MTTF}_\text{stress}$
is $e^{(E_a/k_B)(1/T_\text{use} - 1/T_\text{stress})}$ for temperature and
$e^{\gamma(X_\text{stress} - X_\text{use})}$ for field/voltage. Compute it, and a
short hot test predicts the long cool life.

---

## 2. The ten mechanisms

Each is a rate law with a physical meaning for every parameter; the digests give
the full constant tables, here is the physics and the intuition.

**TDDB — time-dependent dielectric breakdown** (`tddb.py`). The gate oxide
accumulates defects under field until a percolation path shorts it. The separable
E-model lifetime is $t_\text{BD} = \tau_0\,e^{-\gamma_E E_\text{ox}}\,e^{E_a/k_BT}$
(field in MV/cm). A few volts across a 5–20 nm oxide is 1–10 MV/cm, and with
$\gamma_E\sim3$/MV·cm each extra MV/cm cuts the lifetime ~20×. The 1/E
(anode-hole-injection) variant suits thin oxides; Weibull area scaling accounts for
the device size.

**BTI — bias-temperature instability** (`bti.py`). Si–H bonds at the interface
break under bias, freeing hydrogen that diffuses away; the threshold voltage drifts
as $\Delta V_\text{th}\propto t^n$ with $n\approx1/6$ (the H₂ diffusion limit).
Unlike TDDB it never shorts the device — it *de-tunes* the modulator's bias point.

**EM — electromigration** (`em.py`). Electron wind drags metal atoms downstream,
piling them up and nucleating voids upstream. Black's equation:
$\text{MTTF} = A\,J^{-n}e^{E_a/k_BT}$ with $n\approx2$, so halving the current
density quadruples the life. The **Blech criterion** $J\cdot L < (JL)_\text{crit}$
makes a short line *immortal* — the back-stress gradient exactly cancels the
electron wind.

**HCI — hot-carrier injection** (`hci.py`). High lateral fields heat channel
carriers enough to inject into the oxide and create traps; $t_\text{HCI}\propto
(I_\text{sub}/W)^{-m}$ with $m\approx2/3$. Uniquely, its activation energy is
*negative* — HCI worsens at low temperature, because colder carriers scatter less
and stay hot further. It is fed by the impact-ionization substrate current of
[[Physics III Drift-Diffusion Transport]].

**De-doping** (`dedoping.py`). ITO's carriers come from oxygen vacancies; ambient
re-oxidation slowly fills them, so $n$ decays as a first-order Arrhenius process
($E_a\sim2.1$ eV). Since $\omega_p^2\propto n$, the **ENZ wavelength drifts redward
over time** — a silent de-tuning with no visible failure. The model tracks
$\lambda_\text{ENZ}(t)$ by root-finding on the actual `DrudeOptical` model.

**LIDT — laser-induced damage** (`lidt.py`). Pulsed damage scales as
$F_\text{th}\propto\sqrt\tau$ (thermal diffusion, ns–ms). The CW case has a
**thermal-runaway** instability: ITO's absorption peaks at the ENZ operating point,
a small temperature rise broadens the resonance and *increases* absorption — a
positive feedback that, above a critical intensity, has no stable steady
temperature below melting. The model bisects for that critical intensity.

**Fatigue** (`fatigue.py`). Thermal cycling stresses films with mismatched thermal
expansion. Ductile metals follow Coffin-Manson $N_f = C(\Delta\varepsilon_p)^{-1/c}$;
brittle films (ITO, oxide) have a critical stress and crack on the first excursion
(Weibull survival). The Norris-Landzberg factor accelerates thermal-cycle tests.

**Stress migration** (`stress_migration.py`). Even below the Blech limit, stress
and temperature gradients drive atomic flux (Korhonen diffusion + the Soret effect),
relaxing a deposited film's residual stress toward a free surface and possibly
nucleating a void. Solved as a 1-D diffusion PDE.

**Corrosion** (`corrosion.py`). Native-oxide growth follows Deal-Grove (linear then
parabolic); humidity-driven failure follows Peck, $t_\text{fail}\propto
\text{RH}^{-n}e^{E_a/k_BT}$. Low priority for hermetic packages, important for bare
test structures.

**Leakage** (`leakage.py`). Gate tunneling: Fowler-Nordheim (triangular barrier) at
high field, direct tunneling (trapezoidal barrier) for thin oxides — the famous
thin-oxide leakage excess. Temperature-independent by design. (A constants note:
$A_\text{FN}$ uses the *full* Planck constant $h = 2\pi\hbar$, the classic
h-vs-ℏ trap.)

**MTTF aggregation** (`mttf.py`). Independent mechanisms compete; the system hazard
is the *sum of rates*, $1/\text{MTTF}_\text{sys} = \sum_i 1/\text{MTTF}_i$ (immortal
mechanisms contribute zero). Plus the FIT conversion ($10^9/\text{MTTF[hr]}$) and
the Weibull array weakest-link $t_{63}(N) = t_{63}/N^{1/\beta}$ (exact, not an
approximation).

---

## 3. The driver seam

`drivers/reliability_glue.py` connects the simulation to these models without the
heavy solvers leaking into the reliability layer:

- `em_mttf_from_carrier_field(...)` — contact current → $J$ → Black MTTF.
- `tddb_tbd_from_electrothermal(...)` — `ElectroThermalResult` → $(E_\text{ox}, T)$
  → breakdown time.
- `absorbed_fraction(optical_result, region)` / `tmm_absorption_by_layer_name(...)`
  — optical absorption per layer → LIDT / heating.
- `cw_damage_threshold_from_stack(...)` — temperature-dependent stack → critical
  irradiance.

The house "no silent failure" rule holds throughout: a missing terminal current
returns `None` (not a misleading 0), a FEM map passed to a TMM-keyed function
raises, and `enabled=False` returns exact zero. Calibration-bearing prefactors
default to 1.0 and *must* be anchored on a qualified (stress, measured-lifetime)
point.

---

## 4. Validation

Every mechanism is checked against the canonical reference or an analytic oracle
(`validation/reliability_*.py`):

| Mechanism | Oracle |
|---|---|
| TDDB | McPherson E-model; percolation-ODE cross-check |
| BTI | log-slope $d\ln\Delta V_\text{th}/d\ln t = n$ |
| EM | Black (1969); Blech (1976) immortality |
| Corrosion | Deal-Grove (1965) ODE; short/long-time limits; Peck AF |
| LIDT | linear-absorption runaway has the closed form $I_\text{crit} = 1/(a_1 S R_{th})$ |
| Stress migration | semi-infinite $\sigma = \sigma_0\,\mathrm{erf}(x/2\sqrt{\kappa t})$ |
| MTTF | Monte-Carlo competing risks + Weibull order statistics |
| De-doping | analytic ENZ sensitivity $d\lambda_\text{ENZ}/dn$ |

Standards/references in the code: JEDEC conventions, Black 1969, Blech 1976,
Deal-Grove 1965, Stuart 1996 (LIDT), Takeda (HCI), Peck (humidity), Schuegraf-Hu
(direct tunneling), Korhonen (stress migration).

> **The units, restated.** Oxide field in V/m (converted to MV/cm internally);
> temperatures in Kelvin; humidity in *percent*; the Norris-Landzberg $E_{a,K}$ is
> already $E_a/k_B$ in Kelvin (not eV). See the per-function reference for each.

---

## See also

- [[Physics X Thermal and Electro-Thermal Physics]] — the temperatures that drive
  every Arrhenius rate.
- [[Physics III Drift-Diffusion Transport]] — the impact-ionization current that
  feeds HCI.
- [[Physics V The Drude Bridge]] — the ENZ wavelength that de-doping drifts.
- [[Function Reference Reliability]] — every model, constant, and signature.
- [[Guide Reliability Analysis Workflow]] — wiring these into a sweep.
