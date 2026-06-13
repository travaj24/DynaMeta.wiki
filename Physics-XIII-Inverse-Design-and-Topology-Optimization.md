# Physics XIII — Inverse Design and Topology Optimization

> Series chapter 13 of DynaMeta's physics textbook.
> Companion chapters: [[Physics VII The FDTD Engine]],
> [[Physics VI Optical Finite-Element Maxwell]], [[Theory and Conventions]].

Every chapter so far has been *forward*: given a structure, compute its response.
This chapter inverts the question — **given a desired response, find the
structure** — by gradient-based optimization through a *differentiable* forward
solver. The enabling idea is the **adjoint method** (here, JAX automatic
differentiation of the FDTD engine): the gradient of a figure of merit with respect
to *every* design parameter is obtained from a single extra solve, no matter how
many parameters there are. Topology optimization then adds the machinery —
filtering, projection, continuation — that turns a free-form density field into a
manufacturable binary pattern.

The simple idea: **finite-difference gradients cost one forward solve per
parameter — hopeless for thousands of pixels. The adjoint method gets the entire
gradient from one forward solve plus one backward solve, because differentiating
the whole computation graph in reverse is exactly what the backward pass does.**

The code is `dynameta/optics/inverse_design.py` and `topology_opt.py`, built on the
JAX FDTD backend of [[Physics VII The FDTD Engine]].

---

## 1. The adjoint method: one extra solve buys the whole gradient

Suppose a figure of merit $J(\mathbf p)$ depends on $N$ design parameters $\mathbf p$
through a forward solve $A(\mathbf p)\mathbf u = \mathbf f$. The naive gradient costs
$2N$ extra solves (perturb each parameter). The adjoint identity does it in *one*:

$$\frac{dJ}{d\mathbf p} = -\boldsymbol\lambda^T\frac{\partial A}{\partial\mathbf p}\mathbf u, \qquad A^T\boldsymbol\lambda = \Big(\frac{\partial J}{\partial\mathbf u}\Big)^T.$$

Solve the **adjoint** equation $A^T\boldsymbol\lambda = \partial J/\partial\mathbf u$
*once* — same structure as the forward solve, transposed operator — and the
sensitivity to every parameter is just an inner product of the forward field with
the adjoint field at that parameter's location. For the FDTD time loop this becomes
a co-state marched *backwards in time*, accumulating $\partial J/\partial p_i$ at
every cell. The simple statement: *the backward pass visits every parameter once,
so the full gradient costs the same as the forward solve regardless of $N$.*

*Intuition — one extra solve buys the sensitivity to every pixel at once.* The
forward run tells you a single number: how good this design is. The trick of the
backward pass is that it then replays the entire computation in reverse, and on that
one return trip it tallies how much the figure of merit would move if you nudged
each of the thousands of design pixels — all of them, in a single sweep. It is the
chain rule walked from the answer back to the inputs: each link in the long chain is
visited exactly once, so the price of the *complete* gradient is one extra solve, not
one solve per pixel. That single fact is what makes optimizing over a megapixel of
free-form material tractable at all.

DynaMeta does not hand-code the adjoint loop. Instead the JAX-FDTD backend is built
entirely from differentiable primitives inside a `lax.scan`, so `jax.grad` traces
the computation graph and applies reverse-mode autodiff automatically — the adjoint
*is* the JAX backward pass. You write a loss and get the gradient for free:

```python
import jax
vg = jax.jit(jax.value_and_grad(loss_fn))
loss_val, grad = vg(params)        # grad has the shape of params; no FD re-solves
```

The forward model `Fdtd2dDesignProblem` computes reflectance and transmittance at
multiple target wavelengths from one differentiable FDTD run (RFFT amplitudes at the
target bins, with the vacuum reference subtracted to isolate the scattered field);
`weighted_objective` assembles maximize/minimize/target spectral goals into one
scalar loss; `optimize_fdtd` is an Adam optimizer with a non-finite guard.

---

## 2. Topology optimization: from grey to manufacturable

A free-form design is a continuous **density field** $\rho\in[0,1]$ over the design
region, where 0 is the low-index material and 1 the high-index one. Three
differentiable maps turn it into a permittivity, and each solves a real problem:

$$\rho \xrightarrow{\text{filter}} \rho_f \xrightarrow{\text{projection}} \rho_p \xrightarrow{\text{interpolation}} \varepsilon.$$

**Spatial filter** (minimum feature size). A conic kernel of radius $r$ low-pass-
filters $\rho$, so no feature smaller than the kernel can survive — this imposes a
fabrication minimum feature size and prevents the optimizer from creating
single-pixel checkerboards. Periodic in $x$ (the grating period), clamped in $z$.

**Threshold projection** (Wang 2011). A smooth tanh map drives the filtered density
toward binary:

$$\rho_p = \frac{\tanh(\beta\eta) + \tanh(\beta(\rho_f - \eta))}{\tanh(\beta\eta) + \tanh(\beta(1-\eta))},$$

with threshold $\eta = 0.5$ (a fixed point) and sharpness $\beta$. As
$\beta\to\infty$, $\rho_p\to$ a hard Heaviside — a manufacturable 0/1 pattern.

**Material interpolation.** Linear SIMP-like blend
$\varepsilon = \varepsilon_\text{lo} + \rho_p(\varepsilon_\text{hi} - \varepsilon_\text{lo})$.

**β-continuation** is the key to making this work. `topology_optimize` runs an
*annealing schedule* of increasing $\beta$ (default $1, 2, 4, 8, 16$),
`steps_per_beta` Adam steps each. At low $\beta$ the landscape is smooth grey and
easy to traverse; at high $\beta$ it sharpens to binary and the design converges to
a fabricable pattern. The `binarization` score reports the fraction of pixels that
ended up cleanly 0 or 1 — a manufacturability metric. The intuition: *optimize in a
soft, forgiving world first, then gradually harden the rules until the answer is
manufacturable, rather than fighting a discrete problem from the start.*

*Intuition — gradually harden the rules instead of fighting the brutal discrete
problem from the start.* Early in the schedule the projection is barely sharp, so the
permittivity landscape is grey, smooth, and forgiving — every pixel can take any
in-between value and the optimizer slides downhill freely toward a good rough layout.
Then the continuation slowly cranks $\beta$ up, pinching the tanh into a steeper and
steeper step that forces each pixel to commit to clean 0 or 1, i.e. to one
fabricable material or the other. It is annealing in spirit: you let the design relax
in an easy, fuzzy world first and only tighten the manufacturability constraints as
you close in on a buildable answer — far gentler than confronting the raw discrete
0/1 optimization, which is a minefield of bad local optima, on the first step.

---

## 3. Validation

The differentiable machinery is gated on gradient correctness and on convergence to
known optima:

- **Gradient correctness.** `validation/fdtd_2d_autodiff.py` /
  `fdtd_3d_autodiff.py` confirm the reverse-mode `jax.grad` matches central finite
  differences to < 10⁻³ on a transmitted-energy objective (and is non-trivially
  nonzero).
- **Analytic optimum.** `validation/fdtd_inverse_design.py` drives a slab toward
  the half-wave anti-reflection condition $\varepsilon^\star = (\lambda/2d)^2 = 4.0$,
  reaching within 0.25 of the brute-force FDTD minimum with $R < 0.02$.
- **Optimizer.** `tests/test_topology_opt.py` checks the filter (uniform-field
  preservation, periodicity), the projection (endpoints and the $\eta$ fixed
  point), and the interpolation endpoints; `tests/test_inverse_design.py` checks
  Adam on analytic quadratics.

References: Sigmund & Maute (2013) for density filtering/projection; Wang, Lazarov &
Sigmund (2011) for the tanh projection; Molesky et al. (2018) for the adjoint
photonic-design review.

> **A practical note.** `Fdtd2dDesignProblem` runs a full FDTD vacuum-reference
> solve at construction and forces `jax_enable_x64=True`; for safety set
> `JAX_ENABLE_X64=1` before any import (see [[Installation]]). The topology
> `forward_loss` receives the *projected* density — call `eps_from_density` inside
> it to get the permittivity grid.

---

## See also

- [[Physics VII The FDTD Engine]] — the differentiable JAX forward model.
- [[Physics XII Optical Gain and Lasing]] — designing active structures.
- [[Function Reference Inverse Design and Optimization]] — `Fdtd2dDesignProblem`,
  `optimize_fdtd`, `topology_optimize`, every signature.
