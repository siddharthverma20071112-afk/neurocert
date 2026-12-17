# NeuroCert

Browser-based CEGIS workbench for synthesizing and verifying neural inductive invariants, barrier certificates, and safety supermartingales over 2D discrete-time and stochastic systems.

**Live site:** https://neurocert-five.vercel.app/

## Overview

NeuroCert pairs a `Float64Array` ReLU MLP trainer with a branch-and-bound verifier using outward-rounded Interval Bound Propagation (IBP). Each CEGIS round trains the candidate certificate on seeded domain/region samples plus counterexamples, partitions the state space with an adaptive quadtree, and feeds concrete violations or undecided cell midpoints back into the training buffer.

Verified certificates can be exported with exact decimal/rational weights to SMT-LIB2, C++17 (`z3++`), Julia, MATLAB/Octave, or Python (`z3-solver`).

## Benchmarks

1. **Discrete Contracting Loop** (Inductive Invariant)
   - Dynamics: $x' = 0.8x - 0.1y,\; y' = 0.1x + 0.8y$ on $D = [-2, 2]^2$
   - Regions: $X_I = [-0.5, 0.5]^2$, $X_U = \{(x-1.2)^2 + (y-1.2)^2 \le 0.25\}$
2. **Nonlinear Polynomial System** (Barrier Certificate)
   - Dynamics: Euler step ($dt = 0.05$) of $\dot{x} = y,\; \dot{y} = -x - 0.5y - 0.2x^3$ on $D = [-2, 2]^2$
   - Regions: $X_I = [-0.4, 0.4]^2$, $X_U = [1.0, 1.8]^2$
3. **Stochastic Branching Walk** (Safety Supermartingale)
   - Transitions: $p_1 = 0.65 \implies (0.85x, 0.85y)$, $p_2 = 0.35 \implies (x + 0.15, y + 0.1)$ on $D = [0, 3]^2$
   - Regions: $X_T = [0, 0.4]^2$, $X_I = [0.6, 1.0]^2$, $X_U = [2.4, 3.0] \times [0, 3.0]$
   - Conditions: $V \ge 0$ on $D$, $V \le 0.2$ on $X_I$, $V \ge 1.0$ on $X_U$, $\mathbb{E}[V(x')] \le V(x) - 0.005$ on $D \setminus (X_T \cup X_U)$
4. **Custom Box / Linear System**
   - Editable $2 \times 2$ matrix $A$, drift $b$, domain $D$, and $X_I / X_U$ bounding boxes.

## Layout

- `src/math/interval.ts`: `[lo, hi]` interval operations with ULP outward rounding and $W^+/W^-$ affine propagation.
- `src/ml/mlp.ts`: Mulberry32-seeded `2 -> H1 -> H2 -> 1` ReLU MLP, analytical $\nabla_\theta$ and $\nabla_x$, IBP forward pass, Adam + proximal L1 decay.
- `src/systems/benchmarks.ts`: Concrete and interval dynamics definitions.
- `src/verifier/ibpVerifier.ts`: $16 \times 16$ initial grid + quadtree subdivision up to `maxDepth`.
- `src/cegis/engine.ts`: Halton/boundary sampling and CEGIS training/verification loop.
- `src/export/smtExport.ts`: Offline proof/script exporters (`.smt2`, `.cpp`, `.jl`, `.m`, `.py`).
- `src/components/`: Phase-space canvas (marching-squares contours, quadtree overlay, counterexample markers) and numerical tables.

## Build & Run

Requires Node.js >= 22 (used for `--experimental-strip-types` in tests).

```bash
npm install
npm run dev
```

```bash
npm run build
npm test
```

## Export Targets

| Format | Solver / Tool | Notes |
|--------|---------------|-------|
| `.smt2` | Z3, CVC5, MathSAT | `QF_LRA` / `QF_NRA` |
| `.cpp` | `g++ -std=c++17 ... -lz3` | `z3++.h` with `real_val` |
| `.jl` | `julia` | Self-contained `prevfloat`/`nextfloat` IBP quadtree |
| `.m` | MATLAB / GNU Octave | Grid check + `contour` plot |
| `.py` | `python` (`z3-solver`) | `z3.RealVal` constraints |
