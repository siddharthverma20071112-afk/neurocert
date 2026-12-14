import {
  add,
  interval,
  intersects,
  isSubsetOf,
  pow3,
  scale,
  sub,
  type Interval,
} from '../math/interval.ts';

export type Box2D = readonly [Interval, Interval];

export type Region2D =
  | {
      readonly kind: 'box';
      readonly x: Interval;
      readonly y: Interval;
    }
  | {
      readonly kind: 'disk';
      readonly cx: number;
      readonly cy: number;
      readonly radiusSq: number;
    };

export type BenchmarkId =
  | 'contracting_loop'
  | 'nonlinear_barrier'
  | 'stochastic_walk'
  | 'custom_linear';

export interface CustomLinearParams {
  a11: number;
  a12: number;
  a21: number;
  a22: number;
  b1: number;
  b2: number;
  domain: Box2D;
  initBox: { xLo: number; xHi: number; yLo: number; yHi: number };
  unsafeBox: { xLo: number; xHi: number; yLo: number; yHi: number };
}

export interface TransitionBranch {
  readonly probability: number;
  readonly stepConcrete: (x: number, y: number) => [number, number];
  readonly stepInterval: (box: Box2D) => Box2D;
  readonly smtExpr: (xVar: string, yVar: string) => [string, string];
  readonly pyExpr: (xVar: string, yVar: string) => [string, string];
  readonly infixExpr: (xVar: string, yVar: string, lit: (n: number) => string) => [string, string];
  readonly juliaIntervalExpr: (bxVar: string, byVar: string) => [string, string];
}

export interface BenchmarkSpec {
  readonly id: BenchmarkId;
  readonly name: string;
  readonly shortName: string;
  readonly certificateType: string;
  readonly mode: 'invariant' | 'supermartingale';
  readonly description: string;
  readonly domain: Box2D;
  readonly initSet: Region2D;
  readonly unsafeSet: Region2D;
  readonly targetSet?: Region2D;
  readonly initUpperBound: number;
  readonly unsafeLowerBound: number;
  readonly unsafeStrict: boolean;
  readonly epsilon: number;
  readonly branches: readonly TransitionBranch[];
}

export const DEFAULT_CUSTOM_LINEAR: CustomLinearParams = {
  a11: 0.82,
  a12: 0.14,
  a21: -0.14,
  a22: 0.82,
  b1: 0.0,
  b2: 0.0,
  domain: [interval(-2, 2), interval(-2, 2)],
  initBox: { xLo: -0.5, xHi: 0.5, yLo: -0.5, yHi: 0.5 },
  unsafeBox: { xLo: 1.1, xHi: 1.8, yLo: 1.1, yHi: 1.8 },
};

export function containsPoint(region: Region2D, x: number, y: number): boolean {
  if (region.kind === 'box') {
    return x >= region.x.lo && x <= region.x.hi && y >= region.y.lo && y <= region.y.hi;
  }
  const dx = x - region.cx;
  const dy = y - region.cy;
  return dx * dx + dy * dy <= region.radiusSq;
}

export function boxIntersectsRegion(box: Box2D, region: Region2D): boolean {
  if (region.kind === 'box') {
    return intersects(box[0], region.x) && intersects(box[1], region.y);
  }
  let dx = 0;
  if (box[0].lo > region.cx) dx = box[0].lo - region.cx;
  else if (box[0].hi < region.cx) dx = region.cx - box[0].hi;

  let dy = 0;
  if (box[1].lo > region.cy) dy = box[1].lo - region.cy;
  else if (box[1].hi < region.cy) dy = region.cy - box[1].hi;

  return dx * dx + dy * dy <= region.radiusSq;
}

export function boxInsideRegion(box: Box2D, region: Region2D): boolean {
  if (region.kind === 'box') {
    return isSubsetOf(box[0], region.x) && isSubsetOf(box[1], region.y);
  }
  const dx = Math.max(Math.abs(box[0].lo - region.cx), Math.abs(box[0].hi - region.cx));
  const dy = Math.max(Math.abs(box[1].lo - region.cy), Math.abs(box[1].hi - region.cy));
  return dx * dx + dy * dy <= region.radiusSq;
}

export function regionBounds(region: Region2D): Box2D {
  if (region.kind === 'box') {
    return [region.x, region.y];
  }
  const r = Math.sqrt(region.radiusSq);
  return [interval(region.cx - r, region.cx + r), interval(region.cy - r, region.cy + r)];
}

function fmtReal(n: number): string {
  if (Object.is(n, -0) || n === 0) return '0.0';
  if (Number.isInteger(n)) return `${n}.0`;
  return n.toPrecision(17).replace(/\.?0+e/, 'e');
}

function fmtSmtReal(n: number): string {
  const s = fmtReal(n);
  if (s.startsWith('-')) {
    return `(- ${s.slice(1)})`;
  }
  return s;
}

function fmtPyReal(n: number): string {
  if (Object.is(n, -0) || n === 0) return 'RealVal("0")';
  return `RealVal("${n.toString()}")`;
}

export function getBenchmarkSpec(
  id: BenchmarkId,
  custom: CustomLinearParams = DEFAULT_CUSTOM_LINEAR
): BenchmarkSpec {
  switch (id) {
    case 'contracting_loop':
      return {
        id: 'contracting_loop',
        name: 'Discrete Contracting Loop',
        shortName: 'Contracting Loop',
        certificateType: 'Inductive Invariant',
        mode: 'invariant',
        description: "x' = 0.8x - 0.1y, y' = 0.1x + 0.8y on D = [-2, 2]^2",
        domain: [interval(-2, 2), interval(-2, 2)],
        initSet: { kind: 'box', x: interval(-0.5, 0.5), y: interval(-0.5, 0.5) },
        unsafeSet: { kind: 'disk', cx: 1.2, cy: 1.2, radiusSq: 0.25 },
        initUpperBound: 0,
        unsafeLowerBound: 0,
        unsafeStrict: true,
        epsilon: 0,
        branches: [
          {
            probability: 1.0,
            stepConcrete: (x, y) => [0.8 * x - 0.1 * y, 0.1 * x + 0.8 * y],
            stepInterval: ([bx, by]) => [
              sub(scale(0.8, bx), scale(0.1, by)),
              add(scale(0.1, bx), scale(0.8, by)),
            ],
            smtExpr: (xv, yv) => [
              `(- (* 0.8 ${xv}) (* 0.1 ${yv}))`,
              `(+ (* 0.1 ${xv}) (* 0.8 ${yv}))`,
            ],
            pyExpr: (xv, yv) => [
              `(RealVal("0.8") * ${xv} - RealVal("0.1") * ${yv})`,
              `(RealVal("0.1") * ${xv} + RealVal("0.8") * ${yv})`,
            ],
            infixExpr: (xv, yv, lit) => [
              `(${lit(0.8)} * ${xv} - ${lit(0.1)} * ${yv})`,
              `(${lit(0.1)} * ${xv} + ${lit(0.8)} * ${yv})`,
            ],
            juliaIntervalExpr: (bx, by) => [
              `isub(iscale(0.8, ${bx}), iscale(0.1, ${by}))`,
              `iadd(iscale(0.1, ${bx}), iscale(0.8, ${by}))`,
            ],
          },
        ],
      };

    case 'nonlinear_barrier':
      return {
        id: 'nonlinear_barrier',
        name: 'Nonlinear Polynomial System',
        shortName: 'Nonlinear Barrier',
        certificateType: 'Barrier Certificate',
        mode: 'invariant',
        description: "Euler dt=0.05: x' = x + 0.05y, y' = -0.05x + 0.975y - 0.01x^3",
        domain: [interval(-2, 2), interval(-2, 2)],
        initSet: { kind: 'box', x: interval(-0.4, 0.4), y: interval(-0.4, 0.4) },
        unsafeSet: { kind: 'box', x: interval(1.0, 1.8), y: interval(1.0, 1.8) },
        initUpperBound: 0,
        unsafeLowerBound: 0,
        unsafeStrict: true,
        epsilon: 0,
        branches: [
          {
            probability: 1.0,
            stepConcrete: (x, y) => [
              x + 0.05 * y,
              -0.05 * x + 0.975 * y - 0.01 * x * x * x,
            ],
            stepInterval: ([bx, by]) => [
              add(bx, scale(0.05, by)),
              sub(add(scale(-0.05, bx), scale(0.975, by)), scale(0.01, pow3(bx))),
            ],
            smtExpr: (xv, yv) => [
              `(+ ${xv} (* 0.05 ${yv}))`,
              `(- (+ (* (- 0.05) ${xv}) (* 0.975 ${yv})) (* 0.01 (* ${xv} (* ${xv} ${xv}))))`,
            ],
            pyExpr: (xv, yv) => [
              `(${xv} + RealVal("0.05") * ${yv})`,
              `(RealVal("-0.05") * ${xv} + RealVal("0.975") * ${yv} - RealVal("0.01") * (${xv} * ${xv} * ${xv}))`,
            ],
            infixExpr: (xv, yv, lit) => [
              `(${xv} + ${lit(0.05)} * ${yv})`,
              `(${lit(-0.05)} * ${xv} + ${lit(0.975)} * ${yv} - ${lit(0.01)} * (${xv} * ${xv} * ${xv}))`,
            ],
            juliaIntervalExpr: (bx, by) => [
              `iadd(${bx}, iscale(0.05, ${by}))`,
              `isub(iadd(iscale(-0.05, ${bx}), iscale(0.975, ${by})), iscale(0.01, ipow3(${bx})))`,
            ],
          },
        ],
      };

    case 'stochastic_walk':
      return {
        id: 'stochastic_walk',
        name: 'Stochastic Branching Walk',
        shortName: 'Stochastic Walk',
        certificateType: 'Safety Supermartingale',
        mode: 'supermartingale',
        description: 'p1=0.65: (0.85x, 0.85y) | p2=0.35: (x+0.15, y+0.1), eps=0.005',
        domain: [interval(0, 3), interval(0, 3)],
        initSet: { kind: 'box', x: interval(0.6, 1.0), y: interval(0.6, 1.0) },
        unsafeSet: { kind: 'box', x: interval(2.4, 3.0), y: interval(0.0, 3.0) },
        targetSet: { kind: 'box', x: interval(0.0, 0.4), y: interval(0.0, 0.4) },
        initUpperBound: 0.2,
        unsafeLowerBound: 1.0,
        unsafeStrict: false,
        epsilon: 0.005,
        branches: [
          {
            probability: 0.65,
            stepConcrete: (x, y) => [0.85 * x, 0.85 * y],
            stepInterval: ([bx, by]) => [scale(0.85, bx), scale(0.85, by)],
            smtExpr: (xv, yv) => [`(* 0.85 ${xv})`, `(* 0.85 ${yv})`],
            pyExpr: (xv, yv) => [`(RealVal("0.85") * ${xv})`, `(RealVal("0.85") * ${yv})`],
            infixExpr: (xv, yv, lit) => [`(${lit(0.85)} * ${xv})`, `(${lit(0.85)} * ${yv})`],
            juliaIntervalExpr: (bx, by) => [`iscale(0.85, ${bx})`, `iscale(0.85, ${by})`],
          },
          {
            probability: 0.35,
            stepConcrete: (x, y) => [x + 0.15, y + 0.1],
            stepInterval: ([bx, by]) => [add(bx, interval(0.15)), add(by, interval(0.1))],
            smtExpr: (xv, yv) => [`(+ ${xv} 0.15)`, `(+ ${yv} 0.1)`],
            pyExpr: (xv, yv) => [`(${xv} + RealVal("0.15"))`, `(${yv} + RealVal("0.1"))`],
            infixExpr: (xv, yv, lit) => [`(${xv} + ${lit(0.15)})`, `(${yv} + ${lit(0.1)})`],
            juliaIntervalExpr: (bx, by) => [`iadd(${bx}, Ivl(0.15, 0.15))`, `iadd(${by}, Ivl(0.1, 0.1))`],
          },
        ],
      };

    case 'custom_linear': {
      const { a11, a12, a21, a22, b1, b2, domain, initBox, unsafeBox } = custom;
      return {
        id: 'custom_linear',
        name: 'Custom Box / Linear System',
        shortName: 'Custom Linear',
        certificateType: 'Inductive Invariant',
        mode: 'invariant',
        description: `x' = ${a11}x + ${a12}y + ${b1}, y' = ${a21}x + ${a22}y + ${b2}`,
        domain,
        initSet: {
          kind: 'box',
          x: interval(Math.min(initBox.xLo, initBox.xHi), Math.max(initBox.xLo, initBox.xHi)),
          y: interval(Math.min(initBox.yLo, initBox.yHi), Math.max(initBox.yLo, initBox.yHi)),
        },
        unsafeSet: {
          kind: 'box',
          x: interval(Math.min(unsafeBox.xLo, unsafeBox.xHi), Math.max(unsafeBox.xLo, unsafeBox.xHi)),
          y: interval(Math.min(unsafeBox.yLo, unsafeBox.yHi), Math.max(unsafeBox.yLo, unsafeBox.yHi)),
        },
        initUpperBound: 0,
        unsafeLowerBound: 0,
        unsafeStrict: true,
        epsilon: 0,
        branches: [
          {
            probability: 1.0,
            stepConcrete: (x, y) => [a11 * x + a12 * y + b1, a21 * x + a22 * y + b2],
            stepInterval: ([bx, by]) => [
              add(add(scale(a11, bx), scale(a12, by)), interval(b1)),
              add(add(scale(a21, bx), scale(a22, by)), interval(b2)),
            ],
            smtExpr: (xv, yv) => [
              `(+ (* ${fmtSmtReal(a11)} ${xv}) (* ${fmtSmtReal(a12)} ${yv}) ${fmtSmtReal(b1)})`,
              `(+ (* ${fmtSmtReal(a21)} ${xv}) (* ${fmtSmtReal(a22)} ${yv}) ${fmtSmtReal(b2)})`,
            ],
            pyExpr: (xv, yv) => [
              `(${fmtPyReal(a11)} * ${xv} + ${fmtPyReal(a12)} * ${yv} + ${fmtPyReal(b1)})`,
              `(${fmtPyReal(a21)} * ${xv} + ${fmtPyReal(a22)} * ${yv} + ${fmtPyReal(b2)})`,
            ],
            infixExpr: (xv, yv, lit) => [
              `(${lit(a11)} * ${xv} + ${lit(a12)} * ${yv} + ${lit(b1)})`,
              `(${lit(a21)} * ${xv} + ${lit(a22)} * ${yv} + ${lit(b2)})`,
            ],
            juliaIntervalExpr: (bx, by) => [
              `iadd(iadd(iscale(${a11}, ${bx}), iscale(${a12}, ${by})), Ivl(${b1}, ${b1}))`,
              `iadd(iadd(iscale(${a21}, ${bx}), iscale(${a22}, ${by})), Ivl(${b2}, ${b2}))`,
            ],
          },
        ],
      };
    }
  }
}

export const BENCHMARK_OPTIONS: ReadonlyArray<{ id: BenchmarkId; label: string }> = [
  { id: 'contracting_loop', label: '1. Discrete Contracting Loop (Invariant)' },
  { id: 'nonlinear_barrier', label: '2. Nonlinear Polynomial System (Barrier)' },
  { id: 'stochastic_walk', label: '3. Stochastic Branching Walk (Supermartingale)' },
  { id: 'custom_linear', label: '4. Custom Box / Linear System (Invariant)' },
];
