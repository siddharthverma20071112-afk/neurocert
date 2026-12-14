import { add, interval, midpoint, scale, sub, width } from '../math/interval.ts';
import type { ReLUMLP } from '../ml/mlp.ts';
import {
  boxInsideRegion,
  boxIntersectsRegion,
  containsPoint,
  type BenchmarkSpec,
  type Box2D,
} from '../systems/benchmarks.ts';

export type CounterexampleKind = 'init' | 'unsafe' | 'inductive' | 'nonneg' | 'supermartingale';

export interface Counterexample {
  readonly kind: CounterexampleKind;
  readonly x: number;
  readonly y: number;
  readonly violation: number;
}

export interface VerifiedCell {
  readonly box: Box2D;
  readonly depth: number;
}

export interface UndecidedCell {
  readonly box: Box2D;
  readonly depth: number;
  readonly reason: string;
}

export type ConditionStatus = 'VERIFIED' | 'COUNTEREXAMPLES' | 'UNDECIDED';

export interface ConditionReport {
  readonly id: string;
  readonly label: string;
  readonly conditionText: string;
  readonly status: ConditionStatus;
  readonly provenCells: number;
  readonly cexCount: number;
  readonly undecidedCells: number;
}

export interface VerificationReport {
  readonly status: ConditionStatus;
  readonly verifiedCells: VerifiedCell[];
  readonly undecidedCells: UndecidedCell[];
  readonly counterexamples: Counterexample[];
  readonly verifiedAreaRatio: number;
  readonly totalCellsEvaluated: number;
  readonly splitCount: number;
  readonly maxDepthReached: number;
  readonly runtimeMs: number;
  readonly conditionReports: ConditionReport[];
}

export interface VerifierOptions {
  readonly initialGrid?: number;
  readonly maxDepth?: number;
  readonly maxTotalCells?: number;
}

function boxArea(box: Box2D): number {
  return width(box[0]) * width(box[1]);
}

function splitQuad(box: Box2D): [Box2D, Box2D, Box2D, Box2D] {
  const mx = midpoint(box[0]);
  const my = midpoint(box[1]);
  const x0 = interval(box[0].lo, mx);
  const x1 = interval(mx, box[0].hi);
  const y0 = interval(box[1].lo, my);
  const y1 = interval(my, box[1].hi);
  return [
    [x0, y0],
    [x1, y0],
    [x0, y1],
    [x1, y1],
  ];
}

function sampleWitnessPoints(box: Box2D): Array<[number, number]> {
  const mx = midpoint(box[0]);
  const my = midpoint(box[1]);
  return [
    [mx, my],
    [box[0].lo, box[1].lo],
    [box[0].hi, box[1].lo],
    [box[0].lo, box[1].hi],
    [box[0].hi, box[1].hi],
  ];
}

export function verifyCertificateIBP(
  mlp: ReLUMLP,
  spec: BenchmarkSpec,
  options: VerifierOptions = {}
): VerificationReport {
  const tStart = performance.now();
  const gridN = options.initialGrid ?? 16;
  const maxDepth = options.maxDepth ?? 6;
  const maxTotalCells = options.maxTotalCells ?? 150000;

  const domX = spec.domain[0];
  const domY = spec.domain[1];
  const dx = width(domX) / gridN;
  const dy = width(domY) / gridN;
  const totalDomainArea = Math.max(1e-12, width(domX) * width(domY));

  const queue: Array<{ box: Box2D; depth: number }> = [];
  for (let iy = 0; iy < gridN; iy++) {
    const yLo = domY.lo + iy * dy;
    const yHi = iy === gridN - 1 ? domY.hi : domY.lo + (iy + 1) * dy;
    for (let ix = 0; ix < gridN; ix++) {
      const xLo = domX.lo + ix * dx;
      const xHi = ix === gridN - 1 ? domX.hi : domX.lo + (ix + 1) * dx;
      queue.push({
        box: [interval(xLo, xHi), interval(yLo, yHi)],
        depth: 0,
      });
    }
  }

  const verifiedCells: VerifiedCell[] = [];
  const undecidedCells: UndecidedCell[] = [];
  const counterexamples: Counterexample[] = [];

  let verifiedArea = 0;
  let totalCellsEvaluated = 0;
  let splitCount = 0;
  let maxDepthReached = 0;

  let initProven = 0;
  let initCex = 0;
  let initUndecided = 0;

  let unsafeProven = 0;
  let unsafeCex = 0;
  let unsafeUndecided = 0;

  let indProven = 0;
  let indCex = 0;
  let indUndecided = 0;

  let nonNegProven = 0;
  let nonNegCex = 0;
  let nonNegUndecided = 0;

  let qHead = 0;
  while (qHead < queue.length) {
    const { box, depth } = queue[qHead++];
    totalCellsEvaluated++;
    if (depth > maxDepthReached) maxDepthReached = depth;

    const vBounds = mlp.forwardInterval(box);

    const hitsInit = boxIntersectsRegion(box, spec.initSet);
    const hitsUnsafe = boxIntersectsRegion(box, spec.unsafeSet);

    let initOk = true;
    let unsafeOk = true;
    let indOk = true;
    let nonNegOk = true;

    let cellHasCex = false;
    let undecidedReason = '';

    if (hitsInit) {
      if (vBounds.hi <= spec.initUpperBound) {
        initProven++;
      } else {
        initOk = false;
        undecidedReason = undecidedReason || 'Init upper bound';
        let bestViol = 0;
        let bestPt: [number, number] | null = null;
        for (const [px, py] of sampleWitnessPoints(box)) {
          if (!containsPoint(spec.initSet, px, py)) continue;
          const v = mlp.forward([px, py]);
          const viol = v - spec.initUpperBound;
          if (viol > bestViol) {
            bestViol = viol;
            bestPt = [px, py];
          }
        }
        if (bestPt) {
          initCex++;
          cellHasCex = true;
          counterexamples.push({ kind: 'init', x: bestPt[0], y: bestPt[1], violation: bestViol });
        }
      }
    }

    if (hitsUnsafe) {
      const unsafePass = spec.unsafeStrict
        ? vBounds.lo > spec.unsafeLowerBound
        : vBounds.lo >= spec.unsafeLowerBound;
      if (unsafePass) {
        unsafeProven++;
      } else {
        unsafeOk = false;
        undecidedReason = undecidedReason || 'Unsafe lower bound';
        let bestViol = 0;
        let bestPt: [number, number] | null = null;
        for (const [px, py] of sampleWitnessPoints(box)) {
          if (!containsPoint(spec.unsafeSet, px, py)) continue;
          const v = mlp.forward([px, py]);
          const viol = spec.unsafeStrict
            ? v <= spec.unsafeLowerBound
              ? spec.unsafeLowerBound - v + 1e-9
              : 0
            : spec.unsafeLowerBound - v;
          if (viol > bestViol) {
            bestViol = viol;
            bestPt = [px, py];
          }
        }
        if (bestPt) {
          unsafeCex++;
          cellHasCex = true;
          counterexamples.push({ kind: 'unsafe', x: bestPt[0], y: bestPt[1], violation: bestViol });
        }
      }
    }

    if (spec.mode === 'invariant') {
      if (vBounds.lo > 0) {
        indProven++;
      } else {
        const nextBox = spec.branches[0].stepInterval(box);
        const nextBounds = mlp.forwardInterval(nextBox);
        if (nextBounds.hi <= 0) {
          indProven++;
        } else {
          indOk = false;
          undecidedReason = undecidedReason || 'Inductive implication';
          let bestViol = 0;
          let bestPt: [number, number] | null = null;
          for (const [px, py] of sampleWitnessPoints(box)) {
            const v = mlp.forward([px, py]);
            if (v <= 0) {
              const [nx, ny] = spec.branches[0].stepConcrete(px, py);
              const vn = mlp.forward([nx, ny]);
              if (vn > bestViol) {
                bestViol = vn;
                bestPt = [px, py];
              }
            }
          }
          if (bestPt) {
            indCex++;
            cellHasCex = true;
            counterexamples.push({
              kind: 'inductive',
              x: bestPt[0],
              y: bestPt[1],
              violation: bestViol,
            });
          }
        }
      }
    } else {
      if (vBounds.lo >= 0) {
        nonNegProven++;
      } else {
        nonNegOk = false;
        undecidedReason = undecidedReason || 'Non-negativity V >= 0';
        let bestViol = 0;
        let bestPt: [number, number] | null = null;
        for (const [px, py] of sampleWitnessPoints(box)) {
          const v = mlp.forward([px, py]);
          if (v < 0 && -v > bestViol) {
            bestViol = -v;
            bestPt = [px, py];
          }
        }
        if (bestPt) {
          nonNegCex++;
          cellHasCex = true;
          counterexamples.push({
            kind: 'nonneg',
            x: bestPt[0],
            y: bestPt[1],
            violation: bestViol,
          });
        }
      }

      const inTarget = spec.targetSet ? boxInsideRegion(box, spec.targetSet) : false;
      const inUnsafe = boxInsideRegion(box, spec.unsafeSet);

      if (inTarget || inUnsafe) {
        indProven++;
      } else {
        const b1 = spec.branches[0].stepInterval(box);
        const b2 = spec.branches[1].stepInterval(box);
        const v1Bounds = mlp.forwardInterval(b1);
        const v2Bounds = mlp.forwardInterval(b2);
        const expBounds = add(
          scale(spec.branches[0].probability, v1Bounds),
          scale(spec.branches[1].probability, v2Bounds)
        );
        const diffBounds = sub(expBounds, vBounds);

        if (diffBounds.hi <= -spec.epsilon) {
          indProven++;
        } else {
          indOk = false;
          undecidedReason = undecidedReason || 'Supermartingale decrease';
          let bestViol = 0;
          let bestPt: [number, number] | null = null;
          for (const [px, py] of sampleWitnessPoints(box)) {
            if (spec.targetSet && containsPoint(spec.targetSet, px, py)) continue;
            if (containsPoint(spec.unsafeSet, px, py)) continue;
            const v = mlp.forward([px, py]);
            const [x1, y1] = spec.branches[0].stepConcrete(px, py);
            const [x2, y2] = spec.branches[1].stepConcrete(px, py);
            const ev =
              spec.branches[0].probability * mlp.forward([x1, y1]) +
              spec.branches[1].probability * mlp.forward([x2, y2]);
            const viol = ev - v + spec.epsilon;
            if (viol > bestViol) {
              bestViol = viol;
              bestPt = [px, py];
            }
          }
          if (bestPt) {
            indCex++;
            cellHasCex = true;
            counterexamples.push({
              kind: 'supermartingale',
              x: bestPt[0],
              y: bestPt[1],
              violation: bestViol,
            });
          }
        }
      }
    }

    const allOk = initOk && unsafeOk && indOk && nonNegOk;
    if (allOk) {
      verifiedCells.push({ box, depth });
      verifiedArea += boxArea(box);
    } else if (cellHasCex) {
      if (!initOk && initCex === 0) initUndecided++;
      if (!unsafeOk && unsafeCex === 0) unsafeUndecided++;
      if (!indOk && indCex === 0) indUndecided++;
      if (!nonNegOk && nonNegCex === 0) nonNegUndecided++;
    } else if (depth < maxDepth && totalCellsEvaluated + (queue.length - qHead) + 4 <= maxTotalCells) {
      const children = splitQuad(box);
      splitCount++;
      queue.push(
        { box: children[0], depth: depth + 1 },
        { box: children[1], depth: depth + 1 },
        { box: children[2], depth: depth + 1 },
        { box: children[3], depth: depth + 1 }
      );
    } else {
      undecidedCells.push({ box, depth, reason: undecidedReason });
      if (!initOk) initUndecided++;
      if (!unsafeOk) unsafeUndecided++;
      if (!indOk) indUndecided++;
      if (!nonNegOk) nonNegUndecided++;
    }
  }

  const runtimeMs = performance.now() - tStart;
  const verifiedAreaRatio = Math.min(1, verifiedArea / totalDomainArea);

  const overallStatus: ConditionStatus =
    counterexamples.length === 0 && undecidedCells.length === 0
      ? 'VERIFIED'
      : counterexamples.length > 0
      ? 'COUNTEREXAMPLES'
      : 'UNDECIDED';

  const makeCondStatus = (cex: number, und: number): ConditionStatus => {
    if (cex > 0) return 'COUNTEREXAMPLES';
    if (und > 0) return 'UNDECIDED';
    if (overallStatus === 'VERIFIED') return 'VERIFIED';
    return cex === 0 && und === 0 ? 'VERIFIED' : 'UNDECIDED';
  };

  const conditionReports: ConditionReport[] =
    spec.mode === 'invariant'
      ? [
          {
            id: 'init',
            label: 'Initial Set (X_I)',
            conditionText: 'V(x) <= 0',
            status: makeCondStatus(initCex, initUndecided),
            provenCells: initProven,
            cexCount: initCex,
            undecidedCells: initUndecided,
          },
          {
            id: 'unsafe',
            label: 'Unsafe Set (X_U)',
            conditionText: 'V(x) > 0',
            status: makeCondStatus(unsafeCex, unsafeUndecided),
            provenCells: unsafeProven,
            cexCount: unsafeCex,
            undecidedCells: unsafeUndecided,
          },
          {
            id: 'inductive',
            label: 'Inductive Step (D)',
            conditionText: 'V(x) <= 0 => V(f(x)) <= 0',
            status: makeCondStatus(indCex, indUndecided),
            provenCells: indProven,
            cexCount: indCex,
            undecidedCells: indUndecided,
          },
        ]
      : [
          {
            id: 'nonneg',
            label: 'Non-Negativity (D)',
            conditionText: 'V(x) >= 0',
            status: makeCondStatus(nonNegCex, nonNegUndecided),
            provenCells: nonNegProven,
            cexCount: nonNegCex,
            undecidedCells: nonNegUndecided,
          },
          {
            id: 'init',
            label: 'Initial Bound (X_I)',
            conditionText: 'V(x) <= 0.2',
            status: makeCondStatus(initCex, initUndecided),
            provenCells: initProven,
            cexCount: initCex,
            undecidedCells: initUndecided,
          },
          {
            id: 'unsafe',
            label: 'Unsafe Bound (X_U)',
            conditionText: 'V(x) >= 1.0',
            status: makeCondStatus(unsafeCex, unsafeUndecided),
            provenCells: unsafeProven,
            cexCount: unsafeCex,
            undecidedCells: unsafeUndecided,
          },
          {
            id: 'supermartingale',
            label: 'Drift Decrease (D\\(X_T U X_U))',
            conditionText: 'E[V(x\')] <= V(x) - 0.005',
            status: makeCondStatus(indCex, indUndecided),
            provenCells: indProven,
            cexCount: indCex,
            undecidedCells: indUndecided,
          },
        ];

  return {
    status: overallStatus,
    verifiedCells,
    undecidedCells,
    counterexamples,
    verifiedAreaRatio,
    totalCellsEvaluated,
    splitCount,
    maxDepthReached,
    runtimeMs,
    conditionReports,
  };
}
